import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from sqlalchemy import select

from odp.api.lib.upload_staging import resolve_staged_file, sha256_file
from odp.const.db import UploadJobStatus, UploadTargetRepo
from odp.db import Session
from odp.db.models import UploadJob
from odp.queuer.repos import get_client
from odp.queuer.settings import QueuerSettings
from odp.queuer.webdav import ConnectivityError, WebDAVClient

logger = logging.getLogger(__name__)

ClientFactory = Callable[[UploadTargetRepo], Optional[WebDAVClient]]


@contextmanager
def db_transaction():
    """Commit on success, roll back on error, and always release the
    thread's session so each unit of work starts with a fresh one."""
    try:
        yield Session
        Session.commit()
    except Exception:
        Session.rollback()
        raise
    finally:
        Session.remove()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def recover_stale_jobs(settings: QueuerSettings) -> int:
    """Return jobs abandoned in `syncing` (e.g. by a crashed worker) to `pending`."""
    cutoff = _now() - timedelta(minutes=settings.stale_syncing_minutes)
    with db_transaction():
        jobs = Session.execute(
            select(UploadJob)
            .where(UploadJob.status == UploadJobStatus.syncing, UploadJob.updated_at < cutoff)
            .with_for_update(skip_locked=True)
        ).scalars().all()
        for job in jobs:
            job.status = UploadJobStatus.pending
        return len(jobs)


def claim_jobs(repo: UploadTargetRepo, settings: QueuerSettings) -> list[tuple[int, int, str]]:
    """Atomically mark a batch of due jobs as `syncing` and return them as
    (job_id, submission_id, destination_path) tuples. SKIP LOCKED means
    overlapping workers never claim the same job."""
    with db_transaction():
        jobs = Session.execute(
            select(UploadJob)
            .where(
                UploadJob.target_repo == repo,
                UploadJob.status.in_((UploadJobStatus.pending, UploadJobStatus.failed)),
                UploadJob.retry_count < settings.max_retries,
            )
            .order_by(UploadJob.created_at, UploadJob.id)
            .limit(settings.batch_size)
            .with_for_update(skip_locked=True)
        ).scalars().all()
        for job in jobs:
            job.status = UploadJobStatus.syncing
        return [(j.id, j.submission_id, j.destination_path) for j in jobs]


def _release(job_id: int, error: str) -> None:
    """Put a job back in the queue without counting a failure (remote outage)."""
    with db_transaction():
        if job := Session.get(UploadJob, job_id):
            job.status = UploadJobStatus.pending
            job.last_error = error[:1000]


def _fail(job_id: int, error: str, settings: QueuerSettings, permanent: bool = False) -> None:
    with db_transaction():
        if job := Session.get(UploadJob, job_id):
            job.status = UploadJobStatus.failed
            job.retry_count = settings.max_retries if permanent else job.retry_count + 1
            job.last_error = error[:1000]


def _complete(job_id: int) -> None:
    with db_transaction():
        if job := Session.get(UploadJob, job_id):
            job.status = UploadJobStatus.uploaded
            job.uploaded_at = _now()
            job.last_error = None


def process_job(job_id: int, client: WebDAVClient, settings: QueuerSettings, clear_first: bool) -> bool:
    """Transfer one job. Returns False if the remote became unavailable
    (the job is released uncounted and the caller should stop), else True."""
    with db_transaction():
        job = Session.get(UploadJob, job_id)
        if job is None:  # submission deleted while queued
            return True
        folder, remote_file = job.destination_path, f'{job.destination_path}/{job.file_name}'
        staging_path, file_size, sha256 = job.staging_path, job.file_size, job.sha256
        clear = job.clear_destination and clear_first

    try:
        local = resolve_staged_file(staging_path)
        if not local.is_file():
            _fail(job_id, f'staged file missing: {staging_path}', settings, permanent=True)
            return True
        if local.stat().st_size != file_size or sha256_file(local) != sha256:
            _fail(job_id, 'staged file does not match recorded size/checksum', settings, permanent=True)
            return True

        if clear:
            client.delete(folder)
        client.ensure_folder(folder)
        with open(local, 'rb') as f:
            client.upload(remote_file, f, sha256)

        remote_size = client.size(remote_file)
        if remote_size != file_size:
            raise ValueError(f'size mismatch after upload: remote {remote_size}, expected {file_size}')

    except ConnectivityError as e:
        logger.warning(f'Upload job {job_id} paused, remote unavailable: {e}')
        _release(job_id, f'remote unavailable: {e}')
        return False
    except Exception as e:
        logger.exception(f'Upload job {job_id} failed')
        _fail(job_id, str(e), settings)
        return True

    _complete(job_id)
    logger.info(f'Upload job {job_id} uploaded to {remote_file}')
    return True


def process_group(job_ids: list[int], client: WebDAVClient, settings: QueuerSettings) -> bool:
    """Process the jobs of one (submission, destination) in order. The
    destination is cleared at most once, before the group's first file,
    so sibling files are not wiped. Jobs left over after an outage are
    released uncounted. Returns False if the remote went away."""
    for i, job_id in enumerate(job_ids):
        if not process_job(job_id, client, settings, clear_first=(i == 0)):
            for remaining in job_ids[i + 1:]:
                _release(remaining, 'remote unavailable')
            return False
    return True


def sync_repo(repo: UploadTargetRepo, client: WebDAVClient, settings: QueuerSettings) -> None:
    if not client.healthy():
        logger.warning(f'{repo.value} unavailable; skipping this run')
        return

    claimed = claim_jobs(repo, settings)
    if not claimed:
        return
    logger.info(f'{repo.value}: syncing {len(claimed)} job(s)')

    groups: dict[tuple[int, str], list[int]] = defaultdict(list)
    for job_id, submission_id, destination in claimed:
        groups[(submission_id, destination)].append(job_id)

    with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
        results = list(pool.map(lambda ids: process_group(ids, client, settings), groups.values()))

    if not all(results):
        logger.warning(f'{repo.value} became unavailable mid-run; unfinished jobs returned to the queue')


def purge_staged_files(settings: QueuerSettings, limit: int = 200) -> int:
    """Delete staged copies of files uploaded more than `retention_days` ago."""
    cutoff = _now() - timedelta(days=settings.retention_days)
    with db_transaction():
        rows = Session.execute(
            select(UploadJob.staging_path)
            .where(UploadJob.status == UploadJobStatus.uploaded, UploadJob.uploaded_at < cutoff)
            .limit(limit)
        ).all()

    purged = 0
    for (staging_path,) in rows:
        try:
            path = resolve_staged_file(staging_path)
            if path.is_file():
                path.unlink()
                purged += 1
            try:
                path.parent.rmdir()  # only succeeds when empty
            except OSError:
                pass
        except Exception:
            logger.exception(f'Could not purge staged file {staging_path}')
    return purged


def run_cycle(settings: QueuerSettings, client_factory: ClientFactory = get_client) -> None:
    """One sync pass over every target repository."""
    recover_stale_jobs(settings)

    for repo in UploadTargetRepo:
        client = client_factory(repo)
        if client is None:
            logger.debug(f'{repo.value} not configured; skipping')
            continue
        try:
            sync_repo(repo, client, settings)
        except Exception:
            logger.exception(f'Sync of {repo.value} failed')

    purge_staged_files(settings)
