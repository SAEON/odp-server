import logging
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import PurePosixPath

from fastapi import HTTPException
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool
from starlette.status import HTTP_404_NOT_FOUND, HTTP_409_CONFLICT, HTTP_422_UNPROCESSABLE_ENTITY

from odp.api.lib.nextcloud import NEXTCLOUD_SUBMISSIONS_FOLDER
from odp.api.lib.upload_staging import normalize_destination, resolve_staged_file, sha256_file, staging_root
from odp.const.db import UploadJobStatus, UploadTargetRepo
from odp.db import Session
from odp.db.models import UploadJob

logger = logging.getLogger(__name__)

SYNCING_CONFLICT = 'A transfer of this submission\'s file is in progress; try again shortly'


def assert_not_syncing(submission_id: int) -> None:
    """Refuse changes to a submission's staged files while the worker is transferring them.

    The submission's job rows stay locked until the request commits, so the
    worker (which skips locked rows) cannot claim them in the meantime.
    """
    statuses = Session.execute(
        select(UploadJob.status).where(UploadJob.submission_id == submission_id).with_for_update()
    ).scalars().all()
    if UploadJobStatus.syncing in statuses:
        raise HTTPException(HTTP_409_CONFLICT, SYNCING_CONFLICT)


@dataclass(frozen=True)
class StagedFile:
    file_name: str
    destination_path: str
    staging_path: str
    file_size: int
    sha256: str


# NOTE: the ORM session is shared by all requests on the event loop thread, so
# callers must finish all awaited file work before touching the database, and
# must not await between database operations.


def submission_destination(submission_id: int) -> str:
    """The only remote folder a submission's files may be sent to."""
    return f'{NEXTCLOUD_SUBMISSIONS_FOLDER}/{submission_id}'


async def inspect_staged_file(
        *,
        submission_id: int,
        destination_path: str,
        file_path: str,
        file_name: str,
        file_size: int,
) -> StagedFile:
    """Validate a file in the staging directory and checksum it. No database access."""
    if file_name != PurePosixPath(file_name).name or file_name in ('', '.', '..'):
        raise HTTPException(HTTP_422_UNPROCESSABLE_ENTITY, 'file_name must not contain a path')

    try:
        destination_path = normalize_destination(destination_path)
        staged_file = resolve_staged_file(file_path)
    except ValueError as e:
        raise HTTPException(HTTP_422_UNPROCESSABLE_ENTITY, str(e))

    # The worker may clear the destination folder, so a caller must not be able to
    # name any other folder, nor send another submission's files.
    expected = submission_destination(submission_id)
    destination_path = destination_path.removeprefix('UPLOAD/')  # the worker adds the root
    if destination_path != expected:
        raise HTTPException(HTTP_422_UNPROCESSABLE_ENTITY, f"destination_path must be '{expected}'")

    if staging_root() / str(submission_id) not in staged_file.parents:
        raise HTTPException(HTTP_422_UNPROCESSABLE_ENTITY, f"file_path must be inside '{submission_id}/'")

    if not staged_file.is_file():
        raise HTTPException(HTTP_404_NOT_FOUND, 'Staged file not found')

    if (actual_size := staged_file.stat().st_size) != file_size:
        raise HTTPException(
            HTTP_422_UNPROCESSABLE_ENTITY,
            f'file_size mismatch: expected {file_size}, found {actual_size}',
        )

    return StagedFile(
        file_name=file_name,
        destination_path=destination_path,
        staging_path=staged_file.relative_to(staging_root()).as_posix(),
        file_size=actual_size,
        sha256=await run_in_threadpool(sha256_file, staged_file),
    )


def save_upload_job(
        submission_id: int,
        staged: StagedFile,
        target_repo: UploadTargetRepo,
        clear_destination: bool,
) -> UploadJob:
    """Create the job for a staged file. Re-queuing the same
    (submission_id, file_name) replaces the earlier job and resets it to pending.
    """
    job = Session.execute(
        select(UploadJob)
        .where(UploadJob.submission_id == submission_id, UploadJob.file_name == staged.file_name)
        .with_for_update()
    ).scalar_one_or_none()

    if job is None:
        job = UploadJob(submission_id=submission_id, file_name=staged.file_name)
    elif job.status == UploadJobStatus.syncing:
        raise HTTPException(HTTP_409_CONFLICT, SYNCING_CONFLICT)

    job.target_repo = target_repo
    job.destination_path = staged.destination_path
    job.staging_path = staged.staging_path
    job.file_size = staged.file_size
    job.sha256 = staged.sha256
    job.clear_destination = clear_destination
    job.status = UploadJobStatus.pending
    job.retry_count = 0
    job.last_error = None
    job.uploaded_at = None
    job.updated_at = datetime.now(timezone.utc)
    job.save()
    Session.refresh(job)

    return job


def discard_other_uploads(submission_id: int, keep_file_name: str) -> None:
    """Drop queued jobs and staged files for a submission other than
    `keep_file_name`, so a replacement dataset supersedes the old one."""
    assert_not_syncing(submission_id)
    others = Session.execute(
        select(UploadJob).where(UploadJob.submission_id == submission_id, UploadJob.file_name != keep_file_name)
    ).scalars().all()
    for job in others:
        try:
            resolve_staged_file(job.staging_path).unlink(missing_ok=True)
        except (ValueError, OSError):
            logger.exception(f'Could not remove staged file {job.staging_path}')
        job.delete()


def remove_submission_uploads(submission_id: int) -> None:
    """Delete a submission's staged files. Its queued jobs are removed by
    the foreign key cascade when the submission row is deleted."""
    assert_not_syncing(submission_id)
    shutil.rmtree(staging_root() / str(submission_id), ignore_errors=True)
