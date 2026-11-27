import hashlib
from datetime import datetime, timedelta, timezone

import pytest

from odp.config import config
from odp.const.db import UploadJobStatus, UploadTargetRepo
from odp.db import Session
from odp.db.models import UploadJob
from odp.queuer.settings import QueuerSettings
from odp.queuer.webdav import ConnectivityError, WebDAVError
from odp.queuer.worker import purge_staged_files, recover_stale_jobs, run_cycle
from test.factories import SubmissionFactory

SETTINGS = QueuerSettings(concurrency=2, max_retries=3)


def new_submission_id() -> int:
    return SubmissionFactory().id


class FakeClient:
    """In-memory stand-in for a WebDAV repository."""

    def __init__(self, healthy=True, upload_error=None):
        self._healthy = healthy
        self.upload_error = upload_error
        self.files = {}
        self.cleared = []
        self.folders = []

    def healthy(self):
        return self._healthy

    def ensure_folder(self, path):
        self.folders.append(path)

    def delete(self, path):
        self.cleared.append(path)
        self.files = {k: v for k, v in self.files.items() if not k.startswith(path + '/')}

    def upload(self, path, fileobj, sha256=None):
        if self.upload_error:
            raise self.upload_error
        self.files[path] = fileobj.read()

    def size(self, path):
        return len(self.files[path]) if path in self.files else None


@pytest.fixture
def staging_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config.NEXTCLOUD, 'STAGING_DIR', str(tmp_path))
    return tmp_path


def make_job(staging_dir, submission_id, name='data.zip', content=b'dataset', clear=False, repo=UploadTargetRepo.SAEON_REPO, **kwargs):
    folder = staging_dir / str(submission_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(content)
    job = UploadJob(
        submission_id=submission_id,
        target_repo=repo,
        destination_path=f'ODP Data Submissions/{submission_id}',
        staging_path=f'{submission_id}/{name}',
        file_name=name,
        file_size=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        clear_destination=clear,
        retry_count=0,
        **{'status': UploadJobStatus.pending, **kwargs},
    )
    job.save()
    Session.commit()
    return job.id


def reload(job_id):
    Session.remove()
    return Session.get(UploadJob, job_id)


def run(client, repo=UploadTargetRepo.SAEON_REPO):
    run_cycle(SETTINGS, lambda r: client if r == repo else None)


def test_uploads_pending_job(staging_dir):
    submission = new_submission_id()
    job_id = make_job(staging_dir, submission)
    client = FakeClient()

    run(client)

    job = reload(job_id)
    assert job.status == UploadJobStatus.uploaded
    assert job.uploaded_at is not None
    assert client.files == {f'ODP Data Submissions/{submission}/data.zip': b'dataset'}
    assert client.folders == [f'ODP Data Submissions/{submission}']


def test_unhealthy_remote_leaves_jobs_untouched(staging_dir):
    job_id = make_job(staging_dir, new_submission_id())

    run(FakeClient(healthy=False))

    job = reload(job_id)
    assert job.status == UploadJobStatus.pending
    assert job.retry_count == 0


def test_outage_during_upload_is_not_counted(staging_dir):
    job_id = make_job(staging_dir, new_submission_id())

    run(FakeClient(upload_error=ConnectivityError('connection reset')))

    job = reload(job_id)
    assert job.status == UploadJobStatus.pending
    assert job.retry_count == 0
    assert 'unavailable' in job.last_error


def test_upload_error_counts_and_stops_at_max_retries(staging_dir):
    job_id = make_job(staging_dir, new_submission_id())
    client = FakeClient(upload_error=WebDAVError('PUT: HTTP 403'))

    for expected in (1, 2, 3):
        run(client)
        job = reload(job_id)
        assert job.status == UploadJobStatus.failed
        assert job.retry_count == expected
        assert 'HTTP 403' in job.last_error

    client.upload_error = None
    run(client)  # retry budget spent: not claimed again
    assert reload(job_id).status == UploadJobStatus.failed


def test_failed_job_is_retried_and_succeeds(staging_dir):
    job_id = make_job(staging_dir, new_submission_id())

    run(FakeClient(upload_error=WebDAVError('boom')))
    assert reload(job_id).status == UploadJobStatus.failed

    run(FakeClient())
    job = reload(job_id)
    assert job.status == UploadJobStatus.uploaded
    assert job.last_error is None


def test_corrupted_staged_file_fails_permanently(staging_dir):
    submission = new_submission_id()
    job_id = make_job(staging_dir, submission)
    (staging_dir / str(submission) / 'data.zip').write_bytes(b'DATASET')  # same size, different bytes
    client = FakeClient()

    run(client)

    job = reload(job_id)
    assert job.status == UploadJobStatus.failed
    assert job.retry_count == SETTINGS.max_retries
    assert client.files == {}


def test_missing_staged_file_fails_permanently(staging_dir):
    submission = new_submission_id()
    job_id = make_job(staging_dir, submission)
    (staging_dir / str(submission) / 'data.zip').unlink()

    run(FakeClient())

    job = reload(job_id)
    assert job.status == UploadJobStatus.failed
    assert 'missing' in job.last_error


def test_destination_cleared_once_per_group(staging_dir):
    submission = new_submission_id()
    first = make_job(staging_dir, submission, name='a.zip', content=b'aaa', clear=True)
    second = make_job(staging_dir, submission, name='b.zip', content=b'bbbb', clear=True)
    client = FakeClient()
    client.files[f'ODP Data Submissions/{submission}/old.zip'] = b'stale'

    run(client)

    assert client.cleared == [f'ODP Data Submissions/{submission}']
    assert sorted(client.files) == [f'ODP Data Submissions/{submission}/a.zip',
                                    f'ODP Data Submissions/{submission}/b.zip']
    assert reload(first).status == reload(second).status == UploadJobStatus.uploaded


def test_unconfigured_repo_jobs_stay_pending(staging_dir):
    job_id = make_job(staging_dir, new_submission_id(), repo=UploadTargetRepo.MIMS_REPO)

    run(FakeClient())  # factory only configures SAEON_REPO

    job = reload(job_id)
    assert job.status == UploadJobStatus.pending
    assert job.retry_count == 0


def test_recover_stale_syncing_jobs(staging_dir):
    submission = new_submission_id()
    stale = make_job(staging_dir, submission, name='stale.zip', status=UploadJobStatus.syncing)
    fresh = make_job(staging_dir, submission, name='fresh.zip', status=UploadJobStatus.syncing)
    job = Session.get(UploadJob, stale)
    job.updated_at = datetime.now(timezone.utc) - timedelta(minutes=SETTINGS.stale_syncing_minutes + 5)
    Session.commit()

    assert recover_stale_jobs(SETTINGS) == 1

    assert reload(stale).status == UploadJobStatus.pending
    assert reload(fresh).status == UploadJobStatus.syncing


def test_purge_old_uploaded_files_only(staging_dir):
    submission = new_submission_id()
    old = make_job(staging_dir, submission, name='old.zip', status=UploadJobStatus.uploaded,
                   uploaded_at=datetime.now(timezone.utc) - timedelta(days=SETTINGS.retention_days + 1))
    recent = make_job(staging_dir, submission, name='recent.zip', status=UploadJobStatus.uploaded,
                      uploaded_at=datetime.now(timezone.utc))
    pending = make_job(staging_dir, submission, name='pending.zip')

    assert purge_staged_files(SETTINGS) == 1

    folder = staging_dir / str(submission)
    assert not (folder / 'old.zip').exists()
    assert (folder / 'recent.zip').exists()
    assert (folder / 'pending.zip').exists()
