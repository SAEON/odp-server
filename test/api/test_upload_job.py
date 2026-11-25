import hashlib

import pytest
from sqlalchemy import select

from odp.config import config
from odp.const import ODPScope
from odp.const.db import UploadJobStatus
from odp.db import Session
from odp.db.models import UploadJob
from test.api import assert_forbidden
from test.factories import SubmissionFactory


@pytest.fixture
def staging_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config.NEXTCLOUD, 'STAGING_DIR', str(tmp_path))
    return tmp_path


def stage_file(staging_dir, submission_id, name='data.zip', content=b'dataset-bytes'):
    folder = staging_dir / str(submission_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(content)
    return f'{submission_id}/{name}', content


def payload(submission, file_path, size, **overrides):
    return {
        'submission_id': submission.id,
        'target_repo': 'SAEON_REPO',
        'destination_path': f'/ODP Data Submissions/{submission.id}/',
        'file_path': file_path,
        'file_name': 'data.zip',
        'file_size': size,
        'clear_destination': True,
        **overrides,
    }


@pytest.mark.require_scope(ODPScope.SUBMISSION_WRITE)
def test_enqueue_upload_job(api, staging_dir, scopes):
    authorized = ODPScope.SUBMISSION_WRITE in scopes
    submission = SubmissionFactory()
    file_path, content = stage_file(staging_dir, submission.id)

    r = api(scopes).post('/upload_job/', json=payload(submission, file_path, len(content)))

    if authorized:
        assert r.status_code == 200
        assert r.json()['status'] == 'pending'
        assert r.json()['sha256'] == hashlib.sha256(content).hexdigest()
        assert r.json()['destination_path'] == f'ODP Data Submissions/{submission.id}'
        assert r.json()['staging_path'] == file_path
        Session.expire_all()
        job = Session.execute(select(UploadJob)).scalar_one()
        assert job.submission_id == submission.id
        assert job.clear_destination is True
    else:
        assert_forbidden(r)


def test_reenqueue_replaces_job(api, staging_dir):
    scopes = [ODPScope.SUBMISSION_WRITE]
    submission = SubmissionFactory()
    file_path, content = stage_file(staging_dir, submission.id)
    r = api(scopes).post('/upload_job/', json=payload(submission, file_path, len(content)))
    first_id = r.json()['id']

    job = Session.get(UploadJob, first_id)
    job.status = UploadJobStatus.failed
    job.retry_count = 5
    job.last_error = 'boom'
    job.save()

    new_content = b'a-newer-version'
    stage_file(staging_dir, submission.id, content=new_content)
    r = api(scopes).post('/upload_job/', json=payload(submission, file_path, len(new_content)))

    assert r.status_code == 200
    assert r.json()['id'] == first_id
    assert r.json()['status'] == 'pending'
    assert r.json()['retry_count'] == 0
    assert r.json()['last_error'] is None
    assert r.json()['sha256'] == hashlib.sha256(new_content).hexdigest()
    assert len(Session.execute(select(UploadJob)).scalars().all()) == 1


def test_reenqueue_while_syncing_conflicts(api, staging_dir):
    scopes = [ODPScope.SUBMISSION_WRITE]
    submission = SubmissionFactory()
    file_path, content = stage_file(staging_dir, submission.id)
    r = api(scopes).post('/upload_job/', json=payload(submission, file_path, len(content)))

    job = Session.get(UploadJob, r.json()['id'])
    job.status = UploadJobStatus.syncing
    job.save()

    r = api(scopes).post('/upload_job/', json=payload(submission, file_path, len(content)))
    assert r.status_code == 409


def test_enqueue_unknown_submission(api, staging_dir):
    file_path, content = stage_file(staging_dir, 999999)
    body = {
        'submission_id': 999999, 'target_repo': 'SAEON_REPO', 'destination_path': 'x',
        'file_path': file_path, 'file_name': 'data.zip', 'file_size': len(content),
    }
    assert api([ODPScope.SUBMISSION_WRITE]).post('/upload_job/', json=body).status_code == 404


def test_enqueue_missing_file(api, staging_dir):
    submission = SubmissionFactory()
    r = api([ODPScope.SUBMISSION_WRITE]).post('/upload_job/', json=payload(submission, f'{submission.id}/nope.zip', 5))
    assert r.status_code == 404


def test_enqueue_size_mismatch(api, staging_dir):
    submission = SubmissionFactory()
    file_path, content = stage_file(staging_dir, submission.id)
    r = api([ODPScope.SUBMISSION_WRITE]).post('/upload_job/', json=payload(submission, file_path, len(content) + 1))
    assert r.status_code == 422
    assert Session.execute(select(UploadJob)).first() is None


@pytest.mark.parametrize('bad_path', ['../outside.zip', '/etc/passwd', '1/../../outside.zip'])
def test_enqueue_rejects_path_escape(api, staging_dir, bad_path):
    submission = SubmissionFactory()
    r = api([ODPScope.SUBMISSION_WRITE]).post('/upload_job/', json=payload(submission, bad_path, 1))
    assert r.status_code in (404, 422)
    assert Session.execute(select(UploadJob)).first() is None


@pytest.mark.parametrize('bad_destination', ['', '/', '../x', 'a/../../b'])
def test_enqueue_rejects_bad_destination(api, staging_dir, bad_destination):
    submission = SubmissionFactory()
    file_path, content = stage_file(staging_dir, submission.id)
    r = api([ODPScope.SUBMISSION_WRITE]).post(
        '/upload_job/', json=payload(submission, file_path, len(content), destination_path=bad_destination))
    assert r.status_code == 422


@pytest.mark.parametrize('bad_name', ['a/b.zip', '..', '../b.zip'])
def test_enqueue_rejects_path_in_file_name(api, staging_dir, bad_name):
    submission = SubmissionFactory()
    file_path, content = stage_file(staging_dir, submission.id)
    r = api([ODPScope.SUBMISSION_WRITE]).post(
        '/upload_job/', json=payload(submission, file_path, len(content), file_name=bad_name))
    assert r.status_code == 422
