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
    client = api([ODPScope.SUBMISSION_WRITE])
    submission = SubmissionFactory()
    file_path, content = stage_file(staging_dir, submission.id)
    r = client.post('/upload_job/', json=payload(submission, file_path, len(content)))
    first_id = r.json()['id']

    job = Session.get(UploadJob, first_id)
    job.status = UploadJobStatus.failed
    job.retry_count = 5
    job.last_error = 'boom'
    job.save()
    Session.commit()

    new_content = b'a-newer-version'
    stage_file(staging_dir, submission.id, content=new_content)
    r = client.post('/upload_job/', json=payload(submission, file_path, len(new_content)))

    assert r.status_code == 200
    assert r.json()['id'] == first_id
    assert r.json()['status'] == 'pending'
    assert r.json()['retry_count'] == 0
    assert r.json()['last_error'] is None
    assert r.json()['sha256'] == hashlib.sha256(new_content).hexdigest()
    assert len(Session.execute(select(UploadJob)).scalars().all()) == 1


def test_reenqueue_while_syncing_conflicts(api, staging_dir):
    client = api([ODPScope.SUBMISSION_WRITE])
    submission = SubmissionFactory()
    file_path, content = stage_file(staging_dir, submission.id)
    r = client.post('/upload_job/', json=payload(submission, file_path, len(content)))

    job = Session.get(UploadJob, r.json()['id'])
    job.status = UploadJobStatus.syncing
    job.save()
    Session.commit()

    r = client.post('/upload_job/', json=payload(submission, file_path, len(content)))
    assert r.status_code == 409


def test_enqueue_unknown_submission(api, staging_dir):
    file_path, content = stage_file(staging_dir, 999999)
    body = {
        'submission_id': 999999, 'target_repo': 'SAEON_REPO', 'destination_path': 'ODP Data Submissions/999999',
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


def make_job(submission, name='data.zip', **kwargs):
    job = UploadJob(
        submission_id=submission.id,
        target_repo='SAEON_REPO',
        destination_path=f'ODP Data Submissions/{submission.id}',
        staging_path=f'{submission.id}/{name}',
        file_name=name,
        file_size=1,
        sha256='0' * 64,
        retry_count=0,
        **{'status': UploadJobStatus.pending, **kwargs},
    )
    job.save()
    Session.commit()
    return job


@pytest.mark.require_scope(ODPScope.SUBMISSION_ADMIN)
def test_list_upload_jobs(api, scopes):
    client = api(scopes)
    authorized = ODPScope.SUBMISSION_ADMIN in scopes
    submission = SubmissionFactory()
    make_job(submission, 'a.zip')
    make_job(submission, 'b.zip', status=UploadJobStatus.failed)
    failed_only = make_job(submission, 'c.zip', status=UploadJobStatus.failed)

    r = client.get('/upload_job/', params={'status': 'failed'})

    if authorized:
        assert r.status_code == 200
        assert r.json()['total'] == 2
        assert r.json()['items'][0]['id'] == failed_only.id  # newest first
        assert {i['status'] for i in r.json()['items']} == {'failed'}
        assert client.get('/upload_job/').json()['total'] == 3
    else:
        assert_forbidden(r)


@pytest.mark.require_scope(ODPScope.SUBMISSION_ADMIN)
def test_retry_upload_job(api, scopes):
    authorized = ODPScope.SUBMISSION_ADMIN in scopes
    job = make_job(SubmissionFactory(), status=UploadJobStatus.failed, last_error='boom')
    job.retry_count = 5
    job.save()
    Session.commit()

    r = api(scopes).put(f'/upload_job/{job.id}/retry')

    if authorized:
        assert r.status_code == 200
        assert r.json()['status'] == 'pending'
        assert r.json()['retry_count'] == 0
        assert r.json()['last_error'] is None
    else:
        assert_forbidden(r)


@pytest.mark.parametrize('status', [UploadJobStatus.pending, UploadJobStatus.syncing, UploadJobStatus.uploaded])
def test_retry_only_failed_jobs(api, status):
    client = api([ODPScope.SUBMISSION_ADMIN])
    job = make_job(SubmissionFactory(), status=status)
    assert client.put(f'/upload_job/{job.id}/retry').status_code == 409
    assert client.put('/upload_job/999999/retry').status_code == 404


def test_list_submission_upload_jobs(api):
    client = api([ODPScope.SUBMISSION_READ])
    submission = SubmissionFactory()
    make_job(submission)
    make_job(SubmissionFactory())

    r = client.get(f'/upload_job/submission/{submission.id}',
                                            params={'user_id': submission.user_id})
    assert r.status_code == 200
    assert [j['submission_id'] for j in r.json()] == [submission.id]

    r = client.get(f'/upload_job/submission/{submission.id}', params={'user_id': 'someone-else'})
    assert r.status_code == 404


def test_dataset_upload_stages_and_enqueues(api, staging_dir):
    submission = SubmissionFactory()

    r = api([ODPScope.SUBMISSION_WRITE]).put(
        f'/submission/{submission.id}/upload', files={'file': ('big data.zip', b'payload')})

    assert r.status_code == 200
    assert (staging_dir / str(submission.id) / 'big data.zip').read_bytes() == b'payload'
    assert not list((staging_dir / str(submission.id)).glob('*.part'))
    Session.expire_all()
    job = Session.execute(select(UploadJob)).scalar_one()
    assert job.status == UploadJobStatus.pending
    assert job.clear_destination is True
    assert job.destination_path == f'ODP Data Submissions/{submission.id}'
    assert job.sha256 == hashlib.sha256(b'payload').hexdigest()
    assert Session.get(type(submission), submission.id).dataset_file_name == 'big data.zip'


def test_dataset_reupload_replaces_previous_file(api, staging_dir):
    submission = SubmissionFactory()
    client = api([ODPScope.SUBMISSION_WRITE])
    put = lambda name, body: client.put(
        f'/submission/{submission.id}/upload', files={'file': (name, body)})

    assert put('old.zip', b'old').status_code == 200
    assert put('new.zip', b'newer').status_code == 200

    Session.expire_all()
    jobs = Session.execute(select(UploadJob)).scalars().all()
    assert [j.file_name for j in jobs] == ['new.zip']
    assert not (staging_dir / str(submission.id) / 'old.zip').exists()
    assert (staging_dir / str(submission.id) / 'new.zip').exists()


def test_dataset_upload_blocked_while_syncing(api, staging_dir):
    submission = SubmissionFactory()
    make_job(submission, status=UploadJobStatus.syncing)

    r = api([ODPScope.SUBMISSION_WRITE]).put(
        f'/submission/{submission.id}/upload', files={'file': ('data.zip', b'x')})

    assert r.status_code == 409
    assert not (staging_dir / str(submission.id) / 'data.zip').exists()


def test_delete_submission_removes_staged_files_and_jobs(api, staging_dir, monkeypatch):
    monkeypatch.setattr('odp.api.routers.submission.delete_folder_from_nextcloud', lambda *a, **k: None)
    submission = SubmissionFactory()
    client = api([ODPScope.SUBMISSION_WRITE, ODPScope.SUBMISSION_DELETE])
    assert client.put(f'/submission/{submission.id}/upload', files={'file': ('data.zip', b'x')}).status_code == 200
    submission_id, user_id = submission.id, submission.user_id

    r = client.delete(f'/submission/{submission_id}', params={'user_id': user_id})

    assert r.status_code == 200
    assert not (staging_dir / str(submission_id)).exists()
    Session.expire_all()
    assert Session.execute(select(UploadJob)).first() is None


@pytest.mark.parametrize('destination', [
    'ODP Data Submissions', 'ODP Data Submissions/{other}', 'ODP Data Submissions/{own}/sub', 'Somewhere else/{own}',
])
def test_enqueue_rejects_other_destinations(api, staging_dir, destination):
    submission, other = SubmissionFactory(), SubmissionFactory()
    file_path, content = stage_file(staging_dir, submission.id)
    r = api([ODPScope.SUBMISSION_WRITE]).post('/upload_job/', json=payload(
        submission, file_path, len(content),
        destination_path=destination.format(own=submission.id, other=other.id)))
    assert r.status_code == 422
    assert Session.execute(select(UploadJob)).first() is None


def test_enqueue_rejects_another_submissions_file(api, staging_dir):
    submission, other = SubmissionFactory(), SubmissionFactory()
    other_path, content = stage_file(staging_dir, other.id)
    r = api([ODPScope.SUBMISSION_WRITE]).post('/upload_job/', json=payload(submission, other_path, len(content)))
    assert r.status_code == 422
    assert Session.execute(select(UploadJob)).first() is None


def test_enqueue_accepts_upload_prefixed_destination(api, staging_dir):
    submission = SubmissionFactory()
    file_path, content = stage_file(staging_dir, submission.id)
    r = api([ODPScope.SUBMISSION_WRITE]).post('/upload_job/', json=payload(
        submission, file_path, len(content), destination_path=f'/UPLOAD/ODP Data Submissions/{submission.id}/'))
    assert r.status_code == 200
    assert r.json()['destination_path'] == f'ODP Data Submissions/{submission.id}'
