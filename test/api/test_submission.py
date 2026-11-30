from random import randint

import pytest
from sqlalchemy import select

from odp.const import ODPScope
from odp.const.db import SubmissionStatus
from odp.db import Session
from odp.db.models import Submission
from test.api import assert_empty_result, assert_forbidden
from test.factories import SubmissionFactory


@pytest.fixture
def submission_batch():
    return [SubmissionFactory() for _ in range(randint(3, 5))]


def assert_db_submission_state(submissions):
    Session.expire_all()
    result = Session.execute(select(Submission)).scalars().all()
    result.sort(key=lambda s: s.id)
    submissions.sort(key=lambda s: s.id)

    assert len(result) == len(submissions)
    for n, row in enumerate(result):
        assert row.id == submissions[n].id
        assert row.user_id == submissions[n].user_id
        assert row.status == submissions[n].status
        assert row.data == submissions[n].data
        assert row.dataset_file_name == submissions[n].dataset_file_name
        assert row.doi == submissions[n].doi
        assert row.schema_id == submissions[n].schema_id


def assert_json_submission_result(json_data, submission):
    assert json_data['id'] == submission.id
    assert json_data['title'] == submission.data.get('title')
    assert json_data['status'] == submission.status.value


@pytest.mark.require_scope(ODPScope.SUBMISSION_READ)
def test_list_user_submissions(api, submission_batch, scopes):
    authorized = ODPScope.SUBMISSION_READ in scopes
    target_submission = submission_batch[0]

    r = api(scopes).get('/submission/user_submissions', params={'user_id': target_submission.user_id})

    if authorized:
        assert r.status_code == 200
        json_items = r.json()['items']

        expected_items = [s for s in submission_batch if s.user_id == target_submission.user_id]
        assert len(json_items) == len(expected_items)
        assert_json_submission_result(json_items[0], expected_items[0])
    else:
        assert_forbidden(r)

    assert_db_submission_state(submission_batch)


@pytest.mark.require_scope(ODPScope.SUBMISSION_READ)
def test_get_submission(api, submission_batch, scopes):
    authorized = ODPScope.SUBMISSION_READ in scopes
    target = submission_batch[0]

    r = api(scopes).get(f'/submission/{target.id}', params={'user_id': target.user_id})

    if authorized:
        assert r.status_code == 200
        assert r.json()['id'] == target.id
        assert r.json()['data'] == target.data
    else:
        assert_forbidden(r)


@pytest.mark.require_scope(ODPScope.SUBMISSION_WRITE)
def test_create_submission(api, submission_batch, scopes):
    authorized = ODPScope.SUBMISSION_WRITE in scopes

    mock_submission = SubmissionFactory.build()

    r = api(scopes).post('/submission/', json=dict(
        user_id=mock_submission.user_id,
        data=mock_submission.data
    ))

    if authorized:
        assert r.status_code == 200
        assert r.json()['user_id'] == mock_submission.user_id
        assert r.json()['status'] == SubmissionStatus.in_progress.value

        Session.expire_all()
        db_record = Session.get(Submission, r.json()['id'])
        assert db_record is not None
        assert db_record.data == mock_submission.data
    else:
        assert_forbidden(r)


@pytest.mark.require_scope(ODPScope.SUBMISSION_WRITE)
def test_update_submission(api, submission_batch, scopes):
    authorized = ODPScope.SUBMISSION_WRITE in scopes
    target = submission_batch[0]

    updated_data = target.data.copy()
    updated_data['title'] = "An Updated Octopus Garden Title"

    r = api(scopes).put(
        f'/submission/{target.id}',
        params={'user_id': target.user_id},
        json=updated_data
    )

    if authorized:
        assert r.status_code == 200
        assert r.json()['data']['title'] == "An Updated Octopus Garden Title"
        Session.expire_all()
        assert Session.get(Submission, target.id).data['title'] == "An Updated Octopus Garden Title"
    else:
        assert_forbidden(r)


@pytest.mark.require_scope(ODPScope.SUBMISSION_WRITE)
def test_submit_submission(api, submission_batch, scopes):
    authorized = ODPScope.SUBMISSION_WRITE in scopes
    target = submission_batch[0]
    target.status = SubmissionStatus.in_progress
    target.save()

    r = api(scopes).post(f'/submission/submit/{target.id}', params={'user_id': target.user_id})

    if authorized:
        assert r.status_code == 200
        assert r.json()['status'] == SubmissionStatus.submitted.value
        Session.expire_all()
        assert Session.get(Submission, target.id).status == SubmissionStatus.submitted
    else:
        assert_forbidden(r)


@pytest.mark.require_scope(ODPScope.SUBMISSION_DELETE)
def test_delete_submission(api, submission_batch, scopes, monkeypatch):
    authorized = ODPScope.SUBMISSION_DELETE in scopes
    target = submission_batch[0]

    target_id = target.id
    target_user_id = target.user_id

    mock_delete = lambda *args, **kwargs: None
    monkeypatch.setattr('odp.api.routers.submission.delete_folder_from_nextcloud', mock_delete)

    r = api(scopes).delete(f'/submission/{target_id}', params={'user_id': target_user_id})

    if authorized:
        assert_empty_result(r)
        Session.expire_all()
        assert Session.get(Submission, target_id) is None
    else:
        assert_forbidden(r)


@pytest.mark.require_scope(ODPScope.SUBMISSION_ADMIN)
def test_admin_list_submissions(api, submission_batch, scopes):
    authorized = ODPScope.SUBMISSION_ADMIN in scopes

    r = api(scopes).get('/submission/', params={'status': 'all'})

    if authorized:
        assert r.status_code == 200
        assert r.json()['total'] == len(submission_batch)
    else:
        assert_forbidden(r)


@pytest.mark.require_scope(ODPScope.SUBMISSION_WRITE)
def test_chunked_upload_flow(api, submission_batch, scopes, tmp_path, monkeypatch):
    authorized = ODPScope.SUBMISSION_WRITE in scopes
    target = submission_batch[0]

    staging_dir = tmp_path / 'staging'
    datasets_dir = tmp_path / 'datasets'
    monkeypatch.setattr('odp.config.config.ODP.API.UPLOAD_STAGING_DIR', str(staging_dir))
    monkeypatch.setattr('odp.config.config.ODP.API.DATASET_STORAGE_DIR', str(datasets_dir))

    # Stub Redis cache in case TEST-redis isn't running locally
    memory_store = {}

    class FakeCache:
        name = 'submission_upload'

        class redis:
            @staticmethod
            def delete(key):
                memory_store.pop(key, None)

        @staticmethod
        def jset(*keys, value, expiry=None):
            memory_store[f'submission_upload/{"/".join(keys)}'] = value

        @staticmethod
        def jget(*keys, expire=False):
            return memory_store.get(f'submission_upload/{"/".join(keys)}')

    monkeypatch.setattr('odp.api.routers.submission.upload_session_cache', FakeCache())

    enqueued_calls = []
    monkeypatch.setattr(
        'odp.api.routers.submission.enqueue_dataset_upload',
        lambda **kwargs: enqueued_calls.append(kwargs),
    )

    chunk_0 = b'hello '
    chunk_1 = b'world!'
    full_content = chunk_0 + chunk_1
    file_name = 'test_dataset.bin'

    init_resp = api(scopes).post(
        f'/submission/{target.id}/upload/init',
        json={
            'fileName': file_name,
            'fileSize': len(full_content),
            'chunkSize': len(chunk_0),
            'totalChunks': 2,
        },
    )

    if not authorized:
        assert_forbidden(init_resp)
        return

    assert init_resp.status_code == 200
    init_data = init_resp.json()
    upload_id = init_data['uploadId']
    assert init_data['totalChunks'] == 2
    assert init_data['chunkSize'] == len(chunk_0)

    for idx, chunk_bytes in enumerate((chunk_0, chunk_1)):
        chunk_resp = api(scopes).put(
            f'/submission/{target.id}/upload/chunk',
            content=chunk_bytes,
            headers={
                'x-upload-id': upload_id,
                'x-chunk-index': str(idx),
                'x-total-chunks': '2',
                'x-chunk-offset': str(idx * len(chunk_0)),
                'x-file-name': file_name,
                'Content-Type': 'application/octet-stream',
            },
        )
        assert chunk_resp.status_code == 200
        assert chunk_resp.json() == {'success': True, 'chunkIndex': idx}

    complete_resp = api(scopes).post(
        f'/submission/{target.id}/upload/complete',
        json={
            'uploadId': upload_id,
            'fileName': file_name,
            'fileSize': len(full_content),
            'totalChunks': 2,
        },
    )
    assert complete_resp.status_code == 200
    assert complete_resp.json() == {
        'success': True,
        'fileName': file_name,
        'fileSize': len(full_content),
    }

    assembled_file = datasets_dir / str(target.id) / file_name
    assert assembled_file.is_file()
    assert assembled_file.read_bytes() == full_content
    assert not (staging_dir / str(target.id) / upload_id).exists()

    Session.expire_all()
    assert Session.get(Submission, target.id).dataset_file_name == file_name
    assert len(enqueued_calls) == 1
    assert enqueued_calls[0]['submission_id'] == target.id
    assert enqueued_calls[0]['file_name'] == file_name
    assert enqueued_calls[0]['file_size'] == len(full_content)


@pytest.mark.require_scope(ODPScope.SUBMISSION_WRITE)
def test_chunked_upload_missing_chunk_fails(api, submission_batch, scopes, tmp_path, monkeypatch):
    if ODPScope.SUBMISSION_WRITE not in scopes:
        return

    target = submission_batch[0]
    monkeypatch.setattr('odp.config.config.ODP.API.UPLOAD_STAGING_DIR', str(tmp_path / 'staging'))
    monkeypatch.setattr('odp.config.config.ODP.API.DATASET_STORAGE_DIR', str(tmp_path / 'datasets'))

    memory_store = {}

    class FakeCache:
        name = 'submission_upload'

        @staticmethod
        def jset(*keys, value, expiry=None):
            memory_store[f'submission_upload/{"/".join(keys)}'] = value

        @staticmethod
        def jget(*keys, expire=False):
            return memory_store.get(f'submission_upload/{"/".join(keys)}')

    monkeypatch.setattr('odp.api.routers.submission.upload_session_cache', FakeCache())

    init_resp = api(scopes).post(
        f'/submission/{target.id}/upload/init',
        json={
            'fileName': 'incomplete.bin',
            'fileSize': 12,
            'chunkSize': 6,
            'totalChunks': 2,
        },
    )
    assert init_resp.status_code == 200
    upload_id = init_resp.json()['uploadId']

    # Upload only chunk 0
    chunk_resp = api(scopes).put(
        f'/submission/{target.id}/upload/chunk',
        content=b'123456',
        headers={
            'x-upload-id': upload_id,
            'x-chunk-index': '0',
            'Content-Type': 'application/octet-stream',
        },
    )
    assert chunk_resp.status_code == 200

    complete_resp = api(scopes).post(
        f'/submission/{target.id}/upload/complete',
        json={
            'uploadId': upload_id,
            'fileName': 'incomplete.bin',
            'fileSize': 12,
            'totalChunks': 2,
        },
    )
    assert complete_resp.status_code == 400
    assert 'Missing chunk' in complete_resp.json()['detail']
