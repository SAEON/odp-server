import shutil
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
import logging
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Header, Request, UploadFile, File, Query
from jschon import JSON, URI
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool
from starlette.status import HTTP_400_BAD_REQUEST, HTTP_403_FORBIDDEN, HTTP_404_NOT_FOUND, HTTP_422_UNPROCESSABLE_ENTITY

from odp.api.lib.auth import Authorize, Authorized
from odp.api.lib.nextcloud import delete_folder_from_nextcloud
from odp.api.lib.paging import Paginator
from odp.api.lib.record import create_new_record
from odp.api.lib.schema import get_metadata_schema
from odp.api.lib.upload_queue import assert_not_syncing, discard_other_uploads, inspect_staged_file, remove_submission_uploads, save_upload_job, submission_destination
from odp.api.lib.upload_staging import staging_root
from odp.api.lib.utils import remove_empty_elements
from odp.api.models import (
    ChunkedUploadChunkOut,
    ChunkedUploadCompleteIn,
    ChunkedUploadCompleteOut,
    ChunkedUploadInitIn,
    ChunkedUploadInitOut,
    RecordModelIn,
    SubmissionListItemModel,
    SubmissionModelIn,
)
from odp.api.routers.upload_job import upload_job_model
from odp.config import config
from odp.const import DOI_REGEX
from odp.const import ODPScope, ODPMetadataSchema
from odp.const.db import SubmissionStatus, SchemaType, UploadTargetRepo
from odp.db import Session
from odp.db.models import Submission, Schema
from odp.lib.cache import Cache
from odp.lib.schema import schema_catalog

router = APIRouter()

logger = logging.getLogger(__name__)
upload_session_cache = Cache('submission_upload')

ASSEMBLE_BUFFER_SIZE = 1024 * 1024  # 1 MiB


def _get_authorized_submission(submission_id: int, auth: Authorized) -> Submission:
    submission = Session.get(Submission, submission_id)
    if not submission:
        raise HTTPException(HTTP_404_NOT_FOUND, detail="Submission not found")
    if auth.user_id is not None and submission.user_id != auth.user_id:
        raise HTTPException(HTTP_403_FORBIDDEN, detail="Not authorized to modify this submission")
    return submission


def _sanitize_filename(filename: str) -> str:
    safe_name = Path(filename).name
    if not safe_name or safe_name in {'.', '..'}:
        raise HTTPException(HTTP_400_BAD_REQUEST, detail="Invalid file name")
    return safe_name


def _staging_dir(submission_id: int, upload_id: str) -> Path:
    return Path(config.ODP.API.UPLOAD_STAGING_DIR) / str(submission_id) / upload_id


def _dataset_dir(submission_id: int) -> Path:
    return staging_root() / str(submission_id)


def submission_list_item_model(submission: Submission) -> SubmissionListItemModel:
    return SubmissionListItemModel(
        id=submission.id,
        title=(submission.data or {}).get('title') or '',
        status=submission.status
    )


@router.get(
    '/user_submissions',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_READ))],
)
async def list_user_submissions(
        user_id: str,
        paginator: Paginator = Depends(),
):
    stmt = (select(Submission).where(Submission.user_id == user_id))

    return paginator.paginate(
        stmt,
        lambda row: submission_list_item_model(row.Submission),
        sort='submission.id'
    )


@router.get(
    '/{submission_id}',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_READ))],
)
async def get_submission(
        submission_id: int,
        user_id: str,
):
    stmt = select(Submission).where(
        Submission.id == submission_id,
        Submission.user_id == user_id
    )

    result = Session.execute(stmt)
    submission = result.scalar_one_or_none()

    if not submission:
        raise HTTPException(status_code=404, detail="Submission not found")

    return submission


@router.post(
    '/',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_WRITE))],
)
async def create_submission(
        submission_in: SubmissionModelIn,
):
    submission = Submission(
        data=submission_in.data,
        user_id=submission_in.user_id,
        status=SubmissionStatus.in_progress
    )

    submission.save()

    return submission


@router.put(
    '/{submission_id}',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_WRITE))],
)
async def update_submission(
        submission_id: int,
        submission_data: dict[str, Any],
        user_id: str,
):
    statement = select(Submission).where(
        Submission.id == submission_id,
        Submission.user_id == user_id
    )

    result = Session.execute(statement)
    submission = result.scalar_one_or_none()

    if not submission:
        raise HTTPException(HTTP_404_NOT_FOUND)

    submission.data = submission_data

    submission.save()

    return submission


@router.put(
    '/{submission_id}/upload',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_WRITE))],
)
async def dataset_upload(
        submission_id: int,
        file: UploadFile = File(...),
):
    """Stage an uploaded dataset and queue it for transfer to Nextcloud.

    The file is kept in the staging area until the queuer has confirmed
    the transfer, so uploads succeed even while Nextcloud is unavailable.
    """
    file_name = Path(file.filename or '').name
    if not file_name:
        raise HTTPException(HTTP_422_UNPROCESSABLE_ENTITY, 'A file name is required')

    folder = staging_root() / str(submission_id)
    folder.mkdir(parents=True, exist_ok=True)
    # unique per request, so concurrent uploads never share a partial file
    partial_file = folder / f'.{uuid4().hex}.part'

    try:
        # all awaited file work happens before any database access (see upload_queue)
        with open(partial_file, 'wb') as buffer:
            await run_in_threadpool(shutil.copyfileobj, file.file, buffer)
        await file.close()
        staged = await inspect_staged_file(
            submission_id=submission_id,
            destination_path=submission_destination(submission_id),
            file_path=f'{submission_id}/{partial_file.name}',
            file_name=file_name,
            file_size=partial_file.stat().st_size,
        )

        if not (submission := Session.get(Submission, submission_id)):
            raise HTTPException(HTTP_404_NOT_FOUND)

        # never overwrite a staged file while it is being transferred
        assert_not_syncing(submission_id)
        partial_file.replace(folder / file_name)
        job = save_upload_job(
            submission_id,
            replace(staged, staging_path=f'{submission_id}/{file_name}'),
            UploadTargetRepo.SAEON_REPO,
            clear_destination=True,
        )
        discard_other_uploads(submission_id, keep_file_name=file_name)

        submission.dataset_file_name = file.filename
        submission.save()
    finally:
        partial_file.unlink(missing_ok=True)
        try:
            folder.rmdir()  # only succeeds if nothing was staged
        except OSError:
            pass

    return upload_job_model(job)


@router.post(
    '/{submission_id}/upload/init',
    response_model=ChunkedUploadInitOut,
)
async def init_chunked_upload(
        submission_id: int,
        payload: ChunkedUploadInitIn,
        request: Request,
        auth: Authorized = Depends(Authorize(ODPScope.SUBMISSION_WRITE)),
):
    _get_authorized_submission(submission_id, auth)

    if payload.fileSize <= 0 or payload.chunkSize <= 0 or payload.totalChunks <= 0:
        raise HTTPException(HTTP_400_BAD_REQUEST, detail="fileSize, chunkSize, and totalChunks must be positive")

    safe_name = _sanitize_filename(payload.fileName)
    upload_id = str(uuid.uuid4())
    staging_dir = _staging_dir(submission_id, upload_id)
    staging_dir.mkdir(parents=True, exist_ok=True)

    session_data = {
        'uploadId': upload_id,
        'submissionId': submission_id,
        'fileName': safe_name,
        'fileSize': payload.fileSize,
        'chunkSize': payload.chunkSize,
        'totalChunks': payload.totalChunks,
        'created_at': datetime.now(timezone.utc).isoformat(),
    }
    upload_session_cache.jset(
        str(submission_id),
        upload_id,
        value=session_data,
        expiry=config.ODP.API.UPLOAD_SESSION_TTL,
    )

    if config.ODP.API_URL:
        upload_url = f"{str(config.ODP.API_URL).rstrip('/')}/submission/{submission_id}/upload/chunk"
    else:
        chunk_url = request.url_for('dataset_upload_chunk', submission_id=submission_id)
        if forwarded_proto := request.headers.get('x-forwarded-proto'):
            chunk_url = chunk_url.replace(scheme=forwarded_proto)
        if forwarded_prefix := request.headers.get('x-forwarded-prefix', '').rstrip('/'):
            if not chunk_url.path.startswith(forwarded_prefix):
                chunk_url = chunk_url.replace(path=f'{forwarded_prefix}{chunk_url.path}')
        upload_url = str(chunk_url)
    return ChunkedUploadInitOut(
        uploadId=upload_id,
        chunkSize=payload.chunkSize,
        totalChunks=payload.totalChunks,
        uploadUrl=upload_url,
    )


@router.put(
    '/{submission_id}/upload/chunk',
    name='dataset_upload_chunk',
    response_model=ChunkedUploadChunkOut,
)
async def upload_chunk(
        submission_id: int,
        request: Request,
        x_upload_id: str = Header(..., alias='x-upload-id'),
        x_chunk_index: int = Header(..., alias='x-chunk-index'),
        x_total_chunks: Optional[int] = Header(None, alias='x-total-chunks'),
        x_chunk_offset: Optional[int] = Header(None, alias='x-chunk-offset'),
        x_file_name: Optional[str] = Header(None, alias='x-file-name'),
):
    # Authorized via the secret uploadId capability ticket issued by /upload/init
    session = upload_session_cache.jget(str(submission_id), x_upload_id)
    if not session or session.get('submissionId') != submission_id:
        raise HTTPException(HTTP_404_NOT_FOUND, detail="Upload session not found or expired")

    total_chunks = session['totalChunks']
    if x_chunk_index < 0 or x_chunk_index >= total_chunks:
        raise HTTPException(HTTP_400_BAD_REQUEST, detail="Invalid chunk index")

    if x_total_chunks is not None and x_total_chunks != total_chunks:
        raise HTTPException(HTTP_400_BAD_REQUEST, detail="Total chunks mismatch")

    staging_dir = _staging_dir(submission_id, x_upload_id)
    staging_dir.mkdir(parents=True, exist_ok=True)
    chunk_path = staging_dir / f'chunk_{x_chunk_index}.part'

    with open(chunk_path, 'wb') as out_file:
        async for chunk_bytes in request.stream():
            if chunk_bytes:
                out_file.write(chunk_bytes)

    return ChunkedUploadChunkOut(
        success=True,
        chunkIndex=x_chunk_index,
    )


def _assemble_chunks(staging_dir: Path, total_chunks: int, partial_file: Path) -> None:
    with open(partial_file, 'wb') as target_file:
        for idx in range(total_chunks):
            part_path = staging_dir / f'chunk_{idx}.part'
            with open(part_path, 'rb') as part_file:
                shutil.copyfileobj(part_file, target_file, length=ASSEMBLE_BUFFER_SIZE)


@router.post(
    '/{submission_id}/upload/complete',
    response_model=ChunkedUploadCompleteOut,
)
async def complete_chunked_upload(
        submission_id: int,
        payload: ChunkedUploadCompleteIn,
        auth: Authorized = Depends(Authorize(ODPScope.SUBMISSION_WRITE)),
):
    session = upload_session_cache.jget(str(submission_id), payload.uploadId)
    if not session:
        raise HTTPException(HTTP_404_NOT_FOUND, detail="Upload session not found or expired")

    safe_name = _sanitize_filename(payload.fileName)
    total_chunks = session['totalChunks']
    if payload.totalChunks != total_chunks:
        raise HTTPException(HTTP_400_BAD_REQUEST, detail="Total chunks mismatch")

    staging_dir = _staging_dir(submission_id, payload.uploadId)
    missing_chunks = [
        idx for idx in range(total_chunks)
        if not (staging_dir / f'chunk_{idx}.part').is_file()
    ]
    if missing_chunks:
        raise HTTPException(
            HTTP_400_BAD_REQUEST,
            detail=f"Missing chunk(s): {missing_chunks}",
        )

    dest_dir = _dataset_dir(submission_id)
    dest_dir.mkdir(parents=True, exist_ok=True)
    partial_file = dest_dir / f'.{uuid4().hex}.part'

    try:
        # all awaited file work happens before any database access (see upload_queue)
        await run_in_threadpool(_assemble_chunks, staging_dir, total_chunks, partial_file)
        assembled_size = partial_file.stat().st_size
        if assembled_size != payload.fileSize:
            raise HTTPException(
                HTTP_400_BAD_REQUEST,
                detail=f"Assembled file size ({assembled_size}) does not match expected fileSize ({payload.fileSize})",
            )

        staged = await inspect_staged_file(
            submission_id=submission_id,
            destination_path=submission_destination(submission_id),
            file_path=f'{submission_id}/{partial_file.name}',
            file_name=safe_name,
            file_size=assembled_size,
        )

        submission = _get_authorized_submission(submission_id, auth)
        assert_not_syncing(submission_id)
        partial_file.replace(dest_dir / safe_name)
        save_upload_job(
            submission_id,
            replace(staged, staging_path=f'{submission_id}/{safe_name}'),
            UploadTargetRepo.SAEON_REPO,
            clear_destination=True,
        )
        discard_other_uploads(submission_id, keep_file_name=safe_name)

        submission.dataset_file_name = safe_name
        submission.save()
    finally:
        partial_file.unlink(missing_ok=True)

    shutil.rmtree(staging_dir, ignore_errors=True)
    upload_session_cache.redis.delete(f'{upload_session_cache.name}/{submission_id}/{payload.uploadId}')

    return ChunkedUploadCompleteOut(
        success=True,
        fileName=safe_name,
        fileSize=assembled_size,
    )


@router.post(
    '/{submission_id}/dataset_url',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_WRITE))],
)
async def add_dataset_url(
        submission_id: int,
        user_id: str,
        dataset_url: str,
):
    statement = select(Submission).where(
        Submission.id == submission_id,
        Submission.user_id == user_id
    )

    result = Session.execute(statement)
    submission = result.scalar_one_or_none()

    if not submission:
        raise HTTPException(HTTP_404_NOT_FOUND)

    submission.dataset_url = dataset_url

    submission.save()

    return submission


@router.post(
    '/submit/{submission_id}',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_WRITE))],
)
async def submit_submission(
        submission_id: int,
        user_id: str,
):
    statement = select(Submission).where(
        Submission.id == submission_id,
        Submission.user_id == user_id
    )

    result = Session.execute(statement)
    submission = result.scalar_one_or_none()

    if not submission:
        raise HTTPException(HTTP_404_NOT_FOUND)

    submission.status = SubmissionStatus.submitted

    submission.save()

    return submission


@router.delete(
    '/{submission_id}',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_DELETE))],
)
async def delete_submission(
        submission_id: int,
        user_id: str,
        background_tasks: BackgroundTasks,
):
    stmt = select(Submission).where(
        Submission.id == submission_id,
        Submission.user_id == user_id
    )

    result = Session.execute(stmt)
    submission = result.scalar_one_or_none()

    if not submission:
        raise HTTPException(HTTP_404_NOT_FOUND)

    remove_submission_uploads(submission_id)
    background_tasks.add_task(delete_folder_from_nextcloud, submission_id)

    submission.delete()


@router.get(
    '/',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_ADMIN))],
)
async def list_submissions(
        paginator: Paginator = Depends(),
        status: str = 'all'
):
    stmt = (select(Submission))

    if not status == 'all' and status in [s.value for s in SubmissionStatus]:
        stmt = stmt.where(Submission.status == status)

    return paginator.paginate(
        stmt,
        lambda row: submission_list_item_model(row.Submission),
        sort='submission.id'
    )


@router.get(
    '/admin/{submission_id}',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_ADMIN))],
)
async def admin_get_submission(
        submission_id: int
):
    if not (submission := Session.get(Submission, submission_id)):
        raise HTTPException(HTTP_404_NOT_FOUND)

    return submission


@router.put(
    '/admin/{submission_id}',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_ADMIN))],
)
async def admin_update_submission(
        submission_id: int,
        submission_in: SubmissionModelIn,
):
    if not (submission := Session.get(Submission, submission_id)):
        raise HTTPException(HTTP_404_NOT_FOUND)

    submission.data = submission_in.data
    submission.status = submission_in.status if submission_in.status else submission.status
    submission.collection_id = submission_in.collection_id if submission_in.collection_id else submission.collection_id
    submission.schema_id = submission_in.schema_id if submission_in.schema_id else submission.schema_id

    submission.save()

    return submission


@router.delete(
    '/admin/{submission_id}',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_ADMIN))],
)
async def admin_delete_submission(
        submission_id: int,
        background_tasks: BackgroundTasks,
):
    if not (submission := Session.get(Submission, submission_id)):
        raise HTTPException(HTTP_404_NOT_FOUND)

    remove_submission_uploads(submission_id)
    background_tasks.add_task(delete_folder_from_nextcloud, submission_id)

    submission.delete()


@router.put(
    '/admin/{submission_id}/accept',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_ADMIN))],
)
async def accept_submission(
        submission_id: int,
        collection_id: str,
        schema_id: ODPMetadataSchema,
        auth: Authorized = Depends(Authorize(ODPScope.RECORD_READ)),
        doi: str = Query(..., pattern=DOI_REGEX)
) -> bool:
    if not (submission := Session.get(Submission, submission_id)):
        raise HTTPException(HTTP_404_NOT_FOUND)

    submission.collection_id = collection_id
    submission.schema_id = schema_id
    submission.doi = doi
    submission.save()

    _add_additional_metadata_fields(submission, schema_id == ODPMetadataSchema.SAEON_ISO19115)

    cleaned_metadata = remove_empty_elements(submission.data)

    schema = Session.get(Schema, (ODPMetadataSchema.SAEON_DATA_SUBMISSION, SchemaType.metadata))
    data_submission_schema = schema_catalog.get_schema(URI(schema.uri))
    result = data_submission_schema.evaluate(JSON(cleaned_metadata))
    translated_metadata = result.output('translation', scheme='saeon/datacite4', ignore_validity=True)

    record_in = RecordModelIn(
        doi=doi,
        collection_id=collection_id,
        schema_id=ODPMetadataSchema.SAEON_DATACITE4,
        metadata=translated_metadata
    )

    datacite_schema = await get_metadata_schema(record_in)

    created_record = create_new_record(record_in, datacite_schema, auth)

    submission.record_id = created_record.id
    submission.status = SubmissionStatus.accepted
    submission.save()

    return True


def _add_additional_metadata_fields(submission: Submission, is_iso: bool = False):
    submission.data['timestamp'] = datetime.now().strftime("%Y-%m-%d")
    submission.data['language'] = 'en-us'
    submission.data['doi'] = submission.doi

    if is_iso:
        if 'related_identifiers' not in submission.data:
            submission.data['related_identifiers'] = []
        submission.data['related_identifiers'].append({
            "related_identifier": "https://odp.saeon.ac.za/schema/metadata/saeon/iso19115",
            "relationship_type": "HasMetadata",
            "related_metadata_scheme": "ISO 19115-1",
            "scheme_uri": "https://schemas.isotc211.org/19115/",
            "scheme_type": "JSON"
        })
