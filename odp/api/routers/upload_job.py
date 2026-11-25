import logging
from datetime import datetime, timezone
from pathlib import PurePosixPath

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool
from starlette.status import HTTP_404_NOT_FOUND, HTTP_409_CONFLICT, HTTP_422_UNPROCESSABLE_ENTITY

from odp.api.lib.auth import Authorize
from odp.api.lib.upload_staging import normalize_destination, resolve_staged_file, sha256_file, staging_root
from odp.api.models import UploadJobModel, UploadJobModelIn
from odp.const import ODPScope
from odp.const.db import UploadJobStatus
from odp.db import Session
from odp.db.models import Submission, UploadJob

router = APIRouter()

logger = logging.getLogger(__name__)


def upload_job_model(job: UploadJob) -> UploadJobModel:
    return UploadJobModel(
        id=job.id,
        submission_id=job.submission_id,
        target_repo=job.target_repo,
        destination_path=job.destination_path,
        staging_path=job.staging_path,
        file_name=job.file_name,
        file_size=job.file_size,
        sha256=job.sha256,
        clear_destination=job.clear_destination,
        status=job.status,
        retry_count=job.retry_count,
        last_error=job.last_error,
        created_at=job.created_at,
        updated_at=job.updated_at,
        uploaded_at=job.uploaded_at,
    )


@router.post(
    '/',
    response_model=UploadJobModel,
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_WRITE))],
)
async def enqueue_upload_job(
        upload_job_in: UploadJobModelIn,
):
    """Queue a staged file for transfer to a remote repository.

    The file must already exist in the shared staging directory. Enqueuing
    the same `(submission_id, file_name)` again replaces the earlier job and
    resets it to pending, so a re-submitted file is pushed again.
    """
    if not Session.get(Submission, upload_job_in.submission_id):
        raise HTTPException(HTTP_404_NOT_FOUND, 'Submission not found')

    file_name = upload_job_in.file_name
    if file_name != PurePosixPath(file_name).name or file_name in ('', '.', '..'):
        raise HTTPException(HTTP_422_UNPROCESSABLE_ENTITY, 'file_name must not contain a path')

    try:
        destination_path = normalize_destination(upload_job_in.destination_path)
        staged_file = resolve_staged_file(upload_job_in.file_path)
    except ValueError as e:
        raise HTTPException(HTTP_422_UNPROCESSABLE_ENTITY, str(e))

    if not staged_file.is_file():
        raise HTTPException(HTTP_404_NOT_FOUND, 'Staged file not found')

    if (actual_size := staged_file.stat().st_size) != upload_job_in.file_size:
        raise HTTPException(
            HTTP_422_UNPROCESSABLE_ENTITY,
            f'file_size mismatch: expected {upload_job_in.file_size}, found {actual_size}',
        )

    sha256 = await run_in_threadpool(sha256_file, staged_file)
    staging_path = staged_file.relative_to(staging_root()).as_posix()

    job = Session.execute(
        select(UploadJob)
        .where(UploadJob.submission_id == upload_job_in.submission_id, UploadJob.file_name == file_name)
        .with_for_update()
    ).scalar_one_or_none()

    if job is None:
        job = UploadJob(submission_id=upload_job_in.submission_id, file_name=file_name)
    elif job.status == UploadJobStatus.syncing:
        raise HTTPException(HTTP_409_CONFLICT, 'A transfer of this file is in progress; try again shortly')

    job.target_repo = upload_job_in.target_repo
    job.destination_path = destination_path
    job.staging_path = staging_path
    job.file_size = actual_size
    job.sha256 = sha256
    job.clear_destination = upload_job_in.clear_destination
    job.status = UploadJobStatus.pending
    job.retry_count = 0
    job.last_error = None
    job.uploaded_at = None
    job.updated_at = datetime.now(timezone.utc)
    job.save()
    Session.refresh(job)

    return upload_job_model(job)
