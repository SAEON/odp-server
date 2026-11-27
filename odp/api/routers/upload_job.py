import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from starlette.status import HTTP_404_NOT_FOUND, HTTP_409_CONFLICT

from odp.api.lib.auth import Authorize
from odp.api.lib.paging import Paginator
from odp.api.lib.upload_queue import inspect_staged_file, save_upload_job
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
    staged = await inspect_staged_file(
        submission_id=upload_job_in.submission_id,
        destination_path=upload_job_in.destination_path,
        file_path=upload_job_in.file_path,
        file_name=upload_job_in.file_name,
        file_size=upload_job_in.file_size,
    )

    # database work only from here on (see upload_queue)
    if not Session.get(Submission, upload_job_in.submission_id):
        raise HTTPException(HTTP_404_NOT_FOUND, 'Submission not found')

    job = save_upload_job(
        upload_job_in.submission_id, staged, upload_job_in.target_repo, upload_job_in.clear_destination)
    return upload_job_model(job)


@router.get(
    '/',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_ADMIN))],
)
async def list_upload_jobs(
        paginator: Paginator = Depends(),
        status: str = 'all',
):
    """List queued transfers, newest first; filter by status (or 'all')."""
    stmt = select(UploadJob)
    if status != 'all' and status in [s.value for s in UploadJobStatus]:
        stmt = stmt.where(UploadJob.status == status)

    return paginator.paginate(
        stmt,
        lambda row: upload_job_model(row.UploadJob),
        sort='upload_job.id DESC',
    )


@router.get(
    '/submission/{submission_id}',
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_READ))],
)
async def list_submission_upload_jobs(
        submission_id: int,
        user_id: str,
) -> list[UploadJobModel]:
    """Transfer status of the files belonging to a user's submission."""
    submission = Session.execute(
        select(Submission).where(Submission.id == submission_id, Submission.user_id == user_id)
    ).scalar_one_or_none()
    if not submission:
        raise HTTPException(HTTP_404_NOT_FOUND, 'Submission not found')

    jobs = Session.execute(
        select(UploadJob).where(UploadJob.submission_id == submission_id).order_by(UploadJob.id)
    ).scalars().all()
    return [upload_job_model(j) for j in jobs]


@router.put(
    '/{upload_job_id}/retry',
    response_model=UploadJobModel,
    dependencies=[Depends(Authorize(ODPScope.SUBMISSION_ADMIN))],
)
async def retry_upload_job(
        upload_job_id: int,
):
    """Re-queue a failed transfer with a fresh retry budget."""
    job = Session.execute(
        select(UploadJob).where(UploadJob.id == upload_job_id).with_for_update()
    ).scalar_one_or_none()
    if not job:
        raise HTTPException(HTTP_404_NOT_FOUND)

    if job.status != UploadJobStatus.failed:
        raise HTTPException(HTTP_409_CONFLICT, f'Only failed transfers can be retried (status is {job.status.value})')

    job.status = UploadJobStatus.pending
    job.retry_count = 0
    job.last_error = None
    job.save()
    Session.refresh(job)
    return upload_job_model(job)
