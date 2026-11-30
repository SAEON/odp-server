import logging
from pathlib import Path

from odp.config import config

logger = logging.getLogger(__name__)


def enqueue_dataset_upload(
    submission_id: int,
    file_name: str,
    file_path: Path,
    file_size: int,
) -> None:
    """Stub for notifying the external dataset queuing system that a file is ready on disk.

    Once the external queuing service API is finalized, this will POST to
    config.ODP.API.QUEUE_API_URL so the external worker can queue and upload
    the dataset from the shared filesystem.
    """
    logger.info(
        "STUB: enqueue_dataset_upload called for submission_id=%s, file_name=%s, "
        "file_path=%s, file_size=%s (queue_api_url=%s)",
        submission_id,
        file_name,
        file_path,
        file_size,
        config.ODP.API.QUEUE_API_URL,
    )


def notify_dataset_deleted(submission_id: int) -> None:
    """Stub for notifying the external dataset queuing system when a submission is deleted."""
    logger.info(
        "STUB: notify_dataset_deleted called for submission_id=%s (queue_api_url=%s)",
        submission_id,
        config.ODP.API.QUEUE_API_URL,
    )
