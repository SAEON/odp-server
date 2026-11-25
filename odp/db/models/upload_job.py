from sqlalchemy import BigInteger, Boolean, Column, Enum, ForeignKey, Identity, Index, Integer, String, TIMESTAMP, UniqueConstraint, func, text

from odp.const.db import UploadJobStatus, UploadTargetRepo
from odp.db import Base


class UploadJob(Base):
    """A staged dataset file awaiting transfer to a remote repository
    (store-and-forward outbox)."""

    __tablename__ = 'upload_job'

    __table_args__ = (
        UniqueConstraint('submission_id', 'file_name'),
        Index('ix_upload_job_status_created_at', 'status', 'created_at'),
    )

    id = Column(Integer, Identity(), primary_key=True)
    submission_id = Column(Integer, ForeignKey('submission.id', ondelete='CASCADE'), nullable=False)
    target_repo = Column(Enum(UploadTargetRepo), nullable=False)
    destination_path = Column(String, nullable=False)
    staging_path = Column(String, nullable=False)
    file_name = Column(String, nullable=False)
    file_size = Column(BigInteger, nullable=False)
    sha256 = Column(String(64), nullable=False)
    clear_destination = Column(Boolean, nullable=False, server_default=text('false'))
    status = Column(Enum(UploadJobStatus), nullable=False, default=UploadJobStatus.pending)
    retry_count = Column(Integer, nullable=False, default=0, server_default=text('0'))
    last_error = Column(String, nullable=True)
    created_at = Column(TIMESTAMP(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(TIMESTAMP(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())
    uploaded_at = Column(TIMESTAMP(timezone=True), nullable=True)

    _repr_ = 'id', 'submission_id', 'file_name', 'status'
