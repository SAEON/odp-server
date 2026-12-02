"""add_upload_job

Revision ID: 5c1e9a7d2b40
Revises: 8a386c42418d
Create Date: 2026-11-25 10:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '5c1e9a7d2b40'
down_revision = '8a386c42418d'
branch_labels = None
depends_on = None


def upgrade():
    target_repo = postgresql.ENUM('SAEON_REPO', 'MIMS_REPO', name='uploadtargetrepo', create_type=False)
    job_status = postgresql.ENUM('pending', 'syncing', 'uploaded', 'failed', name='uploadjobstatus', create_type=False)
    target_repo.create(op.get_bind(), checkfirst=True)
    job_status.create(op.get_bind(), checkfirst=True)

    op.create_table('upload_job',
    sa.Column('id', sa.Integer(), sa.Identity(), nullable=False),
    sa.Column('submission_id', sa.Integer(), nullable=False),
    sa.Column('target_repo', target_repo, nullable=False),
    sa.Column('destination_path', sa.String(), nullable=False),
    sa.Column('staging_path', sa.String(), nullable=False),
    sa.Column('file_name', sa.String(), nullable=False),
    sa.Column('file_size', sa.BigInteger(), nullable=False),
    sa.Column('sha256', sa.String(length=64), nullable=False),
    sa.Column('clear_destination', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('status', job_status, nullable=False),
    sa.Column('retry_count', sa.Integer(), server_default=sa.text('0'), nullable=False),
    sa.Column('last_error', sa.String(), nullable=True),
    sa.Column('created_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('uploaded_at', sa.TIMESTAMP(timezone=True), nullable=True),
    sa.ForeignKeyConstraint(['submission_id'], ['submission.id'], name=op.f('upload_job_submission_id_fkey'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('upload_job_pkey')),
    sa.UniqueConstraint('submission_id', 'file_name', name=op.f('upload_job_submission_id_file_name_key'))
    )
    op.create_index('ix_upload_job_status_created_at', 'upload_job', ['status', 'created_at'])


def downgrade():
    op.drop_index('ix_upload_job_status_created_at', table_name='upload_job')
    op.drop_table('upload_job')
    postgresql.ENUM(name='uploadjobstatus').drop(op.get_bind(), checkfirst=True)
    postgresql.ENUM(name='uploadtargetrepo').drop(op.get_bind(), checkfirst=True)
