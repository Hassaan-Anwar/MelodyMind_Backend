"""Add image support to messages

Revision ID: 003_add_image_support
Revises: 002_add_refresh_tokens
Create Date: 2024-12-04 10:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '003_add_image_support'
down_revision: Union[str, None] = '002_add_refresh_tokens'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add image support columns to messages table."""
    # Add image_url column
    op.add_column('messages', sa.Column('image_url', sa.String(length=500), nullable=True))
    
    # Add image_metadata column for storing JSON analysis data
    op.add_column('messages', sa.Column('image_metadata', sa.Text(), nullable=True))


def downgrade() -> None:
    """Remove image support columns from messages table."""
    op.drop_column('messages', 'image_metadata')
    op.drop_column('messages', 'image_url')