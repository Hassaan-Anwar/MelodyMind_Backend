"""Initial migration - create all tables

Revision ID: 001_initial
Revises: 
Create Date: 2024-12-03

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '001_initial'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Create users table
    op.create_table(
        'users',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('email', sa.String(length=255), nullable=False),
        sa.Column('username', sa.String(length=100), nullable=False),
        sa.Column('password_hash', sa.String(length=255), nullable=True),
        sa.Column('google_id', sa.String(length=255), nullable=True),
        sa.Column('spotify_access_token', sa.Text(), nullable=True),
        sa.Column('spotify_refresh_token', sa.Text(), nullable=True),
        sa.Column('spotify_token_expires_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('spotify_user_id', sa.String(length=255), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_users_email', 'users', ['email'], unique=True)
    op.create_index('ix_users_username', 'users', ['username'], unique=True)
    op.create_index('ix_users_google_id', 'users', ['google_id'], unique=True)
    
    # Create playlists table
    op.create_table(
        'playlists',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('title', sa.String(length=255), nullable=False),
        sa.Column('spotify_id', sa.String(length=255), nullable=True),
        sa.Column('spotify_url', sa.String(length=500), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_playlists_spotify_id', 'playlists', ['spotify_id'], unique=False)
    
    # Create chats table
    op.create_table(
        'chats',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('title', sa.String(length=255), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_chats_user_id', 'chats', ['user_id'], unique=False)
    
    # Create message_role enum
    op.execute("CREATE TYPE message_role AS ENUM ('user', 'assistant')")
    
    # Create messages table
    op.create_table(
        'messages',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('chat_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('role', postgresql.ENUM('user', 'assistant', name='message_role', create_type=False), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('playlist_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['chat_id'], ['chats.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['playlist_id'], ['playlists.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_messages_chat_id', 'messages', ['chat_id'], unique=False)
    
    # Create playlist_songs table
    op.create_table(
        'playlist_songs',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('playlist_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('track_id', sa.String(length=255), nullable=False),
        sa.Column('title', sa.String(length=500), nullable=False),
        sa.Column('artist', sa.String(length=500), nullable=False),
        sa.Column('album', sa.String(length=500), nullable=True),
        sa.Column('position', sa.Integer(), nullable=False),
        sa.Column('similarity_score', sa.Float(), nullable=True),
        sa.Column('spotify_track_id', sa.String(length=255), nullable=True),
        sa.ForeignKeyConstraint(['playlist_id'], ['playlists.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_playlist_songs_playlist_id', 'playlist_songs', ['playlist_id'], unique=False)
    op.create_index('ix_playlist_songs_track_id', 'playlist_songs', ['track_id'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_playlist_songs_track_id', table_name='playlist_songs')
    op.drop_index('ix_playlist_songs_playlist_id', table_name='playlist_songs')
    op.drop_table('playlist_songs')
    
    op.drop_index('ix_messages_chat_id', table_name='messages')
    op.drop_table('messages')
    
    op.execute('DROP TYPE message_role')
    
    op.drop_index('ix_chats_user_id', table_name='chats')
    op.drop_table('chats')
    
    op.drop_index('ix_playlists_spotify_id', table_name='playlists')
    op.drop_table('playlists')
    
    op.drop_index('ix_users_google_id', table_name='users')
    op.drop_index('ix_users_username', table_name='users')
    op.drop_index('ix_users_email', table_name='users')
    op.drop_table('users')
