"""
Playlist and PlaylistSong database models.
"""
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import DateTime, ForeignKey, Integer, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.chat import Message


class Playlist(Base):
    """Playlist model for storing generated playlists."""
    
    __tablename__ = "playlists"
    
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    title: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    spotify_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        index=True,
    )
    spotify_url: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )
    
    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    
    # Relationships - lazy="raise" prevents accidental N+1 queries
    songs: Mapped[List["PlaylistSong"]] = relationship(
        "PlaylistSong",
        back_populates="playlist",
        cascade="all, delete-orphan",
        lazy="raise",  # Was "selectin" - caused cascade loading
        order_by="PlaylistSong.position",
    )
    messages: Mapped[List["Message"]] = relationship(
        "Message",
        back_populates="playlist",
        lazy="raise",
    )
    
    def __repr__(self) -> str:
        return f"<Playlist(id={self.id}, title={self.title})>"


class PlaylistSong(Base):
    """Song entry within a playlist."""
    
    __tablename__ = "playlist_songs"
    
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    playlist_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("playlists.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    track_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
    )
    title: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
    )
    artist: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
    )
    album: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )
    position: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )
    similarity_score: Mapped[Optional[float]] = mapped_column(
        nullable=True,
    )
    spotify_track_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )
    
    # Relationships
    playlist: Mapped["Playlist"] = relationship(
        "Playlist",
        back_populates="songs",
        lazy="raise",
    )
    
    def __repr__(self) -> str:
        return f"<PlaylistSong(id={self.id}, title={self.title}, artist={self.artist})>"
