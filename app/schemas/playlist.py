"""
Playlist and Song Pydantic schemas for request/response validation.
"""
from datetime import datetime
from typing import List, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class PlaylistSongCreate(BaseModel):
    """Schema for creating a song in a playlist."""
    track_id: str = Field(..., max_length=255)
    title: str = Field(..., max_length=500)
    artist: str = Field(..., max_length=500)
    album: Optional[str] = Field(None, max_length=500)
    position: int = Field(default=0, ge=0)
    similarity_score: Optional[float] = Field(None, ge=0, le=1)


class PlaylistSongResponse(BaseModel):
    """Schema for song in playlist responses."""
    model_config = ConfigDict(from_attributes=True)
    
    id: UUID
    track_id: str
    title: str
    artist: str
    album: Optional[str] = None
    position: int
    similarity_score: Optional[float] = None
    spotify_track_id: Optional[str] = None


class PlaylistCreate(BaseModel):
    """Schema for creating a new playlist."""
    title: str = Field(..., min_length=1, max_length=255)
    songs: List[PlaylistSongCreate] = Field(default_factory=list)


class PlaylistResponse(BaseModel):
    """Schema for playlist in responses."""
    model_config = ConfigDict(from_attributes=True)
    
    id: UUID
    title: str
    spotify_id: Optional[str] = None
    spotify_url: Optional[str] = None
    songs: List[PlaylistSongResponse] = []
    created_at: datetime


class PlaylistExportRequest(BaseModel):
    """Schema for exporting playlist to Spotify."""
    playlist_id: UUID


class PlaylistExportResponse(BaseModel):
    """Schema for playlist export result."""
    success: bool
    spotify_url: Optional[str] = None
    spotify_playlist_id: Optional[str] = None
    tracks_found: int = 0
    tracks_not_found: int = 0
    error_message: Optional[str] = None
