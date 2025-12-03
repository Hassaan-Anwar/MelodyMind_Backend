"""
Search-related Pydantic schemas for request/response validation.
"""
from typing import List, Optional

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Schema for music search requests."""
    
    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Natural language search query",
        examples=["upbeat dance songs for a party", "sad acoustic songs about heartbreak"],
    )
    limit: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of results to return",
    )


class SongResultResponse(BaseModel):
    """Schema for a single song result in search responses."""
    
    track_id: str = Field(..., description="Unique track identifier")
    title: str = Field(..., description="Song title")
    artist: str = Field(..., description="Artist name")
    spotify_id: Optional[str] = Field(None, description="Spotify track ID if available")
    album: Optional[str] = Field(None, description="Album name if available")
    score: float = Field(..., ge=0, le=1, description="Similarity score (0-1)")


class SearchResponse(BaseModel):
    """Schema for music search responses."""
    
    query: str = Field(..., description="The original search query")
    results: List[SongResultResponse] = Field(
        default_factory=list,
        description="List of matching songs",
    )
    total: int = Field(..., description="Number of results returned")
