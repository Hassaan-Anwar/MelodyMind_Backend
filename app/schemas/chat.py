"""
Chat and Message Pydantic schemas for request/response validation.
"""
from datetime import datetime
from typing import List, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.playlist import PlaylistResponse


class MessageCreate(BaseModel):
    """Schema for creating a new message."""
    content: str = Field(..., min_length=1, max_length=10000)
    mode: str = Field(default="text", pattern="^(text|voice)$")


class MessageResponse(BaseModel):
    """Schema for message in responses."""
    model_config = ConfigDict(from_attributes=True)
    
    id: UUID
    chat_id: UUID
    role: str
    content: str
    playlist: Optional[PlaylistResponse] = None
    created_at: datetime


class ChatCreate(BaseModel):
    """Schema for creating a new chat."""
    title: Optional[str] = Field(default="New Chat", max_length=255)


class ChatResponse(BaseModel):
    """Schema for chat in responses."""
    model_config = ConfigDict(from_attributes=True)
    
    id: UUID
    user_id: UUID
    title: str
    messages: List[MessageResponse] = []
    created_at: datetime
    updated_at: datetime


class ChatListResponse(BaseModel):
    """Schema for chat list item (without full messages)."""
    model_config = ConfigDict(from_attributes=True)
    
    id: UUID
    title: str
    last_message: Optional[str] = None
    message_count: int = 0
    created_at: datetime
    updated_at: datetime


class ChatListPaginatedResponse(BaseModel):
    """Schema for paginated chat list response."""
    chats: List[ChatListResponse]
    total: int
    page: int
    page_size: int
    has_more: bool
