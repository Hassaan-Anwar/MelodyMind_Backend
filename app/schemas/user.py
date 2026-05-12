"""
User-related Pydantic schemas for request/response validation.
"""
from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class UserBase(BaseModel):
    """Base schema for user data."""
    email: EmailStr
    username: str = Field(..., min_length=3, max_length=100)


class UserCreate(UserBase):
    """Schema for user registration."""
    password: str = Field(..., min_length=8, max_length=128)
    
    @field_validator("password")
    @classmethod
    def validate_password_strength(cls, v: str) -> str:
        """Validate password has minimum complexity."""
        if not any(c.isupper() for c in v):
            raise ValueError("Password must contain at least one uppercase letter")
        if not any(c.islower() for c in v):
            raise ValueError("Password must contain at least one lowercase letter")
        if not any(c.isdigit() for c in v):
            raise ValueError("Password must contain at least one digit")
        return v


class UserLogin(BaseModel):
    """Schema for user login."""
    email: EmailStr
    password: str


class UserUpdate(BaseModel):
    """Schema for updating user profile."""
    username: Optional[str] = Field(None, min_length=3, max_length=100)
    email: Optional[EmailStr] = None


class UserResponse(BaseModel):
    """Schema for user data in responses."""
    model_config = ConfigDict(from_attributes=True)
    
    id: UUID
    email: str
    username: str
    google_id: Optional[str] = None
    spotify_user_id: Optional[str] = None
    has_spotify_connected: bool = False
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    
    @field_validator("has_spotify_connected", mode="before")
    @classmethod
    def check_spotify_connected(cls, v, info) -> bool:
        """Check if Spotify is connected based on spotify_user_id."""
        if v is not None:
            return v
        # Check if spotify_user_id exists in the data
        data = info.data if hasattr(info, "data") else {}
        return data.get("spotify_user_id") is not None


class GoogleAuthRequest(BaseModel):
    """Schema for Google OAuth authentication."""
    code: str = Field(..., description="Authorization code from Google OAuth flow")
    redirect_uri: Optional[str] = Field(None, description="Redirect URI used in OAuth flow")


class SpotifyAuthRequest(BaseModel):
    """Schema for Spotify OAuth authentication."""
    code: str = Field(..., description="Authorization code from Spotify OAuth flow")
    redirect_uri: Optional[str] = Field(None, description="Redirect URI used in OAuth flow")


class TokenResponse(BaseModel):
    """Schema for authentication token response."""
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = Field(..., description="Access token expiration time in seconds")
    user: UserResponse


class TokenRefreshRequest(BaseModel):
    """Schema for token refresh request."""
    refresh_token: str
