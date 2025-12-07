"""
Dependencies for FastAPI route handlers.
Authentication and authorization utilities.

OPTIMIZED: Uses in-memory cache to avoid DB queries on every request.
"""
from typing import Optional
from uuid import UUID

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.user import User
from app.services.cache import cache_user, get_cached_user

# HTTP Bearer token scheme
security = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    db: AsyncSession = Depends(get_db),
) -> User:
    """
    Dependency to get the current authenticated user.
    
    OPTIMIZED: Uses in-memory cache for repeat requests.
    Only hits DB on cache miss.
    """
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    token = credentials.credentials
    
    # Import here to avoid circular imports
    from app.services.auth import AuthService
    
    auth_service = AuthService()
    
    try:
        payload = auth_service.decode_token(token)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e),
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    user_id = payload.get("sub")
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    try:
        user_uuid = UUID(user_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid user ID in token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # Try cache first (instant - no DB query)
    cached = get_cached_user(user_id)
    if cached:
        # Reconstruct User object from cached data
        user = User(
            id=user_uuid,
            email=cached.get("email"),
            username=cached.get("username"),
            password_hash=cached.get("password_hash"),
            google_id=cached.get("google_id"),
            spotify_access_token=cached.get("spotify_access_token"),
            spotify_refresh_token=cached.get("spotify_refresh_token"),
            spotify_token_expires_at=cached.get("spotify_token_expires_at"),
            spotify_user_id=cached.get("spotify_user_id"),
        )
        # Mark as not needing DB sync for read operations
        return user
    
    # Cache miss - fetch from DB
    result = await db.execute(
        select(User).where(User.id == user_uuid)
    )
    user = result.scalar_one_or_none()
    
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # Cache the user data for next time (5 min TTL)
    cache_user(user_id, {
        "email": user.email,
        "username": user.username,
        "password_hash": user.password_hash,
        "google_id": user.google_id,
        "spotify_access_token": user.spotify_access_token,
        "spotify_refresh_token": user.spotify_refresh_token,
        "spotify_token_expires_at": user.spotify_token_expires_at,
        "spotify_user_id": user.spotify_user_id,
    })
    
    return user


async def get_current_user_optional(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    db: AsyncSession = Depends(get_db),
) -> Optional[User]:
    """
    Dependency to optionally get the current authenticated user.
    
    Returns None if no valid authentication is provided instead of raising an error.
    Useful for endpoints that behave differently for authenticated vs anonymous users.
    """
    if credentials is None:
        return None
    
    try:
        return await get_current_user(credentials, db)
    except HTTPException:
        return None
