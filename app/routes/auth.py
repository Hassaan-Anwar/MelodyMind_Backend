"""
Authentication routes for user registration, login, and OAuth.
"""
import hashlib
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database import get_db
from app.models.refresh_token import RefreshToken
from app.models.user import User
from app.schemas.user import (
    GoogleAuthRequest,
    TokenRefreshRequest,
    TokenResponse,
    UserCreate,
    UserLogin,
    UserResponse,
)
from app.services.auth import AuthService
from app.services.google_oauth import GoogleOAuthService
from app.utils.dependencies import get_current_user
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()
router = APIRouter(prefix="/auth", tags=["Authentication"])

# Service instances
auth_service = AuthService()
google_oauth_service = GoogleOAuthService()


def _hash_token(token: str) -> str:
    """Create a hash of the token for storage."""
    return hashlib.sha256(token.encode()).hexdigest()


async def _create_and_store_tokens(
    db: AsyncSession,
    user: User,
) -> tuple[str, str]:
    """
    Create access and refresh tokens, storing refresh token in database.
    
    Returns:
        Tuple of (access_token, refresh_token)
    """
    access_token = auth_service.create_access_token(user.id)
    refresh_token = auth_service.create_refresh_token(user.id)
    
    # Store refresh token hash in database for revocation capability
    expires_at = datetime.now(timezone.utc) + timedelta(days=settings.refresh_token_expire_days)
    
    db_refresh_token = RefreshToken(
        token_hash=_hash_token(refresh_token),
        user_id=user.id,
        expires_at=expires_at,
    )
    
    db.add(db_refresh_token)
    await db.flush()
    
    return access_token, refresh_token


def _create_token_response(
    user: User,
    access_token: str,
    refresh_token: str,
) -> TokenResponse:
    """Create a TokenResponse from user and tokens."""
    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=settings.access_token_expire_minutes * 60,
        user=UserResponse.model_validate(user),
    )


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register(
    user_data: UserCreate,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """
    Register a new user account.
    
    Creates a new user with email and password authentication.
    Returns access and refresh tokens for immediate login.
    """
    try:
        user = await auth_service.register_user(
            db=db,
            email=user_data.email,
            username=user_data.username,
            password=user_data.password,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    
    access_token, refresh_token = await _create_and_store_tokens(db, user)
    
    logger.info("User registered successfully", user_id=str(user.id))
    
    return _create_token_response(user, access_token, refresh_token)


@router.post("/login", response_model=TokenResponse)
async def login(
    credentials: UserLogin,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """
    Login with email and password.
    
    Returns access and refresh tokens on successful authentication.
    """
    user = await auth_service.authenticate_user(
        db=db,
        email=credentials.email,
        password=credentials.password,
    )
    
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )
    
    access_token, refresh_token = await _create_and_store_tokens(db, user)
    
    logger.info("User logged in", user_id=str(user.id))
    
    return _create_token_response(user, access_token, refresh_token)


@router.post("/google", response_model=TokenResponse)
async def google_auth(
    auth_data: GoogleAuthRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """
    Authenticate with Google OAuth.
    
    Accepts an authorization code from the Google OAuth flow.
    Creates a new user or logs in existing user linked to the Google account.
    """
    # Use provided redirect_uri or default
    # For mobile apps, this is typically a custom scheme or localhost
    redirect_uri = auth_data.redirect_uri
    if not redirect_uri:
        # Default redirect URI for web
        redirect_uri = f"{settings.cors_origins_list[0]}/auth/callback"
    
    try:
        user = await google_oauth_service.authenticate_with_code(
            db=db,
            code=auth_data.code,
            redirect_uri=redirect_uri,
        )
    except ValueError as e:
        logger.error("Google authentication failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    
    access_token, refresh_token = await _create_and_store_tokens(db, user)
    
    logger.info("User authenticated via Google", user_id=str(user.id))
    
    return _create_token_response(user, access_token, refresh_token)


@router.post("/refresh", response_model=TokenResponse)
async def refresh_tokens(
    refresh_data: TokenRefreshRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """
    Refresh access token using a valid refresh token.
    
    The old refresh token is revoked and a new one is issued.
    """
    # Decode and validate refresh token
    try:
        payload = auth_service.decode_token(refresh_data.refresh_token)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e),
        )
    
    # Verify token type
    if payload.get("type") != "refresh":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token type",
        )
    
    # Check if refresh token exists in database and is not revoked
    token_hash = _hash_token(refresh_data.refresh_token)
    result = await db.execute(
        select(RefreshToken).where(
            RefreshToken.token_hash == token_hash,
            RefreshToken.revoked_at.is_(None),
        )
    )
    db_token = result.scalar_one_or_none()
    
    if db_token is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token not found or already revoked",
        )
    
    # Check if token is expired
    if db_token.expires_at < datetime.now(timezone.utc):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has expired",
        )
    
    # Get user
    result = await db.execute(
        select(User).where(User.id == db_token.user_id)
    )
    user = result.scalar_one_or_none()
    
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
        )
    
    # Revoke old refresh token
    db_token.revoked_at = datetime.now(timezone.utc)
    
    # Create new tokens
    access_token, refresh_token = await _create_and_store_tokens(db, user)
    
    logger.info("Tokens refreshed", user_id=str(user.id))
    
    return _create_token_response(user, access_token, refresh_token)


@router.get("/me", response_model=UserResponse)
async def get_current_user_info(
    current_user: User = Depends(get_current_user),
) -> UserResponse:
    """
    Get current authenticated user's information.
    
    Requires a valid access token in the Authorization header.
    """
    return UserResponse.model_validate(current_user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    refresh_data: TokenRefreshRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> None:
    """
    Logout by revoking the refresh token.
    
    The access token will remain valid until it expires,
    but the refresh token cannot be used to get new tokens.
    """
    token_hash = _hash_token(refresh_data.refresh_token)
    
    result = await db.execute(
        select(RefreshToken).where(
            RefreshToken.token_hash == token_hash,
            RefreshToken.user_id == current_user.id,
            RefreshToken.revoked_at.is_(None),
        )
    )
    db_token = result.scalar_one_or_none()
    
    if db_token:
        db_token.revoked_at = datetime.now(timezone.utc)
        logger.info("User logged out", user_id=str(current_user.id))
