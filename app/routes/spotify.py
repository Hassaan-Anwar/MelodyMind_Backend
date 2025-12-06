"""
Spotify OAuth and playlist export routes.

Provides endpoints for:
- Spotify OAuth flow (connect, callback, disconnect)
- Connection status checking
- Playlist export to Spotify
"""
from typing import Optional
from urllib.parse import urlencode
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database import get_db
from app.models.user import User
from app.schemas.playlist import PlaylistExportRequest, PlaylistExportResponse
from app.services.spotify import (
    SpotifyAuthError,
    SpotifyError,
    SpotifyService,
    get_spotify_service,
)
from app.utils.dependencies import get_current_user
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/spotify", tags=["spotify"])
settings = get_settings()


# ============================================================================
# Schemas for Spotify Routes
# ============================================================================

from pydantic import BaseModel


class SpotifyConnectResponse(BaseModel):
    """Response for Spotify connect endpoint."""
    authorization_url: str
    state: str


class SpotifyStatusResponse(BaseModel):
    """Response for Spotify connection status."""
    connected: bool
    spotify_user_id: Optional[str] = None
    expires_at: Optional[str] = None


class SpotifyCallbackResponse(BaseModel):
    """Response for successful OAuth callback."""
    success: bool
    spotify_user_id: Optional[str] = None
    message: str


class SpotifyDisconnectResponse(BaseModel):
    """Response for disconnect endpoint."""
    success: bool
    message: str


class SpotifyPlayRequest(BaseModel):
    """Request to start playback of a track."""
    track_uri: str
    device_id: Optional[str] = None


# ============================================================================
# OAuth Flow Endpoints
# ============================================================================

@router.get("/auth/callback")
async def spotify_auth_callback(
    code: str = Query(None, description="Authorization code from Spotify"),
    error: str = Query(None, description="Error from Spotify OAuth"),
    state: str = Query(None, description="State parameter containing app callback URL"),
):
    """
    Spotify OAuth callback for mobile app authentication.
    Returns an HTML page that redirects to the mobile app.
    The state parameter contains the URL-encoded app callback URL.
    """
    from fastapi.responses import HTMLResponse
    from urllib.parse import unquote
    
    # Decode the app callback URL from state (frontend encodes it)
    # Default to melodymind:// scheme if not provided
    if state:
        try:
            app_callback = unquote(state)
        except:
            app_callback = "melodymind://spotify/callback"
    else:
        app_callback = "melodymind://spotify/callback"
    
    # Build the redirect URL with query params
    if error:
        redirect_url = f"{app_callback}?error={error}&type=cancel"
    elif code:
        redirect_url = f"{app_callback}?code={code}&type=success"
    else:
        redirect_url = f"{app_callback}?error=no_code&type=error"
    
    logger.info(f"Spotify OAuth callback redirecting to: {redirect_url}")
    
    # Return HTML that redirects to the app
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Redirecting...</title>
        <meta http-equiv="refresh" content="0;url={redirect_url}">
    </head>
    <body>
        <p>Redirecting to MelodyMind...</p>
        <p>If you are not redirected, <a href="{redirect_url}">click here</a>.</p>
        <script>
            window.location.href = "{redirect_url}";
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@router.get("/connect", response_model=SpotifyConnectResponse)
async def connect_spotify(
    current_user: User = Depends(get_current_user),
    spotify_service: SpotifyService = Depends(get_spotify_service),
) -> SpotifyConnectResponse:
    """
    Initiate Spotify OAuth flow.
    
    Returns an authorization URL that the client should redirect the user to.
    The state parameter should be stored client-side for CSRF validation.
    """
    logger.info(
        "Initiating Spotify OAuth flow",
        user_id=str(current_user.id),
    )
    
    # Generate authorization URL with state for CSRF protection
    auth_url, state = spotify_service.get_authorization_url(
        state=str(current_user.id)  # Use user ID as state for simplicity
    )
    
    return SpotifyConnectResponse(
        authorization_url=auth_url,
        state=state,
    )


@router.get("/callback")
async def spotify_callback(
    code: str = Query(..., description="Authorization code from Spotify"),
    state: str = Query(..., description="State parameter for CSRF validation"),
    error: Optional[str] = Query(None, description="Error from Spotify OAuth"),
    db: AsyncSession = Depends(get_db),
    spotify_service: SpotifyService = Depends(get_spotify_service),
) -> SpotifyCallbackResponse:
    """
    Handle Spotify OAuth callback.
    
    Exchanges the authorization code for tokens and stores them.
    The state parameter contains the user ID.
    """
    # Check for OAuth errors
    if error:
        logger.warning(
            "Spotify OAuth error",
            error=error,
            state=state,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Spotify authorization failed: {error}",
        )
    
    # Parse user ID from state
    try:
        user_id = UUID(state)
    except ValueError:
        logger.error("Invalid state parameter in Spotify callback", state=state)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid state parameter",
        )
    
    # Get user from database
    from sqlalchemy import select
    result = await db.execute(select(User).filter(User.id == user_id))
    user = result.scalar_one_or_none()
    
    if not user:
        logger.error("User not found for Spotify callback", user_id=str(user_id))
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )
    
    try:
        # Exchange code for tokens (this also stores them in the database)
        tokens = await spotify_service.exchange_code(
            code=code,
            db=db,
            user_id=user.id,
        )
        
        logger.info(
            "Spotify account connected successfully",
            user_id=str(user.id),
            spotify_user_id=tokens.spotify_user_id,
        )
        
        return SpotifyCallbackResponse(
            success=True,
            spotify_user_id=tokens.spotify_user_id,
            message="Spotify account connected successfully",
        )
        
    except SpotifyAuthError as e:
        logger.error(
            "Failed to exchange Spotify authorization code",
            user_id=str(user.id),
            error=str(e),
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to connect Spotify: {str(e)}",
        )
    except SpotifyError as e:
        logger.error(
            "Spotify error during OAuth callback",
            user_id=str(user.id),
            error=str(e),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to connect Spotify account",
        )


@router.post("/disconnect", response_model=SpotifyDisconnectResponse)
async def disconnect_spotify(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    spotify_service: SpotifyService = Depends(get_spotify_service),
) -> SpotifyDisconnectResponse:
    """
    Disconnect Spotify account.
    
    Removes stored Spotify tokens from the user's account.
    Note: This doesn't revoke access on Spotify's end - user must do that
    in their Spotify account settings.
    """
    logger.info(
        "Disconnecting Spotify account",
        user_id=str(current_user.id),
    )
    
    # Clear Spotify tokens
    await spotify_service.clear_tokens(db, current_user)
    
    logger.info(
        "Spotify account disconnected",
        user_id=str(current_user.id),
    )
    
    return SpotifyDisconnectResponse(
        success=True,
        message="Spotify account disconnected. Note: To fully revoke access, "
                "visit your Spotify account settings.",
    )


# ============================================================================
# Playback Endpoint
# ============================================================================

@router.post("/play")
async def play_track(
    request: SpotifyPlayRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    spotify_service: SpotifyService = Depends(get_spotify_service),
):
    """Start playback of a specific Spotify track for the current user."""
    if not current_user.spotify_access_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Spotify account not connected. Please connect your Spotify account first.",
        )

    try:
        await spotify_service.play_track(
            db=db,
            user_id=current_user.id,
            track_uri=request.track_uri,
            device_id=request.device_id,
        )
        return {"success": True}
    except SpotifyAuthError as e:
        logger.error("Spotify auth error during playback", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Spotify authentication failed. Please reconnect your account.",
        )
    except SpotifyError as e:
        logger.error("Spotify error during playback", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start playback: {str(e)}",
        )


# ============================================================================
# Status Endpoint
# ============================================================================

@router.get("/status", response_model=SpotifyStatusResponse)
async def get_spotify_status(
    current_user: User = Depends(get_current_user),
) -> SpotifyStatusResponse:
    """
    Check Spotify connection status.
    
    Returns whether the user has connected their Spotify account
    and token expiration information.
    """
    connected = current_user.spotify_access_token is not None
    
    response = SpotifyStatusResponse(
        connected=connected,
        spotify_user_id=current_user.spotify_user_id if connected else None,
        expires_at=(
            current_user.spotify_token_expires_at.isoformat()
            if connected and current_user.spotify_token_expires_at
            else None
        ),
    )
    
    logger.debug(
        "Spotify status checked",
        user_id=str(current_user.id),
        connected=connected,
    )
    
    return response


# ============================================================================
# Playlist Export Endpoint
# ============================================================================

@router.post("/export", response_model=PlaylistExportResponse)
async def export_playlist_to_spotify(
    request: PlaylistExportRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    spotify_service: SpotifyService = Depends(get_spotify_service),
) -> PlaylistExportResponse:
    """
    Export a MelodyMind playlist to Spotify.
    
    Creates a new playlist in the user's Spotify account and adds
    all matching tracks. Returns information about which tracks
    were found and which couldn't be matched.
    """
    logger.info(
        "Exporting playlist to Spotify",
        user_id=str(current_user.id),
        playlist_id=str(request.playlist_id),
    )
    
    # Check if Spotify is connected
    if not current_user.spotify_access_token:
        logger.warning(
            "Attempted playlist export without Spotify connection",
            user_id=str(current_user.id),
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Spotify account not connected. Please connect your Spotify account first.",
        )
    
    # Get playlist from database
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload
    from app.models.playlist import Playlist
    
    result = await db.execute(
        select(Playlist)
        .options(selectinload(Playlist.songs))
        .filter(Playlist.id == request.playlist_id)
    )
    playlist = result.scalar_one_or_none()
    
    if not playlist:
        logger.warning(
            "Playlist not found for export",
            user_id=str(current_user.id),
            playlist_id=str(request.playlist_id),
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Playlist not found",
        )
    
    # Check if playlist has songs
    if not playlist.songs:
        logger.warning(
            "Attempted to export empty playlist",
            user_id=str(current_user.id),
            playlist_id=str(request.playlist_id),
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Playlist is empty. Add songs before exporting.",
        )
    
    try:
        # Export playlist to Spotify
        result = await spotify_service.export_playlist(
            db=db,
            user_id=current_user.id,
            playlist=playlist,
        )
        
        if result.success:
            logger.info(
                "Playlist exported successfully",
                user_id=str(current_user.id),
                playlist_id=str(playlist.id),
                spotify_url=result.spotify_url,
                tracks_found=result.tracks_found,
                tracks_not_found=result.tracks_not_found,
            )
        else:
            logger.warning(
                "Playlist export failed",
                user_id=str(current_user.id),
                playlist_id=str(playlist.id),
                error=result.error_message,
            )
        
        return PlaylistExportResponse(
            success=result.success,
            spotify_url=result.spotify_url,
            spotify_playlist_id=result.spotify_playlist_id,
            tracks_found=result.tracks_found,
            tracks_not_found=result.tracks_not_found,
            error_message=result.error_message,
        )
        
    except SpotifyAuthError as e:
        logger.error(
            "Spotify authentication error during export",
            user_id=str(current_user.id),
            error=str(e),
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Spotify authentication failed. Please reconnect your account.",
        )
    except SpotifyError as e:
        logger.error(
            "Spotify error during playlist export",
            user_id=str(current_user.id),
            error=str(e),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to export playlist: {str(e)}",
        )


# ============================================================================
# Additional Utility Endpoints
# ============================================================================

@router.post("/refresh-token")
async def refresh_spotify_token(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    spotify_service: SpotifyService = Depends(get_spotify_service),
) -> SpotifyStatusResponse:
    """
    Manually refresh Spotify access token.
    
    This is usually done automatically, but can be triggered manually
    if needed.
    """
    if not current_user.spotify_refresh_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No Spotify account connected",
        )
    
    try:
        new_access_token = await spotify_service.refresh_access_token(db, current_user.id)
        
        # Refresh user data from database
        await db.refresh(current_user)
        
        logger.info(
            "Spotify token refreshed manually",
            user_id=str(current_user.id),
        )
        
        return SpotifyStatusResponse(
            connected=True,
            spotify_user_id=current_user.spotify_user_id,
            expires_at=current_user.spotify_token_expires_at.isoformat() if current_user.spotify_token_expires_at else None,
        )
        
    except SpotifyAuthError as e:
        logger.error(
            "Failed to refresh Spotify token",
            user_id=str(current_user.id),
            error=str(e),
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Failed to refresh token. Please reconnect your Spotify account.",
        )
