"""
Spotify OAuth and playlist export routes.

Provides endpoints for:
- Spotify OAuth flow (connect, callback, disconnect)
- Connection status checking
- Playlist export to Spotify
"""
from typing import List, Optional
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

class SpotifyAccessTokenResponse(BaseModel):
    """Response containing access token for Web Playback SDK."""
    access_token: str
    expires_in: int  # Seconds until expiration


@router.get("/token", response_model=SpotifyAccessTokenResponse)
async def get_spotify_access_token(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    spotify_service: SpotifyService = Depends(get_spotify_service),
) -> SpotifyAccessTokenResponse:
    """
    Get a valid Spotify access token for the Web Playback SDK.
    
    This endpoint refreshes the token if needed and returns a valid
    access token that can be used by the frontend's Web Playback SDK.
    
    Requires the 'streaming' scope which should be part of the OAuth flow.
    """
    if not current_user.spotify_access_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Spotify account not connected. Please connect your Spotify account first.",
        )

    try:
        # Refresh token if needed and get valid access token
        access_token = await spotify_service.refresh_access_token(db, current_user.id)
        
        # Calculate approximate seconds until expiration
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        expires_at = current_user.spotify_token_expires_at
        if expires_at and expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        
        expires_in = int((expires_at - now).total_seconds()) if expires_at else 3600
        expires_in = max(expires_in, 0)  # Don't return negative
        
        logger.debug(
            "Spotify access token provided for Web Playback SDK",
            user_id=str(current_user.id),
            expires_in=expires_in,
        )
        
        return SpotifyAccessTokenResponse(
            access_token=access_token,
            expires_in=expires_in,
        )
        
    except SpotifyAuthError as e:
        logger.error(
            "Failed to get Spotify access token",
            user_id=str(current_user.id),
            error=str(e),
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Spotify authentication failed. Please reconnect your account.",
        )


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
# Playback Control Endpoints
# ============================================================================

class SpotifyPlayerStateResponse(BaseModel):
    """Response containing current Spotify player state."""
    is_playing: bool
    track_name: Optional[str] = None
    artist_name: Optional[str] = None
    album_name: Optional[str] = None
    album_art_url: Optional[str] = None
    track_uri: Optional[str] = None
    progress_ms: int = 0
    duration_ms: int = 0
    device_id: Optional[str] = None
    device_name: Optional[str] = None


class SpotifyDevicesResponse(BaseModel):
    """Response containing available Spotify devices."""
    devices: list


@router.get("/player/state", response_model=SpotifyPlayerStateResponse)
async def get_player_state(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    spotify_service: SpotifyService = Depends(get_spotify_service),
) -> SpotifyPlayerStateResponse:
    """
    Get current Spotify playback state.
    OPTIMIZED: Uses cache-first approach for instant token lookup.
    """
    if not current_user.spotify_access_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Spotify account not connected.",
        )

    try:
        # Try cache first - O(1), instant
        access_token = get_cached_spotify_token(str(current_user.id))
        if not access_token:
            # Cache miss - get valid token (may refresh)
            access_token = await spotify_service.get_valid_access_token(db, current_user.id)
        
        state = await spotify_service.get_player_state(access_token)
        return SpotifyPlayerStateResponse(**state)
    except SpotifyAuthError as e:
        logger.error("Spotify auth error getting player state", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Spotify authentication failed.",
        )
    except SpotifyError as e:
        logger.error("Spotify error getting player state", error=str(e))
        return SpotifyPlayerStateResponse(is_playing=False)


@router.get("/player/devices", response_model=SpotifyDevicesResponse)
async def get_devices(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    spotify_service: SpotifyService = Depends(get_spotify_service),
) -> SpotifyDevicesResponse:
    """Get list of available Spotify devices."""
    if not current_user.spotify_access_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Spotify account not connected.",
        )

    try:
        access_token = await spotify_service.get_valid_access_token(db, current_user.id)
        devices = await spotify_service.get_devices(access_token)
        return SpotifyDevicesResponse(devices=devices)
    except SpotifyAuthError as e:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Spotify authentication failed.")
    except SpotifyError as e:
        return SpotifyDevicesResponse(devices=[])


# ============================================================================
# ULTRA-FAST Playback Controls (< 1 second response time)
# These endpoints skip unnecessary DB queries and use direct Spotify calls
# Cache-first approach: check in-memory cache before decrypting token
# ============================================================================

from app.utils.encryption import decrypt_token
from app.services.cache import get_cached_spotify_token, cache_spotify_token


@router.post("/player/pause")
async def pause_playback(
    current_user: User = Depends(get_current_user),
    spotify_service: SpotifyService = Depends(get_spotify_service),
):
    """
    Ultra-fast pause - direct Spotify call with 2s timeout.
    Uses in-memory cache first (O(1)), falls back to decryption.
    """
    if not current_user.spotify_access_token:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Spotify not connected")

    try:
        # Try cache first - O(1), instant
        access_token = get_cached_spotify_token(str(current_user.id))
        if not access_token:
            # Cache miss - decrypt and cache
            access_token = decrypt_token(current_user.spotify_access_token)
            cache_spotify_token(str(current_user.id), access_token)
        
        success = await spotify_service.fast_pause(access_token)
        return {"success": success}
    except Exception:
        return {"success": False}


@router.post("/player/resume")
async def resume_playback(
    current_user: User = Depends(get_current_user),
    spotify_service: SpotifyService = Depends(get_spotify_service),
):
    """
    Ultra-fast resume - direct Spotify call with 2s timeout.
    Uses in-memory cache first (O(1)), falls back to decryption.
    """
    if not current_user.spotify_access_token:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Spotify not connected")

    try:
        # Try cache first - O(1), instant
        access_token = get_cached_spotify_token(str(current_user.id))
        if not access_token:
            access_token = decrypt_token(current_user.spotify_access_token)
            cache_spotify_token(str(current_user.id), access_token)
        
        success = await spotify_service.fast_resume(access_token)
        return {"success": success}
    except Exception:
        return {"success": False}


class FastPlayRequest(BaseModel):
    """Request for ultra-fast track playback."""
    track_uri: str
    device_id: Optional[str] = None


@router.post("/player/fast-play")
async def fast_play_track(
    request: FastPlayRequest,
    current_user: User = Depends(get_current_user),
    spotify_service: SpotifyService = Depends(get_spotify_service),
):
    """
    Ultra-fast play track - direct Spotify call with 3s timeout.
    Uses in-memory cache first (O(1)), falls back to decryption.
    Skips device lookup entirely for maximum speed.
    """
    if not current_user.spotify_access_token:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Spotify not connected")

    try:
        # Try cache first - O(1), instant
        access_token = get_cached_spotify_token(str(current_user.id))
        if not access_token:
            # Cache miss - decrypt and cache
            access_token = decrypt_token(current_user.spotify_access_token)
            cache_spotify_token(str(current_user.id), access_token)
        
        success = await spotify_service.fast_play(access_token, request.track_uri, request.device_id)
        return {"success": success}
    except Exception as e:
        logger.debug(f"Fast play failed: {e}")
        return {"success": False}


@router.post("/player/next")
async def skip_to_next(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    spotify_service: SpotifyService = Depends(get_spotify_service),
):
    """Skip to next track."""
    if not current_user.spotify_access_token:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Spotify account not connected.")

    try:
        access_token = await spotify_service.get_valid_access_token(db, current_user.id)
        await spotify_service.skip_to_next(access_token)
        return {"success": True}
    except SpotifyAuthError as e:
        logger.error("Spotify auth error skipping next", error=str(e))
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e))
    except SpotifyError as e:
        logger.error("Spotify error skipping to next", error=str(e))
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.post("/player/previous")
async def skip_to_previous(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    spotify_service: SpotifyService = Depends(get_spotify_service),
):
    """Skip to previous track."""
    if not current_user.spotify_access_token:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Spotify account not connected.")

    try:
        access_token = await spotify_service.get_valid_access_token(db, current_user.id)
        await spotify_service.skip_to_previous(access_token)
        return {"success": True}
    except SpotifyAuthError as e:
        logger.error("Spotify auth error skipping previous", error=str(e))
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e))
    except SpotifyError as e:
        logger.error("Spotify error skipping to previous", error=str(e))
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


class SeekRequest(BaseModel):
    position_ms: int


@router.post("/player/seek")
async def seek_to_position(
    request: SeekRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    spotify_service: SpotifyService = Depends(get_spotify_service),
):
    """Seek to a position in the current track."""
    if not current_user.spotify_access_token:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Spotify account not connected.")

    try:
        access_token = await spotify_service.get_valid_access_token(db, current_user.id)
        await spotify_service.seek_to_position(access_token, request.position_ms)
        return {"success": True}
    except SpotifyAuthError as e:
        logger.error("Spotify auth error seeking", error=str(e))
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e))
    except SpotifyError as e:
        logger.error("Spotify error seeking", error=str(e))
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


class TransferPlaybackRequest(BaseModel):
    device_id: str
    play: bool = True


@router.post("/player/transfer")
async def transfer_playback(
    request: TransferPlaybackRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    spotify_service: SpotifyService = Depends(get_spotify_service),
):
    """Transfer playback to a specific device."""
    if not current_user.spotify_access_token:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Spotify account not connected.")

    try:
        access_token = await spotify_service.get_valid_access_token(db, current_user.id)
        await spotify_service.transfer_playback(access_token, request.device_id, request.play)
        return {"success": True}
    except SpotifyAuthError as e:
        logger.error("Spotify auth error transferring playback", error=str(e))
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e))
    except SpotifyError as e:
        logger.error("Spotify error transferring playback", error=str(e))
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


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


# ============================================================================
# User Personalization Endpoints
# Get user's listening data for profile and recommendations
# ============================================================================

class TopArtist(BaseModel):
    """Top artist from Spotify listening history."""
    id: str
    name: str
    image_url: Optional[str] = None
    genres: List[str] = []


class TopTrack(BaseModel):
    """Top track from Spotify listening history."""
    id: str
    name: str
    artist: str
    album: str
    image_url: Optional[str] = None


class RecentlyPlayed(BaseModel):
    """Recently played track."""
    track_name: str
    artist_name: str
    played_at: str
    image_url: Optional[str] = None


class UserMusicProfileResponse(BaseModel):
    """User's music profile data from Spotify."""
    top_artists: List[TopArtist] = []
    top_tracks: List[TopTrack] = []
    top_genres: List[str] = []
    recently_played: List[RecentlyPlayed] = []


@router.get("/user/music-profile", response_model=UserMusicProfileResponse)
async def get_user_music_profile(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    spotify_service: SpotifyService = Depends(get_spotify_service),
):
    """
    Get user's music profile including top artists, tracks, and genres.
    Uses user-top-read and user-read-recently-played scopes.
    """
    if not current_user.spotify_access_token:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Spotify not connected")
    
    try:
        access_token = await spotify_service.get_valid_access_token(db, current_user.id)
        
        # Fetch data concurrently
        import asyncio
        
        async def fetch_top_artists():
            try:
                response = await spotify_service._api_request(
                    "GET", "/me/top/artists", access_token, params={"limit": 10, "time_range": "medium_term"}
                )
                return response.get("items", [])
            except Exception as e:
                logger.warning(f"Failed to fetch top artists: {e}")
                return []
        
        async def fetch_top_tracks():
            try:
                response = await spotify_service._api_request(
                    "GET", "/me/top/tracks", access_token, params={"limit": 10, "time_range": "medium_term"}
                )
                return response.get("items", [])
            except Exception as e:
                logger.warning(f"Failed to fetch top tracks: {e}")
                return []
        
        async def fetch_recently_played():
            try:
                response = await spotify_service._api_request(
                    "GET", "/me/player/recently-played", access_token, params={"limit": 10}
                )
                return response.get("items", [])
            except Exception as e:
                logger.warning(f"Failed to fetch recently played: {e}")
                return []
        
        artists_data, tracks_data, recent_data = await asyncio.gather(
            fetch_top_artists(),
            fetch_top_tracks(),
            fetch_recently_played()
        )
        
        # Process top artists
        top_artists = []
        all_genres = []
        for artist in artists_data:
            image_url = artist.get("images", [{}])[0].get("url") if artist.get("images") else None
            genres = artist.get("genres", [])
            all_genres.extend(genres)
            top_artists.append(TopArtist(
                id=artist["id"],
                name=artist["name"],
                image_url=image_url,
                genres=genres[:3],  # Top 3 genres per artist
            ))
        
        # Get unique top genres by frequency
        from collections import Counter
        genre_counts = Counter(all_genres)
        top_genres = [genre for genre, _ in genre_counts.most_common(10)]
        
        # Process top tracks
        top_tracks = []
        for track in tracks_data:
            image_url = track.get("album", {}).get("images", [{}])[0].get("url") if track.get("album", {}).get("images") else None
            top_tracks.append(TopTrack(
                id=track["id"],
                name=track["name"],
                artist=", ".join([a["name"] for a in track.get("artists", [])]),
                album=track.get("album", {}).get("name", ""),
                image_url=image_url,
            ))
        
        # Process recently played
        recently_played = []
        for item in recent_data:
            track = item.get("track", {})
            image_url = track.get("album", {}).get("images", [{}])[0].get("url") if track.get("album", {}).get("images") else None
            recently_played.append(RecentlyPlayed(
                track_name=track.get("name", ""),
                artist_name=", ".join([a["name"] for a in track.get("artists", [])]),
                played_at=item.get("played_at", ""),
                image_url=image_url,
            ))
        
        return UserMusicProfileResponse(
            top_artists=top_artists,
            top_tracks=top_tracks,
            top_genres=top_genres,
            recently_played=recently_played,
        )
        
    except SpotifyAuthError as e:
        logger.error("Spotify auth error fetching user profile", error=str(e))
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e))
    except Exception as e:
        logger.error("Error fetching user music profile", error=str(e))
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to fetch music profile")


# ============================================================================
# Save Track to Liked Songs
# ============================================================================

class SaveTrackRequest(BaseModel):
    """Request to save a track to liked songs."""
    track_id: str


class SaveTrackResponse(BaseModel):
    """Response for save track operation."""
    success: bool
    already_saved: bool = False
    message: str


@router.post("/tracks/save", response_model=SaveTrackResponse)
async def save_track_to_library(
    request: SaveTrackRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    spotify_service: SpotifyService = Depends(get_spotify_service),
) -> SaveTrackResponse:
    """
    Save a track to the user's Liked Songs library.
    
    Gracefully handles the case where the track is already saved.
    """
    if not current_user.spotify_access_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Spotify account not connected. Please connect your Spotify account first.",
        )
    
    try:
        access_token = await spotify_service.get_valid_access_token(db, current_user.id)
        
        # First check if track is already saved
        check_response = await spotify_service._api_request(
            method="GET",
            endpoint="/me/tracks/contains",
            access_token=access_token,
            params={"ids": request.track_id},
        )
        
        if check_response and check_response[0]:
            # Track is already saved
            logger.info(
                "Track already in liked songs",
                user_id=str(current_user.id),
                track_id=request.track_id,
            )
            return SaveTrackResponse(
                success=True,
                already_saved=True,
                message="This song is already in your Liked Songs!",
            )
        
        # Save the track
        await spotify_service._api_request(
            method="PUT",
            endpoint="/me/tracks",
            access_token=access_token,
            params={"ids": request.track_id},
        )
        
        logger.info(
            "Track saved to liked songs",
            user_id=str(current_user.id),
            track_id=request.track_id,
        )
        
        return SaveTrackResponse(
            success=True,
            already_saved=False,
            message="Song added to your Liked Songs!",
        )
        
    except SpotifyAuthError as e:
        logger.error("Spotify auth error saving track", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Spotify authentication failed. Please reconnect your account.",
        )
    except SpotifyError as e:
        logger.error("Spotify error saving track", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save track: {str(e)}",
        )

