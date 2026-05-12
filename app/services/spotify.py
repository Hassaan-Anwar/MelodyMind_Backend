"""
Spotify OAuth and playlist export service.

Provides Spotify integration for:
- OAuth authentication flow
- Playlist creation and management
- Track searching and matching
- Exporting MelodyMind playlists to Spotify
"""
import asyncio
import base64
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode
from uuid import UUID

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.models.playlist import Playlist, PlaylistSong
from app.models.user import User
from app.utils.encryption import decrypt_token, encrypt_token
from app.utils.logger import get_logger
from app.services.cache import cache_spotify_token, get_cached_spotify_token, invalidate_spotify_token, invalidate_user_cache

logger = get_logger(__name__)
settings = get_settings()


# Spotify API endpoints
SPOTIFY_AUTH_URL = "https://accounts.spotify.com/authorize"
SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
SPOTIFY_API_BASE = "https://api.spotify.com/v1"

# OAuth scopes needed for playlist management and playback
SPOTIFY_SCOPES = [
    "playlist-modify-public",
    "playlist-modify-private",
    "user-read-private",
    "user-read-email",
    # Playback control scopes (required for Web API playback)
    "user-modify-playback-state",
    "user-read-playback-state",
    # Streaming scope (required for Web Playback SDK)
    "streaming",
    # User personalization - for recommendations based on listening history
    "user-top-read",
    "user-read-recently-played",
    # Library management - for saving/removing tracks from Liked Songs
    "user-library-modify",
    "user-library-read",
]

# Rate limiting configuration
MAX_RETRIES = 3
INITIAL_BACKOFF = 1.0  # seconds

# Fast API call timeout (for playback controls)
FAST_TIMEOUT = 2.0  # seconds - ultra-fast for pause/resume

# Shared HTTP client for connection pooling (reuses TCP connections)
# This is ~50-100ms faster per request due to connection reuse
_fast_client: Optional[httpx.AsyncClient] = None


async def get_fast_client() -> httpx.AsyncClient:
    """Get or create the shared fast HTTP client with connection pooling."""
    global _fast_client
    if _fast_client is None or _fast_client.is_closed:
        _fast_client = httpx.AsyncClient(
            timeout=FAST_TIMEOUT,
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )
    return _fast_client


class SpotifyError(Exception):
    """Base exception for Spotify service errors."""
    pass


class SpotifyAuthError(SpotifyError):
    """Authentication-related errors."""
    pass


class SpotifyRateLimitError(SpotifyError):
    """Rate limit exceeded error."""
    
    def __init__(self, retry_after: int = 1):
        self.retry_after = retry_after
        super().__init__(f"Rate limited. Retry after {retry_after} seconds.")


class SpotifyTokens:
    """Container for Spotify OAuth tokens."""
    
    def __init__(
        self,
        access_token: str,
        refresh_token: str,
        expires_at: datetime,
        spotify_user_id: Optional[str] = None,
    ):
        self.access_token = access_token
        self.refresh_token = refresh_token
        self.expires_at = expires_at
        self.spotify_user_id = spotify_user_id
    
    @property
    def is_expired(self) -> bool:
        """Check if access token is expired or about to expire."""
        # Consider expired if less than 5 minutes remaining
        from datetime import timezone
        now = datetime.now(timezone.utc)
        # Handle both offset-aware and offset-naive datetimes
        expires = self.expires_at
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        return now >= (expires - timedelta(minutes=5))


class SpotifyTrack:
    """Spotify track information."""
    
    def __init__(
        self,
        id: str,
        name: str,
        artists: List[str],
        album: str,
        uri: str,
        external_url: str,
    ):
        self.id = id
        self.name = name
        self.artists = artists
        self.album = album
        self.uri = uri
        self.external_url = external_url


class SpotifyPlaylistResult:
    """Result of playlist export operation."""
    
    def __init__(
        self,
        success: bool,
        spotify_url: Optional[str] = None,
        spotify_playlist_id: Optional[str] = None,
        tracks_found: int = 0,
        tracks_not_found: int = 0,
        not_found_tracks: Optional[List[Dict[str, str]]] = None,
        error_message: Optional[str] = None,
    ):
        self.success = success
        self.spotify_url = spotify_url
        self.spotify_playlist_id = spotify_playlist_id
        self.tracks_found = tracks_found
        self.tracks_not_found = tracks_not_found
        self.not_found_tracks = not_found_tracks or []
        self.error_message = error_message


class SpotifyService:
    """
    Service for Spotify OAuth and playlist management.
    
    Handles the full OAuth flow, token management, and playlist operations.
    """
    
    def __init__(self):
        """Initialize Spotify service."""
        self.client_id = settings.spotify_client_id
        self.client_secret = settings.spotify_client_secret
        self.redirect_uri = settings.spotify_redirect_uri
        
        logger.info("SpotifyService initialized")
    
    def _get_client_credentials_header(self) -> str:
        """Get base64 encoded client credentials for token requests."""
        credentials = f"{self.client_id}:{self.client_secret}"
        return base64.b64encode(credentials.encode()).decode()
    
    def get_authorization_url(self, state: Optional[str] = None) -> Tuple[str, str]:
        """
        Generate Spotify OAuth authorization URL.
        
        Args:
            state: State parameter for CSRF protection (typically user ID)
            
        Returns:
            Tuple of (authorization_url, state)
        """
        state_value = state or ""
        
        params = {
            "client_id": self.client_id,
            "response_type": "code",
            "redirect_uri": self.redirect_uri,
            "scope": " ".join(SPOTIFY_SCOPES),
            "state": state_value,
            "show_dialog": "true",  # Force user to approve even if already connected
        }
        
        url = f"{SPOTIFY_AUTH_URL}?{urlencode(params)}"
        logger.debug("Generated Spotify auth URL", state=state_value)
        return url, state_value
    
    async def exchange_code(
        self,
        code: str,
        db: AsyncSession,
        user_id: UUID,
    ) -> SpotifyTokens:
        """
        Exchange authorization code for access and refresh tokens.
        
        Args:
            code: Authorization code from Spotify callback
            db: Database session
            user_id: MelodyMind user ID
            
        Returns:
            SpotifyTokens with access and refresh tokens
        """
        async with httpx.AsyncClient() as client:
            response = await client.post(
                SPOTIFY_TOKEN_URL,
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": self.redirect_uri,
                },
                headers={
                    "Authorization": f"Basic {self._get_client_credentials_header()}",
                    "Content-Type": "application/x-www-form-urlencoded",
                },
            )
            
            if response.status_code != 200:
                logger.error(
                    "Failed to exchange code",
                    status=response.status_code,
                    body=response.text,
                )
                raise SpotifyAuthError(f"Failed to exchange code: {response.text}")
            
            data = response.json()
        
        # Calculate expiration time
        expires_in = data.get("expires_in", 3600)
        expires_at = datetime.utcnow() + timedelta(seconds=expires_in)
        
        access_token = data["access_token"]
        refresh_token = data["refresh_token"]
        
        # Get Spotify user profile
        spotify_user_id = await self._get_spotify_user_id(access_token)
        
        # Store tokens in database (encrypted)
        await self._store_tokens(
            db=db,
            user_id=user_id,
            access_token=access_token,
            refresh_token=refresh_token,
            expires_at=expires_at,
            spotify_user_id=spotify_user_id,
        )
        
        logger.info(
            "Spotify tokens exchanged and stored",
            user_id=str(user_id),
            spotify_user_id=spotify_user_id,
        )
        
        return SpotifyTokens(
            access_token=access_token,
            refresh_token=refresh_token,
            expires_at=expires_at,
            spotify_user_id=spotify_user_id,
        )
    
    async def _get_spotify_user_id(self, access_token: str) -> str:
        """Get Spotify user ID from access token."""
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{SPOTIFY_API_BASE}/me",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            
            if response.status_code != 200:
                logger.warning("Failed to get Spotify user profile")
                return ""
            
            return response.json().get("id", "")
    
    async def _store_tokens(
        self,
        db: AsyncSession,
        user_id: UUID,
        access_token: str,
        refresh_token: str,
        expires_at: datetime,
        spotify_user_id: str,
    ) -> None:
        """Store encrypted tokens in the database."""
        result = await db.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()
        
        if not user:
            raise SpotifyAuthError("User not found")
        
        # Encrypt tokens before storing
        user.spotify_access_token = encrypt_token(access_token)
        user.spotify_refresh_token = encrypt_token(refresh_token)
        user.spotify_token_expires_at = expires_at
        user.spotify_user_id = spotify_user_id
        
        await db.commit()
        
        # Invalidate user cache so next request gets fresh data
        invalidate_user_cache(str(user_id))
    
    async def get_tokens(
        self,
        db: AsyncSession,
        user_id: UUID,
    ) -> Optional[SpotifyTokens]:
        """
        Get Spotify tokens for a user.
        
        Args:
            db: Database session
            user_id: MelodyMind user ID
            
        Returns:
            SpotifyTokens if user has connected Spotify, None otherwise
        """
        result = await db.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()
        
        if not user or not user.spotify_refresh_token:
            return None
        
        try:
            access_token = decrypt_token(user.spotify_access_token) if user.spotify_access_token else ""
            refresh_token = decrypt_token(user.spotify_refresh_token)
            
            return SpotifyTokens(
                access_token=access_token,
                refresh_token=refresh_token,
                expires_at=user.spotify_token_expires_at or datetime.utcnow(),
                spotify_user_id=user.spotify_user_id,
            )
        except ValueError as e:
            logger.error("Failed to decrypt Spotify tokens", error=str(e))
            return None
    
    async def refresh_access_token(
        self,
        db: AsyncSession,
        user_id: UUID,
    ) -> str:
        """
        Refresh an expired access token.
        
        Args:
            db: Database session
            user_id: MelodyMind user ID
            
        Returns:
            New access token
        """
        tokens = await self.get_tokens(db, user_id)
        if not tokens:
            raise SpotifyAuthError("User has not connected Spotify")
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                SPOTIFY_TOKEN_URL,
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": tokens.refresh_token,
                },
                headers={
                    "Authorization": f"Basic {self._get_client_credentials_header()}",
                    "Content-Type": "application/x-www-form-urlencoded",
                },
            )
            
            if response.status_code != 200:
                logger.error(
                    "Failed to refresh token",
                    status=response.status_code,
                    body=response.text,
                )
                raise SpotifyAuthError("Failed to refresh access token")
            
            data = response.json()
        
        # Calculate new expiration
        expires_in = data.get("expires_in", 3600)
        expires_at = datetime.utcnow() + timedelta(seconds=expires_in)
        
        new_access_token = data["access_token"]
        # Refresh token might be rotated
        new_refresh_token = data.get("refresh_token", tokens.refresh_token)
        
        # Update stored tokens
        await self._store_tokens(
            db=db,
            user_id=user_id,
            access_token=new_access_token,
            refresh_token=new_refresh_token,
            expires_at=expires_at,
            spotify_user_id=tokens.spotify_user_id or "",
        )
        
        # Cache the new token for ultra-fast access
        cache_spotify_token(str(user_id), new_access_token, expires_in)
        
        logger.debug("Spotify access token refreshed", user_id=str(user_id))
        return new_access_token
    
    async def get_valid_access_token(
        self,
        db: AsyncSession,
        user_id: UUID,
    ) -> str:
        """
        Get a valid access token, refreshing if necessary.
        Uses in-memory cache for ultra-fast lookups (O(1), no DB query).
        
        Args:
            db: Database session
            user_id: MelodyMind user ID
            
        Returns:
            Valid access token
        """
        # Try cache first - O(1), instant
        cached_token = get_cached_spotify_token(str(user_id))
        if cached_token:
            return cached_token
        
        # Cache miss - fetch from DB
        tokens = await self.get_tokens(db, user_id)
        if not tokens:
            raise SpotifyAuthError("User has not connected Spotify")
        
        if tokens.is_expired:
            return await self.refresh_access_token(db, user_id)
        
        # Cache the token for next time
        # Calculate TTL based on actual expiration
        from datetime import timezone
        now = datetime.now(timezone.utc)
        expires = tokens.expires_at
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        ttl = max(int((expires - now).total_seconds()) - 300, 60)  # At least 1 min, 5 min buffer
        cache_spotify_token(str(user_id), tokens.access_token, ttl)
        
        return tokens.access_token
    
    async def clear_tokens(
        self,
        db: AsyncSession,
        user: User,
    ) -> None:
        """
        Clear Spotify tokens for a user (disconnect Spotify).
        
        Args:
            db: Database session
            user: User object
        """
        # Clear cache first
        invalidate_spotify_token(str(user.id))
        
        user.spotify_access_token = None
        user.spotify_refresh_token = None
        user.spotify_token_expires_at = None
        user.spotify_user_id = None
        
        await db.commit()
        
        logger.info(
            "Spotify tokens cleared",
            user_id=str(user.id),
        )

    async def _api_request(
        self,
        method: str,
        endpoint: str,
        access_token: str,
        data: Optional[Dict] = None,
        params: Optional[Dict] = None,
        retry_count: int = 0,
    ) -> Dict[str, Any]:
        """
        Make an API request to Spotify with retry logic.
        
        Handles rate limiting with exponential backoff.
        """
        url = f"{SPOTIFY_API_BASE}{endpoint}"
        headers = {"Authorization": f"Bearer {access_token}"}
        
        async with httpx.AsyncClient() as client:
            if method == "GET":
                response = await client.get(url, headers=headers, params=params)
            elif method == "POST":
                headers["Content-Type"] = "application/json"
                response = await client.post(url, headers=headers, json=data)
            elif method == "PUT":
                headers["Content-Type"] = "application/json"
                response = await client.put(url, headers=headers, json=data, params=params)
            elif method == "DELETE":
                response = await client.delete(url, headers=headers, params=params)
            else:
                raise ValueError(f"Unsupported method: {method}")
            
            # Handle rate limiting
            if response.status_code == 429:
                retry_after = int(response.headers.get("Retry-After", 1))
                
                if retry_count < MAX_RETRIES:
                    logger.warning(
                        "Spotify rate limited, retrying",
                        retry_after=retry_after,
                        retry_count=retry_count,
                    )
                    await asyncio.sleep(retry_after)
                    return await self._api_request(
                        method, endpoint, access_token, data, params, retry_count + 1
                    )
                else:
                    raise SpotifyRateLimitError(retry_after)
            
            if response.status_code == 401:
                # Explicitly surface auth failure so caller can refresh/reconnect
                raise SpotifyAuthError("Spotify access token invalid or expired")

            if response.status_code == 403:
                # Permission denied - user needs to re-authorize with new scopes
                logger.error(
                    "Spotify 403 Forbidden - missing scopes",
                    endpoint=endpoint,
                    body=response.text,
                )
                raise SpotifyAuthError("Spotify permissions denied. Please disconnect and reconnect Spotify to grant playback permissions.")

            if response.status_code >= 400:
                logger.error(
                    "Spotify API error",
                    status=response.status_code,
                    endpoint=endpoint,
                    body=response.text,
                )
                raise SpotifyError(f"Spotify API error: {response.status_code}")
            
            # Return empty dict for 204 No Content and other responses with empty body
            # Spotify returns 202 Accepted (async) or 204 No Content for skip/pause/resume
            if response.status_code in (202, 204):
                return {}
            
            # Handle responses with empty or whitespace-only body
            if not response.content or not response.content.strip():
                return {}
            
            return response.json()

    async def _pick_device(
        self,
        access_token: str,
    ) -> Optional[str]:
        """Pick an active device if available, otherwise first available."""
        data = await self._api_request(
            method="GET",
            endpoint="/me/player/devices",
            access_token=access_token,
        )
        devices = data.get("devices", []) if isinstance(data, dict) else []
        if not devices:
            return None
        for d in devices:
            if d.get("is_active"):
                return d.get("id")
        return devices[0].get("id")

    async def play_track(
        self,
        db: AsyncSession,
        user_id: UUID,
        track_uri: str,
        device_id: Optional[str] = None,
    ) -> None:
        """Start playback of a single track for the user. Optimized for speed."""
        # Use cached token first, only refresh if expired (not every time!)
        try:
            access_token = await self.get_valid_access_token(db, user_id)
        except SpotifyAuthError as e:
            logger.error("Cannot get valid Spotify token", user_id=str(user_id), error=str(e))
            raise SpotifyAuthError("Spotify token invalid. Please reconnect your account.")

        # Skip device lookup if we already have one
        effective_device = device_id
        if not effective_device:
            effective_device = await self._pick_device(access_token)
        
        if not effective_device:
            raise SpotifyError("No active Spotify devices available for playback")

        await self._api_request(
            method="PUT",
            endpoint="/me/player/play",
            access_token=access_token,
            data={"uris": [track_uri]},
            params={"device_id": effective_device},
        )
    
    # =========================================================================
    # Playback Control Methods
    # =========================================================================
    
    async def get_player_state(self, access_token: str) -> Dict[str, Any]:
        """Get the current playback state."""
        try:
            data = await self._api_request(
                method="GET",
                endpoint="/me/player",
                access_token=access_token,
            )
            
            if not data:
                return {"is_playing": False}
            
            track = data.get("item", {})
            device = data.get("device", {})
            album = track.get("album", {})
            artists = track.get("artists", [])
            images = album.get("images", [])
            
            return {
                "is_playing": data.get("is_playing", False),
                "track_name": track.get("name"),
                "artist_name": ", ".join([a.get("name", "") for a in artists]),
                "album_name": album.get("name"),
                "album_art_url": images[0].get("url") if images else None,
                "track_uri": track.get("uri"),
                "progress_ms": data.get("progress_ms", 0),
                "duration_ms": track.get("duration_ms", 0),
                "device_id": device.get("id"),
                "device_name": device.get("name"),
            }
        except Exception as e:
            logger.error("Error getting player state", error=str(e))
            return {"is_playing": False}
    
    async def get_devices(self, access_token: str) -> List[Dict[str, Any]]:
        """Get list of available Spotify devices."""
        try:
            data = await self._api_request(
                method="GET",
                endpoint="/me/player/devices",
                access_token=access_token,
            )
            return data.get("devices", []) if isinstance(data, dict) else []
        except Exception as e:
            logger.error("Error getting devices", error=str(e))
            return []
    
    async def pause_playback(self, access_token: str) -> None:
        """Pause playback on the active device."""
        await self._api_request(
            method="PUT",
            endpoint="/me/player/pause",
            access_token=access_token,
        )
    
    async def resume_playback(self, access_token: str) -> None:
        """Resume playback on the active device."""
        await self._api_request(
            method="PUT",
            endpoint="/me/player/play",
            access_token=access_token,
        )
    
    # =========================================================================
    # ULTRA-FAST Playback Controls (Pooled HTTP client, 2s timeout, no retry)
    # Uses shared connection pool for ~50-100ms faster requests
    # =========================================================================
    
    async def fast_pause(self, access_token: str) -> bool:
        """
        Ultra-fast pause - pooled HTTP client with 2s timeout.
        Returns True on success, False on failure (no exceptions).
        """
        try:
            client = await get_fast_client()
            response = await client.put(
                f"{SPOTIFY_API_BASE}/me/player/pause",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            return response.status_code in (200, 204)
        except Exception:
            return False
    
    async def fast_resume(self, access_token: str) -> bool:
        """
        Ultra-fast resume - pooled HTTP client with 2s timeout.
        Returns True on success, False on failure (no exceptions).
        """
        try:
            client = await get_fast_client()
            response = await client.put(
                f"{SPOTIFY_API_BASE}/me/player/play",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            return response.status_code in (200, 204)
        except Exception:
            return False

    async def fast_play(self, access_token: str, track_uri: str, device_id: Optional[str] = None) -> bool:
        """
        Ultra-fast play track - pooled HTTP client with 3s timeout.
        Skips device check if device_id is provided.
        Returns True on success, False on failure (no exceptions).
        """
        try:
            client = await get_fast_client()
            
            # Build URL with device_id if provided
            url = f"{SPOTIFY_API_BASE}/me/player/play"
            params = {"device_id": device_id} if device_id else {}
            
            response = await client.put(
                url,
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Content-Type": "application/json",
                },
                params=params,
                json={"uris": [track_uri]},
                timeout=3.0,
            )
            return response.status_code in (200, 204)
        except Exception as e:
            logger.debug(f"fast_play failed: {e}")
            return False

    async def skip_to_next(self, access_token: str) -> None:
        """Skip to the next track."""
        await self._api_request(
            method="POST",
            endpoint="/me/player/next",
            access_token=access_token,
        )
    
    async def skip_to_previous(self, access_token: str) -> None:
        """Skip to the previous track."""
        await self._api_request(
            method="POST",
            endpoint="/me/player/previous",
            access_token=access_token,
        )
    
    async def seek_to_position(self, access_token: str, position_ms: int) -> None:
        """Seek to a specific position in the current track."""
        await self._api_request(
            method="PUT",
            endpoint="/me/player/seek",
            access_token=access_token,
            params={"position_ms": position_ms},
        )
    
    async def transfer_playback(
        self,
        access_token: str,
        device_id: str,
        play: bool = True,
    ) -> None:
        """Transfer playback to a specific device."""
        await self._api_request(
            method="PUT",
            endpoint="/me/player",
            access_token=access_token,
            data={
                "device_ids": [device_id],
                "play": play,
            },
        )
    
    # =========================================================================
    # Search Methods
    # =========================================================================
    
    async def search_track(
        self,
        query: str,
        access_token: str,
    ) -> Optional[SpotifyTrack]:
        """
        Search for a track on Spotify.
        
        Args:
            query: Search query (typically "artist - title")
            access_token: Valid Spotify access token
            
        Returns:
            SpotifyTrack if found, None otherwise
        """
        try:
            data = await self._api_request(
                method="GET",
                endpoint="/search",
                access_token=access_token,
                params={
                    "q": query,
                    "type": "track",
                    "limit": 1,
                },
            )
            
            tracks = data.get("tracks", {}).get("items", [])
            if not tracks:
                logger.debug("Track not found on Spotify", query=query)
                return None
            
            track = tracks[0]
            return SpotifyTrack(
                id=track["id"],
                name=track["name"],
                artists=[a["name"] for a in track.get("artists", [])],
                album=track.get("album", {}).get("name", ""),
                uri=track["uri"],
                external_url=track.get("external_urls", {}).get("spotify", ""),
            )
            
        except SpotifyError:
            return None
    
    async def create_playlist(
        self,
        db: AsyncSession,
        user_id: UUID,
        name: str,
        description: str = "",
        public: bool = False,
    ) -> Tuple[str, str]:
        """
        Create a new playlist on user's Spotify account.
        
        Args:
            db: Database session
            user_id: MelodyMind user ID
            name: Playlist name
            description: Playlist description
            public: Whether playlist is public
            
        Returns:
            Tuple of (playlist_id, playlist_url)
        """
        access_token = await self.get_valid_access_token(db, user_id)
        tokens = await self.get_tokens(db, user_id)
        
        if not tokens or not tokens.spotify_user_id:
            raise SpotifyError("Spotify user ID not found")
        
        data = await self._api_request(
            method="POST",
            endpoint=f"/users/{tokens.spotify_user_id}/playlists",
            access_token=access_token,
            data={
                "name": name,
                "description": description,
                "public": public,
            },
        )
        
        playlist_id = data["id"]
        playlist_url = data.get("external_urls", {}).get("spotify", "")
        
        logger.info(
            "Spotify playlist created",
            playlist_id=playlist_id,
            user_id=str(user_id),
        )
        
        return playlist_id, playlist_url
    
    async def add_tracks_to_playlist(
        self,
        playlist_id: str,
        track_uris: List[str],
        access_token: str,
    ) -> None:
        """
        Add tracks to a Spotify playlist.
        
        Args:
            playlist_id: Spotify playlist ID
            track_uris: List of Spotify track URIs
            access_token: Valid access token
        """
        if not track_uris:
            return
        
        # Spotify allows max 100 tracks per request
        for i in range(0, len(track_uris), 100):
            batch = track_uris[i:i + 100]
            await self._api_request(
                method="POST",
                endpoint=f"/playlists/{playlist_id}/tracks",
                access_token=access_token,
                data={"uris": batch},
            )
        
        logger.debug(
            "Tracks added to Spotify playlist",
            playlist_id=playlist_id,
            track_count=len(track_uris),
        )
    
    async def export_playlist(
        self,
        db: AsyncSession,
        user_id: UUID,
        playlist: Playlist,
    ) -> SpotifyPlaylistResult:
        """
        Export a MelodyMind playlist to Spotify.
        
        Full workflow:
        1. Create a new Spotify playlist
        2. Search for all tracks on Spotify in PARALLEL for speed
        3. Add found tracks to the playlist
        4. Update MelodyMind playlist with Spotify info
        
        Args:
            db: Database session
            user_id: MelodyMind user ID
            playlist: MelodyMind Playlist model
            
        Returns:
            SpotifyPlaylistResult with success/failure details
        """
        try:
            # Check if user has connected Spotify
            tokens = await self.get_tokens(db, user_id)
            if not tokens:
                return SpotifyPlaylistResult(
                    success=False,
                    error_message="Spotify account not connected. Please connect your Spotify account first.",
                )
            
            # Get valid access token
            access_token = await self.get_valid_access_token(db, user_id)
            
            # Create Spotify playlist
            description = f"Generated by MelodyMind - Your AI music companion"
            spotify_playlist_id, spotify_url = await self.create_playlist(
                db=db,
                user_id=user_id,
                name=playlist.title,
                description=description,
            )
            
            # OPTIMIZED: Search for all tracks in parallel using asyncio.gather
            # This significantly reduces export time from ~10s (sequential) to ~1-2s (parallel)
            async def search_single_track(song):
                """Search for a single track and return result tuple."""
                query = f"{song.artist} {song.title}"
                spotify_track = await self.search_track(query, access_token)
                return (song, spotify_track)
            
            # Run all searches in parallel with a semaphore to limit concurrency
            # Limit to 10 concurrent requests to avoid rate limiting
            semaphore = asyncio.Semaphore(10)
            
            async def search_with_semaphore(song):
                async with semaphore:
                    return await search_single_track(song)
            
            # Execute all searches in parallel
            search_tasks = [search_with_semaphore(song) for song in playlist.songs]
            results = await asyncio.gather(*search_tasks, return_exceptions=True)
            
            # Process results
            track_uris = []
            not_found_tracks = []
            
            for result in results:
                if isinstance(result, Exception):
                    # Handle any exceptions that occurred during search
                    logger.warning(f"Track search failed with exception: {result}")
                    continue
                    
                song, spotify_track = result
                
                if spotify_track:
                    track_uris.append(spotify_track.uri)
                    # Store Spotify track ID in database
                    song.spotify_track_id = spotify_track.id
                else:
                    not_found_tracks.append({
                        "title": song.title,
                        "artist": song.artist,
                    })
                    logger.info(
                        "Track not found on Spotify",
                        title=song.title,
                        artist=song.artist,
                    )
            
            # Add tracks to playlist
            if track_uris:
                await self.add_tracks_to_playlist(
                    playlist_id=spotify_playlist_id,
                    track_uris=track_uris,
                    access_token=access_token,
                )
            
            # Update MelodyMind playlist with Spotify info
            playlist.spotify_id = spotify_playlist_id
            playlist.spotify_url = spotify_url
            await db.commit()
            
            result = SpotifyPlaylistResult(
                success=True,
                spotify_url=spotify_url,
                spotify_playlist_id=spotify_playlist_id,
                tracks_found=len(track_uris),
                tracks_not_found=len(not_found_tracks),
                not_found_tracks=not_found_tracks,
            )
            
            logger.info(
                "Playlist exported to Spotify",
                playlist_id=str(playlist.id),
                spotify_playlist_id=spotify_playlist_id,
                tracks_found=result.tracks_found,
                tracks_not_found=result.tracks_not_found,
            )
            
            return result
            
        except SpotifyAuthError as e:
            logger.error("Spotify auth error during export", error=str(e))
            return SpotifyPlaylistResult(
                success=False,
                error_message=f"Authentication error: {str(e)}",
            )
        except SpotifyRateLimitError as e:
            logger.error("Spotify rate limit during export", error=str(e))
            return SpotifyPlaylistResult(
                success=False,
                error_message="Spotify rate limit reached. Please try again later.",
            )
        except SpotifyError as e:
            logger.error("Spotify error during export", error=str(e))
            return SpotifyPlaylistResult(
                success=False,
                error_message=str(e),
            )
        except Exception as e:
            logger.error("Unexpected error during playlist export", error=str(e))
            return SpotifyPlaylistResult(
                success=False,
                error_message="An unexpected error occurred",
            )
    
    async def disconnect(
        self,
        db: AsyncSession,
        user_id: UUID,
    ) -> bool:
        """
        Disconnect user's Spotify account.
        
        Clears stored tokens from database.
        
        Args:
            db: Database session
            user_id: MelodyMind user ID
            
        Returns:
            True if disconnected successfully
        """
        result = await db.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()
        
        if not user:
            return False
        
        user.spotify_access_token = None
        user.spotify_refresh_token = None
        user.spotify_token_expires_at = None
        user.spotify_user_id = None
        
        await db.commit()
        
        logger.info("Spotify account disconnected", user_id=str(user_id))
        return True
    
    async def is_connected(
        self,
        db: AsyncSession,
        user_id: UUID,
    ) -> Tuple[bool, Optional[str]]:
        """
        Check if user has connected Spotify.
        
        Args:
            db: Database session
            user_id: MelodyMind user ID
            
        Returns:
            Tuple of (is_connected, spotify_user_id)
        """
        tokens = await self.get_tokens(db, user_id)
        if tokens:
            return True, tokens.spotify_user_id
        return False, None


# Singleton instance
_spotify_service: Optional[SpotifyService] = None


def get_spotify_service() -> SpotifyService:
    """
    Get the Spotify service singleton.
    
    Returns:
        SpotifyService instance
    """
    global _spotify_service
    if _spotify_service is None:
        _spotify_service = SpotifyService()
    return _spotify_service
