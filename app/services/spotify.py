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

logger = get_logger(__name__)
settings = get_settings()

# Spotify API endpoints
SPOTIFY_AUTH_URL = "https://accounts.spotify.com/authorize"
SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
SPOTIFY_API_BASE = "https://api.spotify.com/v1"

# OAuth scopes needed for playlist management
SPOTIFY_SCOPES = [
    "playlist-modify-public",
    "playlist-modify-private",
    "user-read-private",
    "user-read-email",
]

# Rate limiting configuration
MAX_RETRIES = 3
INITIAL_BACKOFF = 1.0  # seconds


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
        
        logger.debug("Spotify access token refreshed", user_id=str(user_id))
        return new_access_token
    
    async def get_valid_access_token(
        self,
        db: AsyncSession,
        user_id: UUID,
    ) -> str:
        """
        Get a valid access token, refreshing if necessary.
        
        Args:
            db: Database session
            user_id: MelodyMind user ID
            
        Returns:
            Valid access token
        """
        tokens = await self.get_tokens(db, user_id)
        if not tokens:
            raise SpotifyAuthError("User has not connected Spotify")
        
        if tokens.is_expired:
            return await self.refresh_access_token(db, user_id)
        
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

            if response.status_code >= 400:
                logger.error(
                    "Spotify API error",
                    status=response.status_code,
                    endpoint=endpoint,
                    body=response.text,
                )
                raise SpotifyError(f"Spotify API error: {response.status_code}")
            
            # Return empty dict for 204 No Content
            if response.status_code == 204:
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
        """Start playback of a single track for the user."""
        async def _play_with_token(token: str):
            effective_device_inner = device_id or await self._pick_device(token)
            if not effective_device_inner:
                raise SpotifyError("No active Spotify devices available for playback")

            await self._api_request(
                method="PUT",
                endpoint="/me/player/play",
                access_token=token,
                data={"uris": [track_uri]},
                params={"device_id": effective_device_inner},
            )

        access_token = await self.get_valid_access_token(db, user_id)
        try:
            await _play_with_token(access_token)
        except SpotifyAuthError:
            # Refresh and retry once
            new_token = await self.refresh_access_token(db, user_id)
            await _play_with_token(new_token)
    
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
        2. Search for each track on Spotify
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
            
            # Search for each track and collect URIs
            track_uris = []
            not_found_tracks = []
            
            for song in playlist.songs:
                # Build search query
                query = f"{song.artist} {song.title}"
                
                spotify_track = await self.search_track(query, access_token)
                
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
                
                # Small delay to avoid hitting rate limits
                await asyncio.sleep(0.1)
            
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
