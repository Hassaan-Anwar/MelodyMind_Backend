"""
Ultra-fast in-memory cache for Spotify tokens and other frequently accessed data.

This is a simple TTL-based cache that avoids DB queries for hot data.
No external dependencies required - works out of the box.

For production with multiple workers, consider Redis, but for single-worker
development this is faster than Redis (no network hop).
"""
import asyncio
import time
from typing import Any, Dict, Optional
from dataclasses import dataclass
from threading import Lock

from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class CacheEntry:
    """A cached value with expiration time."""
    value: Any
    expires_at: float  # Unix timestamp


class TokenCache:
    """
    Ultra-fast in-memory cache for Spotify access tokens.
    
    Features:
    - O(1) get/set operations
    - TTL-based expiration
    - Thread-safe
    - No external dependencies
    - Automatic cleanup of expired entries
    """
    
    def __init__(self, default_ttl: int = 3300):  # 55 minutes (Spotify tokens last 1 hour)
        self._cache: Dict[str, CacheEntry] = {}
        self._lock = Lock()
        self._default_ttl = default_ttl
        self._last_cleanup = time.time()
        self._cleanup_interval = 300  # Clean up every 5 minutes
    
    def get(self, key: str) -> Optional[str]:
        """
        Get a cached token. Returns None if not found or expired.
        O(1) operation - instant.
        """
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            
            # Check if expired
            if time.time() > entry.expires_at:
                del self._cache[key]
                return None
            
            return entry.value
    
    def set(self, key: str, value: str, ttl: Optional[int] = None) -> None:
        """
        Cache a token with TTL.
        O(1) operation - instant.
        """
        expires_at = time.time() + (ttl or self._default_ttl)
        
        with self._lock:
            self._cache[key] = CacheEntry(value=value, expires_at=expires_at)
            
            # Periodic cleanup of expired entries
            if time.time() - self._last_cleanup > self._cleanup_interval:
                self._cleanup()
    
    def delete(self, key: str) -> None:
        """Delete a cached entry."""
        with self._lock:
            self._cache.pop(key, None)
    
    def clear_user(self, user_id: str) -> None:
        """Clear all cache entries for a user."""
        prefix = f"spotify_token:{user_id}"
        with self._lock:
            keys_to_delete = [k for k in self._cache.keys() if k.startswith(prefix)]
            for key in keys_to_delete:
                del self._cache[key]
    
    def _cleanup(self) -> None:
        """Remove expired entries. Called periodically."""
        now = time.time()
        expired_keys = [
            key for key, entry in self._cache.items()
            if now > entry.expires_at
        ]
        for key in expired_keys:
            del self._cache[key]
        
        self._last_cleanup = now
        if expired_keys:
            logger.debug(f"Cache cleanup: removed {len(expired_keys)} expired entries")
    
    def stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        with self._lock:
            return {
                "size": len(self._cache),
                "active": sum(1 for e in self._cache.values() if time.time() < e.expires_at),
            }


# Global cache instance - shared across all requests
_token_cache = TokenCache()


def get_token_cache() -> TokenCache:
    """Get the global token cache instance."""
    return _token_cache


# Convenience functions for Spotify tokens
def cache_spotify_token(user_id: str, access_token: str, expires_in: int = 3300) -> None:
    """Cache a Spotify access token for a user."""
    key = f"spotify_token:{user_id}"
    _token_cache.set(key, access_token, ttl=expires_in)


def get_cached_spotify_token(user_id: str) -> Optional[str]:
    """Get a cached Spotify access token for a user."""
    key = f"spotify_token:{user_id}"
    return _token_cache.get(key)


def invalidate_spotify_token(user_id: str) -> None:
    """Invalidate cached Spotify token for a user (on disconnect/refresh)."""
    _token_cache.clear_user(str(user_id))


# ============================================================================
# User Cache - Avoid DB lookups for authenticated requests
# ============================================================================

class UserCache:
    """
    Ultra-fast in-memory cache for User objects.
    Caches essential user data to avoid DB queries on every request.
    """
    
    def __init__(self, default_ttl: int = 300):  # 5 minutes
        self._cache: Dict[str, CacheEntry] = {}
        self._lock = Lock()
        self._default_ttl = default_ttl
    
    def get(self, user_id: str) -> Optional[Dict]:
        """Get cached user data."""
        with self._lock:
            entry = self._cache.get(user_id)
            if entry is None:
                return None
            if time.time() > entry.expires_at:
                del self._cache[user_id]
                return None
            return entry.value
    
    def set(self, user_id: str, user_data: Dict, ttl: Optional[int] = None) -> None:
        """Cache user data."""
        expires_at = time.time() + (ttl or self._default_ttl)
        with self._lock:
            self._cache[user_id] = CacheEntry(value=user_data, expires_at=expires_at)
    
    def delete(self, user_id: str) -> None:
        """Delete cached user."""
        with self._lock:
            self._cache.pop(user_id, None)
    
    def invalidate(self, user_id: str) -> None:
        """Invalidate user cache (call on token refresh, logout, etc)."""
        self.delete(user_id)


# Global user cache
_user_cache = UserCache()


def cache_user(user_id: str, user_data: Dict) -> None:
    """Cache user data for fast lookups."""
    _user_cache.set(user_id, user_data)


def get_cached_user(user_id: str) -> Optional[Dict]:
    """Get cached user data."""
    return _user_cache.get(user_id)


def invalidate_user_cache(user_id: str) -> None:
    """Invalidate user cache."""
    _user_cache.invalidate(user_id)
    invalidate_spotify_token(user_id)
