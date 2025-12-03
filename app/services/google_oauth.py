"""
Google OAuth service for authentication with Google accounts.
Handles authorization code exchange and user info retrieval.
"""
from typing import Any, Dict, Optional

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.models.user import User
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class GoogleOAuthService:
    """Service for Google OAuth authentication operations."""
    
    # Google OAuth endpoints
    TOKEN_URL = "https://oauth2.googleapis.com/token"
    USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"
    
    def __init__(self):
        self.client_id = settings.google_client_id
        self.client_secret = settings.google_client_secret
    
    async def exchange_code_for_tokens(
        self,
        code: str,
        redirect_uri: str,
    ) -> Dict[str, Any]:
        """
        Exchange authorization code for access and refresh tokens.
        
        Args:
            code: Authorization code from Google OAuth flow
            redirect_uri: The redirect URI used in the OAuth flow
            
        Returns:
            Dict containing access_token, refresh_token, expires_in, etc.
            
        Raises:
            ValueError: If token exchange fails
        """
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    self.TOKEN_URL,
                    data={
                        "code": code,
                        "client_id": self.client_id,
                        "client_secret": self.client_secret,
                        "redirect_uri": redirect_uri,
                        "grant_type": "authorization_code",
                    },
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                
                if response.status_code != 200:
                    error_data = response.json()
                    error_msg = error_data.get("error_description", error_data.get("error", "Unknown error"))
                    logger.error(
                        "Google token exchange failed",
                        status_code=response.status_code,
                        error=error_msg,
                    )
                    raise ValueError(f"Failed to exchange code: {error_msg}")
                
                tokens = response.json()
                logger.info("Successfully exchanged Google authorization code")
                return tokens
                
            except httpx.RequestError as e:
                logger.error("HTTP request to Google failed", error=str(e))
                raise ValueError(f"Failed to connect to Google: {str(e)}")
    
    async def get_user_info(self, access_token: str) -> Dict[str, Any]:
        """
        Fetch user info from Google using access token.
        
        Args:
            access_token: Google OAuth access token
            
        Returns:
            Dict containing user info (id, email, name, picture, etc.)
            
        Raises:
            ValueError: If user info retrieval fails
        """
        async with httpx.AsyncClient() as client:
            try:
                response = await client.get(
                    self.USERINFO_URL,
                    headers={"Authorization": f"Bearer {access_token}"},
                )
                
                if response.status_code != 200:
                    logger.error(
                        "Failed to get Google user info",
                        status_code=response.status_code,
                    )
                    raise ValueError("Failed to retrieve user info from Google")
                
                user_info = response.json()
                logger.info(
                    "Retrieved Google user info",
                    google_id=user_info.get("id"),
                    email=user_info.get("email"),
                )
                return user_info
                
            except httpx.RequestError as e:
                logger.error("HTTP request to Google failed", error=str(e))
                raise ValueError(f"Failed to connect to Google: {str(e)}")
    
    async def authenticate_with_code(
        self,
        db: AsyncSession,
        code: str,
        redirect_uri: str,
    ) -> User:
        """
        Authenticate user with Google authorization code.
        Creates a new user or returns existing user linked to Google account.
        
        Args:
            db: Database session
            code: Authorization code from Google OAuth flow
            redirect_uri: The redirect URI used in the OAuth flow
            
        Returns:
            User object (existing or newly created)
            
        Raises:
            ValueError: If authentication fails
        """
        # Exchange code for tokens
        tokens = await self.exchange_code_for_tokens(code, redirect_uri)
        access_token = tokens.get("access_token")
        
        if not access_token:
            raise ValueError("No access token received from Google")
        
        # Get user info
        user_info = await self.get_user_info(access_token)
        
        google_id = user_info.get("id")
        email = user_info.get("email")
        name = user_info.get("name", "")
        
        if not google_id or not email:
            raise ValueError("Invalid user info from Google")
        
        # Check if user already exists by google_id
        result = await db.execute(
            select(User).where(User.google_id == google_id)
        )
        user = result.scalar_one_or_none()
        
        if user:
            logger.info("Existing user authenticated via Google", user_id=str(user.id))
            return user
        
        # Check if user exists by email (link accounts)
        result = await db.execute(
            select(User).where(User.email == email)
        )
        user = result.scalar_one_or_none()
        
        if user:
            # Link Google account to existing user
            user.google_id = google_id
            await db.flush()
            await db.refresh(user)
            logger.info(
                "Linked Google account to existing user",
                user_id=str(user.id),
                google_id=google_id,
            )
            return user
        
        # Create new user
        # Generate a unique username from email or name
        username = self._generate_username(email, name)
        
        # Ensure username is unique
        username = await self._ensure_unique_username(db, username)
        
        user = User(
            email=email,
            username=username,
            google_id=google_id,
            password_hash=None,  # OAuth users don't have a password
        )
        
        db.add(user)
        await db.flush()
        await db.refresh(user)
        
        logger.info(
            "Created new user via Google OAuth",
            user_id=str(user.id),
            email=email,
        )
        
        return user
    
    def _generate_username(self, email: str, name: str) -> str:
        """Generate a username from email or name."""
        if name:
            # Use name, remove spaces and special characters
            username = "".join(c for c in name if c.isalnum())
            if len(username) >= 3:
                return username[:50]  # Limit length
        
        # Fall back to email prefix
        email_prefix = email.split("@")[0]
        username = "".join(c for c in email_prefix if c.isalnum())
        
        if len(username) < 3:
            username = f"user{username}"
        
        return username[:50]
    
    async def _ensure_unique_username(
        self,
        db: AsyncSession,
        base_username: str,
    ) -> str:
        """Ensure username is unique by appending numbers if needed."""
        username = base_username
        counter = 1
        
        while True:
            result = await db.execute(
                select(User).where(User.username == username)
            )
            if result.scalar_one_or_none() is None:
                return username
            
            username = f"{base_username}{counter}"
            counter += 1
            
            if counter > 1000:
                # Safety limit
                import uuid as uuid_lib
                return f"{base_username}_{uuid_lib.uuid4().hex[:8]}"


# Singleton instance
_google_oauth_service: Optional[GoogleOAuthService] = None


def get_google_oauth_service() -> GoogleOAuthService:
    """
    Get the Google OAuth service singleton.
    
    Returns:
        GoogleOAuthService instance
    """
    global _google_oauth_service
    if _google_oauth_service is None:
        _google_oauth_service = GoogleOAuthService()
    return _google_oauth_service
