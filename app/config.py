"""
Application configuration using pydantic-settings.
All configuration values are loaded from environment variables.
"""
from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
    
    # Application
    app_name: str = "MelodyMind"
    app_env: str = "development"
    debug: bool = False
    
    # Database - Supabase PostgreSQL
    database_url: str  # Async with pooler for runtime
    direct_url: str = ""  # Sync without pooler for migrations
    
    # Security
    secret_key: str
    access_token_expire_minutes: int = 15
    refresh_token_expire_days: int = 7
    
    # Google OAuth (optional - not currently used)
    google_client_id: str = ""
    google_client_secret: str = ""
    
    # Pinecone
    pinecone_api_key: str
    pinecone_index_name: str = "melodymind-embeddings"
    pinecone_environment: str = "us-east-1"
    
    # LLM Providers
    gemini_api_key: str
    groq_api_key: str
    deepgram_api_key: str = ""
    
    # Spotify
    spotify_client_id: str
    spotify_client_secret: str
    
    # Cloudinary Image Storage (optional - for image features)
    cloudinary_cloud_name: str = ""
    cloudinary_api_key: str = ""
    cloudinary_api_secret: str = ""
    cloudinary_secure: bool = True
    
    # Image Processing
    max_image_size_mb: int = 10
    allowed_image_types: str = "image/jpeg,image/png,image/webp"
    
    # Spotify Redirect (will be ngrok URL when running locally)
    spotify_redirect_uri: str = "http://localhost:8000/api/spotify/auth/callback"
    
    # Nomic
    nomic_api_key: str
    
    # Encryption
    encryption_key: str
    
    # CORS
    cors_origins: str = "http://localhost:8081,http://localhost:19006"
    
    # Web Search (optional)
    tavily_api_key: str = ""

    # Stem Separation
    stem_output_dir: str = "temp/stems"
    demucs_model_name: str = "htdemucs_ft"
    stem_job_timeout_hours: int = 1
    
    @property
    def cors_origins_list(self) -> List[str]:
        """Parse CORS origins from comma-separated string."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]
    
    @property
    def is_development(self) -> bool:
        """Check if running in development mode."""
        return self.app_env.lower() == "development"
    
    @property
    def is_production(self) -> bool:
        """Check if running in production mode."""
        return self.app_env.lower() == "production"


@lru_cache
def get_settings() -> Settings:
    """
    Get cached settings instance.
    Uses lru_cache to avoid reading .env file on every request.
    """
    return Settings()
