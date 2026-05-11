"""
MelodyMind Backend Application Entry Point.

FastAPI application with async support, CORS configuration,
and structured logging.
"""
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.database import close_db, init_db
from app.utils.logger import get_logger, set_correlation_id, setup_logging

# Import routers
from app.routes.health import router as health_router
from app.routes.search import router as search_router
from app.routes.auth import router as auth_router
from app.routes.chat import router as chat_router
from app.routes.voice import router as voice_router
from app.routes.spotify import router as spotify_router
from app.routes.stem_separation import router as stem_router

# Initialize logging
setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan manager.
    Handles startup and shutdown events.
    """
    settings = get_settings()
    
    # Startup
    logger.info(
        "Starting application",
        app_name=settings.app_name,
        environment=settings.app_env,
    )
    
    # Initialize database tables (use migrations in production)
    if settings.is_development:
        try:
            await init_db()
            logger.info("Database tables initialized")
        except Exception as e:
            logger.warning(
                "Database initialization failed in development; continuing startup",
                error=str(e),
            )
            logger.warning(
                "DB-backed routes may fail until DATABASE_URL is fixed"
            )
    
    yield
    
    # Shutdown
    logger.info("Shutting down application")
    await close_db()
    logger.info("Database connections closed")


def create_app() -> FastAPI:
    """
    Application factory.
    Creates and configures the FastAPI application.
    """
    settings = get_settings()
    
    app = FastAPI(
        title=settings.app_name,
        description="AI-powered music recommendation backend with emotional understanding",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs" if settings.is_development else None,
        redoc_url="/redoc" if settings.is_development else None,
    )
    
    # Configure CORS for React Native frontend
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Correlation-ID"],
    )
    
    # Correlation ID middleware
    @app.middleware("http")
    async def correlation_id_middleware(request: Request, call_next) -> Response:
        """Add correlation ID to each request for tracing."""
        # Get correlation ID from header or generate new one
        correlation_id = request.headers.get("X-Correlation-ID", str(uuid.uuid4()))
        set_correlation_id(correlation_id)
        
        # Process request
        response = await call_next(request)
        
        # Add correlation ID to response header
        response.headers["X-Correlation-ID"] = correlation_id
        
        return response
    
    # Request logging middleware
    @app.middleware("http")
    async def logging_middleware(request: Request, call_next) -> Response:
        """Log incoming requests and responses."""
        logger.info(
            "Request received",
            method=request.method,
            path=request.url.path,
            client_ip=request.client.host if request.client else None,
        )
        
        response = await call_next(request)
        
        logger.info(
            "Response sent",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
        )
        
        return response
    
    # Register routers
    app.include_router(health_router, prefix="/api")
    app.include_router(search_router, prefix="/api")
    app.include_router(auth_router, prefix="/api")
    app.include_router(chat_router)  # Already has /api/chats prefix
    app.include_router(voice_router)  # Already has /api/voice prefix
    app.include_router(spotify_router)  # Already has /api/spotify prefix
    app.include_router(stem_router)  # Already has /api/stems prefix
    
    # Root endpoint
    @app.get("/")
    async def root():
        """Root endpoint with API information."""
        return {
            "service": settings.app_name,
            "version": "1.0.0",
            "docs": "/docs" if settings.is_development else None,
        }
    
    return app


# Create application instance
app = create_app()
