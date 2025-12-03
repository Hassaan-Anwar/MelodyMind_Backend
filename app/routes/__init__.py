# Routes
from app.routes.health import router as health_router
from app.routes.search import router as search_router
from app.routes.auth import router as auth_router
from app.routes.chat import router as chat_router
from app.routes.voice import router as voice_router
from app.routes.spotify import router as spotify_router

__all__ = [
    "health_router",
    "search_router",
    "auth_router",
    "chat_router",
    "voice_router",
    "spotify_router",
]
