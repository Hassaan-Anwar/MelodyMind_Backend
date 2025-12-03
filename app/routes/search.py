"""
Search endpoints for music discovery.
Provides text-based semantic search for songs.
"""
from fastapi import APIRouter, HTTPException, status

from app.schemas.search import SearchRequest, SearchResponse, SongResultResponse
from app.services.music_search import get_music_search_service
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/search", tags=["Search"])


@router.post("", response_model=SearchResponse)
async def search_music(request: SearchRequest) -> SearchResponse:
    """
    Search for music using natural language queries.
    
    This endpoint uses semantic search to find songs that match
    the meaning and intent of your query, not just keywords.
    
    Examples:
    - "upbeat dance songs for a party"
    - "sad acoustic songs about heartbreak"
    - "chill lo-fi beats for studying"
    - "energetic rock songs from the 90s"
    """
    try:
        search_service = get_music_search_service()
        
        # Perform the search
        results = await search_service.search_by_text(
            query=request.query,
            top_k=request.limit,
        )
        
        # Convert to response schema
        song_results = [
            SongResultResponse(
                track_id=result.track_id,
                title=result.title,
                artist=result.artist,
                spotify_id=result.spotify_id,
                album=result.album,
                score=result.score,
            )
            for result in results
        ]
        
        return SearchResponse(
            query=request.query,
            results=song_results,
            total=len(song_results),
        )
    except Exception as e:
        logger.error(
            "Search endpoint error",
            query=request.query,
            error=str(e),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while searching. Please try again.",
        )


@router.get("/health")
async def search_health():
    """
    Check the health of the search service.
    Verifies connectivity to embedding and vector store services.
    """
    try:
        search_service = get_music_search_service()
        await search_service.initialize()
        
        # Get vector store stats
        stats = await search_service.vector_store.get_index_stats()
        
        return {
            "status": "healthy",
            "vector_count": stats.get("total_vector_count", 0),
            "dimension": stats.get("dimension", 768),
        }
    except Exception as e:
        logger.error("Search health check failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Search service unavailable: {str(e)}",
        )
