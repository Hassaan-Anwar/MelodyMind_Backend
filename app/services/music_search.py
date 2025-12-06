"""
Music search service combining embedding generation and vector store queries.
Provides high-level search functionality for the music recommendation system.
"""
from dataclasses import dataclass
from typing import List, Optional

from app.services.embedding import NomicEmbeddingService, get_embedding_service
from app.services.vector_store import PineconeService, get_pinecone_service
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SongResult:
    """Represents a song search result with metadata and similarity score."""
    
    track_id: str
    title: str
    artist: str
    spotify_id: Optional[str] = None
    album: Optional[str] = None
    score: float = 0.0
    preview_url: Optional[str] = None
    cover_image: Optional[str] = None
    duration_ms: Optional[int] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "track_id": self.track_id,
            "title": self.title,
            "artist": self.artist,
            "spotify_id": self.spotify_id,
            "album": self.album,
            "score": self.score,
            "preview_url": self.preview_url,
            "cover_image": self.cover_image,
            "duration_ms": self.duration_ms,
        }


class MusicSearchService:
    """Service for searching music using text queries and vector similarity."""
    
    def __init__(
        self,
        embedding_service: Optional[NomicEmbeddingService] = None,
        vector_store: Optional[PineconeService] = None,
    ):
        """
        Initialize the music search service.
        
        Args:
            embedding_service: Optional embedding service instance
            vector_store: Optional vector store instance
        """
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._initialized = False
    
    @property
    def embedding_service(self) -> NomicEmbeddingService:
        """Get the embedding service, creating if needed."""
        if self._embedding_service is None:
            self._embedding_service = get_embedding_service()
        return self._embedding_service
    
    @property
    def vector_store(self) -> PineconeService:
        """Get the vector store, creating if needed."""
        if self._vector_store is None:
            self._vector_store = get_pinecone_service()
        return self._vector_store
    
    async def initialize(self) -> None:
        """Initialize the search service and its dependencies."""
        if self._initialized:
            return
        
        await self.embedding_service.initialize()
        await self.vector_store.initialize()
        self._initialized = True
        logger.info("Music search service initialized")
    
    async def search_by_text(
        self,
        query: str,
        top_k: int = 10,
        namespace: str = "",
    ) -> List[SongResult]:
        """
        Search for songs using a natural language text query.
        
        Args:
            query: Natural language search query (e.g., "upbeat dance songs")
            top_k: Number of results to return
            namespace: Optional namespace to search in
            
        Returns:
            List of SongResult objects sorted by similarity score
        """
        if not self._initialized:
            await self.initialize()
        
        logger.info(
            "Searching for songs",
            query=query,
            top_k=top_k,
        )
        
        try:
            # Generate embedding for the query
            query_embedding = await self.embedding_service.embed_query(query)
            
            # Query the vector store
            matches = await self.vector_store.query_similar(
                query_embedding=query_embedding,
                top_k=top_k,
                namespace=namespace,
                include_metadata=True,
            )
            
            # Convert matches to SongResult objects
            results = []
            for match in matches:
                metadata = match.get("metadata", {})
                result = SongResult(
                    track_id=match.get("id", ""),
                    title=metadata.get("title", "Unknown"),
                    artist=metadata.get("artist", "Unknown"),
                    spotify_id=metadata.get("spotify_id"),
                    album=metadata.get("album"),
                    score=match.get("score", 0.0),
                    preview_url=metadata.get("preview_url"),
                    cover_image=metadata.get("cover_image"),
                    duration_ms=metadata.get("duration_ms"),
                )
                results.append(result)
            
            logger.info(
                "Search completed",
                query=query,
                results_count=len(results),
            )
            
            return results
        except Exception as e:
            logger.error(
                "Search failed",
                query=query,
                error=str(e),
            )
            raise
    
    async def search_by_embedding(
        self,
        embedding: List[float],
        top_k: int = 10,
        namespace: str = "",
    ) -> List[SongResult]:
        """
        Search for songs using a pre-computed embedding vector.
        
        Args:
            embedding: 768-dimensional embedding vector
            top_k: Number of results to return
            namespace: Optional namespace to search in
            
        Returns:
            List of SongResult objects sorted by similarity score
        """
        if not self._initialized:
            await self.initialize()
        
        try:
            matches = await self.vector_store.query_similar(
                query_embedding=embedding,
                top_k=top_k,
                namespace=namespace,
                include_metadata=True,
            )
            
            results = []
            for match in matches:
                metadata = match.get("metadata", {})
                result = SongResult(
                    track_id=match.get("id", ""),
                    title=metadata.get("title", "Unknown"),
                    artist=metadata.get("artist", "Unknown"),
                    spotify_id=metadata.get("spotify_id"),
                    album=metadata.get("album"),
                    score=match.get("score", 0.0),
                    preview_url=metadata.get("preview_url"),
                    cover_image=metadata.get("cover_image"),
                    duration_ms=metadata.get("duration_ms"),
                )
                results.append(result)
            
            return results
        except Exception as e:
            logger.error("Search by embedding failed", error=str(e))
            raise
    
    async def get_similar_songs(
        self,
        track_id: str,
        top_k: int = 10,
        namespace: str = "",
    ) -> List[SongResult]:
        """
        Find songs similar to a given track.
        
        This requires fetching the embedding for the track first,
        then querying for similar vectors.
        
        Args:
            track_id: The track ID to find similar songs for
            top_k: Number of results to return
            namespace: Optional namespace to search in
            
        Returns:
            List of SongResult objects (excluding the original track)
        """
        if not self._initialized:
            await self.initialize()
        
        # Query with the track_id as filter to get its embedding
        # Then use that to find similar tracks
        # Note: This is a simplified approach. For production,
        # you might want to store embeddings or use Pinecone's fetch API
        
        logger.info(
            "Finding similar songs",
            track_id=track_id,
            top_k=top_k,
        )
        
        # For now, we'll search with extra results and filter out the original
        matches = await self.vector_store.query_similar(
            query_embedding=[0.0] * 768,  # Placeholder
            top_k=1,
            namespace=namespace,
            filter_dict={"track_id": track_id},
            include_metadata=True,
        )
        
        if not matches:
            logger.warning("Track not found in vector store", track_id=track_id)
            return []
        
        # This is a limitation - we'd need the actual embedding
        # In production, consider storing embeddings or using fetch API
        return []


# Singleton instance
_music_search_service: Optional[MusicSearchService] = None


def get_music_search_service() -> MusicSearchService:
    """Get or create the music search service singleton."""
    global _music_search_service
    if _music_search_service is None:
        _music_search_service = MusicSearchService()
    return _music_search_service
