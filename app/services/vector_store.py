"""
Pinecone vector store service for music embeddings.
Handles vector storage, retrieval, and similarity search operations.
"""
import asyncio
from typing import Any, Dict, List, Optional

from pinecone import Pinecone, ServerlessSpec

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class PineconeService:
    """Service for interacting with Pinecone vector database."""
    
    # Embedding dimension for nomic-embed-text-v1.5
    EMBEDDING_DIM = 768
    
    def __init__(self):
        """Initialize the Pinecone client."""
        self._client: Optional[Pinecone] = None
        self._index = None
        self._initialized = False
    
    async def initialize(self) -> None:
        """
        Initialize connection to Pinecone and ensure index exists.
        Creates the index if it doesn't exist.
        """
        if self._initialized:
            return
        
        try:
            # Run blocking Pinecone operations in executor
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._setup_pinecone)
            self._initialized = True
            logger.info(
                "Pinecone initialized successfully",
                index_name=settings.pinecone_index_name,
            )
        except Exception as e:
            logger.error("Failed to initialize Pinecone", error=str(e))
            raise
    
    def _setup_pinecone(self) -> None:
        """Synchronous setup for Pinecone client and index."""
        self._client = Pinecone(api_key=settings.pinecone_api_key)
        
        # Check if index exists, create if not
        existing_indexes = [idx.name for idx in self._client.list_indexes()]
        
        if settings.pinecone_index_name not in existing_indexes:
            logger.info(
                "Creating Pinecone index",
                index_name=settings.pinecone_index_name,
                dimension=self.EMBEDDING_DIM,
            )
            self._client.create_index(
                name=settings.pinecone_index_name,
                dimension=self.EMBEDDING_DIM,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region=settings.pinecone_environment,
                ),
            )
        
        self._index = self._client.Index(settings.pinecone_index_name)
    
    async def upsert_vectors(
        self,
        vectors: List[Dict[str, Any]],
        namespace: str = "",
    ) -> int:
        """
        Upsert vectors with metadata to Pinecone.
        
        Args:
            vectors: List of dicts with 'id', 'values', and 'metadata' keys
            namespace: Optional namespace for organizing vectors
            
        Returns:
            Number of vectors upserted
        """
        if not self._initialized:
            await self.initialize()
        
        if not vectors:
            return 0
        
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: self._index.upsert(vectors=vectors, namespace=namespace),
            )
            upserted_count = result.get("upserted_count", len(vectors))
            logger.debug(
                "Vectors upserted to Pinecone",
                count=upserted_count,
                namespace=namespace,
            )
            return upserted_count
        except Exception as e:
            logger.error("Failed to upsert vectors", error=str(e))
            raise
    
    async def upsert_batch(
        self,
        embeddings: List[List[float]],
        track_ids: List[str],
        metadata_list: List[Dict[str, Any]],
        namespace: str = "",
        batch_size: int = 100,
    ) -> int:
        """
        Upsert embeddings with metadata in batches.
        
        Args:
            embeddings: List of embedding vectors
            track_ids: List of track IDs (used as vector IDs)
            metadata_list: List of metadata dicts for each vector
            namespace: Optional namespace
            batch_size: Number of vectors per batch
            
        Returns:
            Total number of vectors upserted
        """
        if len(embeddings) != len(track_ids) or len(embeddings) != len(metadata_list):
            raise ValueError("Embeddings, track_ids, and metadata_list must have same length")
        
        total_upserted = 0
        
        for i in range(0, len(embeddings), batch_size):
            batch_vectors = []
            for j in range(i, min(i + batch_size, len(embeddings))):
                batch_vectors.append({
                    "id": track_ids[j],
                    "values": embeddings[j],
                    "metadata": metadata_list[j],
                })
            
            upserted = await self.upsert_vectors(batch_vectors, namespace)
            total_upserted += upserted
        
        return total_upserted
    
    async def query_similar(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        namespace: str = "",
        filter_dict: Optional[Dict[str, Any]] = None,
        include_metadata: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Query for similar vectors given an embedding.
        
        Args:
            query_embedding: The query vector
            top_k: Number of results to return
            namespace: Optional namespace to search in
            filter_dict: Optional metadata filters
            include_metadata: Whether to include metadata in results
            
        Returns:
            List of matches with id, score, and optionally metadata
        """
        if not self._initialized:
            await self.initialize()
        
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: self._index.query(
                    vector=query_embedding,
                    top_k=top_k,
                    namespace=namespace,
                    filter=filter_dict,
                    include_metadata=include_metadata,
                ),
            )
            
            matches = []
            for match in result.get("matches", []):
                match_data = {
                    "id": match.get("id"),
                    "score": match.get("score"),
                }
                if include_metadata and match.get("metadata"):
                    match_data["metadata"] = match.get("metadata")
                matches.append(match_data)
            
            logger.debug(
                "Pinecone query completed",
                top_k=top_k,
                results_count=len(matches),
            )
            return matches
        except Exception as e:
            logger.error("Failed to query Pinecone", error=str(e))
            raise
    
    async def delete_vectors(
        self,
        track_ids: List[str],
        namespace: str = "",
    ) -> None:
        """
        Delete vectors by their track IDs.
        
        Args:
            track_ids: List of track IDs to delete
            namespace: Optional namespace
        """
        if not self._initialized:
            await self.initialize()
        
        if not track_ids:
            return
        
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self._index.delete(ids=track_ids, namespace=namespace),
            )
            logger.info(
                "Vectors deleted from Pinecone",
                count=len(track_ids),
                namespace=namespace,
            )
        except Exception as e:
            logger.error("Failed to delete vectors", error=str(e))
            raise
    
    async def get_index_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the Pinecone index.
        
        Returns:
            Dict with index statistics
        """
        if not self._initialized:
            await self.initialize()
        
        try:
            loop = asyncio.get_event_loop()
            stats = await loop.run_in_executor(
                None,
                lambda: self._index.describe_index_stats(),
            )
            return {
                "total_vector_count": stats.get("total_vector_count", 0),
                "dimension": stats.get("dimension", self.EMBEDDING_DIM),
                "namespaces": stats.get("namespaces", {}),
            }
        except Exception as e:
            logger.error("Failed to get index stats", error=str(e))
            raise
    
    async def close(self) -> None:
        """Close the Pinecone connection."""
        self._client = None
        self._index = None
        self._initialized = False
        logger.info("Pinecone connection closed")


# Singleton instance
_pinecone_service: Optional[PineconeService] = None


def get_pinecone_service() -> PineconeService:
    """Get or create the Pinecone service singleton."""
    global _pinecone_service
    if _pinecone_service is None:
        _pinecone_service = PineconeService()
    return _pinecone_service
