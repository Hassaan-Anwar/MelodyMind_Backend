"""
Nomic embedding service for generating text embeddings.
Uses nomic-embed-text-v1.5 model for 768-dimensional embeddings.
"""
import asyncio
from typing import List, Optional

import numpy as np
from nomic import embed

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class NomicEmbeddingService:
    """Service for generating text embeddings using Nomic API."""
    
    # Model configuration
    MODEL_NAME = "nomic-embed-text-v1.5"
    EMBEDDING_DIM = 768
    
    # Task type for search queries (as per Nomic documentation)
    TASK_TYPE_SEARCH_QUERY = "search_query"
    TASK_TYPE_SEARCH_DOCUMENT = "search_document"
    
    def __init__(self):
        """Initialize the Nomic embedding service."""
        self._initialized = False
    
    async def initialize(self) -> None:
        """Initialize the Nomic client with API key."""
        if self._initialized:
            return
        
        try:
            # Set API key via environment (Nomic reads NOMIC_API_KEY)
            import os
            import nomic
            os.environ["NOMIC_API_KEY"] = settings.nomic_api_key
            # Programmatically login with the API key
            nomic.login(settings.nomic_api_key)
            self._initialized = True
            logger.info("Nomic embedding service initialized")
        except Exception as e:
            logger.error("Failed to initialize Nomic service", error=str(e))
            raise
    
    def _l2_normalize(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Apply L2 normalization to embeddings.
        This matches the training procedure for the existing embeddings.
        
        Args:
            embeddings: Array of embeddings to normalize
            
        Returns:
            L2-normalized embeddings
        """
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.where(norms == 0, 1, norms)
        return embeddings / norms
    
    async def embed_text(
        self,
        text: str,
        task_type: str = TASK_TYPE_SEARCH_QUERY,
        normalize: bool = True,
    ) -> List[float]:
        """
        Generate embedding for a single text string.
        
        Args:
            text: Text to embed
            task_type: Type of task ('search_query' or 'search_document')
            normalize: Whether to apply L2 normalization
            
        Returns:
            768-dimensional embedding vector
        """
        if not self._initialized:
            await self.initialize()
        
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: embed.text(
                    texts=[text],
                    model=self.MODEL_NAME,
                    task_type=task_type,
                ),
            )
            
            embedding = np.array(result["embeddings"][0])
            
            if normalize:
                embedding = self._l2_normalize(embedding.reshape(1, -1))[0]
            
            logger.debug(
                "Generated text embedding",
                text_length=len(text),
                embedding_dim=len(embedding),
            )
            
            return embedding.tolist()
        except Exception as e:
            logger.error("Failed to generate embedding", error=str(e))
            raise
    
    async def embed_texts(
        self,
        texts: List[str],
        task_type: str = TASK_TYPE_SEARCH_QUERY,
        normalize: bool = True,
        batch_size: int = 96,
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts with batching.
        
        Args:
            texts: List of texts to embed
            task_type: Type of task ('search_query' or 'search_document')
            normalize: Whether to apply L2 normalization
            batch_size: Number of texts per batch (Nomic limit is ~96)
            
        Returns:
            List of 768-dimensional embedding vectors
        """
        if not self._initialized:
            await self.initialize()
        
        if not texts:
            return []
        
        all_embeddings = []
        
        try:
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda bt=batch_texts: embed.text(
                        texts=bt,
                        model=self.MODEL_NAME,
                        task_type=task_type,
                    ),
                )
                
                batch_embeddings = np.array(result["embeddings"])
                
                if normalize:
                    batch_embeddings = self._l2_normalize(batch_embeddings)
                
                all_embeddings.extend(batch_embeddings.tolist())
                
                logger.debug(
                    "Processed embedding batch",
                    batch_start=i,
                    batch_size=len(batch_texts),
                    total_texts=len(texts),
                )
            
            logger.info(
                "Generated embeddings for texts",
                total_count=len(all_embeddings),
                embedding_dim=self.EMBEDDING_DIM,
            )
            
            return all_embeddings
        except Exception as e:
            logger.error("Failed to generate batch embeddings", error=str(e))
            raise
    
    async def embed_query(self, query: str, normalize: bool = True) -> List[float]:
        """
        Generate embedding for a search query.
        Uses the 'search_query' task type for optimal retrieval performance.
        
        Args:
            query: Search query text
            normalize: Whether to apply L2 normalization
            
        Returns:
            768-dimensional embedding vector
        """
        return await self.embed_text(
            text=query,
            task_type=self.TASK_TYPE_SEARCH_QUERY,
            normalize=normalize,
        )
    
    async def embed_documents(
        self,
        documents: List[str],
        normalize: bool = True,
        batch_size: int = 96,
    ) -> List[List[float]]:
        """
        Generate embeddings for documents to be indexed.
        Uses the 'search_document' task type.
        
        Args:
            documents: List of document texts
            normalize: Whether to apply L2 normalization
            batch_size: Number of documents per batch
            
        Returns:
            List of 768-dimensional embedding vectors
        """
        return await self.embed_texts(
            texts=documents,
            task_type=self.TASK_TYPE_SEARCH_DOCUMENT,
            normalize=normalize,
            batch_size=batch_size,
        )

    async def embed_image_analysis(
        self,
        analysis_result: "ImageAnalysisResult",  # Type hint with quotes for forward reference
        include_description: bool = True,
        include_objects: bool = True,
        include_music_query: bool = True,
        normalize: bool = True,
    ) -> List[float]:
        """
        Generate embedding for image analysis results.
        Combines visual analysis components into a searchable text representation.
        
        Args:
            analysis_result: ImageAnalysisResult containing mood, sentiment, etc.
            include_description: Whether to include the description
            include_objects: Whether to include detected objects
            include_music_query: Whether to include the generated music query
            normalize: Whether to apply L2 normalization
            
        Returns:
            768-dimensional embedding vector
        """
        # Build a comprehensive text representation
        text_components = []
        
        if include_description and analysis_result.description:
            text_components.append(f"Scene: {analysis_result.description}")
        
        if analysis_result.mood:
            text_components.append(f"Mood: {analysis_result.mood}")
            
        if analysis_result.sentiment and analysis_result.sentiment_score is not None:
            sentiment_text = f"{analysis_result.sentiment} (confidence: {analysis_result.sentiment_score:.2f})"
            text_components.append(f"Sentiment: {sentiment_text}")
        
        # Include energy and valence for music matching
        if analysis_result.energy is not None:
            text_components.append(f"Energy level: {analysis_result.energy:.2f}")
        if analysis_result.valence is not None:
            text_components.append(f"Emotional valence: {analysis_result.valence:.2f}")
            
        if include_objects and analysis_result.objects:
            objects_text = ", ".join(analysis_result.objects)
            text_components.append(f"Objects: {objects_text}")
            
        if analysis_result.colors:
            colors_text = ", ".join(analysis_result.colors)
            text_components.append(f"Colors: {colors_text}")
            
        if include_music_query and analysis_result.music_query:
            text_components.append(f"Music style: {analysis_result.music_query}")
        
        # Combine all components
        combined_text = ". ".join(text_components)
        
        logger.debug(
            "Generated image analysis text representation",
            mood=analysis_result.mood,
            sentiment=analysis_result.sentiment,
            text_length=len(combined_text),
        )
        
        # Generate embedding for the combined text
        return await self.embed_query(
            query=combined_text,
            normalize=normalize,
        )


# Singleton instance
_embedding_service: Optional[NomicEmbeddingService] = None


def get_embedding_service() -> NomicEmbeddingService:
    """Get or create the embedding service singleton."""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = NomicEmbeddingService()
    return _embedding_service
