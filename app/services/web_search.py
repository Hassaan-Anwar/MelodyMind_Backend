"""
Web search service using Tavily API for real-time information retrieval.

Provides music-related web search capabilities to enrich agent responses
with current information about artists, songs, and music trends.
"""
import asyncio
from typing import Any, Dict, List, Optional

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class WebSearchService:
    """
    Service for performing web searches using Tavily API.
    
    Specialized for music-related queries to provide context
    about artists, songs, albums, and music news.
    """
    
    def __init__(self):
        """Initialize the web search service."""
        self._client = None
        self._api_key = settings.tavily_api_key
        
        if self._api_key:
            try:
                from tavily import TavilyClient
                self._client = TavilyClient(api_key=self._api_key)
                logger.info("Tavily web search client initialized")
            except ImportError:
                logger.warning("Tavily package not installed. Install with: pip install tavily-python")
            except Exception as e:
                logger.error("Failed to initialize Tavily client", error=str(e))
        else:
            logger.warning("TAVILY_API_KEY not configured, web search disabled")
    
    @property
    def is_available(self) -> bool:
        """Check if web search is available."""
        return self._client is not None
    
    async def search(
        self,
        query: str,
        max_results: int = 5,
        search_depth: str = "basic",
        include_domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Perform a web search.
        
        Args:
            query: Search query string
            max_results: Maximum number of results to return
            search_depth: 'basic' or 'advanced' search depth
            include_domains: List of domains to include
            exclude_domains: List of domains to exclude
            
        Returns:
            List of search result dictionaries with 'title', 'url', 'content'
        """
        if not self._client:
            logger.warning("Web search not available")
            return []
        
        try:
            # Run synchronous Tavily client in thread pool
            response = await asyncio.to_thread(
                self._client.search,
                query=query,
                max_results=max_results,
                search_depth=search_depth,
                include_domains=include_domains or [],
                exclude_domains=exclude_domains or [],
            )
            
            results = response.get("results", [])
            logger.debug(f"Web search returned {len(results)} results", query=query)
            
            return [
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "content": r.get("content", ""),
                    "score": r.get("score", 0.0),
                }
                for r in results
            ]
            
        except Exception as e:
            logger.error("Web search failed", error=str(e), query=query)
            return []
    
    async def search_music_info(
        self,
        query: str,
        max_results: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Search for music-related information.
        
        Optimized for queries about artists, songs, albums, and music news.
        
        Args:
            query: Music-related search query
            max_results: Maximum results to return
            
        Returns:
            List of search results
        """
        # Add music context to query for better results
        music_query = f"music {query}"
        
        # Prefer music-focused domains
        music_domains = [
            "allmusic.com",
            "pitchfork.com",
            "rollingstone.com",
            "genius.com",
            "billboard.com",
            "nme.com",
            "stereogum.com",
            "consequenceofsound.net",
        ]
        
        return await self.search(
            query=music_query,
            max_results=max_results,
            search_depth="basic",
            include_domains=music_domains,
        )
    
    async def search_artist_info(self, artist_name: str) -> Dict[str, Any]:
        """
        Search for information about a specific artist.
        
        Args:
            artist_name: Name of the artist
            
        Returns:
            Dictionary with artist information
        """
        results = await self.search(
            query=f"{artist_name} musician artist biography discography",
            max_results=3,
        )
        
        if results:
            return {
                "artist": artist_name,
                "sources": results,
                "summary": results[0].get("content", "") if results else "",
            }
        
        return {"artist": artist_name, "sources": [], "summary": ""}
    
    async def search_song_info(
        self,
        song_title: str,
        artist_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Search for information about a specific song.
        
        Args:
            song_title: Title of the song
            artist_name: Optional artist name for more specific results
            
        Returns:
            Dictionary with song information
        """
        query = f"{song_title}"
        if artist_name:
            query = f"{song_title} by {artist_name}"
        
        query += " song meaning lyrics review"
        
        results = await self.search(
            query=query,
            max_results=3,
        )
        
        return {
            "song": song_title,
            "artist": artist_name,
            "sources": results,
            "summary": results[0].get("content", "") if results else "",
        }
    
    async def search_music_news(
        self,
        topic: Optional[str] = None,
        max_results: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Search for current music news.
        
        Args:
            topic: Optional specific topic (artist, genre, etc.)
            max_results: Maximum results to return
            
        Returns:
            List of news articles
        """
        query = "latest music news"
        if topic:
            query = f"{topic} music news latest"
        
        news_domains = [
            "billboard.com",
            "rollingstone.com",
            "pitchfork.com",
            "nme.com",
            "consequence.net",
        ]
        
        return await self.search(
            query=query,
            max_results=max_results,
            include_domains=news_domains,
        )
    
    def format_results_for_context(
        self,
        results: List[Dict[str, Any]],
        max_length: int = 1000,
    ) -> str:
        """
        Format search results as context for the LLM.
        
        Args:
            results: List of search results
            max_length: Maximum total length of formatted context
            
        Returns:
            Formatted string for LLM context
        """
        if not results:
            return ""
        
        context_parts = []
        current_length = 0
        
        for result in results:
            title = result.get("title", "")
            content = result.get("content", "")
            
            part = f"**{title}**\n{content}\n"
            
            if current_length + len(part) > max_length:
                # Truncate content if needed
                remaining = max_length - current_length - len(f"**{title}**\n\n")
                if remaining > 50:
                    part = f"**{title}**\n{content[:remaining]}...\n"
                    context_parts.append(part)
                break
            
            context_parts.append(part)
            current_length += len(part)
        
        return "\n".join(context_parts)


# Singleton instance
_web_search_service: Optional[WebSearchService] = None


def get_web_search_service() -> WebSearchService:
    """
    Get the web search service singleton.
    
    Returns:
        WebSearchService instance
    """
    global _web_search_service
    if _web_search_service is None:
        _web_search_service = WebSearchService()
    return _web_search_service
