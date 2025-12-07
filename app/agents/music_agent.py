"""
Music Recommendation Agent - Modular AI agent for music discovery and emotional support.

This agent combines:
- LLM for conversational understanding
- Web search for real-time context
- Vector search for music recommendations
- Prompt management for consistent persona
"""
import asyncio
import time
from typing import Any, AsyncGenerator, Dict, List, Optional
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.chat import Chat, Message, MessageRole
from app.models.playlist import Playlist, PlaylistSong
from app.prompts.base import get_prompt_manager
from app.schemas.agent import (
    AgentMessage,
    AgentResponse,
    AgentStreamChunk,
    GeneratedPlaylist,
    PlaylistSong as PlaylistSongSchema,
    WebSearchResult,
)
from app.services.llm import (
    LLMService,
    extract_playlist_from_response,
    get_llm_service,
    remove_playlist_from_response,
)
from app.services.music_search import MusicSearchService, get_music_search_service
from app.services.web_search import WebSearchService, get_web_search_service
from app.services.query_optimizer import QueryOptimizer, get_query_optimizer
from app.services.conversation_memory import ConversationMemoryManager, get_conversation_memory_manager
from app.utils.logger import get_logger

logger = get_logger(__name__)


class MusicRecommendationAgent:
    """
    AI Agent for music recommendations and emotional support.
    
    Combines multiple services to provide:
    - Natural conversation about music and emotions
    - Contextual music recommendations based on mood
    - Real-time information through web search
    - Persistent chat history
    """
    
    def __init__(
        self,
        llm_service: Optional[LLMService] = None,
        music_search_service: Optional[MusicSearchService] = None,
        web_search_service: Optional[WebSearchService] = None,
        query_optimizer: Optional[QueryOptimizer] = None,
        memory_manager: Optional[ConversationMemoryManager] = None,
    ):
        """
        Initialize the music recommendation agent.
        
        Args:
            llm_service: LLM service for text generation
            music_search_service: Service for music vector search
            web_search_service: Service for web search
            query_optimizer: Service for optimizing search queries
            memory_manager: Service for conversation memory
        """
        self.llm = llm_service or get_llm_service()
        self.music_search = music_search_service or get_music_search_service()
        self.web_search = web_search_service or get_web_search_service()
        self.query_optimizer = query_optimizer or get_query_optimizer()
        self.memory_manager = memory_manager or get_conversation_memory_manager()
        self.prompt_manager = get_prompt_manager()
        
        logger.info("MusicRecommendationAgent initialized")
    
    async def process_message(
        self,
        user_message: str,
        user_id: UUID,
        db: AsyncSession,
        chat_id: Optional[UUID] = None,
        mode: str = "text",
        include_web_search: bool = True,
        max_songs: int = 10,
    ) -> AgentResponse:
        """
        Process a user message and generate a response.
        
        Args:
            user_message: The user's input message
            user_id: ID of the user
            db: Database session
            chat_id: Optional existing chat ID
            mode: 'text' or 'voice' interaction mode
            include_web_search: Whether to include web search context
            max_songs: Maximum songs in generated playlist
            
        Returns:
            AgentResponse with message and optional playlist
        """
        start_time = time.time()
        
        # Get or create chat
        chat = await self._get_or_create_chat(db, user_id, chat_id, user_message)
        
        # Get conversation history from database
        history = await self._get_conversation_history(db, chat.id)
        
        # Get conversation context from memory manager
        conversation_context = await self.memory_manager.get_context_for_chat(chat.id)
        
        # Prepare context from web search if enabled
        web_results = []
        web_context = ""
        if include_web_search and self.web_search.is_available:
            web_results = await self._get_web_context(user_message)
            web_context = self.web_search.format_results_for_context(
                [{"title": r.title, "content": r.content, "url": r.url} for r in web_results]
            )
        
        # Build messages for LLM with conversation context
        messages = self._build_messages(history, user_message, web_context, conversation_context)
        
        # Get system prompt based on mode
        system_prompt = self.prompt_manager.get_system_prompt(mode)
        
        # Generate response
        response_text = await self.llm.generate(
            messages=messages,
            system_prompt=system_prompt,
            temperature=0.8,
        )
        
        # Extract playlist if present
        playlist_data = extract_playlist_from_response(response_text)
        clean_response = remove_playlist_from_response(response_text)
        
        # Determine if we probed or curated
        probed_user = not (playlist_data and playlist_data.get("generate"))
        
        # Detect mood from response (simple heuristic)
        detected_mood = playlist_data.get("mood") if playlist_data else None
        
        # Generate playlist if requested
        generated_playlist = None
        if playlist_data and playlist_data.get("generate"):
            generated_playlist = await self._generate_playlist(
                db=db,
                chat=chat,
                playlist_data=playlist_data,
                max_songs=max_songs,
            )
        
        # Save messages to chat
        await self._save_messages(db, chat.id, user_message, clean_response, generated_playlist)
        
        # Update conversation memory with context
        await self.memory_manager.add_exchange(
            chat_id=chat.id,
            user_message=user_message,
            assistant_message=clean_response,
            mood=detected_mood,
            playlist_generated=generated_playlist is not None,
            probed_user=probed_user,
        )
        
        # Calculate processing time
        processing_time = int((time.time() - start_time) * 1000)
        
        return AgentResponse(
            message=clean_response,
            chat_id=chat.id,
            playlist=generated_playlist,
            web_search_results=web_results if web_results else None,
            mode=mode,
            processing_time_ms=processing_time,
        )
    
    async def process_message_stream(
        self,
        user_message: str,
        user_id: UUID,
        db: AsyncSession,
        chat_id: Optional[UUID] = None,
        mode: str = "text",
        include_web_search: bool = True,
        max_songs: int = 10,
    ) -> AsyncGenerator[AgentStreamChunk, None]:
        """
        Process a user message and stream the response.
        
        Args:
            user_message: The user's input message
            user_id: ID of the user
            db: Database session
            chat_id: Optional existing chat ID
            mode: 'text' or 'voice' interaction mode
            include_web_search: Whether to include web search context
            max_songs: Maximum songs in generated playlist
            
        Yields:
            AgentStreamChunk objects
        """
        # Get or create chat
        chat = await self._get_or_create_chat(db, user_id, chat_id, user_message)
        
        # Get conversation history
        history = await self._get_conversation_history(db, chat.id)
        
        # Prepare context from web search if enabled
        web_context = ""
        if include_web_search and self.web_search.is_available:
            web_results = await self._get_web_context(user_message)
            web_context = self.web_search.format_results_for_context(
                [{"title": r.title, "content": r.content, "url": r.url} for r in web_results]
            )
        
        # Build messages for LLM
        messages = self._build_messages(history, user_message, web_context)
        
        # Get system prompt based on mode
        system_prompt = self.prompt_manager.get_system_prompt(mode)
        
        # Stream response
        full_response = ""
        async for chunk in self.llm.generate_stream(
            messages=messages,
            system_prompt=system_prompt,
            temperature=0.8,
        ):
            full_response += chunk
            yield AgentStreamChunk(type="text", content=chunk)
        
        # Extract and generate playlist if present
        playlist_data = extract_playlist_from_response(full_response)
        clean_response = remove_playlist_from_response(full_response)
        
        generated_playlist = None
        if playlist_data and playlist_data.get("generate"):
            generated_playlist = await self._generate_playlist(
                db=db,
                chat=chat,
                playlist_data=playlist_data,
                max_songs=max_songs,
            )
            yield AgentStreamChunk(type="playlist", playlist=generated_playlist)
        
        # Save messages to chat
        await self._save_messages(db, chat.id, user_message, clean_response, generated_playlist)
        
        yield AgentStreamChunk(type="done", chat_id=chat.id)
    
    async def _get_or_create_chat(
        self,
        db: AsyncSession,
        user_id: UUID,
        chat_id: Optional[UUID],
        first_message: str,
    ) -> Chat:
        """Get existing chat or create a new one."""
        if chat_id:
            result = await db.execute(
                select(Chat).where(Chat.id == chat_id, Chat.user_id == user_id)
            )
            chat = result.scalar_one_or_none()
            if chat:
                return chat
        
        # Create new chat with title based on first message
        title = first_message[:50] + "..." if len(first_message) > 50 else first_message
        chat = Chat(user_id=user_id, title=title)
        db.add(chat)
        await db.commit()
        await db.refresh(chat)
        
        logger.info("Created new chat", chat_id=str(chat.id), user_id=str(user_id))
        return chat
    
    async def _get_conversation_history(
        self,
        db: AsyncSession,
        chat_id: UUID,
        limit: int = 20,
    ) -> List[AgentMessage]:
        """Get recent conversation history for context."""
        result = await db.execute(
            select(Message)
            .where(Message.chat_id == chat_id)
            .order_by(Message.created_at.desc())
            .limit(limit)
        )
        messages = result.scalars().all()
        
        # Reverse to get chronological order
        return [
            AgentMessage(
                role="user" if msg.role == MessageRole.USER else "assistant",
                content=msg.content,
            )
            for msg in reversed(messages)
        ]
    
    async def _get_web_context(
        self,
        user_message: str,
        max_results: int = 3,
    ) -> List[WebSearchResult]:
        """Get web search context for the message."""
        try:
            # Check if the message likely needs web context
            needs_search = any(
                keyword in user_message.lower()
                for keyword in [
                    "who is", "what is", "tell me about", "latest",
                    "new album", "released", "concert", "tour",
                    "meaning of", "lyrics", "history of",
                ]
            )
            
            if not needs_search:
                return []
            
            results = await self.web_search.search_music_info(
                query=user_message,
                max_results=max_results,
            )
            
            return [
                WebSearchResult(
                    title=r.get("title", ""),
                    url=r.get("url", ""),
                    content=r.get("content", ""),
                    score=r.get("score"),
                )
                for r in results
            ]
        except Exception as e:
            logger.warning("Web search failed", error=str(e))
            return []

    async def process_image_message(
        self,
        image_url: str,
        caption: Optional[str],
        user_id: UUID,
        db: AsyncSession,
        chat_id: Optional[UUID] = None,
        mode: str = "text",
        include_web_search: bool = True,
        max_songs: int = 10,
    ) -> AgentResponse:
        """
        Process an image message with optional caption and generate music recommendations.
        
        Args:
            image_url: URL of the uploaded image
            caption: Optional text caption/description from user
            user_id: ID of the user
            db: Database session
            chat_id: Optional existing chat ID
            mode: 'text' or 'voice' interaction mode
            include_web_search: Whether to include web search context
            max_songs: Maximum songs in generated playlist
            
        Returns:
            AgentResponse with message and optional playlist based on image analysis
        """
        start_time = time.time()
        
        try:
            # Import image analysis service
            from app.services.image_analysis import get_image_analysis_service
            from app.services.embedding import get_embedding_service
            
            image_service = get_image_analysis_service()
            embedding_service = get_embedding_service()
            
            # Analyze the image
            logger.info("Analyzing uploaded image", image_url=image_url)
            analysis_result = await image_service.analyze_image_from_url(image_url)
            
            # Generate embedding for the image analysis
            image_embedding = await embedding_service.embed_image_analysis(analysis_result)
            
            # Create a user message combining image analysis and optional caption
            message_parts = []
            
            if caption:
                message_parts.append(f"User message: {caption}")
            
            # Add image analysis context
            message_parts.append(f"Image Analysis:")
            message_parts.append(f"- Scene: {analysis_result.description}")
            message_parts.append(f"- Mood: {analysis_result.mood}")
            message_parts.append(f"- Sentiment: {analysis_result.sentiment} (confidence: {analysis_result.sentiment_score:.2f})")
            
            if analysis_result.energy is not None:
                message_parts.append(f"- Energy level: {analysis_result.energy:.2f}")
            if analysis_result.valence is not None:
                message_parts.append(f"- Emotional valence: {analysis_result.valence:.2f}")
                
            if analysis_result.objects:
                objects_text = ", ".join(analysis_result.objects)
                message_parts.append(f"- Objects detected: {objects_text}")
                
            if analysis_result.colors:
                colors_text = ", ".join(analysis_result.colors)
                message_parts.append(f"- Dominant colors: {colors_text}")
            
            if analysis_result.music_query:
                message_parts.append(f"- Suggested music style: {analysis_result.music_query}")
            
            # Combine into a comprehensive message
            combined_message = "\n".join(message_parts)
            
            # Add instruction for playlist generation
            if analysis_result.music_query:
                combined_message += f"\n\nPlease create a playlist that matches this image's mood and atmosphere. Focus on {analysis_result.music_query}."
            else:
                combined_message += f"\n\nPlease create a playlist that matches this image's {analysis_result.mood} mood and emotional tone."
            
            logger.info(
                "Generated image-based music request",
                mood=analysis_result.mood,
                sentiment=analysis_result.sentiment,
                music_query=analysis_result.music_query,
            )
            
            # Get or create chat with image context
            chat = await self._get_or_create_chat(
                db, user_id, chat_id, 
                f"Shared an image{f': {caption}' if caption else ''}"
            )
            
            # Get conversation history
            history = await self._get_conversation_history(db, chat.id)
            
            # Prepare context from web search if enabled and if we have a music query
            web_context = ""
            web_results = []
            if include_web_search and self.web_search.is_available and analysis_result.music_query:
                try:
                    search_query = f"music {analysis_result.music_query} {analysis_result.mood}"
                    web_results = await self._get_web_context(search_query)
                    web_context = self.web_search.format_results_for_context(
                        [{"title": r.title, "content": r.content, "url": r.url} for r in web_results]
                    )
                except Exception as e:
                    logger.warning("Failed to get web context for image", error=str(e))
            
            # Build messages for LLM with image analysis
            messages = self._build_messages(history, combined_message, web_context)
            
            # Get system prompt for image mode - fall back to text mode if image_mode doesn't exist
            try:
                system_prompt = self.prompt_manager.get_system_prompt("image_mode")
            except Exception:
                # Fallback to text mode if image_mode is not available
                system_prompt = self.prompt_manager.get_system_prompt(mode)
            
            # Generate response
            response_text = await self.llm.generate(
                messages=messages,
                system_prompt=system_prompt,
                temperature=0.8,
            )
            
            # Extract playlist if present
            playlist_data = extract_playlist_from_response(response_text)
            clean_response = remove_playlist_from_response(response_text)
            
            # Generate playlist if requested
            generated_playlist = None
            if playlist_data and playlist_data.get("generate"):
                # Enhance playlist data with image analysis
                if analysis_result.music_query and "query" not in playlist_data:
                    playlist_data["query"] = analysis_result.music_query
                    
                generated_playlist = await self._generate_playlist(
                    db=db,
                    chat=chat,
                    playlist_data=playlist_data,
                    max_songs=max_songs,
                )
            
            # Save messages to chat (include image URL in the user message)
            user_message = caption if caption else "Shared an image"
            await self._save_image_messages(
                db, chat.id, user_message, image_url, clean_response, generated_playlist
            )
            
            # Calculate processing time
            processing_time = int((time.time() - start_time) * 1000)
            
            return AgentResponse(
                message=clean_response,
                chat_id=chat.id,
                playlist=generated_playlist,
                web_search_results=web_results if web_results else None,
                mode=mode,
                processing_time_ms=processing_time,
            )
            
        except Exception as e:
            logger.error("Failed to process image message", error=str(e), image_url=image_url)
            
            # Fallback to text processing if image analysis fails
            fallback_message = caption if caption else "I shared an image but couldn't analyze it. Can you help me find music for my mood?"
            return await self.process_message(
                user_message=fallback_message,
                user_id=user_id,
                db=db,
                chat_id=chat_id,
                mode=mode,
                include_web_search=include_web_search,
                max_songs=max_songs,
            )
    
    def _build_messages(
        self,
        history: List[AgentMessage],
        current_message: str,
        web_context: str = "",
        conversation_context: str = "",
    ) -> List[Dict[str, str]]:
        """Build message list for LLM with conversation context."""
        messages = []
        
        # Add conversation context as a system message if available
        if conversation_context:
            messages.append({
                "role": "system", 
                "content": f"[Conversation Context]\n{conversation_context}"
            })
        
        # Add history
        for msg in history:
            messages.append({"role": msg.role, "content": msg.content})
        
        # Add current message with optional web context
        user_content = current_message
        if web_context:
            user_content = f"{current_message}\n\n[Web Context]\n{web_context}"
        
        messages.append({"role": "user", "content": user_content})
        
        return messages
    
    async def _generate_playlist(
        self,
        db: AsyncSession,
        chat: Chat,
        playlist_data: Dict[str, Any],
        max_songs: int = 10,
    ) -> Optional[GeneratedPlaylist]:
        """Generate a playlist based on LLM output using smart query optimization."""
        try:
            raw_query = playlist_data.get("query", "")
            if not raw_query:
                return None
            
            # Use query optimizer to create structured, optimized search queries
            logger.info("Optimizing search query", raw_query=raw_query)
            optimized = await self.query_optimizer.optimize_query(
                user_request=raw_query,
                context=playlist_data.get("description", ""),
            )
            
            logger.info(
                "Query optimized",
                primary_query=optimized.primary_query,
                alternatives=len(optimized.alternative_queries),
                mood=optimized.mood,
                energy=optimized.energy,
            )
            
            # Search with optimized primary query
            search_results = await self.music_search.search_by_text(
                query=optimized.primary_query,
                top_k=max_songs,
            )
            
            # If primary query yields few results, try alternatives
            if len(search_results) < max_songs and optimized.alternative_queries:
                remaining = max_songs - len(search_results)
                existing_ids = {r.track_id for r in search_results}
                
                for alt_query in optimized.alternative_queries[:2]:  # Limit to 2 alternatives
                    if remaining <= 0:
                        break
                    
                    alt_results = await self.music_search.search_by_text(
                        query=alt_query,
                        top_k=remaining + 3,  # Get a few extra to filter duplicates
                    )
                    
                    for result in alt_results:
                        if result.track_id not in existing_ids:
                            search_results.append(result)
                            existing_ids.add(result.track_id)
                            remaining -= 1
                            if remaining <= 0:
                                break
            
            if not search_results:
                logger.warning("No songs found for playlist query", query=optimized.primary_query)
                return None
            
            # Convert to playlist songs
            songs = []
            for result in search_results:
                songs.append(
                    PlaylistSongSchema(
                        id=result.track_id or "",
                        title=result.title or "Unknown",
                        artist=result.artist or "Unknown",
                        album=result.album,
                        duration_ms=None,  # Not available in SongResult
                        spotify_uri=f"spotify:track:{result.spotify_id}" if result.spotify_id else None,
                        preview_url=None,  # Not available in SongResult
                        cover_image=None,  # Not available in SongResult
                        similarity_score=result.score,
                        metadata=None,
                    )
                )
            
            # Calculate total duration
            total_duration = sum(
                s.duration_ms for s in songs if s.duration_ms
            )
            
            # Create playlist in database
            db_playlist = Playlist(
                title=playlist_data.get("title", "AI Generated Playlist"),
            )
            db.add(db_playlist)
            await db.flush()
            
            # Add songs to playlist
            for idx, song in enumerate(songs):
                db_song = PlaylistSong(
                    playlist_id=db_playlist.id,
                    track_id=song.id,
                    title=song.title,
                    artist=song.artist,
                    album=song.album,
                    position=idx,
                    similarity_score=song.similarity_score,
                    spotify_track_id=song.spotify_uri.replace("spotify:track:", "") if song.spotify_uri else None,
                )
                db.add(db_song)
            
            await db.commit()
            
            return GeneratedPlaylist(
                id=db_playlist.id,
                title=playlist_data.get("title", "AI Generated Playlist"),
                description=playlist_data.get("description", ""),
                query=optimized.primary_query,
                songs=songs,
                total_duration_ms=total_duration if total_duration > 0 else None,
                mood=optimized.mood or playlist_data.get("mood"),
            )
            
        except Exception as e:
            logger.error("Failed to generate playlist", error=str(e))
            return None
    
    async def _save_messages(
        self,
        db: AsyncSession,
        chat_id: UUID,
        user_message: str,
        assistant_message: str,
        playlist: Optional[GeneratedPlaylist] = None,
    ) -> None:
        """Save user and assistant messages to the chat."""
        # Save user message
        user_msg = Message(
            chat_id=chat_id,
            role=MessageRole.USER,
            content=user_message,
        )
        db.add(user_msg)
        
        # Save assistant message
        assistant_msg = Message(
            chat_id=chat_id,
            role=MessageRole.ASSISTANT,
            content=assistant_message,
        )
        
        # Link playlist if generated
        if playlist:
            # Get the playlist we just created
            result = await db.execute(
                select(Playlist)
                .where(Playlist.title == playlist.title)
                .order_by(Playlist.created_at.desc())
                .limit(1)
            )
            db_playlist = result.scalar_one_or_none()
            if db_playlist:
                assistant_msg.playlist_id = db_playlist.id
        
        db.add(assistant_msg)
        await db.commit()

    async def _save_image_messages(
        self,
        db: AsyncSession,
        chat_id: UUID,
        user_message: str,
        image_url: str,
        assistant_message: str,
        playlist: Optional[GeneratedPlaylist] = None,
    ) -> None:
        """Save user image message and assistant response to the chat."""
        # Save user message with image
        user_msg = Message(
            chat_id=chat_id,
            role=MessageRole.USER,
            content=user_message,
            image_url=image_url,
        )
        db.add(user_msg)
        
        # Save assistant message
        assistant_msg = Message(
            chat_id=chat_id,
            role=MessageRole.ASSISTANT,
            content=assistant_message,
        )
        
        # Link playlist if generated
        if playlist:
            # Get the playlist we just created
            result = await db.execute(
                select(Playlist)
                .where(Playlist.title == playlist.title)
                .order_by(Playlist.created_at.desc())
                .limit(1)
            )
            db_playlist = result.scalar_one_or_none()
            if db_playlist:
                assistant_msg.playlist_id = db_playlist.id
        
        db.add(assistant_msg)
        await db.commit()


# Singleton instance
_agent: Optional[MusicRecommendationAgent] = None


def get_music_agent() -> MusicRecommendationAgent:
    """
    Get the music recommendation agent singleton.
    
    Returns:
        MusicRecommendationAgent instance
    """
    global _agent
    if _agent is None:
        _agent = MusicRecommendationAgent()
    return _agent
