"""
Voice DJ Agent - Specialized agent for voice-based music discovery.

Extends the base music recommendation agent with voice-specific behaviors:
- Shorter, more conversational responses
- Emotional tracking through conversation
- Progressive conversation flow before music suggestions
"""
import time
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.music_agent import MusicRecommendationAgent, get_music_agent
from app.prompts.base import get_prompt_manager
from app.schemas.agent import GeneratedPlaylist, PlaylistSong
from app.services.llm import (
    extract_playlist_from_response,
    get_llm_service,
    remove_playlist_from_response,
)
from app.services.music_search import get_music_search_service
from app.services.query_optimizer import get_query_optimizer
from app.services.voice_session import (
    ConversationPhase,
    VoiceSession,
    VoiceSessionManager,
    get_voice_session_manager,
)
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Maximum response length for voice (to keep responses under 30 seconds)
MAX_VOICE_RESPONSE_WORDS = 80
MAX_VOICE_RESPONSE_CHARS = 400


class VoiceDJAgent:
    """
    AI Agent specialized for voice-based music recommendations.
    
    Key differences from text mode:
    - Responses are shorter and more conversational
    - Tracks emotional state across the conversation
    - Follows a progressive conversation flow
    - Music suggestions come after emotional connection
    """
    
    def __init__(
        self,
        base_agent: Optional[MusicRecommendationAgent] = None,
        session_manager: Optional[VoiceSessionManager] = None,
    ):
        """
        Initialize the voice DJ agent.
        
        Args:
            base_agent: Base music recommendation agent to use
            session_manager: Voice session manager
        """
        self.base_agent = base_agent or get_music_agent()
        self.session_manager = session_manager or get_voice_session_manager()
        self.prompt_manager = get_prompt_manager()
        self.llm = get_llm_service()
        self.music_search = get_music_search_service()
        self.query_optimizer = get_query_optimizer()
        
        logger.info("VoiceDJAgent initialized")

    def _get_phase_context(self, session: VoiceSession) -> str:
        """Get additional context based on conversation phase."""
        phase_instructions = {
            ConversationPhase.GREETING: """
                This is the start of the conversation. Give a warm, brief greeting.
                Ask an open-ended question about how they're feeling or what's on their mind.
                Keep it to 1-2 sentences.
            """,
            ConversationPhase.EXPLORATION: """
                We're getting to know the user's current state. Ask follow-up questions.
                Show genuine interest in what they're sharing.
                Don't suggest music yet - focus on understanding them.
                Keep responses to 2-3 sentences.
            """,
            ConversationPhase.DEEPENING: """
                The user is sharing something meaningful. Be present and supportive.
                Validate their feelings. Ask gentle questions if appropriate.
                Only suggest music if they seem ready for it.
                Keep responses supportive and brief (2-3 sentences).
            """,
            ConversationPhase.TRANSITION: """
                We've connected emotionally and can now transition to music.
                If it feels right, offer to put on some music.
                Frame it naturally, like "Let me find something that fits this moment."
            """,
            ConversationPhase.MUSIC_READY: """
                The conversation has reached a point where music would help.
                Offer to play something that matches their mood or need.
                Keep the suggestion natural and brief.
            """,
            ConversationPhase.LISTENING: """
                Music has been suggested. Keep responses very brief.
                Check in gently. Be available but not intrusive.
                One sentence is usually enough.
            """,
        }
        return phase_instructions.get(session.phase, "")
    
    def _build_voice_system_prompt(self, session: VoiceSession) -> str:
        """Build the system prompt for voice mode."""
        base_prompt = self.prompt_manager.get_system_prompt("voice")
        phase_context = self._get_phase_context(session)
        
        # Add emotional context if available
        emotional_context = ""
        if session.emotional_context.primary_emotion:
            emotional_context = f"""
            
            DETECTED EMOTIONAL CONTEXT:
            - Primary emotion: {session.emotional_context.primary_emotion}
            - Sentiment: {session.emotional_context.sentiment}
            - Needs support: {session.emotional_context.needs_support}
            - Conversation depth: {session.emotional_context.conversation_depth}
            """
        
        # Add response length constraint
        length_constraint = f"""
        
        CRITICAL RESPONSE LENGTH CONSTRAINT:
        Your response MUST be under {MAX_VOICE_RESPONSE_WORDS} words (about {MAX_VOICE_RESPONSE_CHARS} characters).
        This will be spoken aloud - keep it concise and natural.
        No lists, no bullet points, no long explanations.
        """
        tone_guardrails = """
        Tone: supportive, calm, and plain English. Avoid hype, slang, or phrases like "say less". Keep it human, empathetic, and steady.
        """
        
        return f"{base_prompt}\n\nCURRENT PHASE: {session.phase.value}\n{phase_context}{emotional_context}{tone_guardrails}{length_constraint}"
    
    def _truncate_response(self, response: str) -> str:
        """Ensure response is within voice length limits."""
        # Remove playlist block first
        clean_response = remove_playlist_from_response(response)
        
        words = clean_response.split()
        if len(words) > MAX_VOICE_RESPONSE_WORDS:
            # Find a good breaking point at a sentence boundary
            truncated = " ".join(words[:MAX_VOICE_RESPONSE_WORDS])
            
            # Try to end at the last sentence boundary (. ! ?) instead of mid-sentence
            for punct in [".", "!", "?"]:
                last_punct = truncated.rfind(punct)
                if last_punct != -1:
                    truncated = truncated[:last_punct + 1]
                    return truncated
            
            # If no punctuation found, just return at word boundary
            return truncated
        
        return clean_response
    
    async def generate_greeting(self, session: VoiceSession) -> str:
        """
        Generate a personalized greeting for a new voice session.
        
        Args:
            session: The voice session
            
        Returns:
            Greeting text
        """
        greetings = [
            "Hey there. How are you doing today?",
            "Hi, welcome. What's on your mind right now?",
            "Hey, glad you're here. How's your day going?",
            "Hi there. Take a breath and tell me, how are you feeling?",
            "Hey, it's good to have you. What brings you here today?",
        ]
        
        # Choose based on session ID hash for consistency
        index = hash(str(session.id)) % len(greetings)
        return greetings[index]
    
    async def process_message(
        self,
        session: VoiceSession,
        user_message: str,
        db: AsyncSession,
    ) -> Tuple[str, Optional[GeneratedPlaylist]]:
        """
        Process a voice message and generate a response.
        
        Args:
            session: The voice session
            user_message: Transcribed user message
            db: Database session
            
        Returns:
            Tuple of (response_text, optional_playlist)
        """
        start_time = time.time()
        
        # Build conversation history (keep it short for voice)
        messages = self._build_message_history(session, user_message)
        
        # Get voice-specific system prompt
        system_prompt = self._build_voice_system_prompt(session)
        
        # Decide if music suggestions are allowed for this turn
        explicit_music_request = self._is_direct_music_request(user_message)
        allow_music = self.should_suggest_music(session, user_message)
        
        if not allow_music:
            system_prompt += """
            
            IMPORTANT: Do NOT suggest music yet. Focus on the conversation.
            We need to understand the user better first. No playlist blocks.
            """
        else:
            system_prompt += """
            
            If you suggest music, keep wording gentle and name the track you'll play.
            Only 1 song is needed for voice mode.
            Avoid hype or slang; stay supportive/neutral.
            """
        
        # Generate response
        response = await self.llm.generate(
            messages=messages,
            system_prompt=system_prompt,
            temperature=0.85,  # Slightly higher for more natural voice
            max_tokens=300,  # Shorter for voice
        )
        
        # Extract playlist if present
        playlist_data = extract_playlist_from_response(response) if allow_music else None
        
        # Fallback: if user explicitly asked for music but LLM did not return a playlist
        if allow_music and not playlist_data and explicit_music_request:
            playlist_data = {
                "generate": True,
                "title": "DJ Pick",
                "description": "Handpicked for what you just asked",
                "query": user_message,
            }
        
        # Generate playlist if data present
        generated_playlist: Optional[GeneratedPlaylist] = None
        if playlist_data and playlist_data.get("generate"):
            generated_playlist = await self._generate_playlist(
                db=db,
                session=session,
                playlist_data=playlist_data,
                max_songs=1,
            )
        
        # Clean and truncate response for voice
        clean_response = self._truncate_response(response)

        # If we actually generated a playlist, override the spoken line to match the exact song selected
        if generated_playlist and generated_playlist.songs:
            first_song = generated_playlist.songs[0]
            # Keep it short and factual to avoid mismatch between voice and actual track
            aligned_line = f"I'm putting on {first_song.title} by {first_song.artist}."
            clean_response = self._truncate_response(aligned_line)
        
        # Update session state
        await self.session_manager.update_session(
            session_id=session.id,
            user_message=user_message,
            assistant_response=clean_response,
            playlist_suggested=generated_playlist is not None,
        )
        
        processing_time = int((time.time() - start_time) * 1000)
        logger.debug(
            "Voice message processed",
            session_id=str(session.id),
            processing_time_ms=processing_time,
            has_playlist=generated_playlist is not None,
        )
        
        return clean_response, generated_playlist
    
    def _build_message_history(
        self,
        session: VoiceSession,
        current_message: str,
    ) -> List[Dict[str, str]]:
        """Build message history for LLM context."""
        # For voice, we keep minimal history to maintain focus
        # The session state tracks emotional context instead
        messages = []
        
        # Add context about conversation so far
        if session.message_count > 0:
            context = f"[Previous exchanges: {session.message_count}. Phase: {session.phase.value}]"
            messages.append({"role": "system", "content": context})
        
        # Add current message
        messages.append({"role": "user", "content": current_message})
        
        return messages
    
    async def _generate_playlist(
        self,
        db: AsyncSession,
        session: VoiceSession,
        playlist_data: Dict[str, Any],
        max_songs: int = 8,
    ) -> Optional[GeneratedPlaylist]:
        """Generate a playlist based on LLM output using smart query optimization."""
        try:
            raw_query = playlist_data.get("query", "")
            if not raw_query:
                return None

            # Build context from session emotional state
            context = None
            if session.emotional_context.primary_emotion:
                context = f"Mood: {session.emotional_context.primary_emotion}, Sentiment: {session.emotional_context.sentiment}"
            
            # Use query optimizer to create structured, optimized search queries
            logger.info("Optimizing voice search query", raw_query=raw_query)
            optimized = await self.query_optimizer.optimize_query(
                user_request=raw_query,
                context=context,
            )
            
            logger.info(
                "Voice query optimized",
                primary_query=optimized.primary_query,
                mood=optimized.mood,
                energy=optimized.energy,
            )

            search_results = await self.music_search.search_by_text(
                query=optimized.primary_query,
                top_k=max_songs,
            )
            
            if not search_results:
                return None
            
            songs = []
            for result in search_results:
                # SongResult is a dataclass; use attribute access
                # Fallback to empty strings when data is missing
                spotify_uri = None
                spotify_id = getattr(result, "spotify_id", None)
                if spotify_id:
                    # Normalize to full Spotify track URI for playback
                    spotify_uri = f"spotify:track:{spotify_id}" if not str(spotify_id).startswith("spotify:") else spotify_id

                songs.append(
                    PlaylistSong(
                        id=getattr(result, "track_id", ""),
                        title=getattr(result, "title", "Unknown"),
                        artist=getattr(result, "artist", "Unknown"),
                        album=getattr(result, "album", None),
                        duration_ms=getattr(result, "duration_ms", None),
                        spotify_uri=spotify_uri,
                        preview_url=getattr(result, "preview_url", None),
                        cover_image=getattr(result, "cover_image", None),
                        similarity_score=getattr(result, "score", None),
                        metadata=result.to_dict() if hasattr(result, "to_dict") else None,
                    )
                )
            
            return GeneratedPlaylist(
                title=playlist_data.get("title", "Voice Session Playlist"),
                description=playlist_data.get("description", ""),
                query=optimized.primary_query,
                songs=songs,
                mood=optimized.mood or session.emotional_context.primary_emotion,
            )
            
        except Exception as e:
            logger.error("Failed to generate voice playlist", error=str(e))
            return None
    
    def should_suggest_music(self, session: VoiceSession, user_message: str) -> bool:
        """
        Determine if this is a good moment to suggest music.
        """
        message_lower = user_message.lower()
        music_request_phrases = [
            "play",
            "music",
            "song",
            "playlist",
            "listen",
            "put on",
            "something to",
            "need some music",
        ]

        # If the user explicitly asks for music, honor it immediately
        if any(phrase in message_lower for phrase in music_request_phrases):
            return True

        # Otherwise rely on session readiness and conversation phase
        if self.session_manager.is_ready_for_music(session):
            return True

        if session.emotional_context.ready_for_music:
            return True

        return session.phase in [
            ConversationPhase.TRANSITION,
            ConversationPhase.MUSIC_READY,
            ConversationPhase.LISTENING,
        ]

    def _is_direct_music_request(self, user_message: str) -> bool:
        """Detect if the user explicitly asked to play music (keyword-only)."""
        message_lower = user_message.lower()
        direct_phrases = [
            "play",
            "song",
            "playlist",
            "put on",
            "listen",
            "spin",
            "queue",
        ]
        return any(phrase in message_lower for phrase in direct_phrases)
    
    async def generate_session_summary(self, session: VoiceSession) -> str:
        """Generate a brief summary when session ends."""
        if session.message_count == 0:
            return "Session ended before any messages were exchanged."
        
        emotion = session.emotional_context.primary_emotion or "unspecified"
        return (
            f"Session lasted {session.message_count} exchanges. "
            f"Primary mood detected: {emotion}. "
            f"Playlists suggested: {session.playlists_suggested}."
        )


# Singleton instance
_voice_agent: Optional[VoiceDJAgent] = None


def get_voice_dj_agent() -> VoiceDJAgent:
    """
    Get the voice DJ agent singleton.
    
    Returns:
        VoiceDJAgent instance
    """
    global _voice_agent
    if _voice_agent is None:
        _voice_agent = VoiceDJAgent()
    return _voice_agent
