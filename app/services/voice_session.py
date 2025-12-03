"""
Voice session management service.

Tracks active voice sessions, conversation state, and emotional context
for the voice mode pipeline.
"""
import asyncio
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from app.utils.logger import get_logger

logger = get_logger(__name__)


class ConversationPhase(str, Enum):
    """Phases of a voice conversation."""
    
    GREETING = "greeting"  # Initial greeting, establishing connection
    EXPLORATION = "exploration"  # Understanding user's mood and context
    DEEPENING = "deepening"  # Going deeper into emotions
    TRANSITION = "transition"  # Moving toward music suggestion
    MUSIC_READY = "music_ready"  # Ready to suggest music
    LISTENING = "listening"  # Music is playing, minimal interaction


class EmotionalContext(BaseModel):
    """Detected emotional context from conversation."""
    
    primary_emotion: Optional[str] = None
    emotion_intensity: float = 0.5  # 0.0 to 1.0
    sentiment: str = "neutral"  # positive, negative, neutral, mixed
    topics_mentioned: List[str] = Field(default_factory=list)
    needs_support: bool = False
    ready_for_music: bool = False
    conversation_depth: int = 0  # Number of meaningful exchanges


class VoiceSession(BaseModel):
    """A voice session with conversation state."""
    
    id: UUID = Field(default_factory=uuid4)
    user_id: UUID
    created_at: datetime = Field(default_factory=datetime.utcnow)
    last_activity: datetime = Field(default_factory=datetime.utcnow)
    phase: ConversationPhase = ConversationPhase.GREETING
    emotional_context: EmotionalContext = Field(default_factory=EmotionalContext)
    message_count: int = 0
    playlists_suggested: int = 0
    voice_persona: str = "default"
    is_active: bool = True
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    def update_activity(self) -> None:
        """Update last activity timestamp."""
        self.last_activity = datetime.utcnow()
    
    def is_expired(self, timeout_minutes: int = 30) -> bool:
        """Check if session has expired due to inactivity."""
        timeout = timedelta(minutes=timeout_minutes)
        return datetime.utcnow() - self.last_activity > timeout


class VoiceSessionManager:
    """
    Manager for voice sessions.
    
    Tracks active sessions, handles state transitions, and manages
    session lifecycle including timeout cleanup.
    """
    
    def __init__(self, session_timeout_minutes: int = 30):
        """
        Initialize the session manager.
        
        Args:
            session_timeout_minutes: Minutes of inactivity before session expires
        """
        self._sessions: Dict[UUID, VoiceSession] = {}
        self._user_sessions: Dict[UUID, UUID] = {}  # user_id -> session_id
        self._timeout_minutes = session_timeout_minutes
        self._cleanup_task: Optional[asyncio.Task] = None
        
        logger.info("VoiceSessionManager initialized", timeout_minutes=session_timeout_minutes)
    
    async def start_cleanup_task(self) -> None:
        """Start the background cleanup task."""
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())
            logger.debug("Session cleanup task started")
    
    async def stop_cleanup_task(self) -> None:
        """Stop the background cleanup task."""
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            logger.debug("Session cleanup task stopped")
    
    async def _cleanup_loop(self) -> None:
        """Background loop to clean up expired sessions."""
        while True:
            try:
                await asyncio.sleep(60)  # Check every minute
                await self._cleanup_expired_sessions()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in session cleanup", error=str(e))
    
    async def _cleanup_expired_sessions(self) -> None:
        """Remove expired sessions."""
        expired_ids = [
            session_id
            for session_id, session in self._sessions.items()
            if session.is_expired(self._timeout_minutes)
        ]
        
        for session_id in expired_ids:
            await self.end_session(session_id)
            logger.info("Expired session cleaned up", session_id=str(session_id))
    
    async def create_session(
        self,
        user_id: UUID,
        voice_persona: str = "default",
    ) -> VoiceSession:
        """
        Create a new voice session.
        
        If user already has an active session, it will be ended first.
        
        Args:
            user_id: ID of the user
            voice_persona: Voice persona to use for this session
            
        Returns:
            New VoiceSession instance
        """
        # End existing session if any
        if user_id in self._user_sessions:
            existing_session_id = self._user_sessions[user_id]
            await self.end_session(existing_session_id)
        
        # Create new session
        session = VoiceSession(
            user_id=user_id,
            voice_persona=voice_persona,
        )
        
        self._sessions[session.id] = session
        self._user_sessions[user_id] = session.id
        
        logger.info(
            "Voice session created",
            session_id=str(session.id),
            user_id=str(user_id),
        )
        
        return session
    
    async def get_session(self, session_id: UUID) -> Optional[VoiceSession]:
        """
        Get a session by ID.
        
        Args:
            session_id: Session ID
            
        Returns:
            VoiceSession if found and active, None otherwise
        """
        session = self._sessions.get(session_id)
        
        if session and session.is_expired(self._timeout_minutes):
            await self.end_session(session_id)
            return None
        
        return session
    
    async def get_user_session(self, user_id: UUID) -> Optional[VoiceSession]:
        """
        Get the active session for a user.
        
        Args:
            user_id: User ID
            
        Returns:
            VoiceSession if user has an active session, None otherwise
        """
        session_id = self._user_sessions.get(user_id)
        if session_id:
            return await self.get_session(session_id)
        return None
    
    async def update_session(
        self,
        session_id: UUID,
        user_message: str,
        assistant_response: str,
        playlist_suggested: bool = False,
    ) -> Optional[VoiceSession]:
        """
        Update session state after a message exchange.
        
        Args:
            session_id: Session ID
            user_message: The user's message
            assistant_response: The assistant's response
            playlist_suggested: Whether a playlist was suggested
            
        Returns:
            Updated session or None if session not found
        """
        session = await self.get_session(session_id)
        if not session:
            return None
        
        # Update basic counters
        session.message_count += 1
        session.update_activity()
        
        if playlist_suggested:
            session.playlists_suggested += 1
        
        # Update emotional context
        self._update_emotional_context(session, user_message)
        
        # Determine phase transition
        self._update_conversation_phase(session, playlist_suggested)
        
        logger.debug(
            "Session updated",
            session_id=str(session_id),
            phase=session.phase.value,
            message_count=session.message_count,
        )
        
        return session
    
    def _update_emotional_context(
        self,
        session: VoiceSession,
        user_message: str,
    ) -> None:
        """Analyze message and update emotional context."""
        message_lower = user_message.lower()
        ctx = session.emotional_context
        
        # Simple emotion detection based on keywords
        # In production, this would use a more sophisticated NLP model
        emotion_keywords = {
            "sad": ["sad", "down", "depressed", "crying", "hurt", "lonely", "miss"],
            "happy": ["happy", "great", "amazing", "excited", "wonderful", "love"],
            "anxious": ["anxious", "worried", "stressed", "nervous", "panic", "fear"],
            "angry": ["angry", "mad", "frustrated", "annoyed", "upset"],
            "tired": ["tired", "exhausted", "drained", "sleepy", "worn out"],
            "nostalgic": ["remember", "miss", "used to", "back when", "memories"],
            "hopeful": ["hope", "looking forward", "excited about", "can't wait"],
        }
        
        detected_emotions = []
        for emotion, keywords in emotion_keywords.items():
            if any(keyword in message_lower for keyword in keywords):
                detected_emotions.append(emotion)
        
        if detected_emotions:
            ctx.primary_emotion = detected_emotions[0]
            
            # Determine sentiment
            positive_emotions = {"happy", "hopeful", "excited"}
            negative_emotions = {"sad", "anxious", "angry", "tired"}
            
            if detected_emotions[0] in positive_emotions:
                ctx.sentiment = "positive"
            elif detected_emotions[0] in negative_emotions:
                ctx.sentiment = "negative"
            else:
                ctx.sentiment = "mixed"
        
        # Check for support indicators
        support_phrases = [
            "feeling", "i need", "help me", "hard time",
            "struggling", "difficult", "can't", "don't know what"
        ]
        if any(phrase in message_lower for phrase in support_phrases):
            ctx.needs_support = True
        
        # Update conversation depth
        if len(user_message) > 50:  # Substantial message
            ctx.conversation_depth += 1
    
    def _update_conversation_phase(
        self,
        session: VoiceSession,
        playlist_suggested: bool,
    ) -> None:
        """Update conversation phase based on state."""
        ctx = session.emotional_context
        
        # Phase transitions based on conversation state
        if session.phase == ConversationPhase.GREETING:
            # Move to exploration after first exchange
            if session.message_count >= 1:
                session.phase = ConversationPhase.EXPLORATION
        
        elif session.phase == ConversationPhase.EXPLORATION:
            # Move to deepening if user is sharing emotionally
            if ctx.needs_support or ctx.conversation_depth >= 2:
                session.phase = ConversationPhase.DEEPENING
            # Or move to transition if conversation is light
            elif session.message_count >= 3 and not ctx.needs_support:
                session.phase = ConversationPhase.TRANSITION
        
        elif session.phase == ConversationPhase.DEEPENING:
            # Move to transition after sufficient emotional exchange
            if ctx.conversation_depth >= 3:
                session.phase = ConversationPhase.TRANSITION
                ctx.ready_for_music = True
        
        elif session.phase == ConversationPhase.TRANSITION:
            ctx.ready_for_music = True
            if playlist_suggested:
                session.phase = ConversationPhase.LISTENING
        
        elif session.phase == ConversationPhase.MUSIC_READY:
            if playlist_suggested:
                session.phase = ConversationPhase.LISTENING
        
        elif session.phase == ConversationPhase.LISTENING:
            # Can cycle back to exploration if conversation continues
            if session.message_count > session.playlists_suggested * 3:
                session.phase = ConversationPhase.EXPLORATION
                ctx.ready_for_music = False
    
    def is_ready_for_music(self, session: VoiceSession) -> bool:
        """
        Determine if the session is ready for music suggestions.
        
        Args:
            session: The voice session
            
        Returns:
            True if ready for music suggestions
        """
        # Always ready after at least 2 exchanges
        if session.message_count >= 2:
            return True
        
        # Ready if in transition or later phases
        if session.phase in [
            ConversationPhase.TRANSITION,
            ConversationPhase.MUSIC_READY,
            ConversationPhase.LISTENING,
        ]:
            return True
        
        # Ready if emotional context indicates readiness
        if session.emotional_context.ready_for_music:
            return True
        
        # Not ready if user needs support and we are still early
        if session.emotional_context.needs_support and session.message_count < 2:
            return False
        
        return False
    
    async def end_session(self, session_id: UUID) -> bool:
        """
        End a voice session.
        
        Args:
            session_id: Session ID
            
        Returns:
            True if session was ended, False if not found
        """
        session = self._sessions.pop(session_id, None)
        
        if session:
            # Remove from user mapping
            if session.user_id in self._user_sessions:
                if self._user_sessions[session.user_id] == session_id:
                    del self._user_sessions[session.user_id]
            
            session.is_active = False
            
            logger.info(
                "Voice session ended",
                session_id=str(session_id),
                message_count=session.message_count,
                duration_seconds=(datetime.utcnow() - session.created_at).total_seconds(),
            )
            return True
        
        return False
    
    def get_session_count(self) -> int:
        """Get the number of active sessions."""
        return len(self._sessions)
    
    async def get_all_user_sessions(self, user_id: UUID) -> List[VoiceSession]:
        """Get all sessions for a user (for debugging/admin)."""
        return [
            session
            for session in self._sessions.values()
            if session.user_id == user_id
        ]


# Singleton instance
_session_manager: Optional[VoiceSessionManager] = None


def get_voice_session_manager() -> VoiceSessionManager:
    """
    Get the voice session manager singleton.
    
    Returns:
        VoiceSessionManager instance
    """
    global _session_manager
    if _session_manager is None:
        _session_manager = VoiceSessionManager()
    return _session_manager
