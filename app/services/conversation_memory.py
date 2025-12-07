"""
Conversation Memory Service - Manages context and memory for chat sessions.

Uses LangChain's conversation memory patterns to maintain context across messages.
Provides sliding window memory and summarization for long conversations.
"""
from typing import Any, Dict, List, Optional
from uuid import UUID
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import asyncio

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage

from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ConversationContext:
    """Represents the current conversation context with emotional and topical tracking."""
    
    # Recent conversation summary (if conversation is long)
    summary: Optional[str] = None
    
    # Key topics mentioned in the conversation
    topics: List[str] = field(default_factory=list)
    
    # Emotional trajectory (list of detected emotions chronologically)
    emotional_trajectory: List[str] = field(default_factory=list)
    
    # Current dominant mood
    current_mood: Optional[str] = None
    
    # Music preferences mentioned
    music_preferences: Dict[str, Any] = field(default_factory=dict)
    
    # Number of playlists already generated this session
    playlists_generated: int = 0
    
    # Last time the user asked a clarifying question vs got a playlist
    last_probed: bool = False
    
    def to_context_string(self) -> str:
        """Convert context to a string for LLM consumption."""
        parts = []
        
        if self.summary:
            parts.append(f"Conversation Summary: {self.summary}")
        
        if self.current_mood:
            parts.append(f"Current Mood: {self.current_mood}")
        
        if self.emotional_trajectory:
            recent_emotions = self.emotional_trajectory[-3:]  # Last 3 emotions
            parts.append(f"Recent Emotional States: {', '.join(recent_emotions)}")
        
        if self.topics:
            parts.append(f"Topics Discussed: {', '.join(self.topics[-5:])}")  # Last 5 topics
        
        if self.music_preferences:
            prefs = []
            if self.music_preferences.get("liked_genres"):
                prefs.append(f"Likes: {', '.join(self.music_preferences['liked_genres'])}")
            if self.music_preferences.get("disliked_genres"):
                prefs.append(f"Dislikes: {', '.join(self.music_preferences['disliked_genres'])}")
            if prefs:
                parts.append(f"Music Preferences: {'; '.join(prefs)}")
        
        if self.playlists_generated > 0:
            parts.append(f"Playlists Generated This Session: {self.playlists_generated}")
        
        return "\n".join(parts) if parts else ""


class ConversationMemory:
    """
    Manages conversation memory for a single chat session.
    
    Uses a sliding window approach to maintain recent context
    while keeping memory usage bounded.
    """
    
    def __init__(
        self,
        chat_id: UUID,
        window_size: int = 10,
    ):
        """
        Initialize conversation memory for a chat.
        
        Args:
            chat_id: Unique identifier for this chat
            window_size: Number of message pairs to keep in memory
        """
        self.chat_id = chat_id
        self.window_size = window_size
        self.messages: List[Dict[str, str]] = []
        self.context = ConversationContext()
        self.created_at = datetime.utcnow()
        self.last_updated = datetime.utcnow()
        
    def add_message(self, role: str, content: str) -> None:
        """
        Add a message to memory.
        
        Args:
            role: 'user' or 'assistant'
            content: The message content
        """
        self.messages.append({"role": role, "content": content})
        self.last_updated = datetime.utcnow()
        
        # Keep only the last N message pairs (2N messages)
        max_messages = self.window_size * 2
        if len(self.messages) > max_messages:
            self.messages = self.messages[-max_messages:]
    
    def add_user_message(self, content: str) -> None:
        """Add a user message."""
        self.add_message("user", content)
    
    def add_assistant_message(self, content: str) -> None:
        """Add an assistant message."""
        self.add_message("assistant", content)
    
    def get_messages(self, limit: Optional[int] = None) -> List[Dict[str, str]]:
        """
        Get messages from memory.
        
        Args:
            limit: Optional limit on number of messages to return
            
        Returns:
            List of message dicts with 'role' and 'content'
        """
        if limit:
            return self.messages[-limit:]
        return self.messages
    
    def get_langchain_messages(self) -> List[BaseMessage]:
        """Convert messages to LangChain format."""
        lc_messages = []
        for msg in self.messages:
            if msg["role"] == "user":
                lc_messages.append(HumanMessage(content=msg["content"]))
            else:
                lc_messages.append(AIMessage(content=msg["content"]))
        return lc_messages
    
    def update_context(
        self,
        mood: Optional[str] = None,
        topics: Optional[List[str]] = None,
        playlist_generated: bool = False,
        probed_user: bool = False,
        music_prefs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Update conversation context.
        
        Args:
            mood: Current detected mood
            topics: New topics to add
            playlist_generated: Whether a playlist was just generated
            probed_user: Whether we just asked a clarifying question
            music_prefs: Music preference updates
        """
        if mood:
            self.context.current_mood = mood
            self.context.emotional_trajectory.append(mood)
            # Keep trajectory bounded
            if len(self.context.emotional_trajectory) > 20:
                self.context.emotional_trajectory = self.context.emotional_trajectory[-20:]
        
        if topics:
            for topic in topics:
                if topic not in self.context.topics:
                    self.context.topics.append(topic)
            # Keep topics bounded
            if len(self.context.topics) > 20:
                self.context.topics = self.context.topics[-20:]
        
        if playlist_generated:
            self.context.playlists_generated += 1
        
        self.context.last_probed = probed_user
        
        if music_prefs:
            for key, value in music_prefs.items():
                if key not in self.context.music_preferences:
                    self.context.music_preferences[key] = []
                if isinstance(value, list):
                    self.context.music_preferences[key].extend(value)
                else:
                    self.context.music_preferences[key].append(value)
    
    def get_context_prompt(self) -> str:
        """Get context as a prompt string for the LLM."""
        return self.context.to_context_string()
    
    def is_stale(self, max_age_hours: int = 24) -> bool:
        """Check if the memory is stale and should be cleaned up."""
        age = datetime.utcnow() - self.last_updated
        return age > timedelta(hours=max_age_hours)


class ConversationMemoryManager:
    """
    Manages conversation memories across multiple chats.
    
    Provides caching and cleanup of conversation contexts.
    """
    
    def __init__(
        self,
        default_window_size: int = 10,
        max_cached_chats: int = 100,
        cleanup_interval_hours: int = 1,
    ):
        """
        Initialize the memory manager.
        
        Args:
            default_window_size: Default sliding window size for new chats
            max_cached_chats: Maximum number of chats to cache in memory
            cleanup_interval_hours: How often to run cleanup
        """
        self.default_window_size = default_window_size
        self.max_cached_chats = max_cached_chats
        self.memories: Dict[UUID, ConversationMemory] = {}
        self._lock = asyncio.Lock()
        
        logger.info(
            "ConversationMemoryManager initialized",
            window_size=default_window_size,
            max_cached=max_cached_chats,
        )
    
    async def get_memory(self, chat_id: UUID) -> ConversationMemory:
        """
        Get or create memory for a chat.
        
        Args:
            chat_id: The chat ID
            
        Returns:
            ConversationMemory for the chat
        """
        async with self._lock:
            if chat_id not in self.memories:
                self.memories[chat_id] = ConversationMemory(
                    chat_id=chat_id,
                    window_size=self.default_window_size,
                )
                
                # Cleanup if we're at capacity
                if len(self.memories) > self.max_cached_chats:
                    await self._cleanup_stale()
            
            return self.memories[chat_id]
    
    async def add_exchange(
        self,
        chat_id: UUID,
        user_message: str,
        assistant_message: str,
        mood: Optional[str] = None,
        topics: Optional[List[str]] = None,
        playlist_generated: bool = False,
        probed_user: bool = False,
    ) -> None:
        """
        Add a message exchange to memory.
        
        Args:
            chat_id: The chat ID
            user_message: The user's message
            assistant_message: The assistant's response
            mood: Detected mood (if any)
            topics: Topics mentioned (if any)
            playlist_generated: Whether a playlist was generated
            probed_user: Whether we asked a clarifying question
        """
        memory = await self.get_memory(chat_id)
        memory.add_user_message(user_message)
        memory.add_assistant_message(assistant_message)
        memory.update_context(
            mood=mood,
            topics=topics,
            playlist_generated=playlist_generated,
            probed_user=probed_user,
        )
    
    async def get_context_for_chat(self, chat_id: UUID) -> str:
        """
        Get the context string for a chat.
        
        Args:
            chat_id: The chat ID
            
        Returns:
            Context string for LLM consumption
        """
        memory = await self.get_memory(chat_id)
        return memory.get_context_prompt()
    
    async def get_recent_messages(
        self,
        chat_id: UUID,
        limit: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """
        Get recent messages for a chat.
        
        Args:
            chat_id: The chat ID
            limit: Optional limit on messages
            
        Returns:
            List of message dicts
        """
        memory = await self.get_memory(chat_id)
        return memory.get_messages(limit)
    
    async def _cleanup_stale(self) -> None:
        """Remove stale memories to free up space."""
        stale_ids = [
            chat_id for chat_id, memory in self.memories.items()
            if memory.is_stale()
        ]
        
        for chat_id in stale_ids:
            del self.memories[chat_id]
        
        # If still over capacity, remove oldest
        if len(self.memories) > self.max_cached_chats:
            sorted_by_age = sorted(
                self.memories.items(),
                key=lambda x: x[1].last_updated,
            )
            to_remove = len(self.memories) - self.max_cached_chats
            for chat_id, _ in sorted_by_age[:to_remove]:
                del self.memories[chat_id]
        
        if stale_ids:
            logger.info(
                "Cleaned up stale conversation memories",
                removed=len(stale_ids),
                remaining=len(self.memories),
            )
    
    async def clear_chat_memory(self, chat_id: UUID) -> None:
        """Clear memory for a specific chat."""
        async with self._lock:
            if chat_id in self.memories:
                del self.memories[chat_id]


# Singleton instance
_memory_manager: Optional[ConversationMemoryManager] = None


def get_conversation_memory_manager() -> ConversationMemoryManager:
    """Get or create the conversation memory manager singleton."""
    global _memory_manager
    if _memory_manager is None:
        _memory_manager = ConversationMemoryManager()
    return _memory_manager
