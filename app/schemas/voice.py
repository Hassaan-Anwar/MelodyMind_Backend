"""
Schemas for the voice mode pipeline.
"""
import base64
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class AudioFormat(str, Enum):
    """Supported audio formats."""
    
    WEBM = "webm"
    MP3 = "mp3"
    WAV = "wav"
    M4A = "m4a"
    OGG = "ogg"


class VoicePersona(str, Enum):
    """Available voice personas."""
    
    DEFAULT = "default"
    ENERGETIC = "energetic"
    SOOTHING = "soothing"
    FRIENDLY = "friendly"


class ConversationPhaseEnum(str, Enum):
    """Phases of a voice conversation."""
    
    GREETING = "greeting"
    EXPLORATION = "exploration"
    DEEPENING = "deepening"
    TRANSITION = "transition"
    MUSIC_READY = "music_ready"
    LISTENING = "listening"


class VoiceSessionCreate(BaseModel):
    """Request to create a new voice session."""
    
    voice_persona: Optional[VoicePersona] = Field(
        default=None,
        description="Voice persona to use for TTS. If not provided, will cycle through available personas."
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional metadata for the session"
    )


class VoiceSessionResponse(BaseModel):
    """Response containing voice session information."""
    
    session_id: UUID = Field(..., description="Unique session identifier")
    created_at: datetime = Field(..., description="When the session was created")
    phase: ConversationPhaseEnum = Field(..., description="Current conversation phase")
    voice_persona: str = Field(..., description="Active voice persona")
    greeting_text: str = Field(..., description="Greeting message text")
    greeting_audio: str = Field(..., description="Base64 encoded greeting audio")
    audio_format: AudioFormat = Field(
        default=AudioFormat.MP3,
        description="Format of the audio data"
    )


class VoiceSessionStatus(BaseModel):
    """Status of a voice session."""
    
    session_id: UUID = Field(..., description="Session identifier")
    is_active: bool = Field(..., description="Whether session is active")
    phase: ConversationPhaseEnum = Field(..., description="Current conversation phase")
    message_count: int = Field(..., description="Number of messages exchanged")
    playlists_suggested: int = Field(..., description="Number of playlists suggested")
    created_at: datetime = Field(..., description="Session creation time")
    last_activity: datetime = Field(..., description="Last activity timestamp")
    ready_for_music: bool = Field(..., description="Whether ready to suggest music")
    emotional_context: Dict[str, Any] = Field(
        default_factory=dict,
        description="Detected emotional context"
    )


class VoicePlaylistSong(BaseModel):
    """A song in a voice-generated playlist."""
    
    id: str = Field(..., description="Song identifier")
    title: str = Field(..., description="Song title")
    artist: str = Field(..., description="Artist name")
    album: Optional[str] = Field(None, description="Album name")
    spotify_uri: Optional[str] = Field(None, description="Spotify URI")
    preview_url: Optional[str] = Field(None, description="Audio preview URL")


class VoicePlaylist(BaseModel):
    """A playlist generated during voice interaction."""
    
    title: str = Field(..., description="Playlist title")
    description: str = Field(..., description="Playlist description")
    songs: List[VoicePlaylistSong] = Field(
        default_factory=list,
        description="Songs in the playlist"
    )
    mood: Optional[str] = Field(None, description="Detected mood")


class VoiceMessageRequest(BaseModel):
    """Request for processing a voice message.
    
    Note: The actual audio is sent as multipart/form-data,
    not in this schema. This is used for additional parameters.
    """
    
    audio_format: AudioFormat = Field(
        default=AudioFormat.WEBM,
        description="Format of the uploaded audio"
    )
    include_transcript: bool = Field(
        default=True,
        description="Whether to include transcript in response"
    )
    output_format: AudioFormat = Field(
        default=AudioFormat.MP3,
        description="Desired format for response audio"
    )


class VoiceMessageResponse(BaseModel):
    """Response from processing a voice message."""
    
    session_id: UUID = Field(..., description="Session identifier")
    transcript: Optional[str] = Field(
        None,
        description="Transcribed user message"
    )
    response_text: str = Field(..., description="Agent response text")
    response_audio: str = Field(..., description="Base64 encoded response audio")
    audio_format: AudioFormat = Field(..., description="Format of the audio")
    audio_duration_estimate: float = Field(
        ...,
        description="Estimated audio duration in seconds"
    )
    playlist: Optional[VoicePlaylist] = Field(
        None,
        description="Generated playlist if applicable"
    )
    phase: ConversationPhaseEnum = Field(..., description="Current conversation phase")
    ready_for_music: bool = Field(
        ...,
        description="Whether the session is ready for music suggestions"
    )
    processing_time_ms: int = Field(..., description="Total processing time")


class VoiceSessionEnd(BaseModel):
    """Response when ending a voice session."""
    
    session_id: UUID = Field(..., description="Session that was ended")
    duration_seconds: float = Field(..., description="Total session duration")
    message_count: int = Field(..., description="Total messages exchanged")
    playlists_suggested: int = Field(..., description="Total playlists suggested")
    summary: Optional[str] = Field(
        None,
        description="Optional session summary"
    )


class VoiceError(BaseModel):
    """Error response for voice endpoints."""
    
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Human-readable error message")
    session_id: Optional[UUID] = Field(None, description="Related session if applicable")


class VoicePersonaInfo(BaseModel):
    """Information about a voice persona."""
    
    id: str = Field(..., description="Persona identifier")
    name: str = Field(..., description="Display name")
    description: str = Field(..., description="Persona description")


class VoiceCapabilities(BaseModel):
    """Response showing voice service capabilities."""
    
    stt_available: bool = Field(..., description="Speech-to-text available")
    tts_available: bool = Field(..., description="Text-to-speech available")
    supported_input_formats: List[AudioFormat] = Field(
        ...,
        description="Supported input audio formats"
    )
    supported_output_formats: List[AudioFormat] = Field(
        ...,
        description="Supported output audio formats"
    )
    available_personas: List[VoicePersonaInfo] = Field(
        ...,
        description="Available voice personas"
    )
    max_audio_duration_seconds: int = Field(
        default=60,
        description="Maximum input audio duration"
    )
