"""
Voice mode routes for MelodyMind.

Provides endpoints for:
- Voice session management
- Audio message processing (STT -> Agent -> TTS)
- Session status and cleanup
"""
import base64
import time
from datetime import datetime
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.voice_agent import VoiceDJAgent, get_voice_dj_agent
from app.database import get_db
from app.models.user import User
from app.schemas.voice import (
    AudioFormat,
    ConversationPhaseEnum,
    VoiceCapabilities,
    VoiceError,
    VoiceMessageResponse,
    VoicePersona,
    VoicePersonaInfo,
    VoicePlaylist,
    VoicePlaylistSong,
    VoiceSessionCreate,
    VoiceSessionEnd,
    VoiceSessionResponse,
    VoiceSessionStatus,
)
from app.services.speech_to_text import (
    SpeechToTextError,
    SpeechToTextService,
    get_speech_to_text_service,
)
from app.services.text_to_speech import (
    TextToSpeechError,
    TextToSpeechService,
    get_text_to_speech_service,
)
from app.services.voice_session import (
    ConversationPhase,
    VoiceSessionManager,
    get_voice_session_manager,
)
from app.utils.dependencies import get_current_user
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/voice", tags=["voice"])

# Maximum audio file size (10MB)
MAX_AUDIO_SIZE = 10 * 1024 * 1024


def _convert_phase(phase: ConversationPhase) -> ConversationPhaseEnum:
    """Convert internal phase enum to API enum."""
    return ConversationPhaseEnum(phase.value)


@router.get("/capabilities", response_model=VoiceCapabilities)
async def get_voice_capabilities(
    stt_service: SpeechToTextService = Depends(get_speech_to_text_service),
    tts_service: TextToSpeechService = Depends(get_text_to_speech_service),
) -> VoiceCapabilities:
    """
    Get voice service capabilities.
    
    Returns information about available services, supported formats,
    and voice personas.
    """
    return VoiceCapabilities(
        stt_available=stt_service.is_available,
        tts_available=tts_service.is_available,
        supported_input_formats=[
            AudioFormat.WEBM,
            AudioFormat.MP3,
            AudioFormat.WAV,
            AudioFormat.M4A,
            AudioFormat.OGG,
        ],
        supported_output_formats=[AudioFormat.MP3, AudioFormat.WAV],
        available_personas=[
            VoicePersonaInfo(id=v["id"], name=v["name"], description=v["description"])
            for v in tts_service.available_voices
        ],
        max_audio_duration_seconds=60,
    )


# ============================================================================
# Transcription-only endpoint (for chat voice input)
# ============================================================================

from pydantic import BaseModel

class TranscriptionResponse(BaseModel):
    """Response for transcription-only endpoint."""
    transcript: str
    language: Optional[str] = None


@router.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio(
    audio: UploadFile = File(..., description="Audio file to transcribe"),
    audio_format: AudioFormat = Form(default=AudioFormat.M4A),
    current_user: User = Depends(get_current_user),
    stt_service: SpeechToTextService = Depends(get_speech_to_text_service),
) -> TranscriptionResponse:
    """
    Transcribe audio to text (no AI response).
    
    This is a simpler endpoint for converting voice to text,
    useful for chat voice input where you just need the transcription.
    """
    # Validate file size
    content = await audio.read()
    if len(content) > MAX_AUDIO_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Audio file too large. Maximum size is {MAX_AUDIO_SIZE // (1024*1024)}MB",
        )
    
    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty audio file",
        )
    
    try:
        # Force English transcription to avoid incorrect language detection
        transcript = await stt_service.transcribe(
            audio_bytes=content,
            format=audio_format.value,
            language="en",  # Force English
        )
        
        if not transcript or not transcript.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Could not transcribe audio. Please speak clearly and try again.",
            )
        
        logger.info(
            "Audio transcribed successfully",
            user_id=str(current_user.id),
            transcript_length=len(transcript),
        )
        
        return TranscriptionResponse(transcript=transcript.strip())
        
    except SpeechToTextError as e:
        logger.error("Transcription failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Transcription service error. Please try again.",
        )


@router.post("/session/start", response_model=VoiceSessionResponse)
async def start_voice_session(
    request: VoiceSessionCreate = None,
    current_user: User = Depends(get_current_user),
    session_manager: VoiceSessionManager = Depends(get_voice_session_manager),
    voice_agent: VoiceDJAgent = Depends(get_voice_dj_agent),
    tts_service: TextToSpeechService = Depends(get_text_to_speech_service),
) -> VoiceSessionResponse:
    """
    Start a new voice session.
    
    Creates a new voice session and returns a greeting audio message.
    If the user already has an active session, it will be ended first.
    """
    if request is None:
        request = VoiceSessionCreate()
    
    try:
        # Determine voice persona - cycle through if not specified
        if request.voice_persona:
            selected_persona = request.voice_persona.value
        else:
            # Get user's current session count to cycle through personas
            user_session = await session_manager.get_user_session(current_user.id)
            all_personas = [p.value for p in VoicePersona]
            
            # Use a combination of user ID hash and session count to cycle deterministically
            persona_index = (hash(str(current_user.id)) + 
                           (user_session.message_count if user_session else 0)) % len(all_personas)
            selected_persona = all_personas[persona_index]
            logger.info(
                "Auto-selecting voice persona",
                user_id=str(current_user.id),
                persona=selected_persona,
            )
        
        # Create new session
        session = await session_manager.create_session(
            user_id=current_user.id,
            voice_persona=selected_persona,
        )
        
        # Generate greeting
        greeting_text = await voice_agent.generate_greeting(session)
        
        # Synthesize greeting audio
        try:
            greeting_audio_bytes = await tts_service.synthesize(
                text=greeting_text,
                voice=session.voice_persona,
                output_format="mp3",
            )
            greeting_audio = base64.b64encode(greeting_audio_bytes).decode("utf-8")
        except TextToSpeechError as e:
            logger.warning("TTS failed for greeting", error=str(e))
            greeting_audio = ""
        
        logger.info(
            "Voice session started",
            session_id=str(session.id),
            user_id=str(current_user.id),
        )
        
        return VoiceSessionResponse(
            session_id=session.id,
            created_at=session.created_at,
            phase=_convert_phase(session.phase),
            voice_persona=session.voice_persona,
            greeting_text=greeting_text,
            greeting_audio=greeting_audio,
            audio_format=AudioFormat.MP3,
        )
        
    except Exception as e:
        logger.error("Failed to start voice session", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start voice session",
        )


@router.post("/session/{session_id}/message", response_model=VoiceMessageResponse)
async def process_voice_message(
    session_id: UUID,
    audio: UploadFile = File(..., description="Audio file to transcribe"),
    audio_format: str = Form(default="webm", description="Format of the audio file"),
    output_format: str = Form(default="mp3", description="Desired output audio format"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    session_manager: VoiceSessionManager = Depends(get_voice_session_manager),
    voice_agent: VoiceDJAgent = Depends(get_voice_dj_agent),
    stt_service: SpeechToTextService = Depends(get_speech_to_text_service),
    tts_service: TextToSpeechService = Depends(get_text_to_speech_service),
) -> VoiceMessageResponse:
    """
    Process a voice message in an active session.
    
    1. Transcribes the audio to text
    2. Processes the message through the voice agent
    3. Synthesizes the response to audio
    4. Returns transcript, response text, audio, and optional playlist
    """
    start_time = time.time()
    
    # Get session
    session = await session_manager.get_session(session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Voice session not found or expired",
        )
    
    # Verify session belongs to user
    if session.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Session does not belong to current user",
        )
    
    # Read and validate audio file
    try:
        audio_bytes = await audio.read()
        
        if len(audio_bytes) > MAX_AUDIO_SIZE:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Audio file too large. Maximum size: {MAX_AUDIO_SIZE // (1024*1024)}MB",
            )
        
        if len(audio_bytes) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Empty audio file",
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to read audio file", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to read audio file",
        )
    
    # Transcribe audio
    try:
        transcript = await stt_service.transcribe(
            audio_bytes=audio_bytes,
            format=audio_format,
            language="en",  # enforce English transcription
        )
        
        if not transcript:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not transcribe audio. Please speak clearly and try again.",
            )
            
    except SpeechToTextError as e:
        logger.error("Transcription failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )
    
    # Process message through voice agent
    try:
        response_text, playlist = await voice_agent.process_message(
            session=session,
            user_message=transcript,
            db=db,
        )
    except Exception as e:
        logger.error("Agent processing failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process message",
        )
    
    # Refresh session to get updated state
    session = await session_manager.get_session(session_id)
    
    # Synthesize response audio
    try:
        # Always use the user-selected voice persona to avoid switching mid-session
        chosen_voice = session.voice_persona if session else "default"
        response_audio_bytes = await tts_service.synthesize(
            text=response_text,
            voice=chosen_voice,
            output_format=output_format,
        )
        
        response_audio = base64.b64encode(response_audio_bytes).decode("utf-8")
        audio_duration = tts_service.estimate_duration(response_text)
        
    except TextToSpeechError as e:
        logger.error("TTS failed", error=str(e))
        # Return text response even if TTS fails
        response_audio = ""
        audio_duration = 0.0
    
    # Convert playlist if present
    voice_playlist = None
    if playlist:
        voice_playlist = VoicePlaylist(
            title=playlist.title,
            description=playlist.description,
            songs=[
                VoicePlaylistSong(
                    id=song.id,
                    title=song.title,
                    artist=song.artist,
                    album=song.album,
                    spotify_uri=song.spotify_uri,
                    preview_url=song.preview_url,
                )
                for song in playlist.songs
            ],
            mood=playlist.mood,
        )
    
    processing_time = int((time.time() - start_time) * 1000)
    
    # Auto-start playback if a playlist with Spotify URI is returned and user is connected
    if voice_playlist and voice_playlist.songs and current_user.spotify_access_token:
        first_track = voice_playlist.songs[0]
        if first_track.spotify_uri:
            try:
                from app.services.spotify import get_spotify_service
                spotify_service = get_spotify_service()
                await spotify_service.play_track(
                    db=db,
                    user_id=current_user.id,
                    track_uri=first_track.spotify_uri,
                )
                logger.info(
                    "Auto-started Spotify playback",
                    session_id=str(session_id),
                    track_uri=first_track.spotify_uri,
                )
            except Exception as e:
                logger.warning(
                    "Failed to auto-start playback",
                    session_id=str(session_id),
                    error=str(e),
                )
    
    logger.info(
        "Voice message processed",
        session_id=str(session_id),
        transcript_length=len(transcript),
        response_length=len(response_text),
        has_playlist=voice_playlist is not None,
        processing_time_ms=processing_time,
    )
    
    return VoiceMessageResponse(
        session_id=session_id,
        transcript=transcript,
        response_text=response_text,
        response_audio=response_audio,
        audio_format=AudioFormat(output_format),
        audio_duration_estimate=audio_duration,
        playlist=voice_playlist,
        phase=_convert_phase(session.phase) if session else ConversationPhaseEnum.GREETING,
        ready_for_music=session_manager.is_ready_for_music(session) if session else False,
        processing_time_ms=processing_time,
    )


@router.get("/session/{session_id}/status", response_model=VoiceSessionStatus)
async def get_session_status(
    session_id: UUID,
    current_user: User = Depends(get_current_user),
    session_manager: VoiceSessionManager = Depends(get_voice_session_manager),
) -> VoiceSessionStatus:
    """
    Get the current status of a voice session.
    """
    session = await session_manager.get_session(session_id)
    
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Voice session not found or expired",
        )
    
    if session.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Session does not belong to current user",
        )
    
    return VoiceSessionStatus(
        session_id=session.id,
        is_active=session.is_active,
        phase=_convert_phase(session.phase),
        message_count=session.message_count,
        playlists_suggested=session.playlists_suggested,
        created_at=session.created_at,
        last_activity=session.last_activity,
        ready_for_music=session_manager.is_ready_for_music(session),
        emotional_context={
            "primary_emotion": session.emotional_context.primary_emotion,
            "sentiment": session.emotional_context.sentiment,
            "needs_support": session.emotional_context.needs_support,
            "conversation_depth": session.emotional_context.conversation_depth,
        },
    )


@router.post("/session/{session_id}/end", response_model=VoiceSessionEnd)
async def end_voice_session(
    session_id: UUID,
    current_user: User = Depends(get_current_user),
    session_manager: VoiceSessionManager = Depends(get_voice_session_manager),
    voice_agent: VoiceDJAgent = Depends(get_voice_dj_agent),
) -> VoiceSessionEnd:
    """
    End a voice session and cleanup resources.
    """
    session = await session_manager.get_session(session_id)
    
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Voice session not found or already ended",
        )
    
    if session.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Session does not belong to current user",
        )
    
    # Generate summary before ending
    summary = await voice_agent.generate_session_summary(session)
    
    # Calculate duration
    duration_seconds = (datetime.utcnow() - session.created_at).total_seconds()
    
    # Store counts before ending
    message_count = session.message_count
    playlists_suggested = session.playlists_suggested
    
    # End the session
    await session_manager.end_session(session_id)
    
    logger.info(
        "Voice session ended by user",
        session_id=str(session_id),
        duration_seconds=duration_seconds,
    )
    
    return VoiceSessionEnd(
        session_id=session_id,
        duration_seconds=duration_seconds,
        message_count=message_count,
        playlists_suggested=playlists_suggested,
        summary=summary,
    )


@router.delete("/session/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_voice_session(
    session_id: UUID,
    current_user: User = Depends(get_current_user),
    session_manager: VoiceSessionManager = Depends(get_voice_session_manager),
) -> None:
    """
    Force delete a voice session (for cleanup/error recovery).
    """
    session = await session_manager.get_session(session_id)
    
    if session and session.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Session does not belong to current user",
        )
    
    await session_manager.end_session(session_id)
    logger.info("Voice session deleted", session_id=str(session_id))
