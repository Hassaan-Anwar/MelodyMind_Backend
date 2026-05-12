"""
Speech-to-Text service using GROQ Whisper API.

Provides audio transcription capabilities for the voice mode pipeline.
"""
import asyncio
import io
import tempfile
from pathlib import Path
from typing import Optional

from groq import AsyncGroq

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

# Supported audio formats and their MIME types
SUPPORTED_FORMATS = {
    "webm": "audio/webm",
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "m4a": "audio/m4a",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
}


class SpeechToTextError(Exception):
    """Custom exception for speech-to-text errors."""
    pass


class SpeechToTextService:
    """
    Service for converting speech to text using GROQ Whisper API.
    
    Uses whisper-large-v3 model for high-quality transcription
    with support for multiple audio formats.
    """
    
    def __init__(self):
        """Initialize the speech-to-text service."""
        self._client: Optional[AsyncGroq] = None
        self._model = "whisper-large-v3"
        
        if settings.groq_api_key:
            try:
                self._client = AsyncGroq(api_key=settings.groq_api_key)
                logger.info("Speech-to-text service initialized with GROQ Whisper")
            except Exception as e:
                logger.error("Failed to initialize GROQ client for STT", error=str(e))
        else:
            logger.warning("GROQ_API_KEY not configured, speech-to-text disabled")
    
    @property
    def is_available(self) -> bool:
        """Check if the service is available."""
        return self._client is not None
    
    def _validate_format(self, format: str) -> str:
        """
        Validate and normalize audio format.
        
        Args:
            format: Audio format string (e.g., 'webm', 'mp3')
            
        Returns:
            Normalized format string
            
        Raises:
            SpeechToTextError: If format is not supported
        """
        format_lower = format.lower().strip(".")
        if format_lower not in SUPPORTED_FORMATS:
            supported = ", ".join(SUPPORTED_FORMATS.keys())
            raise SpeechToTextError(
                f"Unsupported audio format: {format}. Supported formats: {supported}"
            )
        return format_lower
    
    async def transcribe(
        self,
        audio_bytes: bytes,
        format: str = "webm",
        language: Optional[str] = None,
    ) -> str:
        """
        Transcribe audio to text.
        
        Args:
            audio_bytes: Raw audio data as bytes
            format: Audio format (webm, mp3, wav, m4a, ogg, flac)
            language: Optional language code (e.g., 'en', 'es')
            
        Returns:
            Transcribed text
            
        Raises:
            SpeechToTextError: If transcription fails
        """
        if not self._client:
            raise SpeechToTextError("Speech-to-text service is not available")
        
        if not audio_bytes:
            raise SpeechToTextError("No audio data provided")
        
        # Validate format
        format = self._validate_format(format)
        
        try:
            # Create a temporary file for the audio
            # GROQ API requires a file-like object with a name
            suffix = f".{format}"
            
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
                tmp_file.write(audio_bytes)
                tmp_path = tmp_file.name
            
            try:
                # Open the file for reading
                with open(tmp_path, "rb") as audio_file:
                    # Call GROQ Whisper API with text format response
                    transcription = await self._client.audio.transcriptions.create(
                        file=(f"audio{suffix}", audio_file),
                        model=self._model,
                        language=language,
                        response_format="text",
                    )
                
                # Handle both string and object responses
                # response_format="text" should return string, but handle gracefully
                if isinstance(transcription, str):
                    text = transcription.strip()
                elif hasattr(transcription, 'text'):
                    # If it's an object with .text attribute, use that
                    text = transcription.text.strip() if transcription.text else ""
                else:
                    # Fallback: convert to string
                    text = str(transcription).strip()
                
                if not text:
                    raise SpeechToTextError("Transcription returned empty text")
                
                logger.debug(
                    "Audio transcribed successfully",
                    format=format,
                    text_length=len(text),
                )
                
                return text
                
            finally:
                # Clean up temp file
                try:
                    Path(tmp_path).unlink()
                except Exception:
                    pass
                    
        except SpeechToTextError:
            raise
        except Exception as e:
            logger.error("Transcription failed", error=str(e), format=format, error_type=type(e).__name__)
            raise SpeechToTextError(f"Failed to transcribe audio: {str(e)}")
    
    async def transcribe_stream(
        self,
        audio_stream,
        format: str = "webm",
        language: Optional[str] = None,
    ) -> str:
        """
        Transcribe audio from a stream.
        
        Args:
            audio_stream: Async iterator yielding audio chunks
            format: Audio format
            language: Optional language code
            
        Returns:
            Transcribed text
        """
        # Collect all chunks
        chunks = []
        async for chunk in audio_stream:
            chunks.append(chunk)
        
        audio_bytes = b"".join(chunks)
        return await self.transcribe(audio_bytes, format, language)


# Singleton instance
_stt_service: Optional[SpeechToTextService] = None


def get_speech_to_text_service() -> SpeechToTextService:
    """
    Get the speech-to-text service singleton.
    
    Returns:
        SpeechToTextService instance
    """
    global _stt_service
    if _stt_service is None:
        _stt_service = SpeechToTextService()
    return _stt_service
