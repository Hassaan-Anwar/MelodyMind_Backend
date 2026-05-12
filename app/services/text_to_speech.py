"""
Text-to-Speech service with Deepgram and multi-provider fallback support.

Provides audio synthesis capabilities for the voice mode pipeline.
"""
import asyncio
import base64
import io
from typing import Dict, List, Optional, Tuple

import httpx

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


# Voice personas (rebranded to remove DJ flair)
VOICE_PERSONAS = {
    "default": {
        "name": "Calm",
        "description": "Warm, balanced voice for general use",
        "deepgram_voice": "aura-2-thalia-en",
        "groq_voice": "Arista-PlayAI",
        "google_voice": "en-US-Neural2-D",
        "elevenlabs_voice": "Rachel",
    },
    "energetic": {
        "name": "Bright",
        "description": "Upbeat and present for higher energy",
        "deepgram_voice": "aura-2-apollo-en",
        "groq_voice": "Fritz-PlayAI",
        "google_voice": "en-US-Neural2-J",
        "elevenlabs_voice": "Clyde",
    },
    "soothing": {
        "name": "Soothing",
        "description": "Soft, gentle voice for support",
        "deepgram_voice": "aura-2-arcas-en",
        "groq_voice": "Celeste-PlayAI",
        "google_voice": "en-US-Neural2-F",
        "elevenlabs_voice": "Bella",
    },
    "friendly": {
        "name": "Friendly",
        "description": "Casual, conversational tone",
        "deepgram_voice": "aura-2-orion-en",
        "groq_voice": "Chip-PlayAI",
        "google_voice": "en-US-Neural2-A",
        "elevenlabs_voice": "Sam",
    },
}


class TextToSpeechError(Exception):
    """Custom exception for text-to-speech errors."""
    pass


class TextToSpeechService:
    """
    Service for converting text to speech.
    
    Primary: Deepgram Aura TTS
    Fallbacks: GROQ PlayAI, Google Cloud, ElevenLabs, gTTS
    
    Returns audio as bytes in MP3 or WAV format.
    """
    
    def __init__(self):
        """Initialize the text-to-speech service."""
        self._deepgram_api_key = settings.deepgram_api_key
        self._groq_client = None
        self._google_client = None
        self._elevenlabs_api_key = settings.elevenlabs_api_key if hasattr(settings, "elevenlabs_api_key") else None
        self._default_voice = "default"

        if self._deepgram_api_key:
            logger.info("Deepgram TTS configured")
        else:
            logger.debug("Deepgram TTS not configured")
        
        # Initialize GROQ client
        if settings.groq_api_key:
            try:
                from groq import AsyncGroq
                self._groq_client = AsyncGroq(api_key=settings.groq_api_key)
                logger.info("GROQ TTS client initialized")
            except Exception as e:
                logger.error("Failed to initialize GROQ client for TTS", error=str(e))
        
        # Initialize Google Cloud TTS client (optional fallback)
        self._init_google_tts()
    
    def _init_google_tts(self) -> None:
        """Initialize Google Cloud TTS client if credentials are available."""
        try:
            from google.cloud import texttospeech
            self._google_client = texttospeech.TextToSpeechAsyncClient()
            logger.info("Google Cloud TTS client initialized")
        except ImportError:
            logger.debug("Google Cloud TTS not installed, skipping")
        except Exception as e:
            logger.debug("Google Cloud TTS not configured", error=str(e))
    
    @property
    def is_available(self) -> bool:
        """Check if the service is available."""
        return (
            bool(self._deepgram_api_key)
            or self._groq_client is not None
            or self._google_client is not None
            or bool(self._elevenlabs_api_key)
        )
    
    @property
    def available_voices(self) -> List[Dict[str, str]]:
        """Get list of available voice personas."""
        return [
            {
                "id": key,
                **{
                    k: v
                    for k, v in value.items()
                    if k not in {"deepgram_voice", "groq_voice", "google_voice", "elevenlabs_voice"}
                },
            }
            for key, value in VOICE_PERSONAS.items()
        ]
    
    def _get_voice_config(self, voice: str) -> Dict[str, str]:
        """Get voice configuration by persona ID."""
        return VOICE_PERSONAS.get(voice, VOICE_PERSONAS["default"])
    
    async def synthesize(
        self,
        text: str,
        voice: str = "default",
        output_format: str = "mp3",
    ) -> bytes:
        """
        Synthesize text to speech.
        
        Args:
            text: Text to convert to speech
            voice: Voice persona ID (default, energetic, soothing, friendly)
            output_format: Output audio format (mp3 or wav)
            
        Returns:
            Audio data as bytes
            
        Raises:
            TextToSpeechError: If synthesis fails
        """
        if not text:
            raise TextToSpeechError("No text provided for synthesis")
        
        if not self.is_available:
            raise TextToSpeechError("Text-to-speech service is not available")
        
        # Get voice configuration
        voice_config = self._get_voice_config(voice)
        
        # Try Deepgram first
        if self._deepgram_api_key:
            try:
                return await self._synthesize_deepgram(text, voice_config, output_format)
            except Exception as e:
                logger.warning("Deepgram TTS failed, trying GROQ", error=str(e))

        # Fallback to GROQ
        if self._groq_client:
            try:
                return await self._synthesize_groq(text, voice_config, output_format)
            except Exception as e:
                logger.warning("GROQ TTS failed, trying fallback", error=str(e))
        
        # Fallback to Google Cloud TTS
        if self._google_client:
            try:
                return await self._synthesize_google(text, voice_config, output_format)
            except Exception as e:
                logger.warning("Google TTS failed, trying ElevenLabs", error=str(e))

        # Fallback to ElevenLabs if configured
        if self._elevenlabs_api_key:
            try:
                return await self._synthesize_elevenlabs(text, voice_config, output_format)
            except Exception as e:
                logger.warning("ElevenLabs TTS failed, trying gTTS", error=str(e))

        # Final fallback: gTTS (requires internet, no auth)
        try:
            return await self._synthesize_gtts(text, output_format)
        except Exception as e:
            logger.error("gTTS fallback failed", error=str(e))
            raise TextToSpeechError("All TTS providers failed")
        
        raise TextToSpeechError("No TTS providers available")
    
    async def _synthesize_groq(
        self,
        text: str,
        voice_config: Dict[str, str],
        output_format: str,
    ) -> bytes:
        """Synthesize using GROQ PlayAI TTS."""
        voice_name = voice_config.get("groq_voice", "Arista-PlayAI")
        
        # GROQ TTS API call
        response = await self._groq_client.audio.speech.create(
            model="playai-tts",
            voice=voice_name,
            input=text,
            response_format=output_format,
        )
        
        # Read the response content
        audio_bytes = b""
        async for chunk in response.iter_bytes():
            audio_bytes += chunk
        
        logger.debug(
            "GROQ TTS synthesis complete",
            voice=voice_name,
            text_length=len(text),
            audio_size=len(audio_bytes),
        )
        
        return audio_bytes

    async def _synthesize_deepgram(
        self,
        text: str,
        voice_config: Dict[str, str],
        output_format: str,
    ) -> bytes:
        """Synthesize using Deepgram Aura TTS."""
        if not self._deepgram_api_key:
            raise TextToSpeechError("Deepgram API key not configured")

        model = voice_config.get("deepgram_voice", "aura-2-thalia-en")
        params = {"model": model}

        if output_format == "mp3":
            params["encoding"] = "mp3"
        else:
            params["encoding"] = "linear16"
            params["container"] = "wav"

        headers = {
            "Authorization": f"Token {self._deepgram_api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://api.deepgram.com/v1/speak",
                params=params,
                headers=headers,
                json={"text": text},
            )

            if response.status_code >= 400:
                raise TextToSpeechError(
                    f"Deepgram TTS error {response.status_code}: {response.text}"
                )

            audio_bytes = response.content

        logger.debug(
            "Deepgram TTS synthesis complete",
            voice=model,
            text_length=len(text),
            audio_size=len(audio_bytes),
        )

        return audio_bytes
    
    async def _synthesize_google(
        self,
        text: str,
        voice_config: Dict[str, str],
        output_format: str,
    ) -> bytes:
        """Synthesize using Google Cloud TTS."""
        from google.cloud import texttospeech
        
        voice_name = voice_config.get("google_voice", "en-US-Neural2-D")
        
        # Determine audio encoding
        audio_encoding = (
            texttospeech.AudioEncoding.MP3
            if output_format == "mp3"
            else texttospeech.AudioEncoding.LINEAR16
        )
        
        # Build synthesis request
        synthesis_input = texttospeech.SynthesisInput(text=text)
        
        voice = texttospeech.VoiceSelectionParams(
            language_code="en-US",
            name=voice_name,
        )
        
        audio_config = texttospeech.AudioConfig(
            audio_encoding=audio_encoding,
            speaking_rate=1.0,
            pitch=0.0,
        )
        
        # Call API
        response = await self._google_client.synthesize_speech(
            input=synthesis_input,
            voice=voice,
            audio_config=audio_config,
        )
        
        logger.debug(
            "Google TTS synthesis complete",
            voice=voice_name,
            text_length=len(text),
            audio_size=len(response.audio_content),
        )
        
        return response.audio_content

    async def _synthesize_gtts(
        self,
        text: str,
        output_format: str,
    ) -> bytes:
        """Final fallback using gTTS (Google translate TTS)."""
        try:
            from gtts import gTTS
        except ImportError as e:
            raise TextToSpeechError("gTTS not installed") from e

        loop = asyncio.get_event_loop()

        def _generate_bytes() -> bytes:
            tts = gTTS(text=text, lang="en")
            buf = io.BytesIO()
            tts.write_to_fp(buf)
            return buf.getvalue()

        audio_bytes = await loop.run_in_executor(None, _generate_bytes)
        return audio_bytes

    async def _synthesize_elevenlabs(
        self,
        text: str,
        voice_config: Dict[str, str],
        output_format: str,
    ) -> bytes:
        """Synthesize using ElevenLabs if GROQ and Google fail."""
        if not self._elevenlabs_api_key:
            raise TextToSpeechError("ElevenLabs API key not configured")

        voice_name = voice_config.get("elevenlabs_voice", "Rachel")
        model_id = "eleven_flash_v2"  # lightweight, fast model

        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_name}"
        headers = {
            "xi-api-key": self._elevenlabs_api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg" if output_format == "mp3" else "audio/wav",
        }
        payload = {
            "text": text,
            "model_id": model_id,
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.5,
            },
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise TextToSpeechError(f"ElevenLabs TTS error {resp.status_code}: {resp.text}")
            return resp.content
    
    async def synthesize_with_emotion(
        self,
        text: str,
        detected_emotion: str,
        output_format: str = "mp3",
    ) -> bytes:
        """
        Synthesize text with emotion-appropriate voice.
        
        Automatically selects voice based on detected emotion.
        
        Args:
            text: Text to synthesize
            detected_emotion: Detected user emotion (sad, happy, anxious, etc.)
            output_format: Output audio format
            
        Returns:
            Audio data as bytes
        """
        # Map emotions to voice personas (aimed at support/neutral, not hype)
        emotion_voice_map = {
            "sad": "soothing",
            "depressed": "soothing",
            "anxious": "soothing",
            "stressed": "soothing",
            "happy": "energetic",
            "excited": "energetic",
            "energetic": "energetic",
            "neutral": "default",
            "tired": "soothing",
            "angry": "default",
            "frustrated": "default",
        }
        
        voice = emotion_voice_map.get(detected_emotion.lower(), "default")
        return await self.synthesize(text, voice, output_format)
    
    def estimate_duration(self, text: str) -> float:
        """
        Estimate the duration of synthesized speech in seconds.
        
        Uses average speaking rate of ~150 words per minute.
        
        Args:
            text: Text to estimate duration for
            
        Returns:
            Estimated duration in seconds
        """
        words = len(text.split())
        # Average speaking rate: 150 words per minute = 2.5 words per second
        return words / 2.5


# Singleton instance
_tts_service: Optional[TextToSpeechService] = None


def get_text_to_speech_service() -> TextToSpeechService:
    """
    Get the text-to-speech service singleton.
    
    Returns:
        TextToSpeechService instance
    """
    global _tts_service
    if _tts_service is None:
        _tts_service = TextToSpeechService()
    return _tts_service
