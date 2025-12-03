"""
LLM service with primary (Gemini) and fallback (GROQ) support.

Provides a unified interface for LLM interactions with automatic
failover, retry logic, and streaming support.
"""
import asyncio
import json
import re
from typing import Any, AsyncGenerator, Dict, List, Optional, Union

import google.generativeai as genai
from groq import AsyncGroq

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class LLMService:
    """
    Service for interacting with LLM providers.
    
    Primary: Google Gemini
    Fallback: GROQ (Llama/Mixtral)
    
    Supports both streaming and non-streaming responses.
    """
    
    def __init__(self):
        """Initialize LLM clients."""
        self._gemini_configured = False
        self._groq_client: Optional[AsyncGroq] = None
        
        # Configure Gemini
        if settings.gemini_api_key:
            try:
                genai.configure(api_key=settings.gemini_api_key)
                self._gemini_configured = True
                logger.info("Gemini API configured successfully")
            except Exception as e:
                logger.error("Failed to configure Gemini API", error=str(e))
        
        # Configure GROQ
        if settings.groq_api_key:
            try:
                self._groq_client = AsyncGroq(api_key=settings.groq_api_key)
                logger.info("GROQ client initialized successfully")
            except Exception as e:
                logger.error("Failed to initialize GROQ client", error=str(e))
    
    async def generate(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        use_fallback: bool = True,
    ) -> str:
        """
        Generate a response from the LLM.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            system_prompt: System prompt to use
            model: Specific model to use (overrides default)
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum tokens in response
            use_fallback: Whether to use fallback if primary fails
            
        Returns:
            Generated response text
        """
        # Try Gemini first
        if self._gemini_configured:
            try:
                response = await self._generate_gemini(
                    messages=messages,
                    system_prompt=system_prompt,
                    model=model or "gemini-1.5-flash",
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return response
            except Exception as e:
                logger.warning("Gemini generation failed, trying fallback", error=str(e))
                if not use_fallback:
                    raise
        
        # Fallback to GROQ
        if self._groq_client:
            try:
                response = await self._generate_groq(
                    messages=messages,
                    system_prompt=system_prompt,
                    model=model or "llama-3.3-70b-versatile",
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return response
            except Exception as e:
                logger.error("GROQ generation failed", error=str(e))
                raise
        
        raise RuntimeError("No LLM providers available")
    
    async def generate_stream(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> AsyncGenerator[str, None]:
        """
        Generate a streaming response from the LLM.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            system_prompt: System prompt to use
            model: Specific model to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            
        Yields:
            Response text chunks
        """
        # Try Gemini streaming first
        if self._gemini_configured:
            try:
                async for chunk in self._generate_gemini_stream(
                    messages=messages,
                    system_prompt=system_prompt,
                    model=model or "gemini-1.5-flash",
                    temperature=temperature,
                    max_tokens=max_tokens,
                ):
                    yield chunk
                return
            except Exception as e:
                logger.warning("Gemini streaming failed, trying fallback", error=str(e))
        
        # Fallback to GROQ streaming
        if self._groq_client:
            async for chunk in self._generate_groq_stream(
                messages=messages,
                system_prompt=system_prompt,
                model=model or "llama-3.3-70b-versatile",
                temperature=temperature,
                max_tokens=max_tokens,
            ):
                yield chunk
            return
        
        raise RuntimeError("No LLM providers available for streaming")
    
    async def _generate_gemini(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Generate response using Gemini."""
        # Create the model with system instruction
        generation_config = genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        
        gemini_model = genai.GenerativeModel(
            model_name=model,
            generation_config=generation_config,
            system_instruction=system_prompt,
        )
        
        # Convert messages to Gemini format
        gemini_messages = self._convert_to_gemini_format(messages)
        
        # Start chat and send messages
        chat = gemini_model.start_chat(history=gemini_messages[:-1] if len(gemini_messages) > 1 else [])
        
        # Send the last message
        last_message = gemini_messages[-1] if gemini_messages else {"parts": [""]}
        response = await asyncio.to_thread(
            chat.send_message,
            last_message["parts"][0] if isinstance(last_message.get("parts"), list) else last_message.get("parts", "")
        )
        
        return response.text
    
    async def _generate_gemini_stream(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> AsyncGenerator[str, None]:
        """Generate streaming response using Gemini."""
        generation_config = genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        
        gemini_model = genai.GenerativeModel(
            model_name=model,
            generation_config=generation_config,
            system_instruction=system_prompt,
        )
        
        gemini_messages = self._convert_to_gemini_format(messages)
        chat = gemini_model.start_chat(history=gemini_messages[:-1] if len(gemini_messages) > 1 else [])
        
        last_message = gemini_messages[-1] if gemini_messages else {"parts": [""]}
        content = last_message["parts"][0] if isinstance(last_message.get("parts"), list) else last_message.get("parts", "")
        
        response = await asyncio.to_thread(
            chat.send_message,
            content,
            stream=True
        )
        
        for chunk in response:
            if chunk.text:
                yield chunk.text
    
    async def _generate_groq(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Generate response using GROQ."""
        if not self._groq_client:
            raise RuntimeError("GROQ client not initialized")
        
        # Prepare messages with system prompt
        groq_messages = []
        if system_prompt:
            groq_messages.append({"role": "system", "content": system_prompt})
        
        groq_messages.extend(messages)
        
        response = await self._groq_client.chat.completions.create(
            model=model,
            messages=groq_messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        
        return response.choices[0].message.content
    
    async def _generate_groq_stream(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> AsyncGenerator[str, None]:
        """Generate streaming response using GROQ."""
        if not self._groq_client:
            raise RuntimeError("GROQ client not initialized")
        
        groq_messages = []
        if system_prompt:
            groq_messages.append({"role": "system", "content": system_prompt})
        
        groq_messages.extend(messages)
        
        stream = await self._groq_client.chat.completions.create(
            model=model,
            messages=groq_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    
    def _convert_to_gemini_format(
        self,
        messages: List[Dict[str, str]]
    ) -> List[Dict[str, Any]]:
        """Convert standard message format to Gemini format."""
        gemini_messages = []
        
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            # Gemini uses 'user' and 'model' instead of 'user' and 'assistant'
            gemini_role = "model" if role == "assistant" else "user"
            
            gemini_messages.append({
                "role": gemini_role,
                "parts": [content]
            })
        
        return gemini_messages


def extract_playlist_from_response(response: str) -> Optional[Dict[str, Any]]:
    """
    Extract playlist JSON from LLM response.
    
    The LLM may include a playlist block in the format:
    ```playlist
    {
        "title": "...",
        "description": "...",
        "generate": true,
        "query": "..."
    }
    ```
    
    Args:
        response: The full LLM response text
        
    Returns:
        Extracted playlist dictionary or None if not found
    """
    # Look for playlist code block
    playlist_pattern = r"```playlist\s*\n?(.*?)\n?```"
    match = re.search(playlist_pattern, response, re.DOTALL)
    
    if match:
        try:
            playlist_json = match.group(1).strip()
            playlist_data = json.loads(playlist_json)
            return playlist_data
        except json.JSONDecodeError as e:
            logger.warning("Failed to parse playlist JSON", error=str(e))
            return None
    
    return None


def remove_playlist_from_response(response: str) -> str:
    """
    Remove playlist JSON block from response, leaving just the conversational text.
    
    Args:
        response: The full LLM response text
        
    Returns:
        Response with playlist block removed
    """
    playlist_pattern = r"```playlist\s*\n?.*?\n?```"
    cleaned = re.sub(playlist_pattern, "", response, flags=re.DOTALL)
    return cleaned.strip()


# Singleton instance
_llm_service: Optional[LLMService] = None


def get_llm_service() -> LLMService:
    """
    Get the LLM service singleton.
    
    Returns:
        LLMService instance
    """
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service
