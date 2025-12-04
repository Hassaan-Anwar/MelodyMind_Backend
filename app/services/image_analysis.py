"""
Image analysis service using Gemini Vision API.

Provides AI-powered image analysis to extract emotional context,
mood, setting, and descriptive keywords for music recommendation.
"""
import asyncio
import json
import base64
import io
from typing import Dict, Any, Optional
from PIL import Image as PILImage

import google.generativeai as genai
import httpx

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class ImageAnalysisResult:
    """Result of image analysis containing extracted features."""
    
    def __init__(self, data: Dict[str, Any]):
        self.description: str = data.get('description', '')
        self.mood: str = data.get('mood', 'neutral')  # Text description instead of numeric
        self.energy: Optional[float] = self._safe_float(data.get('energy', 5)) / 10.0  # Normalize to 0-1
        self.valence: Optional[float] = self._safe_float(data.get('valence', 5)) / 10.0  # Normalize to 0-1
        self.sentiment: Optional[str] = data.get('sentiment', 'neutral')  # Added
        self.sentiment_score: Optional[float] = self._safe_float(data.get('sentiment_score', 0.5))  # Added
        self.setting: str = data.get('setting', '')
        self.keywords: list = data.get('keywords', [])
        self.objects: list = data.get('objects', [])  # Added
        self.colors: list = data.get('colors', [])  # Added
        self.color_palette: str = data.get('color_palette', '')
        self.music_query: str = data.get('music_query', '')  # Added
        self.raw_response: str = data.get('raw_response', '')  # Store raw LLM response
        self.raw_data: Dict[str, Any] = data
    
    def _safe_float(self, value: Any, default: float = 5.0) -> float:
        """Safely convert value to float."""
        try:
            return float(value)
        except (TypeError, ValueError):
            return default
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'description': self.description,
            'mood': self.mood,
            'energy': self.energy,
            'valence': self.valence,
            'sentiment': self.sentiment,
            'sentiment_score': self.sentiment_score,
            'setting': self.setting,
            'keywords': self.keywords,
            'objects': self.objects,
            'colors': self.colors,
            'color_palette': self.color_palette,
            'music_query': self.music_query,
            'raw_response': self.raw_response,
            'raw_data': self.raw_data
        }
    
    def generate_music_query(self) -> str:
        """Generate a semantic search query for music recommendation."""
        # Return pre-generated query if available
        if self.music_query:
            return self.music_query
        
        # Create query based on analysis results
        query_parts = []
        
        # Add mood
        if self.mood:
            query_parts.append(str(self.mood))
        
        # Add energy descriptors
        if self.energy is not None:
            if self.energy >= 0.7:
                query_parts.append("energetic upbeat")
            elif self.energy <= 0.3:
                query_parts.append("calm relaxing")
            else:
                query_parts.append("moderate tempo")
        
        # Add emotional valence
        if self.valence is not None:
            if self.valence >= 0.7:
                query_parts.append("happy positive")
            elif self.valence <= 0.3:
                query_parts.append("melancholic introspective")
            else:
                query_parts.append("balanced emotional")
        
        # Add setting context
        if self.setting:
            query_parts.append(self.setting)
        
        # Add keywords (limit to top 3)
        if self.keywords:
            query_parts.extend(self.keywords[:3])
        
        return " ".join(query_parts)


class ImageAnalysisService:
    """Service for analyzing images using Gemini Vision API."""
    
    # Analysis prompt template
    ANALYSIS_PROMPT = """
    Analyze this image and provide a detailed analysis in JSON format with the following fields:

    1. "description": A detailed objective description of what you see in the image (2-3 sentences)
    2. "mood": Overall mood/emotional tone on a scale of 1-10 (1=very sad/dark, 10=very happy/bright)
    3. "energy": Energy level on a scale of 1-10 (1=very calm/peaceful, 10=very energetic/intense)
    4. "valence": Emotional valence on a scale of 1-10 (1=very negative, 10=very positive)
    5. "setting": Context/setting description (indoor/outdoor, time of day, activity, location type)
    6. "color_palette": Dominant colors and overall color scheme description
    7. "keywords": Array of 3-5 descriptive keywords that could be used for music matching (mood, genre, activity, atmosphere)

    Focus on emotional and atmospheric qualities that would be relevant for music recommendation.
    Respond ONLY with valid JSON, no other text.
    
    Example format:
    {
        "description": "A serene mountain landscape at sunset with golden light illuminating snow-capped peaks",
        "mood": 8,
        "energy": 4,
        "valence": 9,
        "setting": "outdoor mountain sunset peaceful",
        "color_palette": "warm golden orange purple mountain natural",
        "keywords": ["peaceful", "majestic", "sunset", "nature", "contemplative"]
    }
    """
    
    def __init__(self):
        """Initialize the image analysis service."""
        self._initialized = False
        self._client = None
    
    async def initialize(self) -> None:
        """Initialize Gemini client with API key."""
        if self._initialized:
            return
        
        try:
            genai.configure(api_key=settings.gemini_api_key)
            self._client = genai.GenerativeModel('models/gemini-2.5-flash')
            self._initialized = True
            logger.info("Image analysis service initialized with Gemini Vision")
        except Exception as e:
            logger.error("Failed to initialize image analysis service", error=str(e))
            raise
    
    async def analyze_image_from_url(self, image_url: str) -> ImageAnalysisResult:
        """
        Analyze an image from a URL.
        
        Args:
            image_url: URL of the image to analyze
            
        Returns:
            ImageAnalysisResult containing analysis data
        """
        await self.initialize()
        
        try:
            # Download image from URL
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.get(image_url)
                response.raise_for_status()
                image_data = response.content
            
            return await self._analyze_image_data(image_data)
            
        except Exception as e:
            logger.error("Failed to analyze image from URL", url=image_url, error=str(e))
            raise
    
    async def analyze_image_from_bytes(self, image_data: bytes) -> ImageAnalysisResult:
        """
        Analyze an image from bytes.
        
        Args:
            image_data: Raw image bytes
            
        Returns:
            ImageAnalysisResult containing analysis data
        """
        await self.initialize()
        return await self._analyze_image_data(image_data)
    
    async def _analyze_image_data(self, image_data: bytes) -> ImageAnalysisResult:
        """
        Internal method to analyze image data.
        
        Args:
            image_data: Raw image bytes
            
        Returns:
            ImageAnalysisResult containing analysis data
        """
        try:
            # Validate and process image
            image = PILImage.open(io.BytesIO(image_data))
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize if too large (Gemini has size limits)
            max_size = 1024
            if max(image.size) > max_size:
                image.thumbnail((max_size, max_size), PILImage.Resampling.LANCZOS)
            
            # Convert back to bytes
            img_buffer = io.BytesIO()
            image.save(img_buffer, format='JPEG', quality=85)
            processed_image_data = img_buffer.getvalue()
            
            # Prepare image for Gemini
            image_part = {
                "mime_type": "image/jpeg",
                "data": processed_image_data
            }
            
            # Send to Gemini Vision
            logger.info("Sending image to Gemini Vision API for analysis")
            
            response = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self._client.generate_content([self.ANALYSIS_PROMPT, image_part])
            )
            
            # Parse response
            response_text = response.text.strip()
            logger.debug("Gemini Vision raw response", response=response_text[:500])
            
            # Try to extract JSON from response, but don't fail if it's not valid
            analysis_data = {}
            json_parsed = False
            
            try:
                # Extract JSON from response (in case there's extra text)
                json_start = response_text.find('{')
                json_end = response_text.rfind('}') + 1
                
                if json_start != -1 and json_end > 0:
                    json_text = response_text[json_start:json_end]
                    analysis_data = json.loads(json_text)
                    json_parsed = True
                    logger.info("Successfully parsed JSON from Gemini response")
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning(f"Could not parse JSON from Gemini response: {e}. Using text fallback.")
            
            # If JSON parsing failed, create basic analysis from text
            if not json_parsed:
                # Extract basic info from text response
                analysis_data = {
                    'description': response_text[:500],  # Use first 500 chars as description
                    'mood': self._extract_mood_from_text(response_text),
                    'energy': 5,
                    'valence': 5,
                    'sentiment': 'neutral',
                    'sentiment_score': 0.5,
                    'setting': '',
                    'keywords': self._extract_keywords_from_text(response_text),
                    'objects': [],
                    'colors': [],
                    'color_palette': '',
                    'music_query': '',
                    'raw_response': response_text
                }
            else:
                # Store raw response even if JSON parsed
                analysis_data['raw_response'] = response_text
            
            # Validate required fields
            required_fields = ['description', 'mood', 'energy', 'valence', 'setting', 'keywords']
            for field in required_fields:
                if field not in analysis_data:
                    logger.warning(f"Missing field {field} in analysis, using default")
                    if field in ['mood', 'energy', 'valence']:
                        analysis_data[field] = 5
                    elif field == 'keywords':
                        analysis_data[field] = []
                    else:
                        analysis_data[field] = ""
            
            # Ensure numeric fields are integers
            for field in ['mood', 'energy', 'valence']:
                if isinstance(analysis_data[field], (int, float)):
                    analysis_data[field] = max(1, min(10, int(analysis_data[field])))
                else:
                    analysis_data[field] = 5
            
            # Ensure keywords is a list
            if not isinstance(analysis_data['keywords'], list):
                analysis_data['keywords'] = []
            
            result = ImageAnalysisResult(analysis_data)
            
            logger.info(
                "Image analysis completed",
                mood=result.mood,
                energy=result.energy,
                valence=result.valence,
                keywords=result.keywords[:3],
                description_length=len(result.description)
            )
            
            return result
            
        except json.JSONDecodeError as e:
            logger.error("Failed to parse Gemini Vision response as JSON", error=str(e), response=response_text[:500])
            # Return fallback result
            return ImageAnalysisResult({
                'description': 'Image analysis failed - could not parse response',
                'mood': 5,
                'energy': 5,
                'valence': 5,
                'setting': 'unknown',
                'keywords': ['visual', 'image'],
                'color_palette': 'mixed colors'
            })
            
        except Exception as e:
            logger.error("Failed to analyze image with Gemini Vision", error=str(e))
            # Return fallback result
            return ImageAnalysisResult({
                'description': 'Image analysis failed due to technical error',
                'mood': 5,
                'energy': 5,
                'valence': 5,
                'setting': 'unknown',
                'keywords': ['visual', 'content'],
                'color_palette': 'various colors'
            })


    def _extract_mood_from_text(self, text: str) -> str:
        """Extract mood from text response as fallback."""
        text_lower = text.lower()
        mood_keywords = {
            'happy': ['happy', 'joyful', 'cheerful', 'bright', 'uplifting'],
            'sad': ['sad', 'melancholic', 'somber', 'dark', 'gloomy'],
            'calm': ['calm', 'peaceful', 'serene', 'relaxing', 'tranquil'],
            'energetic': ['energetic', 'dynamic', 'vibrant', 'lively', 'intense'],
            'mysterious': ['mysterious', 'enigmatic', 'haunting', 'eerie'],
        }
        
        for mood, keywords in mood_keywords.items():
            if any(kw in text_lower for kw in keywords):
                return mood
        
        return 'neutral'
    
    def _extract_keywords_from_text(self, text: str) -> list:
        """Extract potential keywords from text response."""
        # Simple keyword extraction - take first few descriptive words
        words = text.lower().split()
        # Filter out common words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'is', 'are', 'was', 'were'}
        keywords = [w for w in words if len(w) > 3 and w not in stop_words]
        return keywords[:5]  # Return first 5 meaningful words


# Global service instance
_image_analysis_service: Optional[ImageAnalysisService] = None


def get_image_analysis_service() -> ImageAnalysisService:
    """Get the global image analysis service instance."""
    global _image_analysis_service
    if _image_analysis_service is None:
        _image_analysis_service = ImageAnalysisService()
    return _image_analysis_service