"""
Smart Query Optimizer - Generates optimized search queries for music discovery.

Instead of embedding raw user text directly, this service uses the LLM to generate
structured, semantically-rich search queries that better match our music database.
"""
import json
from typing import Any, Dict, List, Optional
from dataclasses import dataclass

from app.services.llm import LLMService, get_llm_service
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class OptimizedQuery:
    """Represents an optimized search query with structured attributes."""
    
    # Primary search query (most important for embedding)
    primary_query: str
    
    # Additional search variations for broader coverage
    alternative_queries: List[str]
    
    # Structured attributes for filtering/ranking
    mood: Optional[str] = None
    energy: Optional[str] = None  # low, medium, high
    tempo: Optional[str] = None   # slow, moderate, fast
    genre_hints: Optional[List[str]] = None
    era: Optional[str] = None     # 60s, 70s, 80s, 90s, 2000s, 2010s, 2020s
    instrumentation: Optional[List[str]] = None
    vocal_style: Optional[str] = None  # male, female, mixed, instrumental
    
    # Original context for debugging
    original_request: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_query": self.primary_query,
            "alternative_queries": self.alternative_queries,
            "mood": self.mood,
            "energy": self.energy,
            "tempo": self.tempo,
            "genre_hints": self.genre_hints,
            "era": self.era,
            "instrumentation": self.instrumentation,
            "vocal_style": self.vocal_style,
            "original_request": self.original_request,
        }


QUERY_OPTIMIZATION_PROMPT = """You are a music search query optimizer. Your job is to convert user requests into optimized search queries that will work well with a music database using semantic embeddings.

Given a user's music request, generate:
1. A PRIMARY QUERY: A descriptive phrase (10-20 words) that captures the musical essence, mood, and style. Focus on sonic/musical characteristics rather than abstract emotions.
2. ALTERNATIVE QUERIES: 2-3 alternative phrasings that might match different songs in the database.
3. STRUCTURED ATTRIBUTES: Extract any detectable attributes.

IMPORTANT GUIDELINES:
- Convert emotional requests into musical terms (e.g., "I'm sad" → "melancholic slow ballads with gentle piano")
- Include genre hints when possible (pop, rock, jazz, electronic, hip-hop, R&B, indie, classical, etc.)
- Describe the sonic qualities: tempo, instrumentation, vocal style, production style
- If the user mentions specific artists, include style descriptors similar to those artists
- For vague requests, create rich, descriptive queries that capture multiple possible interpretations

Respond in valid JSON format only:
{{
    "primary_query": "descriptive musical search phrase",
    "alternative_queries": ["alternative 1", "alternative 2"],
    "mood": "detected mood or null",
    "energy": "low/medium/high or null",
    "tempo": "slow/moderate/fast or null",
    "genre_hints": ["genre1", "genre2"] or null,
    "era": "decade like 80s, 90s, 2000s or null",
    "instrumentation": ["instrument1", "instrument2"] or null,
    "vocal_style": "male/female/mixed/instrumental or null"
}}

USER REQUEST: {user_request}

CONTEXT (if available): {context}

Respond with JSON only, no explanation:"""


class QueryOptimizer:
    """
    Service for optimizing search queries using LLM intelligence.
    
    Converts natural language music requests into structured, 
    semantically-rich queries optimized for vector search.
    """
    
    def __init__(self, llm_service: Optional[LLMService] = None):
        self.llm = llm_service or get_llm_service()
        logger.info("QueryOptimizer initialized")
    
    async def optimize_query(
        self,
        user_request: str,
        context: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> OptimizedQuery:
        """
        Optimize a user's music request into structured search queries.
        
        Args:
            user_request: The raw user request/query
            context: Optional additional context (mood, conversation summary, etc.)
            conversation_history: Optional recent conversation for context
            
        Returns:
            OptimizedQuery with primary query, alternatives, and attributes
        """
        try:
            # Build context string
            context_str = context or ""
            if conversation_history:
                # Add recent conversation for context
                recent = conversation_history[-3:] if len(conversation_history) > 3 else conversation_history
                history_str = " | ".join([
                    f"{msg['role']}: {msg['content'][:100]}" 
                    for msg in recent
                ])
                if context_str:
                    context_str = f"{context_str} | Recent conversation: {history_str}"
                else:
                    context_str = f"Recent conversation: {history_str}"
            
            if not context_str:
                context_str = "No additional context available"
            
            # Generate optimized query using LLM
            prompt = QUERY_OPTIMIZATION_PROMPT.format(
                user_request=user_request,
                context=context_str,
            )
            
            response = await self.llm.generate(
                messages=[{"role": "user", "content": prompt}],
                system_prompt="You are a music search query optimizer. Respond only with valid JSON.",
                temperature=0.3,  # Lower temperature for more consistent formatting
                max_tokens=500,
            )
            
            # Parse JSON response
            try:
                # Clean response - remove markdown code blocks if present
                clean_response = response.strip()
                if clean_response.startswith("```json"):
                    clean_response = clean_response[7:]
                if clean_response.startswith("```"):
                    clean_response = clean_response[3:]
                if clean_response.endswith("```"):
                    clean_response = clean_response[:-3]
                clean_response = clean_response.strip()
                
                data = json.loads(clean_response)
                
                return OptimizedQuery(
                    primary_query=data.get("primary_query", user_request),
                    alternative_queries=data.get("alternative_queries", []),
                    mood=data.get("mood"),
                    energy=data.get("energy"),
                    tempo=data.get("tempo"),
                    genre_hints=data.get("genre_hints"),
                    era=data.get("era"),
                    instrumentation=data.get("instrumentation"),
                    vocal_style=data.get("vocal_style"),
                    original_request=user_request,
                )
                
            except json.JSONDecodeError as e:
                logger.warning(
                    "Failed to parse LLM response as JSON, using fallback",
                    error=str(e),
                    response=response[:200],
                )
                return self._create_fallback_query(user_request)
                
        except Exception as e:
            logger.error("Query optimization failed", error=str(e))
            return self._create_fallback_query(user_request)
    
    def _create_fallback_query(self, user_request: str) -> OptimizedQuery:
        """Create a basic query when optimization fails."""
        # Simple keyword enhancement for common patterns
        enhanced = user_request.lower()
        
        # Detect and enhance common patterns
        mood_hints = []
        if any(word in enhanced for word in ["sad", "cry", "heartbreak", "miss"]):
            mood_hints.append("melancholic slow emotional ballad")
        elif any(word in enhanced for word in ["happy", "joy", "celebrate", "party"]):
            mood_hints.append("upbeat energetic feel-good pop")
        elif any(word in enhanced for word in ["relax", "chill", "calm", "sleep"]):
            mood_hints.append("calm ambient relaxing instrumental")
        elif any(word in enhanced for word in ["workout", "gym", "run", "exercise"]):
            mood_hints.append("high energy fast tempo workout motivation")
        elif any(word in enhanced for word in ["focus", "study", "work", "concentrate"]):
            mood_hints.append("ambient focus concentration instrumental")
        
        # Combine original with hints
        if mood_hints:
            primary = f"{user_request} - {mood_hints[0]}"
        else:
            primary = user_request
        
        return OptimizedQuery(
            primary_query=primary,
            alternative_queries=[user_request],
            original_request=user_request,
        )
    
    async def optimize_for_mood(
        self,
        mood: str,
        energy_level: Optional[float] = None,
        valence: Optional[float] = None,
    ) -> OptimizedQuery:
        """
        Generate optimized queries based on detected mood parameters.
        
        Args:
            mood: Primary mood descriptor
            energy_level: 0.0-1.0 scale (0=calm, 1=energetic)
            valence: 0.0-1.0 scale (0=negative, 1=positive)
            
        Returns:
            OptimizedQuery optimized for the mood
        """
        # Build a detailed request from mood parameters
        energy_desc = "calm low-energy" if energy_level and energy_level < 0.4 else \
                      "high-energy upbeat" if energy_level and energy_level > 0.7 else \
                      "moderate tempo"
        
        valence_desc = "melancholic introspective" if valence and valence < 0.4 else \
                       "uplifting positive" if valence and valence > 0.7 else \
                       "emotionally balanced"
        
        request = f"Music that feels {mood}, {energy_desc}, {valence_desc}"
        
        return await self.optimize_query(
            user_request=request,
            context=f"Mood: {mood}, Energy: {energy_level}, Valence: {valence}",
        )


# Singleton instance
_query_optimizer: Optional[QueryOptimizer] = None


def get_query_optimizer() -> QueryOptimizer:
    """Get or create the query optimizer singleton."""
    global _query_optimizer
    if _query_optimizer is None:
        _query_optimizer = QueryOptimizer()
    return _query_optimizer
