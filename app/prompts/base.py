"""
Prompt management utilities for loading and formatting YAML prompts.
"""
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from app.utils.logger import get_logger

logger = get_logger(__name__)

# Path to prompts directory
PROMPTS_DIR = Path(__file__).parent


class PromptManager:
    """
    Manager for loading and formatting YAML prompts.
    
    Provides methods to load prompts by mode (text/voice) and inject
    dynamic context into prompt templates.
    """
    
    def __init__(self):
        """Initialize the prompt manager and load all prompts."""
        self._prompts: Dict[str, Dict[str, Any]] = {}
        self._load_all_prompts()
    
    def _load_all_prompts(self) -> None:
        """Load all YAML prompt files from the prompts directory."""
        prompt_files = ["system.yaml", "text_mode.yaml", "voice_mode.yaml", "image_mode.yaml"]
        
        for filename in prompt_files:
            filepath = PROMPTS_DIR / filename
            if filepath.exists():
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        name = filename.replace(".yaml", "")
                        self._prompts[name] = yaml.safe_load(f)
                        logger.debug(f"Loaded prompt file: {filename}")
                except Exception as e:
                    logger.error(f"Failed to load prompt file {filename}", error=str(e))
            else:
                logger.warning(f"Prompt file not found: {filepath}")
    
    def get_system_context(self) -> Dict[str, Any]:
        """
        Get the shared system context and persona configuration.
        
        Returns:
            Dictionary containing system prompts and persona configuration
        """
        return self._prompts.get("system", {})
    
    def get_prompt_by_mode(self, mode: str) -> Dict[str, Any]:
        """
        Get the prompt configuration for a specific mode.
        
        Args:
            mode: Either 'text' or 'voice'
            
        Returns:
            Dictionary containing mode-specific prompts
        """
        mode_key = f"{mode}_mode"
        if mode_key not in self._prompts:
            logger.warning(f"Unknown mode: {mode}, falling back to text_mode")
            mode_key = "text_mode"
        
        return self._prompts.get(mode_key, {})
    
    def get_system_prompt(self, mode: str) -> str:
        """
        Get the complete system prompt for a given mode.
        
        Combines the shared system context with mode-specific instructions.
        
        Args:
            mode: Either 'text' or 'voice'
            
        Returns:
            Complete system prompt string
        """
        # Get system context
        system_context = self.get_system_context()
        
        # Get mode-specific prompt
        mode_prompts = self.get_prompt_by_mode(mode)
        
        # Build the complete system prompt
        parts = []
        
        # Add persona
        persona = system_context.get("persona", {})
        if persona:
            parts.append(f"# {persona.get('name', 'MelodyMind')}")
            parts.append(f"Role: {persona.get('role', 'AI Music Curator')}")
            if persona.get("description"):
                parts.append(persona["description"])
        
        # Add emotional intelligence guidelines
        if system_context.get("emotional_intelligence_guidelines"):
            parts.append("\n## Emotional Intelligence")
            parts.append(system_context["emotional_intelligence_guidelines"])
        
        # Add mode-specific system prompt
        if mode_prompts.get("system_prompt"):
            parts.append("\n## Mode-Specific Instructions")
            parts.append(mode_prompts["system_prompt"])
        
        # Add output format guidelines
        if system_context.get("output_format_guidelines"):
            parts.append("\n## Output Guidelines")
            parts.append(system_context["output_format_guidelines"])
        
        return "\n".join(parts)
    
    def format_prompt(
        self,
        template: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Format a prompt template with dynamic context variables.
        
        Args:
            template: The prompt template string with {variable} placeholders
            context: Dictionary of variables to substitute
            
        Returns:
            Formatted prompt string
        """
        if context is None:
            context = {}
        
        try:
            return template.format(**context)
        except KeyError as e:
            logger.warning(f"Missing template variable: {e}")
            # Return template with missing variables intact
            return template
    
    def get_error_prompt(self, error_type: str, mode: str = "text") -> str:
        """
        Get an error handling prompt for a specific error type.
        
        Args:
            error_type: Type of error (e.g., 'no_context', 'clarification_needed')
            mode: The current mode
            
        Returns:
            Error handling prompt string
        """
        mode_prompts = self.get_prompt_by_mode(mode)
        error_handling = mode_prompts.get("error_handling", {})
        
        return error_handling.get(error_type, "I'm not sure I understood. Could you tell me more?")
    
    def get_examples(self, mode: str) -> list:
        """
        Get example conversations for a specific mode.
        
        Args:
            mode: Either 'text' or 'voice'
            
        Returns:
            List of example conversation dictionaries
        """
        mode_prompts = self.get_prompt_by_mode(mode)
        return mode_prompts.get("examples", [])
    
    def reload_prompts(self) -> None:
        """Reload all prompts from disk. Useful for development."""
        self._prompts.clear()
        self._load_all_prompts()
        logger.info("Prompts reloaded")


@lru_cache()
def get_prompt_manager() -> PromptManager:
    """
    Get a cached PromptManager instance.
    
    Returns:
        Singleton PromptManager instance
    """
    return PromptManager()
