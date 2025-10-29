"""
Google Gemini API Client
Wrapper for interacting with Gemini Pro model
"""

import os
from typing import Optional, Dict
import google.generativeai as genai
from config import GOOGLE_API_KEY, GEMINI_MODEL, TEMPERATURE, MAX_TOKENS


class GeminiClient:
    """Client for interacting with Google Gemini API"""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Gemini client
        
        Args:
            api_key: Google API key (uses environment variable if not provided)
        """
        self.api_key = api_key or GOOGLE_API_KEY
        
        if not self.api_key:
            raise ValueError(
                "Google API key not found. Please set GOOGLE_API_KEY in your .env file"
            )
        
        # Configure the API
        genai.configure(api_key=self.api_key)
        
        # Initialize the model
        self.model = genai.GenerativeModel(GEMINI_MODEL)
        
        # Generation config
        self.generation_config = {
            'temperature': TEMPERATURE,
            'max_output_tokens': MAX_TOKENS,
        }
    
    def generate_response(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None
    ) -> str:
        """
        Generate a response from Gemini
        
        Args:
            prompt: The prompt to send to the model
            system_instruction: Optional system instruction
            temperature: Optional temperature override
            
        Returns:
            Generated text response
        """
        try:
            # Create generation config
            config = self.generation_config.copy()
            if temperature is not None:
                config['temperature'] = temperature
            
            # Create model with system instruction if provided
            if system_instruction:
                model = genai.GenerativeModel(
                    GEMINI_MODEL,
                    system_instruction=system_instruction
                )
            else:
                model = self.model
            
            # Generate response
            response = model.generate_content(
                prompt,
                generation_config=config
            )
            
            return response.text
        
        except Exception as e:
            raise Exception(f"Error generating response from Gemini: {str(e)}")
    
    def fact_check(self, text: str, system_prompt: str) -> str:
        """
        Perform fact-checking using Gemini
        
        Args:
            text: Text to fact-check
            system_prompt: System prompt for fact-checking
            
        Returns:
            Fact-check analysis
        """
        return self.generate_response(
            prompt=text,
            system_instruction=system_prompt,
            temperature=0.3  # Low temperature for factual analysis
        )
    
    def generate_explanation(self, prompt: str) -> str:
        """
        Generate a human-readable explanation
        
        Args:
            prompt: Prompt for explanation generation
            
        Returns:
            Generated explanation
        """
        return self.generate_response(
            prompt=prompt,
            temperature=0.5  # Slightly higher for more natural language
        )
    
    def analyze_sentiment(self, text: str) -> Dict[str, any]:
        """
        Analyze sentiment of text using Gemini
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment analysis results
        """
        prompt = f"""Analyze the sentiment and emotional tone of the following text.

Text: "{text}"

Provide:
1. Overall sentiment: [POSITIVE/NEGATIVE/NEUTRAL]
2. Emotional intensity: [LOW/MEDIUM/HIGH]
3. Manipulation indicators: [YES/NO]
4. Brief reasoning

Format your response as:
SENTIMENT: [value]
INTENSITY: [value]
MANIPULATION: [value]
REASONING: [brief explanation]"""

        try:
            response = self.generate_response(prompt, temperature=0.2)
            
            # Parse response
            lines = response.strip().split('\n')
            result = {
                'sentiment': 'NEUTRAL',
                'intensity': 'MEDIUM',
                'manipulation': False,
                'reasoning': '',
                'raw_response': response
            }
            
            for line in lines:
                if 'SENTIMENT:' in line:
                    result['sentiment'] = line.split(':', 1)[1].strip()
                elif 'INTENSITY:' in line:
                    result['intensity'] = line.split(':', 1)[1].strip()
                elif 'MANIPULATION:' in line:
                    manip = line.split(':', 1)[1].strip()
                    result['manipulation'] = 'YES' in manip.upper()
                elif 'REASONING:' in line:
                    result['reasoning'] = line.split(':', 1)[1].strip()
            
            return result
        
        except Exception as e:
            return {
                'sentiment': 'NEUTRAL',
                'intensity': 'MEDIUM',
                'manipulation': False,
                'reasoning': f'Error: {str(e)}',
                'error': str(e)
            }
    
    def health_check(self) -> bool:
        """
        Check if the API is accessible
        
        Returns:
            True if API is accessible, False otherwise
        """
        try:
            response = self.generate_response("Say 'OK'")
            return len(response) > 0
        except:
            return False
