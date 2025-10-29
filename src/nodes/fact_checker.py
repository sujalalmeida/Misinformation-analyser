"""
Fact Checker Node
Uses Gemini to analyze factual accuracy
"""

from typing import Dict, Any
from src.models.gemini_client import GeminiClient
from src.utils.prompts import (
    FACT_CHECK_SYSTEM_PROMPT,
    create_fact_check_prompt
)
import re


def fact_check_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Perform fact-checking using LLM
    
    Args:
        state: Current workflow state
        
    Returns:
        Updated state with fact-check results
    """
    # Check if preprocessing was successful
    if not state.get('preprocessing_complete', False):
        state['fact_check_complete'] = False
        return state
    
    # Initialize Gemini client
    try:
        gemini = GeminiClient()
    except Exception as e:
        state['error'] = f"Failed to initialize Gemini client: {str(e)}"
        state['fact_check_complete'] = False
        return state
    
    # Get preprocessed text and features
    text = state.get('model_text', '')
    text_features = state.get('text_features', {})
    
    # Create fact-checking prompt
    prompt = create_fact_check_prompt(text, text_features)
    
    # Perform fact-check
    try:
        fact_check_response = gemini.generate_response(
            prompt=prompt,
            system_instruction=FACT_CHECK_SYSTEM_PROMPT,
            temperature=0.2  # Low temperature for factual analysis
        )
        
        # Parse the response
        parsed_result = parse_fact_check_response(fact_check_response)
        
        # Get sentiment analysis
        sentiment = gemini.analyze_sentiment(text)
        
        # Update state
        state.update({
            'fact_check_response': fact_check_response,
            'fact_check_parsed': parsed_result,
            'sentiment_analysis': sentiment,
            'fact_check_complete': True
        })
        
    except Exception as e:
        state['error'] = f"Fact-checking failed: {str(e)}"
        state['fact_check_complete'] = False
        
        # Provide fallback analysis
        state['fact_check_parsed'] = {
            'verdict': 'UNCERTAIN',
            'confidence': 'LOW',
            'reasoning': 'Unable to complete fact-check due to API error'
        }
        state['sentiment_analysis'] = {
            'sentiment': 'NEUTRAL',
            'intensity': 'MEDIUM',
            'manipulation': False
        }
    
    return state


def parse_fact_check_response(response: str) -> Dict[str, Any]:
    """
    Parse the structured fact-check response
    
    Args:
        response: Raw LLM response
        
    Returns:
        Dictionary with parsed components
    """
    result = {
        'verdict': 'UNCERTAIN',
        'confidence': 'MEDIUM',
        'reasoning': '',
        'claims_identified': [],
        'logical_issues': [],
        'raw_response': response
    }
    
    # Extract verdict
    verdict_match = re.search(
        r'FINAL VERDICT:\s*\[?(FACTUAL|MISLEADING|MISINFORMATION)\]?',
        response,
        re.IGNORECASE
    )
    if verdict_match:
        result['verdict'] = verdict_match.group(1).upper()
    
    # Extract confidence
    confidence_match = re.search(
        r'CONFIDENCE:\s*\[?(HIGH|MEDIUM|LOW)\]?',
        response,
        re.IGNORECASE
    )
    if confidence_match:
        result['confidence'] = confidence_match.group(1).upper()
    
    # Extract reasoning
    reasoning_match = re.search(
        r'REASONING:\s*\n?(.*?)(?:\n\n|\Z)',
        response,
        re.IGNORECASE | re.DOTALL
    )
    if reasoning_match:
        result['reasoning'] = reasoning_match.group(1).strip()
    
    # Extract claims
    claims_match = re.search(
        r'CLAIMS IDENTIFIED:\s*\n(.*?)(?=\n\n[A-Z]|\Z)',
        response,
        re.IGNORECASE | re.DOTALL
    )
    if claims_match:
        claims_text = claims_match.group(1).strip()
        result['claims_identified'] = [
            c.strip('- ').strip()
            for c in claims_text.split('\n')
            if c.strip()
        ]
    
    # Extract logical issues
    logic_match = re.search(
        r'LOGICAL ISSUES:\s*\n(.*?)(?=\n\n[A-Z]|\Z)',
        response,
        re.IGNORECASE | re.DOTALL
    )
    if logic_match:
        logic_text = logic_match.group(1).strip()
        result['logical_issues'] = [
            l.strip('- ').strip()
            for l in logic_text.split('\n')
            if l.strip()
        ]
    
    return result


def convert_verdict_to_score(verdict: str, confidence: str) -> float:
    """
    Convert verdict and confidence to numerical score
    
    Args:
        verdict: FACTUAL, MISLEADING, or MISINFORMATION
        confidence: HIGH, MEDIUM, or LOW
        
    Returns:
        Score from 0-100 (higher = more likely misinformation)
    """
    # Base scores
    verdict_scores = {
        'MISINFORMATION': 85,
        'MISLEADING': 60,
        'FACTUAL': 15,
        'UNCERTAIN': 50
    }
    
    # Confidence modifiers
    confidence_modifiers = {
        'HIGH': 1.0,
        'MEDIUM': 0.8,
        'LOW': 0.6
    }
    
    base_score = verdict_scores.get(verdict.upper(), 50)
    modifier = confidence_modifiers.get(confidence.upper(), 0.8)
    
    # For FACTUAL, inverse the logic (lower score with high confidence)
    if verdict.upper() == 'FACTUAL':
        final_score = base_score * (2 - modifier)  # High confidence = lower score
    else:
        final_score = base_score * modifier
    
    return round(min(100, max(0, final_score)), 2)
