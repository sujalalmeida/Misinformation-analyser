"""
Preprocessing Node
Cleans and prepares text for analysis
"""

from typing import Dict, Any
from src.utils.text_processor import (
    clean_text,
    extract_text_features,
    preprocess_for_model,
    extract_urls
)
from src.utils.pattern_detector import analyze_all_patterns
from config import MAX_INPUT_LENGTH, MIN_INPUT_LENGTH


def preprocess_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Preprocess input text
    
    Args:
        state: Current workflow state containing 'text' key
        
    Returns:
        Updated state with preprocessing results
    """
    # Get input text
    raw_text = state.get('text', '')
    
    # Validate input
    if not raw_text or len(raw_text) < MIN_INPUT_LENGTH:
        state['error'] = f"Input text too short. Minimum {MIN_INPUT_LENGTH} characters required."
        state['preprocessing_complete'] = False
        return state
    
    if len(raw_text) > MAX_INPUT_LENGTH:
        state['error'] = f"Input text too long. Maximum {MAX_INPUT_LENGTH} characters allowed."
        state['preprocessing_complete'] = False
        return state
    
    # Clean text
    cleaned_text = clean_text(raw_text)
    
    # Extract features
    text_features = extract_text_features(cleaned_text)
    
    # Analyze patterns
    pattern_analysis = analyze_all_patterns(cleaned_text)
    
    # Prepare text for model
    model_ready_text = preprocess_for_model(cleaned_text)
    
    # Extract URLs separately for verification
    urls = extract_urls(raw_text)
    
    # Update state
    state.update({
        'original_text': raw_text,
        'cleaned_text': cleaned_text,
        'model_text': model_ready_text,
        'text_features': text_features,
        'pattern_analysis': pattern_analysis,
        'urls': urls,
        'preprocessing_complete': True,
        'error': None
    })
    
    return state


def validate_input(text: str) -> tuple[bool, str]:
    """
    Validate input text
    
    Args:
        text: Input text to validate
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not text or not text.strip():
        return False, "Input text cannot be empty"
    
    if len(text) < MIN_INPUT_LENGTH:
        return False, f"Input text too short. Minimum {MIN_INPUT_LENGTH} characters required."
    
    if len(text) > MAX_INPUT_LENGTH:
        return False, f"Input text too long. Maximum {MAX_INPUT_LENGTH} characters allowed."
    
    return True, ""
