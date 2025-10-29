"""
Confidence Scorer Node
Calculates overall confidence score from multiple signals
"""

from typing import Dict, Any
from config import SCORING_WEIGHTS
from src.nodes.fact_checker import convert_verdict_to_score


def confidence_score_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calculate confidence score from all analysis components
    
    Args:
        state: Current workflow state
        
    Returns:
        Updated state with confidence scores
    """
    # Check if previous steps completed
    if not state.get('fact_check_complete', False):
        state['scoring_complete'] = False
        return state
    
    # Get analysis results
    fact_check = state.get('fact_check_parsed', {})
    pattern_analysis = state.get('pattern_analysis', {})
    sentiment = state.get('sentiment_analysis', {})
    text_features = state.get('text_features', {})
    
    # Calculate component scores
    scores = calculate_component_scores(
        fact_check,
        pattern_analysis,
        sentiment,
        text_features
    )
    
    # Calculate weighted overall score
    overall_score = calculate_weighted_score(scores)
    
    # Determine classification
    classification = determine_classification(overall_score)
    
    # Update state
    state.update({
        'component_scores': scores,
        'confidence_score': overall_score,
        'classification': classification,
        'scoring_complete': True
    })
    
    return state


def calculate_component_scores(
    fact_check: Dict[str, Any],
    pattern_analysis: Dict[str, Any],
    sentiment: Dict[str, Any],
    text_features: Dict[str, Any]
) -> Dict[str, float]:
    """
    Calculate individual component scores
    
    Args:
        fact_check: Fact-check results
        pattern_analysis: Pattern detection results
        sentiment: Sentiment analysis results
        text_features: Text features
        
    Returns:
        Dictionary of component scores (0-100)
    """
    scores = {}
    
    # 1. LLM Reasoning Score
    verdict = fact_check.get('verdict', 'UNCERTAIN')
    confidence = fact_check.get('confidence', 'MEDIUM')
    scores['llm_reasoning'] = convert_verdict_to_score(verdict, confidence)
    
    # 2. Pattern Detection Score
    scores['pattern_detection'] = pattern_analysis.get('overall_pattern_score', 50)
    
    # 3. Sentiment Analysis Score
    scores['sentiment_analysis'] = calculate_sentiment_score(sentiment)
    
    # 4. Linguistic Features Score
    scores['linguistic_features'] = calculate_linguistic_score(text_features)
    
    return scores


def calculate_sentiment_score(sentiment: Dict[str, Any]) -> float:
    """
    Calculate score based on sentiment analysis
    
    Args:
        sentiment: Sentiment analysis results
        
    Returns:
        Score from 0-100
    """
    base_score = 0
    
    # Sentiment contribution
    sentiment_type = sentiment.get('sentiment', 'NEUTRAL').upper()
    if sentiment_type == 'NEGATIVE':
        base_score += 30
    elif sentiment_type == 'POSITIVE':
        base_score += 10  # Overly positive can also indicate manipulation
    else:
        base_score += 5
    
    # Intensity contribution
    intensity = sentiment.get('intensity', 'MEDIUM').upper()
    if intensity == 'HIGH':
        base_score += 30
    elif intensity == 'MEDIUM':
        base_score += 15
    else:
        base_score += 5
    
    # Manipulation indicator
    if sentiment.get('manipulation', False):
        base_score += 40
    
    return min(100, base_score)


def calculate_linguistic_score(text_features: Dict[str, Any]) -> float:
    """
    Calculate score based on linguistic features
    
    Args:
        text_features: Text features dictionary
        
    Returns:
        Score from 0-100
    """
    score = 0
    
    # Check caps ratio (excessive caps = higher score)
    caps_ratio = text_features.get('caps_ratio', 0)
    if caps_ratio > 0.3:
        score += 40
    elif caps_ratio > 0.15:
        score += 25
    elif caps_ratio > 0.05:
        score += 10
    
    # Check punctuation patterns
    punctuation = text_features.get('punctuation', {})
    punct_count = sum([
        punctuation.get('multiple_exclamation', 0),
        punctuation.get('multiple_question', 0),
        punctuation.get('mixed_punctuation', 0)
    ])
    
    if punct_count > 5:
        score += 30
    elif punct_count > 2:
        score += 20
    elif punct_count > 0:
        score += 10
    
    # Check URL presence (can indicate clickbait)
    url_count = text_features.get('url_count', 0)
    if url_count > 3:
        score += 20
    elif url_count > 1:
        score += 10
    
    # Check text length (very short texts can be misleading)
    word_count = text_features.get('word_count', 0)
    if word_count < 20:
        score += 15
    
    return min(100, score)


def calculate_weighted_score(scores: Dict[str, float]) -> float:
    """
    Calculate weighted overall score
    
    Args:
        scores: Component scores dictionary
        
    Returns:
        Weighted overall score (0-100)
    """
    weighted_sum = 0
    
    for component, score in scores.items():
        weight = SCORING_WEIGHTS.get(component, 0)
        weighted_sum += score * weight
    
    return round(weighted_sum, 2)


def determine_classification(score: float) -> str:
    """
    Determine classification based on confidence score
    
    Args:
        score: Confidence score (0-100)
        
    Returns:
        Classification string
    """
    from config import MISINFORMATION_THRESHOLD, UNCERTAIN_THRESHOLD
    
    if score >= MISINFORMATION_THRESHOLD:
        return "MISINFORMATION"
    elif score >= UNCERTAIN_THRESHOLD:
        return "UNCERTAIN"
    else:
        return "FACTUAL"


def get_confidence_explanation(
    classification: str,
    score: float,
    component_scores: Dict[str, float]
) -> str:
    """
    Generate human-readable confidence explanation
    
    Args:
        classification: Final classification
        score: Overall confidence score
        component_scores: Individual component scores
        
    Returns:
        Explanation string
    """
    # Sort components by score
    sorted_components = sorted(
        component_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )
    
    top_components = sorted_components[:2]
    
    explanation = f"Classification: {classification} (Confidence: {score}/100)\n\n"
    explanation += "Key factors:\n"
    
    component_names = {
        'llm_reasoning': 'AI Fact-Check Analysis',
        'pattern_detection': 'Misinformation Pattern Detection',
        'sentiment_analysis': 'Sentiment & Manipulation Analysis',
        'linguistic_features': 'Linguistic Feature Analysis'
    }
    
    for component, comp_score in top_components:
        name = component_names.get(component, component)
        explanation += f"- {name}: {comp_score}/100\n"
    
    return explanation
