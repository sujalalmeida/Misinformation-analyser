"""
Pattern Detection Utilities
Detect misinformation patterns and linguistic markers
"""

import re
from typing import Dict, List, Tuple
from config import (
    MISINFORMATION_KEYWORDS,
    EXAGGERATION_PATTERNS,
    EMOTIONAL_MANIPULATION_INDICATORS
)


def detect_misinformation_keywords(text: str) -> Dict[str, any]:
    """
    Detect common misinformation keywords and phrases
    
    Args:
        text: Input text
        
    Returns:
        Dictionary with detected keywords and count
    """
    text_lower = text.lower()
    detected = []
    
    for keyword in MISINFORMATION_KEYWORDS:
        if keyword.lower() in text_lower:
            detected.append(keyword)
    
    return {
        'detected_keywords': detected,
        'count': len(detected),
        'score': min(len(detected) * 15, 100)  # Cap at 100
    }


def detect_exaggeration_patterns(text: str) -> Dict[str, any]:
    """
    Detect exaggeration patterns in text
    
    Args:
        text: Input text
        
    Returns:
        Dictionary with exaggeration indicators
    """
    patterns_found = []
    
    for pattern in EXAGGERATION_PATTERNS:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            patterns_found.extend(matches)
    
    return {
        'patterns_found': patterns_found,
        'count': len(patterns_found),
        'score': min(len(patterns_found) * 10, 100)
    }


def detect_emotional_manipulation(text: str) -> Dict[str, any]:
    """
    Detect emotional manipulation indicators
    
    Args:
        text: Input text
        
    Returns:
        Dictionary with emotional manipulation indicators
    """
    text_lower = text.lower()
    detected_emotions = []
    
    for indicator in EMOTIONAL_MANIPULATION_INDICATORS:
        if indicator.lower() in text_lower:
            detected_emotions.append(indicator)
    
    return {
        'emotional_words': detected_emotions,
        'count': len(detected_emotions),
        'score': min(len(detected_emotions) * 12, 100)
    }


def detect_urgency_language(text: str) -> Dict[str, any]:
    """
    Detect urgency and pressure tactics
    
    Args:
        text: Input text
        
    Returns:
        Dictionary with urgency indicators
    """
    urgency_patterns = [
        r'\b(now|immediately|urgent|hurry|quick|fast|asap)\b',
        r'\b(before it\'s too late|don\'t wait|act now|limited time)\b',
        r'\b(last chance|final warning|ending soon)\b'
    ]
    
    text_lower = text.lower()
    detected = []
    
    for pattern in urgency_patterns:
        matches = re.findall(pattern, text_lower)
        detected.extend(matches)
    
    return {
        'urgency_phrases': detected,
        'count': len(detected),
        'score': min(len(detected) * 15, 100)
    }


def detect_source_credibility_markers(text: str) -> Dict[str, any]:
    """
    Detect markers of source credibility or lack thereof
    
    Args:
        text: Input text
        
    Returns:
        Dictionary with credibility indicators
    """
    # Positive markers (reduce misinformation score)
    credible_markers = [
        r'\b(study shows|research indicates|according to|data suggests)\b',
        r'\b(peer-reviewed|published|journal|scientific)\b',
        r'\b(expert|professor|dr\.|phd)\b'
    ]
    
    # Negative markers (increase misinformation score)
    dubious_markers = [
        r'\b(they say|people say|i heard|someone told me)\b',
        r'\b(trust me|believe me|take my word)\b',
        r'\b(secret|hidden|covered up|conspiracy)\b'
    ]
    
    text_lower = text.lower()
    
    credible_found = []
    for pattern in credible_markers:
        credible_found.extend(re.findall(pattern, text_lower))
    
    dubious_found = []
    for pattern in dubious_markers:
        dubious_found.extend(re.findall(pattern, text_lower))
    
    # Score: positive if more credible markers, negative if more dubious
    score = (len(dubious_found) * 15) - (len(credible_found) * 10)
    
    return {
        'credible_markers': credible_found,
        'dubious_markers': dubious_found,
        'score': max(0, min(score, 100))
    }


def detect_absolute_language(text: str) -> Dict[str, any]:
    """
    Detect absolute language that oversimplifies complex issues
    
    Args:
        text: Input text
        
    Returns:
        Dictionary with absolute language indicators
    """
    absolute_words = [
        r'\b(always|never|everyone|no one|all|none)\b',
        r'\b(every|completely|totally|absolutely|definitely)\b',
        r'\b(impossible|certain|guaranteed|proven)\b'
    ]
    
    text_lower = text.lower()
    detected = []
    
    for pattern in absolute_words:
        matches = re.findall(pattern, text_lower)
        detected.extend(matches)
    
    return {
        'absolute_terms': detected,
        'count': len(detected),
        'score': min(len(detected) * 8, 100)
    }


def analyze_all_patterns(text: str) -> Dict[str, any]:
    """
    Run all pattern detection analyses
    
    Args:
        text: Input text
        
    Returns:
        Comprehensive dictionary of all pattern analysis results
    """
    results = {
        'misinformation_keywords': detect_misinformation_keywords(text),
        'exaggeration': detect_exaggeration_patterns(text),
        'emotional_manipulation': detect_emotional_manipulation(text),
        'urgency': detect_urgency_language(text),
        'source_credibility': detect_source_credibility_markers(text),
        'absolute_language': detect_absolute_language(text)
    }
    
    # Calculate overall pattern score
    total_score = (
        results['misinformation_keywords']['score'] * 0.25 +
        results['exaggeration']['score'] * 0.15 +
        results['emotional_manipulation']['score'] * 0.20 +
        results['urgency']['score'] * 0.15 +
        results['source_credibility']['score'] * 0.15 +
        results['absolute_language']['score'] * 0.10
    )
    
    results['overall_pattern_score'] = round(total_score, 2)
    
    return results
