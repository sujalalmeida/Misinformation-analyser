"""
Text Processing Utilities
Functions for cleaning, normalizing, and preprocessing text
"""

import re
import emoji
from typing import Dict, List
import unicodedata


def clean_text(text: str) -> str:
    """
    Clean and normalize input text
    
    Args:
        text: Raw input text
        
    Returns:
        Cleaned text string
    """
    if not text:
        return ""
    
    # Convert to lowercase for processing (keep original for display)
    original = text
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Normalize unicode characters
    text = unicodedata.normalize('NFKD', text)
    
    # Remove or replace emojis with text descriptions
    text = emoji.demojize(text, delimiters=(" ", " "))
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def extract_urls(text: str) -> List[str]:
    """
    Extract all URLs from text
    
    Args:
        text: Input text
        
    Returns:
        List of URLs found in text
    """
    url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    return re.findall(url_pattern, text)


def remove_urls(text: str) -> str:
    """
    Remove URLs from text
    
    Args:
        text: Input text
        
    Returns:
        Text with URLs removed
    """
    url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    return re.sub(url_pattern, '', text)


def extract_mentions_hashtags(text: str) -> Dict[str, List[str]]:
    """
    Extract social media mentions and hashtags
    
    Args:
        text: Input text
        
    Returns:
        Dictionary with 'mentions' and 'hashtags' lists
    """
    mentions = re.findall(r'@\w+', text)
    hashtags = re.findall(r'#\w+', text)
    
    return {
        'mentions': mentions,
        'hashtags': hashtags
    }


def count_caps_words(text: str) -> int:
    """
    Count number of words in ALL CAPS
    
    Args:
        text: Input text
        
    Returns:
        Count of all-caps words
    """
    words = text.split()
    caps_words = [w for w in words if w.isupper() and len(w) > 1]
    return len(caps_words)


def count_punctuation_patterns(text: str) -> Dict[str, int]:
    """
    Count excessive punctuation usage
    
    Args:
        text: Input text
        
    Returns:
        Dictionary with punctuation pattern counts
    """
    return {
        'multiple_exclamation': len(re.findall(r'!{2,}', text)),
        'multiple_question': len(re.findall(r'\?{2,}', text)),
        'ellipsis': len(re.findall(r'\.{3,}', text)),
        'mixed_punctuation': len(re.findall(r'[!?]{2,}', text))
    }


def extract_text_features(text: str) -> Dict:
    """
    Extract various features from text for analysis
    
    Args:
        text: Input text
        
    Returns:
        Dictionary of extracted features
    """
    words = text.split()
    sentences = text.split('.')
    
    features = {
        'length': len(text),
        'word_count': len(words),
        'sentence_count': len([s for s in sentences if s.strip()]),
        'avg_word_length': sum(len(w) for w in words) / len(words) if words else 0,
        'caps_ratio': count_caps_words(text) / len(words) if words else 0,
        'urls': extract_urls(text),
        'url_count': len(extract_urls(text)),
        'punctuation': count_punctuation_patterns(text),
        **extract_mentions_hashtags(text)
    }
    
    return features


def preprocess_for_model(text: str) -> str:
    """
    Preprocess text specifically for model input
    
    Args:
        text: Raw input text
        
    Returns:
        Preprocessed text ready for model
    """
    # Clean text
    text = clean_text(text)
    
    # Remove URLs (but we've already extracted them)
    text = remove_urls(text)
    
    # Replace multiple spaces with single space
    text = re.sub(r'\s+', ' ', text)
    
    # Limit length if needed
    max_length = 4000
    if len(text) > max_length:
        text = text[:max_length] + "..."
    
    return text.strip()


def tokenize_simple(text: str) -> List[str]:
    """
    Simple word tokenization
    
    Args:
        text: Input text
        
    Returns:
        List of tokens
    """
    # Remove punctuation and split
    text = re.sub(r'[^\w\s]', ' ', text)
    tokens = text.lower().split()
    return [t for t in tokens if len(t) > 1]
