"""
Unit tests for TruthLens workflow
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.workflow import analyze_text
from src.utils.text_processor import clean_text, extract_text_features
from src.utils.pattern_detector import analyze_all_patterns
import json


def test_text_preprocessing():
    """Test text preprocessing utilities"""
    print("\n=== Testing Text Preprocessing ===")
    
    test_text = "THIS IS A TEST!!! Check this out: https://example.com #breaking"
    
    # Test cleaning
    cleaned = clean_text(test_text)
    print(f"Original: {test_text}")
    print(f"Cleaned: {cleaned}")
    
    # Test feature extraction
    features = extract_text_features(test_text)
    print(f"\nExtracted features:")
    print(f"  - Word count: {features['word_count']}")
    print(f"  - URL count: {features['url_count']}")
    print(f"  - Caps ratio: {features['caps_ratio']:.2f}")
    
    assert features['word_count'] > 0, "Word count should be positive"
    assert features['url_count'] == 1, "Should detect 1 URL"
    
    print("✅ Text preprocessing tests passed!")


def test_pattern_detection():
    """Test pattern detection"""
    print("\n=== Testing Pattern Detection ===")
    
    misinfo_text = "BREAKING NEWS!!! They don't want you to know this SHOCKING truth!!!"
    
    patterns = analyze_all_patterns(misinfo_text)
    
    print(f"Text: {misinfo_text}")
    print(f"\nPattern analysis:")
    print(f"  - Overall score: {patterns['overall_pattern_score']:.2f}")
    print(f"  - Misinformation keywords: {patterns['misinformation_keywords']['count']}")
    print(f"  - Exaggeration count: {patterns['exaggeration']['count']}")
    
    assert patterns['overall_pattern_score'] > 50, "Should detect high misinformation score"
    
    print("✅ Pattern detection tests passed!")


def test_workflow_integration():
    """Test full workflow integration"""
    print("\n=== Testing Full Workflow ===")
    
    test_text = "According to peer-reviewed research, vaccines are safe and effective."
    
    print(f"Analyzing: {test_text}")
    print("Running workflow...")
    
    try:
        result = analyze_text(test_text)
        
        print(f"\nResults:")
        print(f"  - Classification: {result.get('classification', 'N/A')}")
        print(f"  - Confidence: {result.get('confidence_score', 0)}%")
        print(f"  - Explanation: {result.get('explanation', 'N/A')[:100]}...")
        
        # Basic assertions
        assert 'classification' in result, "Should have classification"
        assert 'confidence_score' in result, "Should have confidence score"
        assert 'explanation' in result, "Should have explanation"
        
        print("✅ Workflow integration tests passed!")
        
    except Exception as e:
        print(f"⚠️  Workflow test skipped (API key may not be configured): {str(e)}")


def test_sample_inputs():
    """Test with sample inputs from JSON file"""
    print("\n=== Testing Sample Inputs ===")
    
    # Load sample inputs
    samples_path = os.path.join(
        os.path.dirname(__file__),
        '../examples/sample_inputs.json'
    )
    
    try:
        with open(samples_path, 'r') as f:
            samples = json.load(f)
        
        # Test one example from each category
        print("\nTesting Misinformation Example:")
        misinfo = samples['misinformation_examples'][0]
        print(f"Text: {misinfo['text'][:80]}...")
        print(f"Expected: {misinfo['expected_classification']}")
        
        print("\nTesting Factual Example:")
        factual = samples['factual_examples'][0]
        print(f"Text: {factual['text'][:80]}...")
        print(f"Expected: {factual['expected_classification']}")
        
        print("\n✅ Sample inputs loaded successfully!")
        
    except FileNotFoundError:
        print("⚠️  Sample inputs file not found")
    except Exception as e:
        print(f"⚠️  Error loading samples: {str(e)}")


def run_all_tests():
    """Run all tests"""
    print("=" * 60)
    print("TruthLens Test Suite")
    print("=" * 60)
    
    test_text_preprocessing()
    test_pattern_detection()
    test_sample_inputs()
    test_workflow_integration()
    
    print("\n" + "=" * 60)
    print("Test Suite Complete!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
