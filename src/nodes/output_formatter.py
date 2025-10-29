"""
Output Formatter Node
Formats final results into structured output
"""

from typing import Dict, Any
from datetime import datetime


def output_format_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Format final output with all analysis results
    
    Args:
        state: Current workflow state
        
    Returns:
        Updated state with formatted output
    """
    # Check if all previous steps completed
    if not state.get('scoring_complete', False):
        state['output_complete'] = False
        return state
    
    # Get analysis results
    classification = state.get('classification', 'UNCERTAIN')
    confidence_score = state.get('confidence_score', 0)
    fact_check = state.get('fact_check_parsed', {})
    pattern_analysis = state.get('pattern_analysis', {})
    sentiment = state.get('sentiment_analysis', {})
    component_scores = state.get('component_scores', {})
    text_features = state.get('text_features', {})
    
    # Generate explanation
    explanation = generate_explanation(
        classification,
        confidence_score,
        fact_check,
        pattern_analysis,
        sentiment
    )
    
    # Create formatted output
    output = {
        'timestamp': datetime.now().isoformat(),
        'classification': classification,
        'confidence_score': confidence_score,
        'explanation': explanation,
        'verdict': fact_check.get('verdict', 'UNCERTAIN'),
        'details': {
            'component_scores': component_scores,
            'fact_check_reasoning': fact_check.get('reasoning', ''),
            'claims_identified': fact_check.get('claims_identified', []),
            'logical_issues': fact_check.get('logical_issues', []),
            'pattern_flags': extract_pattern_flags(pattern_analysis),
            'sentiment': {
                'type': sentiment.get('sentiment', 'NEUTRAL'),
                'intensity': sentiment.get('intensity', 'MEDIUM'),
                'manipulation_detected': sentiment.get('manipulation', False)
            },
            'text_statistics': {
                'word_count': text_features.get('word_count', 0),
                'url_count': text_features.get('url_count', 0),
                'caps_ratio': round(text_features.get('caps_ratio', 0) * 100, 1)
            }
        },
        'recommendations': generate_recommendations(classification, confidence_score)
    }
    
    # Update state
    state['final_output'] = output
    state['output_complete'] = True
    
    return state


def generate_explanation(
    classification: str,
    confidence_score: float,
    fact_check: Dict[str, Any],
    pattern_analysis: Dict[str, Any],
    sentiment: Dict[str, Any]
) -> str:
    """
    Generate human-readable explanation
    
    Args:
        classification: Final classification
        confidence_score: Overall confidence score
        fact_check: Fact-check results
        pattern_analysis: Pattern analysis results
        sentiment: Sentiment analysis
        
    Returns:
        Formatted explanation string
    """
    explanation_parts = []
    
    # Opening statement
    if classification == "MISINFORMATION":
        explanation_parts.append(
            f"⚠️ This content is likely misinformation (confidence: {confidence_score}%)."
        )
    elif classification == "UNCERTAIN":
        explanation_parts.append(
            f"❓ This content requires further verification (confidence: {confidence_score}%)."
        )
    else:
        explanation_parts.append(
            f"✅ This content appears to be factual (confidence: {confidence_score}%)."
        )
    
    # Add fact-check reasoning if available
    if fact_check.get('reasoning'):
        reasoning = fact_check['reasoning']
        if len(reasoning) > 200:
            reasoning = reasoning[:200] + "..."
        explanation_parts.append(f"\n**Analysis:** {reasoning}")
    
    # Add pattern detection insights
    pattern_score = pattern_analysis.get('overall_pattern_score', 0)
    if pattern_score > 60:
        flags = []
        if pattern_analysis.get('misinformation_keywords', {}).get('count', 0) > 0:
            flags.append("common misinformation keywords")
        if pattern_analysis.get('exaggeration', {}).get('count', 0) > 2:
            flags.append("exaggerated language")
        if pattern_analysis.get('emotional_manipulation', {}).get('count', 0) > 0:
            flags.append("emotional manipulation tactics")
        
        if flags:
            explanation_parts.append(f"\n**Red flags:** Contains {', '.join(flags)}.")
    
    # Add sentiment insights
    if sentiment.get('manipulation', False):
        explanation_parts.append(
            "\n**Warning:** Shows signs of emotional manipulation."
        )
    
    return "\n".join(explanation_parts)


def extract_pattern_flags(pattern_analysis: Dict[str, Any]) -> list:
    """
    Extract notable pattern flags
    
    Args:
        pattern_analysis: Pattern analysis results
        
    Returns:
        List of flag descriptions
    """
    flags = []
    
    # Misinformation keywords
    misinfo_kw = pattern_analysis.get('misinformation_keywords', {})
    if misinfo_kw.get('count', 0) > 0:
        detected = misinfo_kw.get('detected_keywords', [])
        flags.append({
            'type': 'misinformation_keywords',
            'severity': 'high',
            'count': len(detected),
            'examples': detected[:3]
        })
    
    # Exaggeration
    exag = pattern_analysis.get('exaggeration', {})
    if exag.get('count', 0) > 2:
        flags.append({
            'type': 'exaggeration',
            'severity': 'medium',
            'count': exag.get('count', 0)
        })
    
    # Emotional manipulation
    emotion = pattern_analysis.get('emotional_manipulation', {})
    if emotion.get('count', 0) > 1:
        flags.append({
            'type': 'emotional_manipulation',
            'severity': 'high',
            'count': emotion.get('count', 0),
            'examples': emotion.get('emotional_words', [])[:3]
        })
    
    # Urgency
    urgency = pattern_analysis.get('urgency', {})
    if urgency.get('count', 0) > 0:
        flags.append({
            'type': 'urgency_language',
            'severity': 'medium',
            'count': urgency.get('count', 0)
        })
    
    # Source credibility
    source = pattern_analysis.get('source_credibility', {})
    if source.get('score', 0) > 50:
        flags.append({
            'type': 'dubious_sourcing',
            'severity': 'high',
            'dubious_markers': source.get('dubious_markers', [])[:3]
        })
    
    return flags


def generate_recommendations(classification: str, confidence_score: float) -> list:
    """
    Generate recommendations based on analysis
    
    Args:
        classification: Final classification
        confidence_score: Confidence score
        
    Returns:
        List of recommendation strings
    """
    recommendations = []
    
    if classification == "MISINFORMATION":
        recommendations.extend([
            "🔍 Verify claims with credible sources before sharing",
            "🌐 Check multiple reliable news outlets",
            "📚 Look for peer-reviewed sources on scientific claims",
            "⚠️ Be cautious of sharing this content"
        ])
    elif classification == "UNCERTAIN":
        recommendations.extend([
            "🔍 Additional verification needed",
            "📊 Look for primary sources and data",
            "🤔 Apply critical thinking before accepting claims",
            "⏰ Wait for more information if possible"
        ])
    else:
        recommendations.extend([
            "✅ Content appears reliable",
            "📌 Still verify important claims independently",
            "🔗 Check sources cited for more context"
        ])
    
    return recommendations


def format_for_display(output: Dict[str, Any]) -> str:
    """
    Format output for console/terminal display
    
    Args:
        output: Final output dictionary
        
    Returns:
        Formatted string for display
    """
    lines = [
        "=" * 60,
        "TRUTHLENS ANALYSIS RESULTS",
        "=" * 60,
        f"\nClassification: {output['classification']}",
        f"Confidence Score: {output['confidence_score']}/100",
        f"\n{output['explanation']}",
        "\n" + "-" * 60,
        "\nRECOMMENDATIONS:",
    ]
    
    for rec in output['recommendations']:
        lines.append(f"  {rec}")
    
    lines.append("\n" + "=" * 60)
    
    return "\n".join(lines)
