"""
Prompt Templates for LLM Fact-Checking
"""

# System prompt for fact-checking
FACT_CHECK_SYSTEM_PROMPT = """You are a professional fact-checker and misinformation analyst. Your role is to analyze text content and determine if it contains misinformation, misleading claims, or factual inaccuracies.

Consider the following when analyzing:
1. Factual accuracy: Does the claim align with established facts and scientific consensus?
2. Logical consistency: Are there logical fallacies or contradictions?
3. Source credibility: Are claims supported by credible sources?
4. Context: Is information taken out of context or manipulated?
5. Temporal relevance: Is outdated information presented as current?

Be objective, balanced, and thorough in your analysis."""


def create_fact_check_prompt(text: str, text_features: dict) -> str:
    """
    Create a detailed fact-checking prompt
    
    Args:
        text: The text to fact-check
        text_features: Dictionary of extracted text features
        
    Returns:
        Formatted prompt string
    """
    prompt = f"""Analyze the following text for potential misinformation:

TEXT:
\"\"\"{text}\"\"\"

TEXT CHARACTERISTICS:
- Word count: {text_features.get('word_count', 0)}
- Contains URLs: {'Yes' if text_features.get('url_count', 0) > 0 else 'No'}
- Emotional language indicators: {'Present' if text_features.get('caps_ratio', 0) > 0.1 else 'Minimal'}

TASK:
1. Identify any factual claims made in the text
2. Assess the credibility of these claims based on your knowledge
3. Identify any logical fallacies, misleading statements, or manipulation tactics
4. Consider if claims align with scientific consensus and verified facts
5. Note any red flags or concerning patterns

Provide your analysis in the following format:

CLAIMS IDENTIFIED:
[List key factual claims]

FACT-CHECK ANALYSIS:
[Your detailed analysis of each claim]

LOGICAL ISSUES:
[Any logical fallacies or inconsistencies]

CREDIBILITY ASSESSMENT:
[Overall assessment of text credibility]

FINAL VERDICT:
[State whether this appears to be: FACTUAL, MISLEADING, or MISINFORMATION]

CONFIDENCE:
[Your confidence level: HIGH, MEDIUM, or LOW]

REASONING:
[Brief explanation of your verdict]"""

    return prompt


def create_confidence_explanation_prompt(
    text: str,
    llm_verdict: str,
    pattern_score: float,
    sentiment_analysis: dict
) -> str:
    """
    Create prompt to generate human-readable explanation
    
    Args:
        text: Original text
        llm_verdict: LLM's verdict
        pattern_score: Pattern detection score
        sentiment_analysis: Sentiment analysis results
        
    Returns:
        Formatted prompt for explanation
    """
    prompt = f"""Generate a clear, concise explanation for why the following text was classified as potentially containing misinformation.

TEXT: "{text[:200]}..."

ANALYSIS RESULTS:
- LLM Verdict: {llm_verdict}
- Pattern Detection Score: {pattern_score}/100
- Sentiment: {sentiment_analysis.get('label', 'N/A')}

Create a brief (2-3 sentences) explanation that:
1. States the main reason for the classification
2. Mentions specific red flags or concerns
3. Is accessible to non-technical users

Explanation:"""

    return prompt


# Quick analysis prompt for shorter texts
SHORT_TEXT_PROMPT = """Analyze this brief text for misinformation indicators:

"{text}"

Respond with:
1. VERDICT: [FACTUAL/MISLEADING/MISINFORMATION]
2. KEY CONCERN: [Main issue in one sentence]
3. CONFIDENCE: [0-100]"""


# Prompt for explaining confidence score
CONFIDENCE_BREAKDOWN_PROMPT = """Based on these analysis components:

- LLM Fact-Check: {llm_score}/100
- Pattern Detection: {pattern_score}/100
- Sentiment Analysis: {sentiment_score}/100
- Linguistic Features: {linguistic_score}/100

Explain in 1-2 sentences why the overall confidence score is {final_score}/100."""
