"""
LangGraph Workflow for Misinformation Detection
Defines the agent workflow using LangGraph
"""

from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from src.nodes import (
    preprocess_node,
    fact_check_node,
    confidence_score_node,
    output_format_node
)


class WorkflowState(TypedDict):
    """State definition for the workflow"""
    # Input
    text: str
    
    # Preprocessing
    original_text: str
    cleaned_text: str
    model_text: str
    text_features: dict
    pattern_analysis: dict
    urls: list
    preprocessing_complete: bool
    
    # Fact checking
    fact_check_response: str
    fact_check_parsed: dict
    sentiment_analysis: dict
    fact_check_complete: bool
    
    # Scoring
    component_scores: dict
    confidence_score: float
    classification: str
    scoring_complete: bool
    
    # Output
    final_output: dict
    output_complete: bool
    
    # Error handling
    error: str


def create_misinformation_workflow() -> StateGraph:
    """
    Create the LangGraph workflow for misinformation detection
    
    Returns:
        Compiled StateGraph workflow
    """
    # Create the graph
    workflow = StateGraph(WorkflowState)
    
    # Add nodes
    workflow.add_node("preprocess", preprocess_node)
    workflow.add_node("fact_check", fact_check_node)
    workflow.add_node("confidence_score", confidence_score_node)
    workflow.add_node("output_format", output_format_node)
    
    # Define edges (workflow flow)
    workflow.set_entry_point("preprocess")
    
    # Preprocess -> Fact Check (with conditional check)
    workflow.add_conditional_edges(
        "preprocess",
        lambda state: "fact_check" if state.get("preprocessing_complete", False) else "output_format",
        {
            "fact_check": "fact_check",
            "output_format": "output_format"
        }
    )
    
    # Fact Check -> Confidence Score (with conditional check)
    workflow.add_conditional_edges(
        "fact_check",
        lambda state: "confidence_score" if state.get("fact_check_complete", False) else "output_format",
        {
            "confidence_score": "confidence_score",
            "output_format": "output_format"
        }
    )
    
    # Confidence Score -> Output Format (with conditional check)
    workflow.add_conditional_edges(
        "confidence_score",
        lambda state: "output_format" if state.get("scoring_complete", False) else "output_format",
        {
            "output_format": "output_format"
        }
    )
    
    # Output Format -> END
    workflow.add_edge("output_format", END)
    
    # Compile the workflow
    return workflow.compile()


def analyze_text(text: str) -> dict:
    """
    Convenience function to analyze text through the workflow
    
    Args:
        text: Input text to analyze
        
    Returns:
        Analysis results dictionary
    """
    # Create workflow
    workflow = create_misinformation_workflow()
    
    # Initial state
    initial_state = {
        "text": text,
        "preprocessing_complete": False,
        "fact_check_complete": False,
        "scoring_complete": False,
        "output_complete": False,
        "error": None
    }
    
    # Run workflow
    result = workflow.invoke(initial_state)
    
    # Return final output
    if result.get("output_complete", False):
        return result.get("final_output", {})
    else:
        # Return error state
        return {
            "error": result.get("error", "Unknown error occurred"),
            "classification": "ERROR",
            "confidence_score": 0,
            "explanation": "Analysis could not be completed due to an error."
        }


def get_workflow_visualization() -> str:
    """
    Get a text visualization of the workflow
    
    Returns:
        ASCII art representation of the workflow
    """
    viz = """
    TruthLens Workflow
    ==================
    
    ┌─────────────┐
    │   INPUT     │
    │    TEXT     │
    └──────┬──────┘
           │
           ▼
    ┌─────────────────────┐
    │   PREPROCESSING     │
    │  - Clean text       │
    │  - Extract features │
    │  - Detect patterns  │
    └──────┬──────────────┘
           │
           ▼
    ┌─────────────────────┐
    │   FACT CHECKING     │
    │  - LLM analysis     │
    │  - Claim verification│
    │  - Sentiment check  │
    └──────┬──────────────┘
           │
           ▼
    ┌─────────────────────┐
    │  CONFIDENCE SCORING │
    │  - Combine signals  │
    │  - Weight scores    │
    │  - Classify result  │
    └──────┬──────────────┘
           │
           ▼
    ┌─────────────────────┐
    │  OUTPUT FORMATTING  │
    │  - Generate report  │
    │  - Add explanations │
    │  - Recommendations  │
    └──────┬──────────────┘
           │
           ▼
    ┌─────────────┐
    │   RESULT    │
    └─────────────┘
    """
    return viz


# Example usage
if __name__ == "__main__":
    # Test the workflow
    test_text = "Breaking news: Scientists discover that drinking coffee cures all diseases!"
    
    print("Testing TruthLens Workflow...")
    print("=" * 60)
    
    result = analyze_text(test_text)
    
    print(f"\nInput: {test_text}")
    print(f"\nClassification: {result.get('classification', 'N/A')}")
    print(f"Confidence: {result.get('confidence_score', 0)}%")
    print(f"\nExplanation: {result.get('explanation', 'N/A')}")
    
    if result.get('error'):
        print(f"\nError: {result['error']}")
