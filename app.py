"""
TruthLens - Misinformation Detection Agent
Streamlit Web Interface
"""

import streamlit as st
from src.workflow import analyze_text, get_workflow_visualization
from config import STREAMLIT_CONFIG
import time


def init_page():
    """Initialize Streamlit page configuration"""
    st.set_page_config(
        page_title=STREAMLIT_CONFIG['page_title'],
        page_icon=STREAMLIT_CONFIG['page_icon'],
        layout=STREAMLIT_CONFIG['layout'],
        initial_sidebar_state=STREAMLIT_CONFIG['initial_sidebar_state']
    )


def render_header():
    """Render the application header"""
    st.title("🔍 TruthLens")
    st.markdown(
        """
        **AI-Powered Misinformation Detection**
        
        Analyze text content (tweets, posts, articles) to detect potential misinformation 
        using advanced NLP and AI reasoning.
        """
    )
    st.divider()


def render_input_section():
    """Render the input section"""
    st.subheader("📝 Enter Text to Analyze")
    
    # Example texts
    with st.expander("📋 Try Example Texts"):
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🧪 Example 1: Misinformation"):
                st.session_state.input_text = (
                    "BREAKING NEWS!!! Scientists SHOCKED to discover that 5G towers "
                    "are causing coronavirus! The government doesn't want you to know "
                    "this TRUTH! Share before it's deleted!!!"
                )
        
        with col2:
            if st.button("✅ Example 2: Factual"):
                st.session_state.input_text = (
                    "According to a peer-reviewed study published in Nature, "
                    "researchers found that regular exercise may help reduce the risk "
                    "of cardiovascular disease in adults."
                )
    
    # Text input
    text_input = st.text_area(
        "Paste or type text here:",
        value=st.session_state.get('input_text', ''),
        height=200,
        placeholder="Enter the text you want to analyze for misinformation...",
        key='text_input_area'
    )
    
    return text_input


def render_analysis_button():
    """Render the analyze button"""
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        return st.button("🔍 Analyze Text", type="primary", use_container_width=True)


def display_result(result: dict):
    """Display analysis results"""
    
    # Classification badge
    classification = result.get('classification', 'UNKNOWN')
    confidence = result.get('confidence_score', 0)
    
    if classification == 'MISINFORMATION':
        badge_color = 'red'
        emoji = '⚠️'
    elif classification == 'UNCERTAIN':
        badge_color = 'orange'
        emoji = '❓'
    elif classification == 'FACTUAL':
        badge_color = 'green'
        emoji = '✅'
    else:
        badge_color = 'gray'
        emoji = '❌'
    
    # Results header
    st.divider()
    st.subheader("📊 Analysis Results")
    
    # Main result card
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown(f"### {emoji} {classification}")
    
    with col2:
        st.metric("Confidence Score", f"{confidence}%")
    
    # Explanation
    st.markdown("#### 💡 Explanation")
    st.info(result.get('explanation', 'No explanation available'))
    
    # Detailed analysis
    with st.expander("🔬 Detailed Analysis", expanded=False):
        details = result.get('details', {})
        
        # Component scores
        st.markdown("**Component Scores:**")
        comp_scores = details.get('component_scores', {})
        
        for component, score in comp_scores.items():
            component_name = component.replace('_', ' ').title()
            st.progress(score / 100, text=f"{component_name}: {score}/100")
        
        # Fact-check reasoning
        if details.get('fact_check_reasoning'):
            st.markdown("**Fact-Check Reasoning:**")
            st.write(details['fact_check_reasoning'])
        
        # Claims identified
        claims = details.get('claims_identified', [])
        if claims:
            st.markdown("**Claims Identified:**")
            for claim in claims:
                st.write(f"- {claim}")
        
        # Pattern flags
        flags = details.get('pattern_flags', [])
        if flags:
            st.markdown("**Pattern Flags:**")
            for flag in flags:
                flag_type = flag.get('type', 'unknown').replace('_', ' ').title()
                severity = flag.get('severity', 'low').upper()
                st.write(f"- **{flag_type}** (Severity: {severity})")
        
        # Sentiment analysis
        sentiment = details.get('sentiment', {})
        if sentiment:
            st.markdown("**Sentiment Analysis:**")
            st.write(f"- Type: {sentiment.get('type', 'N/A')}")
            st.write(f"- Intensity: {sentiment.get('intensity', 'N/A')}")
            st.write(f"- Manipulation Detected: {sentiment.get('manipulation_detected', False)}")
        
        # Text statistics
        stats = details.get('text_statistics', {})
        if stats:
            st.markdown("**Text Statistics:**")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Word Count", stats.get('word_count', 0))
            with col2:
                st.metric("URLs", stats.get('url_count', 0))
            with col3:
                st.metric("CAPS %", f"{stats.get('caps_ratio', 0)}%")
    
    # Recommendations
    recommendations = result.get('recommendations', [])
    if recommendations:
        st.markdown("#### 💡 Recommendations")
        for rec in recommendations:
            st.markdown(f"- {rec}")


def render_sidebar():
    """Render sidebar with information"""
    with st.sidebar:
        st.header("ℹ️ About TruthLens")
        st.markdown(
            """
            TruthLens uses advanced NLP and AI to detect misinformation in text content.
            
            **How it works:**
            1. Text preprocessing & feature extraction
            2. AI-powered fact-checking (Gemini)
            3. Pattern detection analysis
            4. Confidence scoring
            5. Result generation
            
            **Note:** This tool provides automated analysis and should not be the sole 
            source for determining misinformation. Always verify critical information 
            through multiple reliable sources.
            """
        )
        
        st.divider()
        
        st.markdown("### 📖 Workflow")
        with st.expander("View Workflow Diagram"):
            st.code(get_workflow_visualization(), language=None)
        
        st.divider()
        
        st.markdown("### ⚙️ Configuration")
        st.info(
            """
            Configure your API keys in the `.env` file:
            - `GOOGLE_API_KEY` for Gemini
            """
        )
        
        st.divider()
        
        st.markdown(
            """
            <div style='text-align: center'>
                <small>Made with ❤️ for NLP/ISE Course</small>
            </div>
            """,
            unsafe_allow_html=True
        )


def main():
    """Main application function"""
    # Initialize page
    init_page()
    
    # Initialize session state
    if 'analysis_result' not in st.session_state:
        st.session_state.analysis_result = None
    if 'input_text' not in st.session_state:
        st.session_state.input_text = ''
    
    # Render sidebar
    render_sidebar()
    
    # Render main content
    render_header()
    
    # Input section
    text_input = render_input_section()
    
    # Update session state
    if text_input != st.session_state.get('input_text', ''):
        st.session_state.input_text = text_input
    
    # Analyze button
    if render_analysis_button():
        if not text_input or len(text_input.strip()) < 10:
            st.error("⚠️ Please enter at least 10 characters of text to analyze.")
        else:
            # Show progress
            with st.spinner("🔍 Analyzing text... This may take a few moments."):
                progress_bar = st.progress(0)
                
                # Simulate progress (actual analysis)
                progress_bar.progress(20, text="Preprocessing text...")
                time.sleep(0.5)
                
                progress_bar.progress(40, text="Fact-checking with AI...")
                
                try:
                    # Run analysis
                    result = analyze_text(text_input)
                    
                    progress_bar.progress(70, text="Calculating confidence scores...")
                    time.sleep(0.3)
                    
                    progress_bar.progress(100, text="Analysis complete!")
                    time.sleep(0.2)
                    
                    # Store result
                    st.session_state.analysis_result = result
                    
                    # Clear progress
                    progress_bar.empty()
                    
                    # Check for errors
                    if result.get('error'):
                        st.error(f"❌ Error: {result['error']}")
                    else:
                        st.success("✅ Analysis complete!")
                
                except Exception as e:
                    progress_bar.empty()
                    st.error(f"❌ An error occurred during analysis: {str(e)}")
                    st.session_state.analysis_result = None
    
    # Display results if available
    if st.session_state.analysis_result and not st.session_state.analysis_result.get('error'):
        display_result(st.session_state.analysis_result)


if __name__ == "__main__":
    main()
