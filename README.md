# 🔍 TruthLens - Misinformation Detection Agent

An AI-powered misinformation detection system built with LangGraph, Gemini API, and Streamlit. TruthLens analyzes text content (tweets, articles, posts) to determine if it's likely misinformation, providing confidence scores and explanations.

## 🌟 Features

- **Intelligent Analysis**: Multi-stage NLP pipeline using LangGraph workflow
- **AI-Powered Reasoning**: Leverages Google Gemini for fact-checking and reasoning
- **Confidence Scoring**: Provides 0-100% confidence scores with explanations
- **Pattern Detection**: Identifies misinformation patterns, sentiment cues, and language markers
- **Interactive UI**: Clean Streamlit interface for easy text analysis
- **Explainable Results**: Detailed reasoning for each classification

## 🏗️ Architecture

```
User Input → LangGraph Workflow → Result
              ↓
   1. Text Preprocessing
   2. Fact Check Agent (Gemini)
   3. Confidence Scorer
   4. Output Formatter
```

## 📋 Prerequisites

- Python 3.9+
- Google Gemini API key ([Get one here](https://makersuite.google.com/app/apikey))

## 🚀 Quick Start

### 1. Clone and Setup

```bash
cd /Users/sujalalmeida/Documents/College/NLPISE
python -m venv venv
source venv/bin/activate  # On macOS/Linux
pip install -r requirements.txt
```

### 2. Download NLP Models

```bash
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('vader_lexicon')"
```

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY
```

### 4. Run the Application

```bash
streamlit run app.py
```

Visit `http://localhost:8501` in your browser.

## 📁 Project Structure

```
NLPISE/
├── app.py                      # Streamlit frontend
├── config.py                   # Configuration settings
├── requirements.txt            # Dependencies
├── .env.example               # Environment template
├── README.md                  # This file
│
├── src/
│   ├── __init__.py
│   ├── workflow.py            # LangGraph workflow definition
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── preprocessor.py    # Text preprocessing node
│   │   ├── fact_checker.py    # Fact-checking node
│   │   ├── confidence_scorer.py  # Confidence scoring node
│   │   └── output_formatter.py   # Output formatting node
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── gemini_client.py   # Gemini API integration
│   │
│   └── utils/
│       ├── __init__.py
│       ├── text_processor.py  # Text cleaning utilities
│       ├── pattern_detector.py  # Misinformation patterns
│       └── prompts.py         # LLM prompts
│
├── tests/
│   ├── __init__.py
│   └── test_workflow.py       # Unit tests
│
└── examples/
    └── sample_inputs.json     # Example texts to test
```

## 🎯 Usage Examples

### Via UI
1. Launch the Streamlit app
2. Paste or type text content
3. Click "Analyze"
4. View results with confidence score and explanation

### Via Python API

```python
from src.workflow import create_misinformation_workflow

# Initialize workflow
workflow = create_misinformation_workflow()

# Analyze text
result = workflow.invoke({
    "text": "Breaking: Scientists discover that vaccines cause autism!"
})

print(f"Classification: {result['classification']}")
print(f"Confidence: {result['confidence_score']}%")
print(f"Reasoning: {result['explanation']}")
```

## 🧠 How It Works

### 1. Text Preprocessing
- Cleans and normalizes input text
- Removes noise, URLs, special characters
- Tokenizes and extracts key features

### 2. Fact Check Agent
- Uses Gemini LLM to analyze factual accuracy
- Compares claims against known facts
- Identifies logical inconsistencies

### 3. Confidence Scorer
- Analyzes language patterns (exaggeration, urgency)
- Evaluates sentiment and emotional manipulation
- Detects misinformation indicators (all caps, excessive punctuation)
- Combines multiple signals into confidence score

### 4. Output Formatter
- Aggregates results from all nodes
- Provides structured JSON output
- Generates human-readable explanations

## 🔧 Configuration

Edit `config.py` to customize:
- API settings
- Confidence thresholds
- Pattern detection rules
- UI customization

## 🧪 Testing

```bash
# Run unit tests
python -m pytest tests/

# Test with sample inputs
python -c "from tests.test_workflow import test_sample_inputs; test_sample_inputs()"
```

## 📊 Example Results

**Input**: "Breaking news: Moon landing was completely faked by Hollywood!"

**Output**:
- Classification: **Misinformation**
- Confidence: **89%**
- Reasoning: "This text contains a debunked conspiracy theory. The claim contradicts extensive scientific evidence, photographic documentation, and testimonies from multiple independent sources. Language patterns show sensationalism ('Breaking news') typical of misinformation."

## 🤝 Contributing

Feel free to enhance TruthLens with:
- Additional fact-checking data sources
- More sophisticated NLP models
- Multi-language support
- Advanced pattern detection

## 📝 License

MIT License - Feel free to use for educational purposes

## ⚠️ Disclaimer

TruthLens is an educational project demonstrating NLP and AI agent techniques. It should not be the sole source for determining misinformation in real-world scenarios. Always verify critical information through multiple reliable sources.

## 🙏 Acknowledgments

- Built with LangGraph and LangChain
- Powered by Google Gemini API
- UI with Streamlit
- NLP processing with spaCy and NLTK

---

**Made with ❤️ for NLP/ISE Course**
