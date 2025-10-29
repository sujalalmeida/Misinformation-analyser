"""
TruthLens Configuration
Central configuration file for the misinformation detection agent
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project paths
BASE_DIR = Path(__file__).parent
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"

# API Configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Model Settings
GEMINI_MODEL = "gemini-2.5-flash"
TEMPERATURE = 0.3  # Lower temperature for more factual responses
MAX_TOKENS = 1024

# App Settings
APP_NAME = os.getenv("APP_NAME", "TruthLens")
DEBUG_MODE = os.getenv("DEBUG_MODE", "False").lower() == "true"

# Classification Thresholds
MISINFORMATION_THRESHOLD = 60  # If confidence >= 60%, classify as misinformation
UNCERTAIN_THRESHOLD = 40  # Between 40-60% is uncertain

# Text Processing Settings
MAX_INPUT_LENGTH = 5000  # Maximum characters for input text
MIN_INPUT_LENGTH = 10    # Minimum characters for meaningful analysis

# Pattern Detection Settings
MISINFORMATION_KEYWORDS = [
    "breaking", "shocking", "they don't want you to know",
    "doctors hate", "this one trick", "you won't believe",
    "mainstream media won't tell you", "wake up", "do your research"
]

EXAGGERATION_PATTERNS = [
    r"\b(always|never|every|all|none|completely|totally|absolutely)\b",
    r"[!]{2,}",  # Multiple exclamation marks
    r"[A-Z]{4,}",  # ALL CAPS words
]

# Sentiment Analysis
EMOTIONAL_MANIPULATION_INDICATORS = [
    "fear", "scary", "terrifying", "shocking", "outrageous",
    "unbelievable", "devastating", "alarming"
]

# Confidence Scoring Weights
SCORING_WEIGHTS = {
    "llm_reasoning": 0.40,      # 40% weight to LLM fact-check
    "pattern_detection": 0.25,   # 25% weight to pattern matching
    "sentiment_analysis": 0.20,  # 20% weight to sentiment
    "linguistic_features": 0.15  # 15% weight to linguistic markers
}

# UI Configuration
UI_THEME = {
    "primaryColor": "#FF4B4B",
    "backgroundColor": "#0E1117",
    "secondaryBackgroundColor": "#262730",
    "textColor": "#FAFAFA",
    "font": "sans serif"
}

STREAMLIT_CONFIG = {
    "page_title": "TruthLens - Misinformation Detector",
    "page_icon": "🔍",
    "layout": "centered",
    "initial_sidebar_state": "collapsed"
}

# Logging
LOG_LEVEL = "INFO" if not DEBUG_MODE else "DEBUG"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
