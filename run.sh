#!/bin/bash

# TruthLens Run Script
# Quick script to run the Streamlit app

echo "🔍 Starting TruthLens..."
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Please run setup.sh first."
    exit 1
fi

# Activate virtual environment
source venv/bin/activate

# Check if .env exists and has API key
if [ ! -f ".env" ]; then
    echo "⚠️  Warning: .env file not found. Please create it from .env.example"
    echo ""
fi

# Run Streamlit
echo "🚀 Launching TruthLens web interface..."
echo "📍 The app will open in your browser at http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

streamlit run app.py
