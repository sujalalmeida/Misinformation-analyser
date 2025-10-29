#!/bin/bash

# TruthLens Quick Setup Script (for main.py)
# Minimal setup for production-ready single file version

echo "🔍 TruthLens - Quick Setup"
echo "=========================="
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.9+"
    exit 1
fi

echo "✅ Python found: $(python3 --version)"
echo ""

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    echo "✅ Virtual environment created"
else
    echo "✅ Virtual environment exists"
fi
echo ""

# Activate and install
echo "🔄 Activating environment..."
source venv/bin/activate

echo "📚 Installing minimal dependencies..."
pip install --upgrade pip --quiet
pip install -r requirements-minimal.txt --quiet
echo "✅ Dependencies installed"
echo ""

# Setup .env
if [ ! -f ".env" ]; then
    echo "📝 Creating .env file..."
    cp .env.example .env
    echo "✅ .env created"
    echo ""
    echo "⚠️  IMPORTANT: Edit .env and add your GOOGLE_API_KEY"
    echo "   Get your API key: https://makersuite.google.com/app/apikey"
else
    echo "✅ .env file exists"
fi
echo ""

echo "=========================="
echo "✅ Setup Complete!"
echo "=========================="
echo ""
echo "To run TruthLens:"
echo "  1. Edit .env and add your GOOGLE_API_KEY"
echo "  2. Run: streamlit run main.py"
echo ""
