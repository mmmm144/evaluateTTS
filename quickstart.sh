#!/bin/bash

# Quick Start Script for TTS Evaluation Pipeline
# Usage: ./quickstart.sh [--no-install] [--limit N]

set -e

echo "=========================================="
echo "TTS Evaluation Pipeline - Quick Start"
echo "=========================================="
echo ""

# Configuration
LIMIT=${LIMIT:-20}
SKIP_INSTALL=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --no-install)
            SKIP_INSTALL=true
            shift
            ;;
        --limit)
            LIMIT=$2
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            shift
            ;;
    esac
done

# Check Python version
echo "✓ Checking Python version..."
python_version=$(python3 --version | awk '{print $2}')
echo "  Using Python $python_version"

# Create virtual environment if needed
if [ ! -d "venv" ]; then
    echo "✓ Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
else
    echo "✓ Activating existing virtual environment..."
    source venv/bin/activate
fi

# Install dependencies
if [ "$SKIP_INSTALL" = false ]; then
    echo "✓ Installing dependencies..."
    pip install -q -r requirements.txt
fi

# Create output directories
echo "✓ Creating output directories..."
mkdir -p outputs/{audio/{xtts,mms,vieneu_lora,vieneu_base},asr,metrics,logs,reports,spectrograms}

# Check dataset
echo "✓ Checking dataset..."
if [ -f "dataset/evaluation_texts.json" ]; then
    echo "  ✓ Dataset found ($(jq '.test_sets | keys | length' dataset/evaluation_texts.json) categories)"
else
    echo "  ✗ Dataset not found!"
    exit 1
fi

# Run evaluation
echo ""
echo "=========================================="
echo "Running TTS Evaluation"
echo "=========================================="
echo ""
echo "Models to evaluate:"
echo "  1. aimy144/XTTSv2VietAudiobook"
echo "  2. facebook/mms-tts-vie"
echo "  3. anyu205/VieNeu-TTS-0.3B-lora-aimy144-dataset"
echo "  4. pnnbao-ump/VieNeu-TTS-v2"
echo ""
echo "Test samples: $LIMIT"
echo ""

# Detect device
DEVICE="cpu"
if python3 -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    DEVICE="cuda"
    echo "✓ CUDA detected, using GPU"
elif python3 -c "import torch; exit(0 if torch.backends.mps.is_available() else 1)" 2>/dev/null; then
    DEVICE="mps"
    echo "✓ Apple Silicon detected, using MPS"
else
    echo "✓ Using CPU (no GPU available)"
fi

echo ""
echo "Starting evaluation..."
echo ""

# Run main evaluation
python3 scripts/evaluate_tts.py \
    --device $DEVICE \
    --limit $LIMIT \
    --asr-qc

# Run benchmark
echo ""
echo "Running performance benchmark..."
python3 scripts/benchmark.py \
    --device $DEVICE \
    --limit $((LIMIT / 2))

# Generate reports
echo ""
echo "Generating reports..."
python3 scripts/generate_report.py

echo ""
echo "=========================================="
echo "Evaluation Complete!"
echo "=========================================="
echo ""
echo "Results saved to:"
echo "  - Audio samples: outputs/audio/{model}/"
echo "  - Metrics: outputs/metrics/"
echo "  - Reports: outputs/reports/"
echo "  - Logs: outputs/logs/"
echo ""
echo "View reports:"
echo "  cat outputs/reports/evaluation_report.md"
echo "  cat outputs/reports/leaderboard.md"
echo ""
