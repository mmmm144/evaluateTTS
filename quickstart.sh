#!/bin/bash

# Quick Start Script for TTS Evaluation Pipeline
# Run: bash quickstart.sh

set -e

DEVICE=${1:-cuda}
WHISPER_MODEL=${2:-small}
MAX_LINES=${3:-20}

echo "=========================================="
echo "Vietnamese TTS Evaluation Pipeline"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  Device: $DEVICE"
echo "  Whisper Model: $WHISPER_MODEL"
echo "  Max QC Lines: $MAX_LINES"
echo ""

echo "[1/4] Generating audio for all 4 models..."
echo "  - aiMy144/XTTSv2VietAudiobook"
echo "  - facebook/mms-tts-vie"
echo "  - anyu205/VieNeu-TTS-0.3B-lora-aimy144-dataset"
echo "  - pnnbao-ump/VieNeu-TTS-v2"
python generate.py --device "$DEVICE"

echo ""
echo "[2/4] Calculating objective metrics (WER/CER, Speaker Similarity, Acoustic Features)..."
python evaluate_metrics.py --whisper_model "$WHISPER_MODEL"

echo ""
echo "[3/4] Running ASR Quality Control on 2 main models (using sách.txt)..."
echo "  - XTTS vs VieNeu-Lora"
echo "  - Processing $MAX_LINES sentences"
python asr_qc.py --whisper_model "$WHISPER_MODEL" --max_lines "$MAX_LINES" --device "$DEVICE"

echo ""
echo "[4/4] Generating report..."
if [ -f "generate_report.py" ]; then
    python generate_report.py
    echo "Report saved to results/report.md"
else
    echo "Report generation script not found (generate_report.py)"
fi

echo ""
echo "=========================================="
echo "✓ Evaluation Complete!"
echo "=========================================="
echo ""
echo "Results saved to:"
echo "  - outputs/              (Generated audio files)"
echo "  - outputs_qc/           (QC audio files)"
echo "  - results/              (Metrics and reports)"
echo ""
echo "Key files:"
echo "  - results/metrics.csv                    (Objective metrics)"
echo "  - results/asr_qc_summary.csv            (ASR QC Summary)"
echo "  - results/asr_qc_results.csv            (ASR QC Details)"
echo "  - results/report.md                     (Full report)"
