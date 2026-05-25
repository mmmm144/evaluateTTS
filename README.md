# TTS Model Evaluation Pipeline

Comprehensive evaluation framework for Vietnamese Text-to-Speech models on Apple Silicon (M4 Pro CPU-only).

## 🎯 Models Evaluated

1. **aimy144/XTTSv2VietAudiobook** - XTTS v2 with voice cloning
2. **facebook/mms-tts-vie** - Meta MMS TTS (Vietnamese)
3. **anyu205/VieNeu-TTS-0.3B-lora-aimy144-dataset** - VieNeu LoRA finetuned
4. **pnnbao-ump/VieNeu-TTS-v2** - VieNeu base model

## 📋 Evaluation Metrics

### A. TTS Quality Evaluation
- Naturalness & pronunciation accuracy
- Vietnamese tone accuracy
- Speaking pace & pause handling
- Noise level & audio clipping
- Silence duration & distribution
- Stability on long-form text
- Audiobook suitability

### B. Voice Cloning Evaluation
- Speaker similarity (cosine distance)
- Prosody preservation
- Timbre preservation
- Cloning consistency across texts
- Stability on long-form audio

### C. ASR Quality Control (for XTTS & VieNeu LoRA)
- Word Error Rate (WER)
- Character Error Rate (CER)
- Exact match rate
- Error type analysis:
  - Missing words
  - Extra words (hallucination)
  - Tone errors
  - Clipping detection

### D. Audio Analysis
- Spectrograms & waveforms
- Silence regions detection
- Frequency analysis
- Audio quality issues detection
- Volume statistics

### E. Performance Benchmark
- Inference time
- Real-time factor (RTF)
- Peak memory usage
- CPU optimization

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create Python 3.11+ environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# For Apple Silicon optimization (optional)
pip install torch-mlx accelerate
```

### 2. Prepare Test Data

Test data is pre-configured in `dataset/evaluation_texts.json` with:
- Short sentences (easy, medium)
- Long paragraphs (audiobook style)
- Edge cases (numbers, abbreviations, special characters)
- Voice cloning test texts
- ASR QC test texts

### 3. Run Evaluation

```bash
# Basic evaluation (all 4 models)
python scripts/evaluate_tts.py

# With ASR QC (for XTTS & VieNeu LoRA only)
python scripts/evaluate_tts.py --asr-qc

# With voice cloning evaluation
python scripts/evaluate_tts.py --cloning

# Specific models only
python scripts/evaluate_tts.py --models aimy144/XTTSv2VietAudiobook facebook/mms-tts-vie

# Limit test samples
python scripts/evaluate_tts.py --limit 10

# Use GPU if available
python scripts/evaluate_tts.py --device cuda

# Use MPS (Apple Silicon)
python scripts/evaluate_tts.py --device mps
```

## 📁 Directory Structure

```
outputs/
├── audio/
│   ├── xtts/                 # Generated audio samples
│   ├── mms/
│   ├── vieneu_lora/
│   └── vieneu_base/
├── asr/                      # ASR QC results
├── metrics/                  # CSV, JSON metrics
├── logs/                     # Evaluation logs
├── reports/                  # Summary reports
└── spectrograms/            # PNG spectrogram visualizations

dataset/
└── evaluation_texts.json    # Test texts

models/
├── base.py                  # Base model wrapper
├── xtts.py                  # XTTS v2 wrapper
├── mms.py                   # MMS TTS wrapper
└── vieneu.py               # VieNeu wrapper

evaluation/
├── base.py                  # Core utilities & metrics
├── tts_quality.py          # Quality evaluation
├── voice_cloning.py        # Voice cloning metrics
├── asr_qc.py               # ASR quality control
└── audio_analysis.py       # Audio analysis tools

scripts/
├── evaluate_tts.py         # Main evaluation script
├── evaluate_clone.py       # Voice cloning evaluation
├── evaluate_asr_qc.py      # ASR QC evaluation
├── benchmark.py            # Performance benchmark
└── generate_report.py      # Report generation
```

## 📊 Output Files

### Metrics
- `metrics/metrics.json` - Detailed metrics for each sample
- `metrics/metrics.csv` - CSV format for analysis
- `metrics/summary.json` - Aggregate statistics by model
- `metrics/quality_metrics.json` - Quality evaluation results
- `metrics/audio_analysis.json` - Audio analysis results

### Reports
- `reports/summary_report.json` - Overall summary
- `reports/leaderboard.json` - Model ranking
- `reports/failure_analysis.json` - Common errors

### Audio
- `audio/{model}/` - Generated WAV files
- `spectrograms/` - PNG spectrogram visualizations
- `asr/asr_results_*.json` - ASR transcription results

## 🔧 Configuration

### Device Selection
- **CPU**: Default, works everywhere
- **CUDA**: Requires NVIDIA GPU (not available on Mac)
- **MPS**: Apple Silicon acceleration (M1/M2/M3/M4)

The pipeline auto-selects optimal device:
```python
# In code
pipeline = TTSEvaluationPipeline(device="cpu")  # or "mps" or "cuda"
```

### Memory Optimization
- Batch size: 1 (no batching to minimize memory)
- Model loading: Sequential, not parallel
- Cleanup: Automatic garbage collection between samples
- Tensor cleanup: MPS/CUDA cache flushed after each inference

### Inference Parameters

```bash
# Temperature (0.7-1.5)
# - Lower: more consistent
# - Higher: more varied

# Top-P (0.8-1.0)
# - Nucleus sampling parameter
# - Lower: more focused

# Repetition penalty (1.0-1.5)
# - Prevents repetition
```

## 📈 Performance Notes

### Apple Silicon M4 Pro (24GB)
- XTTS: ~30-40s per sentence, ~1.5GB peak memory
- MMS: ~5-10s per sentence, ~500MB peak memory
- VieNeu: ~10-20s per sentence, ~1GB peak memory
- ASR (Whisper Small): ~3-5s per sample

### CPU Optimization
- No CUDA (intentional)
- fp32 for stability on CPU
- Sequential inference (no parallel)
- Automatic tensor cleanup

## 🐛 Troubleshooting

### Out of Memory
```python
# Reduce model precision
torch.set_float32_matmul_precision('medium')

# Or use smaller models
# MMS: Smallest, fastest
# VieNeu: Medium size
# XTTS: Largest, slowest
```

### Model Loading Fails
```bash
# Clear cache
rm -rf ~/.cache/huggingface

# Reinstall dependencies
pip install --upgrade transformers torch torchaudio
```

### Audio Quality Issues
Check `outputs/reports/failure_analysis.json` for:
- Excessive silence (>30%)
- Clipping detection
- Volume too low
- Missing words (ASR mismatch)

## 📝 Sample Usage

```python
from evaluation import AudioProcessor, Logger
from models import get_model
from pathlib import Path

# Initialize
logger = Logger("test", Path("logs"))
model = get_model("aimy144/XTTSv2VietAudiobook", device="cpu")
model.load()

# Infer
text = "Xin chào, hôm nay là ngày 25 tháng 5 năm 2026."
audio, sr = model.infer(text)

# Save
AudioProcessor.save_audio(audio, "output.wav", sr)

# Analyze
AudioProcessor.generate_spectrogram(audio, sr, "spectrogram.png")

logger.info(f"Generated {len(audio)} samples at {sr}Hz")
```

## 🎓 Dataset Structure

```json
{
  "test_sets": {
    "short_sentences": [
      {
        "id": "short_001",
        "text": "Xin chào, hôm nay là ngày 25 tháng 5 năm 2026.",
        "category": "greeting_with_date",
        "difficulty": "easy"
      }
    ],
    "medium_sentences": [...],
    "long_paragraphs": [...],
    "edge_cases": [...],
    "voice_cloning_test": [...],
    "asr_qc_test": [...]
  }
}
```

## Important Notes: Vietnamese TTS Evaluation

### Common Issues with VieNeu
- **Câu ngắn**: Có thể không đọc tốt, nhiều khoảng lặng, âm nhiễu
- **Solution**: Test với các câu trung bình + dài, điều chỉnh temperature
- **LoRA versions**: Có thể cải thiện nhưng cần kiểm tra ASR output

### XTTS Evaluation
- Voice cloning: Cần reference audio chất lượng cao
- Best for: Long-form audiobook content
- Issues: Có thể slow trên CPU, cần MPS optimization

### MMS TTS Evaluation
- Ưu: Nhanh, nhẹ, stable trên CPU
- Nhược: Quality thấp hơn XTTS/VieNeu
- Best for: Quick TTS, embedded systems

## 📚 References

- [XTTS v2 Documentation](https://github.com/coqui-ai/TTS)
- [Meta MMS](https://github.com/facebookresearch/fairseq/tree/main/mms)
- [VieNeu](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v2)
- [faster-whisper](https://github.com/openai/whisper)
- [librosa](https://librosa.org/)

## 📄 License

This evaluation pipeline is provided as-is for research purposes.

---

**Last Updated**: May 2026  
**Python Version**: 3.11+  
**Device**: Apple Silicon M4 Pro (CPU-only)
1. **Normalization**: Different models produce audio at vastly different volumes. We normalize all outputs to -23 LUFS to ensure human evaluators and ASR systems are not biased by loudness.
2. **Text Preprocessing**: Some models (like MMS) might struggle with numbers or punctuation. The dataset `evaluation_texts.json` explicitly tests these corner cases.
3. **Reference Audio**: Zero-shot models rely heavily on the quality of the reference audio. Use clean, noise-free references for fair comparison.
4. **ASR Bias**: Whisper models may auto-correct unnatural pronunciations, so CER/WER doesn't fully capture "naturalness". Always complement with human MOS scores.
