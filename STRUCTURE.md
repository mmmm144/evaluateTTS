# Evaluation Pipeline Structure & Architecture

## 📦 Project Organization

### `/models/` - Model Wrappers
Abstraction layer for different TTS models, providing unified interface.

**Files:**
- `base.py` - Abstract base classes and interfaces
  - `BaseTTSModel` - Base class for all models
  - `TextToSpeechGenerator` - Generic TTS generator with batch support
  - `VoiceCloningModel` - Model with voice cloning capability
  - `MultiSpeakerTTS` - Model with multiple speaker support

- `xtts.py` - XTTS v2 Model (aimy144/XTTSv2VietAudiobook)
  - `XTTSv2Model` - Wrapper for XTTS with voice cloning
  - Features: Voice cloning, streaming, natural synthesis

- `mms.py` - Meta MMS TTS (facebook/mms-tts-vie)
  - `MMSTTSModel` - Lightweight, fast Vietnamese TTS
  - Features: Multi-lingual, CPU-friendly, multilingual

- `vieneu.py` - VieNeu TTS (both base and LoRA versions)
  - `VieNeuModel` - Unified wrapper for base and LoRA models
  - Features: LoRA support, Vietnamese-optimized

**Usage:**
```python
from models import get_model

model = get_model("aimy144/XTTSv2VietAudiobook", device="cpu")
model.load()
audio, sr = model.infer("Xin chào")
model.unload()
```

---

### `/evaluation/` - Evaluation Modules
Core evaluation framework with metrics and analysis tools.

**Files:**
- `base.py` - Foundation utilities
  - `TTSMetrics` - Dataclass for TTS metrics
  - `Logger` - Logging utility with file + console output
  - `AudioProcessor` - Audio I/O, feature extraction
  - `ResourceMonitor` - RAM usage tracking
  - `MetricsCollector` - Metrics aggregation and serialization
  - `TextNormalizer` - Vietnamese text preprocessing

- `tts_quality.py` - Quality evaluation metrics
  - `QualityMetrics` - Dataclass for quality scores
  - `QualityEvaluator` - Evaluate naturalness, pronunciation, etc.
  - `AnomalyDetector` - Detect repetition, missing words, hallucination
  - `ProsodicAnalyzer` - Pitch and energy contour analysis

- `voice_cloning.py` - Voice cloning evaluation
  - `CloningMetrics` - Dataclass for cloning metrics
  - `VoiceCloningEvaluator` - Speaker similarity, prosody preservation
  - DTW distance, speaker embedding similarity

- `asr_qc.py` - ASR-based quality control
  - `ASRQCResult` - Dataclass for ASR results
  - `ASRQCEvaluator` - WER/CER calculation, error analysis
  - Integrates with faster-whisper for CPU inference

- `audio_analysis.py` - Audio signal analysis
  - `AudioAnalysisResult` - Dataclass for audio metrics
  - `AudioAnalyzer` - Silence detection, frequency analysis
  - Spectrogram and waveform generation

**Usage:**
```python
from evaluation import QualityEvaluator, AudioProcessor

processor = AudioProcessor()
audio, sr = processor.load_audio("sample.wav")
silence_dur, regions = processor.detect_silence(audio, sr)

evaluator = QualityEvaluator()
metrics = evaluator.evaluate_audio(audio, sr, text, model_name)
```

---

### `/dataset/` - Test Data
Evaluation datasets with curated test cases.

**Files:**
- `evaluation_texts.json` - Main test dataset with categories:
  - `short_sentences` - Easy, quick tests (3-15 words)
  - `medium_sentences` - Medium complexity (15-30 words)
  - `long_paragraphs` - Audiobook-style (100-500 words)
  - `edge_cases` - Numbers, abbreviations, special chars
  - `voice_cloning_test` - For voice cloning evaluation
  - `asr_qc_test` - For ASR QC evaluation

**Structure:**
```json
{
  "test_sets": {
    "category_name": [
      {
        "id": "unique_id",
        "text": "Test text",
        "category": "type",
        "difficulty": "easy|medium|hard"
      }
    ]
  },
  "metadata": {...}
}
```

---

### `/scripts/` - Evaluation Scripts
Executable scripts for running evaluations.

**Files:**
- `evaluate_tts.py` - Main evaluation pipeline
  - Runs all evaluations on all models
  - Configurable: models, dataset, device, limits
  - CLI arguments: --models, --device, --asr-qc, --cloning

- `benchmark.py` - Performance benchmarking
  - Measures inference time, RTF, output size
  - Compares models by speed/efficiency
  - Outputs leaderboard

- `generate_report.py` - Report generation
  - Creates markdown reports from results
  - Generates leaderboard rankings
  - Aggregates all metrics

**Usage:**
```bash
# Full evaluation
python scripts/evaluate_tts.py

# With specific options
python scripts/evaluate_tts.py --models facebook/mms-tts-vie --device mps --limit 20

# Benchmark only
python scripts/benchmark.py --device cpu

# Generate report
python scripts/generate_report.py
```

---

### `/outputs/` - Results Directory

**Structure:**
```
outputs/
├── audio/
│   ├── xtts/              # Generated audio (WAV)
│   ├── mms/
│   ├── vieneu_lora/
│   └── vieneu_base/
├── asr/                   # ASR QC results (JSON)
├── metrics/               # Aggregated metrics
│   ├── metrics.json       # Raw metrics
│   ├── metrics.csv        # CSV format
│   ├── summary.json       # Summary stats
│   ├── quality_metrics.json
│   └── audio_analysis.json
├── logs/                  # Evaluation logs
├── reports/               # Generated reports
│   ├── evaluation_report.md
│   ├── leaderboard.md
│   ├── benchmark_results.json
│   └── report_summary.json
└── spectrograms/          # PNG visualizations
```

---

## 🔄 Data Flow

```
Dataset (evaluation_texts.json)
         ↓
Model Wrappers (models/*.py)
         ↓
         ├→ Audio Generation
         ├→ Quality Evaluation (evaluation/tts_quality.py)
         ├→ ASR QC (evaluation/asr_qc.py)
         ├→ Audio Analysis (evaluation/audio_analysis.py)
         └→ Voice Cloning (evaluation/voice_cloning.py)
         ↓
Metrics Collection (evaluation/base.py)
         ↓
Results Output (outputs/metrics/*.json)
         ↓
Report Generation (scripts/generate_report.py)
         ↓
Reports (outputs/reports/*.md)
```

---

## 🎯 Key Design Patterns

### 1. **Abstraction Hierarchy**
```
BaseTTSModel
    ├── TextToSpeechGenerator
    │   ├── VoiceCloningModel
    │   │   └── XTTSv2Model
    │   └── MultiSpeakerTTS
    │       └── MMSTTSModel
    └── VieNeuModel
```

### 2. **Dataclass-Based Metrics**
```python
@dataclass
class TTSMetrics:
    model_name: str
    text: str
    inference_time: float
    # ... more fields
```

### 3. **Sequential Pipeline**
- Load model → Infer → Evaluate → Save → Cleanup
- One sample at a time to minimize memory
- Automatic garbage collection

### 4. **Modular Evaluation**
Each evaluation aspect is independent:
- Quality evaluation (naturalness, pronunciation)
- Voice cloning (speaker similarity)
- ASR QC (WER, CER)
- Audio analysis (silence, clipping)

### 5. **Flexible Device Selection**
```python
device = "cpu"  # Default
device = "cuda"  # NVIDIA GPU
device = "mps"   # Apple Silicon
```

---

## 📊 Metrics Collection

### Inference Metrics
- `inference_time` - Time to generate audio
- `generation_time` - Total generation time
- `rtf` - Real-time factor (audio_duration / inference_time)
- `peak_memory_mb` - Peak RAM usage

### Audio Quality Metrics
- `clipping_detected` - Audio clipping
- `rms_level` - Root mean square level
- `peak_amplitude` - Maximum amplitude
- `noise_level` - Estimated noise floor
- `silence_duration` - Total silence duration

### ASR QC Metrics
- `wer_score` - Word error rate
- `cer_score` - Character error rate
- `exact_match` - Perfect match with original
- `missing_words` - Detected missing words
- `extra_words` - Detected hallucinated words

### Voice Cloning Metrics
- `speaker_similarity_cosine` - Cosine distance of embeddings
- `prosody_similarity` - Rhythm/intonation preservation
- `spectral_similarity` - Frequency content preservation
- `timbre_similarity` - Vocal quality preservation

---

## 🔧 Extension Points

### Adding a New Model
1. Create wrapper in `models/new_model.py`
2. Inherit from appropriate base class
3. Implement `load()`, `infer()`, `unload()`
4. Register in `models/__init__.py`

### Adding a New Metric
1. Create evaluator in `evaluation/new_metric.py`
2. Inherit from appropriate base class
3. Implement metric calculation
4. Integrate into evaluation pipeline

### Adding a New Dataset
1. Create JSON file in `dataset/`
2. Follow `evaluation_texts.json` structure
3. Use `--dataset` flag to specify

---

## 📝 File Size & Complexity

| File | Lines | Complexity |
|------|-------|-----------|
| evaluation/base.py | ~400 | High |
| evaluation/tts_quality.py | ~350 | Medium |
| evaluation/voice_cloning.py | ~350 | Medium |
| evaluation/asr_qc.py | ~350 | High |
| models/xtts.py | ~150 | Medium |
| models/mms.py | ~150 | Medium |
| models/vieneu.py | ~200 | Medium |
| scripts/evaluate_tts.py | ~400 | High |
| scripts/benchmark.py | ~250 | Medium |
| scripts/generate_report.py | ~300 | Medium |

---

## 🚀 Performance Optimization

### Memory
- Sequential inference (no batching)
- Automatic tensor cleanup
- Selective model loading
- ~1.5GB peak for XTTS, ~500MB for MMS

### Speed
- MPS acceleration for Apple Silicon
- fp32 on CPU for stability
- Optimized inference parameters

### I/O
- JSON/CSV serialization
- Spectrogram caching
- Lazy model loading

---

## 🔍 Debugging

### Check Logs
```bash
cat outputs/logs/evaluation_*.log
```

### Inspect Metrics
```bash
# View JSON metrics
cat outputs/metrics/metrics.json | python -m json.tool

# View CSV metrics
head outputs/metrics/metrics.csv
```

### Analyze Failures
```bash
cat outputs/reports/failure_analysis.json
```

### Test Single Model
```python
from models import get_model
from evaluation import Logger
from pathlib import Path

logger = Logger("debug", Path("outputs/logs"))
model = get_model("facebook/mms-tts-vie", device="cpu")
model.load()
audio, sr = model.infer("Test text")
print(f"Generated {len(audio)} samples at {sr}Hz")
```

---

## 📚 Dependencies Graph

```
torch, torchaudio
    ↓
transformers, huggingface-hub
    ↓
librosa, soundfile
    ↓
evaluation/ modules
    ↓
models/ wrappers
    ↓
scripts/ pipelines
```

---

**Version**: 1.0  
**Last Updated**: May 2026  
**Python**: 3.11+  
**Device Target**: Apple Silicon M4 Pro (CPU)
