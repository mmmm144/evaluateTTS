# TTS Evaluation - Structure Cleanup & Model Update

## Summary of Changes

### 1. Cleaned Up Structure
- ✅ Deleted old `outputs/` folder (cleaned up old model outputs)
- ✅ Deleted old `results/` folder (cleaned up old metrics)
- ✅ Recreated clean `outputs/` and `results/` directories
- ✅ Kept: `data/`, `model_wrappers/`, `utils/`, `eval/` (venv)

### 2. Model Updates (4 Models)
**Old Models:**
- ❌ anhnh2002/vnTTS (removed - complex library dependency)
- ❌ aiMy144/VieNeu-TTS-v2-lora (removed - old repo)
- ❌ anyu205/VieNeu-TTS-v2-lora (removed - old repo)

**New Models (Evaluation Set 2):**
1. ✅ `aiMy144/XTTSv2VietAudiobook` - XTTS v2 (NEW wrapper created)
2. ✅ `facebook/mms-tts-vie` - MMS-TTS (existing wrapper)
3. ✅ `anyu205/VieNeu-TTS-0.3B-lora-aimy144-dataset` - VieNeu 0.3B LoRA (updated)
4. ✅ `pnnbao-ump/VieNeu-TTS-v2` - VieNeu Base (existing wrapper)

### 3. New Features

#### New Wrapper: XTTS
- **File**: `model_wrappers/xtts.py`
- **Features**: Zero-shot voice cloning using speaker reference audio
- **Language**: Vietnamese (vi)
- Uses TTS library from Coqui

#### New QC Script: ASR Quality Control
- **File**: `asr_qc.py`
- **Purpose**: Test 2 main models (XTTS + VieNeu-Lora) using sentences from `sách.txt`
- **Metrics**: CER (Character Error Rate), WER (Word Error Rate)
- **Process**: Generate audio → Transcribe (Whisper) → Compare with original
- **Output**:
  - `results/asr_qc_results.csv` - per-sentence results
  - `results/asr_qc_summary.csv` - summary statistics
  - `outputs_qc/` - generated audio files

### 4. Updated Files
- ✅ `generate.py` - Updated model list to 4 new models
- ✅ `model_wrappers/__init__.py` - Added XTTSWrapper import
- ✅ `README.md` - Updated documentation with new models and QC section

### 5. File Structure
```
eval/
├── generate.py                     # Main generation script (updated)
├── evaluate_metrics.py             # Objective metrics (unchanged)
├── asr_qc.py                      # NEW: ASR Quality Control
├── README.md                       # Updated documentation
├── evaluation_texts.json          # Test texts
├── sách.txt                       # Story data for QC
├── requirements.txt               # Dependencies
│
├── model_wrappers/                # Model wrappers
│   ├── __init__.py               # Updated: added XTTSWrapper
│   ├── base.py                   # Base class (unchanged)
│   ├── xtts.py                   # NEW: XTTS wrapper
│   ├── mms.py                    # MMS wrapper (unchanged)
│   ├── vieneu.py                 # VieNeu base (unchanged)
│   ├── vieneu_lora.py            # VieNeu LoRA (updated model ID)
│   └── vntts.py                  # (REMOVED from workflow)
│
├── utils/
│   └── audio_utils.py            # Audio processing (unchanged)
│
├── outputs/                       # Generated audio (by model)
│   ├── aiMy144_XTTSv2VietAudiobook/
│   ├── facebook_mms-tts-vie/
│   ├── anyu205_VieNeu-TTS-0.3B-lora-aimy144-dataset/
│   └── pnnbao-ump_VieNeu-TTS-v2/
│
├── outputs_qc/                    # QC ASR audio
│   ├── XTTS/
│   └── VieNeu_Lora/
│
└── results/
    ├── generation_stats.csv       # Generation performance stats
    ├── metrics.csv                # Objective evaluation metrics
    ├── asr_qc_results.csv         # ASR QC detailed results (NEW)
    ├── asr_qc_summary.csv         # ASR QC summary (NEW)
    ├── report.md                  # Full report
    └── plots/                     # Visualization plots
```

## Running Evaluation

### Step 1: Generate Audio (All 4 Models)
```bash
python generate.py --device cuda
```

### Step 2: Evaluate Metrics (Objective)
```bash
python evaluate_metrics.py --whisper_model medium
```

### Step 3: ASR Quality Control (2 Main Models)
```bash
python asr_qc.py --whisper_model small --max_lines 20 --device cuda
```

### Step 4: Generate Report
```bash
python generate_report.py
```

## Known Issues & Notes

### VieNeu Models (0.3B LoRA & Base)
- ⚠️ Short sentences (< 5 words) may have excessive silence and noise
- ⚠️ LoRA variant should perform better on aimy144 dataset
- Consider in QC results interpretation

### XTTS v2
- ✅ Zero-shot voice cloning with reference audio
- ✅ Good multilingual support (Vietnamese included)
- Check TTS library version compatibility

### MMS-TTS
- ✅ Fast inference
- Note: May have issues with certain Vietnamese tones/diacritics

## Next Steps (Optional)
- [ ] Add human MOS (Mean Opinion Score) evaluation
- [ ] Add objective voice quality metrics (PESQ, etc.)
- [ ] Fine-tune reference audio for voice cloning
- [ ] Add batch processing for large-scale evaluation
- [ ] Create WebUI for real-time testing
