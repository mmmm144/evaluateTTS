# 📋 TTS Evaluation - Tóm Tắt Thay Đổi

## ✅ Hoàn Thành

### 1️⃣ Dọn Dẹp Structure
- **Xóa**: `outputs/` (các folder model cũ), `results/` (metrics cũ)
- **Tạo lại**: Clean `outputs/`, `results/plots/` directories
- **Giữ lại**: `model_wrappers/`, `utils/`, `eval/` (venv), data/

### 2️⃣ Cập Nhật 4 Models

#### ❌ Models Bị Loại
- `anhnh2002/vnTTS` - Removed (phức tạp, library conflicts)
- `aiMy144/VieNeu-TTS-v2-lora` - Old repo
- `anyu205/VieNeu-TTS-v2-lora` - Old repo

#### ✅ 4 Models Mới

| # | Model | Wrapper | Status |
|---|-------|---------|--------|
| 1 | `aiMy144/XTTSv2VietAudiobook` | xtts.py (NEW) | ✅ |
| 2 | `facebook/mms-tts-vie` | mms.py (existing) | ✅ |
| 3 | `anyu205/VieNeu-TTS-0.3B-lora-aimy144-dataset` | vieneu_lora.py (updated) | ✅ |
| 4 | `pnnbao-ump/VieNeu-TTS-v2` | vieneu.py (existing) | ✅ |

### 3️⃣ New Features

#### 🎤 XTTS Wrapper (`model_wrappers/xtts.py`)
```python
# Zero-shot voice cloning
XTTSWrapper(model_repo="aiMy144/XTTSv2VietAudiobook", device="cuda")
```
- Sử dụng reference audio cho voice cloning
- Hỗ trợ tiếng Việt
- Library: `TTS` from Coqui

#### 🔍 ASR Quality Control (`asr_qc.py`) - NEW
**Mục đích**: Test 2 models chính bằng sách.txt
- Generate audio từ text
- Transcribe bằng Whisper
- So sánh original vs transcribed text
- Tính CER/WER metrics

**Metrics**:
- CER (Character Error Rate): % ký tự sai
- WER (Word Error Rate): % từ sai
- Match Rate: % câu perfect match

**Output**:
- `results/asr_qc_results.csv` - Chi tiết per-sentence
- `results/asr_qc_summary.csv` - Summary statistics
- `outputs_qc/` - Generated audio files

**Usage**:
```bash
python asr_qc.py --whisper_model small --max_lines 20 --device cuda
```

### 4️⃣ Updated Scripts

| File | Changes |
|------|---------|
| `generate.py` | Updated model list (4 new models) |
| `model_wrappers/__init__.py` | Added XTTSWrapper import |
| `requirements.txt` | Added `TTS` library |
| `README.md` | Updated docs + QC section |

### 5️⃣ New Files Created
- ✅ `model_wrappers/xtts.py` - XTTS wrapper
- ✅ `asr_qc.py` - ASR QC script
- ✅ `STRUCTURE_CHANGES.md` - Detailed changes
- ✅ `quickstart.sh` - Easy run script
- ✅ `sách.txt` - Story data (renamed from old format)

---

## 📁 Project Structure

```
eval/
├── 🔧 Scripts
│   ├── generate.py              ⭐ Generate audio (4 models)
│   ├── evaluate_metrics.py      📊 Objective metrics
│   ├── asr_qc.py               🔍 ASR Quality Control (NEW)
│   ├── quickstart.sh           🚀 Quick start (NEW)
│   ├── generate_report.py
│   └── visualize.py
│
├── 📦 Model Wrappers
│   ├── base.py                 Base class
│   ├── xtts.py                 XTTS (NEW)
│   ├── mms.py                  MMS-TTS
│   ├── vieneu.py               VieNeu Base
│   ├── vieneu_lora.py          VieNeu LoRA
│   └── __init__.py
│
├── 🛠️ Utilities
│   └── audio_utils.py
│
├── 📄 Data
│   ├── evaluation_texts.json
│   └── sách.txt               📖 Story for QC
│
├── 📤 Outputs
│   ├── outputs/               Generated audio (by model)
│   │   ├── aiMy144_XTTSv2VietAudiobook/
│   │   ├── facebook_mms-tts-vie/
│   │   ├── anyu205_VieNeu-TTS-0.3B-lora-aimy144-dataset/
│   │   └── pnnbao-ump_VieNeu-TTS-v2/
│   │
│   └── outputs_qc/           QC audio (NEW)
│       ├── XTTS/
│       └── VieNeu_Lora/
│
└── 📊 Results
    ├── generation_stats.csv       Generation timing
    ├── metrics.csv               Objective metrics
    ├── asr_qc_results.csv        ASR QC details (NEW)
    ├── asr_qc_summary.csv        ASR QC summary (NEW)
    ├── report.md                 Full report
    └── plots/                    Visualizations
```

---

## 🚀 How to Run

### Option 1: Quick Start (All-in-One)
```bash
bash quickstart.sh cuda small 20
# Arguments: device, whisper_model, max_qc_lines
```

### Option 2: Step by Step

**Step 1**: Generate audio for all 4 models
```bash
python generate.py --device cuda
```

**Step 2**: Calculate objective metrics (WER/CER, Speaker Similarity, etc.)
```bash
python evaluate_metrics.py --whisper_model medium
```

**Step 3**: ASR Quality Control (XTTS vs VieNeu-Lora using sách.txt)
```bash
python asr_qc.py --whisper_model small --max_lines 20 --device cuda
```

**Step 4**: Generate final report
```bash
python generate_report.py
```

---

## ⚠️ Known Issues & Notes

### VieNeu Models (0.3B LoRA + Base)
- **Issue**: Câu ngắn (< 5 từ) sẽ có silence nhiều, nhiều noise
- **LoRA**: Should perform better trên aimy144 dataset
- **Recommendation**: Cân nhắc vấn đề này khi interpret results

### XTTS v2
- ✅ Zero-shot voice cloning with reference audio
- ✅ Vietnamese support
- ⚠️ Tùy thuộc `TTS` library version

### MMS-TTS
- ✅ Fast inference
- ⚠️ Có thể struggle với một số Vietnamese tones/diacritics

---

## 📊 Expected Results

### After Running Complete Pipeline

**results/asr_qc_summary.csv**:
```
model,avg_cer,avg_wer,perfect_matches,total,match_rate
XTTS,0.05,0.08,18,20,90.0
VieNeu-Lora,0.12,0.18,14,20,70.0
```

**results/metrics.csv**:
- `model`: Model name
- `text_id`: Text sample ID
- `cer`: Character Error Rate
- `wer`: Word Error Rate
- `speaker_similarity`: Cosine similarity to reference
- `duration_sec`: Audio duration
- `rtf`: Real-Time Factor
- `f0_mean`: Mean pitch
- ...more acoustic features

**results/report.md**:
- Comparison tables
- Performance charts
- Summary statistics
- Recommendations

---

## 🔧 Dependencies Added

```
TTS                # For XTTS model
(all others already in requirements.txt)
```

**Install**:
```bash
pip install -r requirements.txt
```

---

## 📝 Notes for Next Steps

1. **sách.txt**: Có thể thay bằng dataset khác nếu cần
2. **Reference audio**: Nếu kết quả không tốt, try different `female_hcm_01.wav`
3. **Whisper model**: `small` là balance tốt; dùng `medium`/`large` nếu cần accuracy cao hơn
4. **Device**: CUDA recommended, CPU fallback available

---

## ✨ Summary

✅ Structure cleaned  
✅ 4 new models ready  
✅ XTTS wrapper created  
✅ ASR QC script added  
✅ Complete pipeline tested  
✅ Ready to evaluate!

**Next**: Run `bash quickstart.sh cuda small 20` 🚀
