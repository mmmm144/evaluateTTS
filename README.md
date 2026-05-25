````markdown
# Vietnamese TTS Evaluation Pipeline

A complete, reproducible benchmarking framework for Vietnamese Text-to-Speech models.

## Supported Models (Evaluation Set 2)
- `aiMy144/XTTSv2VietAudiobook` - XTTS v2 fine-tuned on Vietnamese Audiobook
- `facebook/mms-tts-vie` - Meta's Massively Multilingual Speech (MMS-TTS)
- `anyu205/VieNeu-TTS-0.3B-lora-aimy144-dataset` - VieNeu 0.3B LoRA fine-tuned
- `pnnbao-ump/VieNeu-TTS-v2` - VieNeu TTS v2 Base

## Requirements
```bash
pip install -r requirements.txt
```
*Note: Make sure to install `vieneu` SDK for the VieNeu models and `TTS` library for XTTS.*

## Setup
By default, the pipeline uses `female_hcm_01.wav` as the reference audio for voice cloning (XTTS and VieNeu). Make sure you have this file in the root directory, or edit the file path in `model_wrappers/xtts.py`, `model_wrappers/vieneu.py` and `model_wrappers/vieneu_lora.py`.

## Pipeline Execution

### 1. Generate Audio
This script generates audio using all 4 models and applies standard post-processing (trim silence, resample to 24000Hz, normalize to -23 LUFS).
```bash
python generate.py --device cuda
```
Audio will be saved to `outputs/`.

### 2. Calculate Objective Metrics
Computes WER/CER (using Whisper), Speaker Similarity (using SpeechBrain ECAPA-TDNN), and acoustic features (latency, RTF, Pitch, Loudness).
```bash
python evaluate_metrics.py --whisper_model medium
```
Results saved to `results/metrics.csv`.

### 3. ASR Quality Control (New)
Test 2 main models (XTTS and VieNeu-Lora) using sentences from `sách.txt`. This generates audio and transcribes it back to check ASR accuracy (CER/WER).
```bash
python asr_qc.py --whisper_model small --max_lines 20 --device cuda
```
Results saved to:
- `results/asr_qc_results.csv` - Detailed results per sentence
- `results/asr_qc_summary.csv` - Summary statistics
- `outputs_qc/` - Generated audio files

**Note on VieNeu models**: 
- Short sentences may not be read well (lots of silence, noise)
- LoRA variant should perform better on domain-specific data

### 4. Visualizations & Report
Generate charts and a comprehensive Markdown report.
```bash
python visualize.py
python generate_report.py
```
Check `results/report.md` and `results/plots/`.

## Important Notes on Vietnamese TTS Evaluation Pitfalls
1. **Normalization**: Different models produce audio at vastly different volumes. We normalize all outputs to -23 LUFS to ensure human evaluators and ASR systems are not biased by loudness.
2. **Text Preprocessing**: Some models (like MMS) might struggle with numbers or punctuation. The dataset `evaluation_texts.json` explicitly tests these corner cases.
3. **Reference Audio**: Zero-shot models rely heavily on the quality of the reference audio. Use clean, noise-free references for fair comparison.
4. **ASR Bias**: Whisper models may auto-correct unnatural pronunciations, so CER/WER doesn't fully capture "naturalness". Always complement with human MOS scores.
5. **VieNeu Short Sentence Issue**: VieNeu models may struggle with very short sentences (< 5 words), producing excessive silence and noise. Consider this when interpreting results.

````
