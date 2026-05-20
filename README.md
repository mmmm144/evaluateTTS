# Vietnamese TTS Evaluation Pipeline

A complete, reproducible benchmarking framework for Vietnamese Text-to-Speech models.

## Supported Models
- `aiMy144/VieNeu-TTS-v2-lora`
- `pnnbao-ump/VieNeu-TTS-v2`
- `anhnh2002/vnTTS`
- `facebook/mms-tts-vie`

## Requirements
```bash
pip install -r requirements.txt
```
*Note: Make sure to install `vieneu` SDK for the VieNeu models.*

## Setup
By default, the pipeline uses `female_hcm_01.wav` as the reference audio for voice cloning (VieNeu). Make sure you have this file in the root directory, or edit the file path in `model_wrappers/vieneu.py` and `model_wrappers/vieneu_lora.py`.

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

### 3. Subjective Listening Test (Optional)
Generate a blind test package and an Excel template for human MOS scoring.
```bash
python generate_listening_test.py --num_samples 10
```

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
