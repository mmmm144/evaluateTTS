# Vietnamese TTS Evaluation Report

## Objective Metrics Summary

This report provides an automated benchmark of the generated audio for Vietnamese Text-to-Speech models.

### Average Metrics by Model

| model                      |    cer |    wer |    rtf |   speaker_similarity |   f0_mean |   pitch_variance |
|:---------------------------|-------:|-------:|-------:|---------------------:|----------:|-----------------:|
| aiMy144_VieNeu-TTS-v2-lora | 0.9733 | 1.0408 | 3.6173 |               0.0311 |   165.399 |          827.111 |
| anhnh2002_vnTTS            | 0.4586 | 0.5974 | 0.652  |               0.5303 |   178.072 |          878.789 |
| anyu205_VieNeu-TTS-v2-lora | 1.0547 | 1.1678 | 3.7329 |               0.1067 |   175.473 |          445.5   |
| mms-tts-vie                | 0.1887 | 0.3376 | 0.1295 |               0.2062 |   126.585 |         2875.71  |
| pnnbao-ump_VieNeu-TTS-v2   | 1.1584 | 1.2858 | 2.7426 |               0.0008 |   128.568 |          469.532 |

## Visualizations

### Character and Word Error Rate (CER/WER)
Lower is better. Assessed using OpenAI Whisper.
![CER/WER](plots/cer_wer_comparison.png)

### Real Time Factor (RTF)
Lower is better. Measures generation speed relative to audio duration on CPU.
![RTF](plots/rtf_comparison.png)

### Speaker Similarity
Higher is better. Computed using ECAPA-TDNN embeddings cosine similarity between generated audio and reference audio.
![Speaker Similarity](plots/speaker_similarity_comparison.png)

### Mean Fundamental Frequency (F0)
Shows the pitch distribution across generated samples for different models.
![F0 Mean](plots/f0_mean_comparison.png)

## Evaluation Details
- **Hardware**: CPU Inference
- **Audio Processing**: All outputs are normalized to -23 LUFS and resampled to 24000Hz for a fair comparison.
- **ASR**: Whisper Medium model.
- **Dataset**: `evaluation_texts.json` with 50 diverse sentences covering numbers, English-mixed, difficult pronunciations, and various sentence lengths.
