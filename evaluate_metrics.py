import os
import glob
import pandas as pd
import numpy as np
import librosa
from tqdm import tqdm
import torch
import parselmouth
from parselmouth.praat import call
from transformers import pipeline
import jiwer
import argparse
import whisper

# For speaker similarity
try:
    from speechbrain.inference.speaker import EncoderClassifier
except ImportError:
    EncoderClassifier = None

def get_pitch_features(audio_path):
    """Extract pitch features using Praat-Parselmouth"""
    try:
        sound = parselmouth.Sound(audio_path)
        pitch = call(sound, "To Pitch", 0.0, 75, 600)
        pitch_values = pitch.selected_array['frequency']
        pitch_values = pitch_values[pitch_values > 0] # remove unvoiced
        
        if len(pitch_values) == 0:
            return 0, 0
            
        f0_mean = np.mean(pitch_values)
        pitch_variance = np.var(pitch_values)
        return f0_mean, pitch_variance
    except Exception as e:
        print(f"Error extracting pitch for {audio_path}: {e}")
        return 0, 0

def get_acoustic_features(audio_path):
    """Extract acoustic features like RMS, Peak Amplitude, Silence Ratio"""
    y, sr = librosa.load(audio_path, sr=None)
    
    # Duration
    duration = librosa.get_duration(y=y, sr=sr)
    
    # Peak amplitude
    peak_amp = np.max(np.abs(y))
    
    # RMS Energy
    rms = np.sqrt(np.mean(y**2))
    
    # Silence ratio (using simple threshold)
    intervals = librosa.effects.split(y, top_db=30)
    non_silent_duration = sum([(end - start) / sr for start, end in intervals])
    silence_ratio = 1.0 - (non_silent_duration / duration) if duration > 0 else 0
    
    return duration, peak_amp, rms, silence_ratio

def compute_speaker_similarity(ref_audio, gen_audio, model_classifier):
    """Compute cosine similarity between embeddings of reference and generated audio"""
    if model_classifier is None:
        return 0.0
        
    try:
        signal1, fs1 = librosa.load(ref_audio, sr=16000)
        signal2, fs2 = librosa.load(gen_audio, sr=16000)
        
        emb1 = model_classifier.encode_batch(torch.tensor(signal1).unsqueeze(0))
        emb2 = model_classifier.encode_batch(torch.tensor(signal2).unsqueeze(0))
        
        # Cosine similarity
        cos = torch.nn.CosineSimilarity(dim=-1)
        sim = cos(emb1, emb2).item()
        return sim
    except Exception as e:
        print(f"Error computing speaker similarity: {e}")
        return 0.0

def main():
    parser = argparse.ArgumentParser(description="Evaluate Objective Metrics")
    parser.add_argument("--output_dir", default="outputs", help="Directory with generated audios")
    parser.add_argument("--results_dir", default="results", help="Directory to save metrics")
    parser.add_argument("--ref_audio", default="female_hcm_01.wav", help="Reference audio for speaker similarity")
    parser.add_argument("--whisper_model", default="medium", help="Whisper model for ASR")
    parser.add_argument("--texts", default="evaluation_texts.json", help="Original texts JSON")
    args = parser.parse_args()
    
    os.makedirs(args.results_dir, exist_ok=True)
    
    # Load original texts
    import json
    with open(args.texts, 'r', encoding='utf-8') as f:
        texts_data = json.load(f)
    text_dict = {item['id']: item['text'] for item in texts_data}
    
    # 1. Load ASR Model (Whisper)
    print(f"Loading Whisper model ({args.whisper_model})...")
    asr_model = whisper.load_model(args.whisper_model)
    
    # 2. Load Speaker Embedding Model
    print("Loading ECAPA-TDNN for Speaker Similarity...")
    if EncoderClassifier is not None:
        speaker_model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb", 
            savedir="tmpdir"
        )
    else:
        speaker_model = None
        print("Warning: speechbrain not installed. Skipping speaker similarity.")
        
    results = []
    
    models = os.listdir(args.output_dir)
    for model_name in models:
        model_dir = os.path.join(args.output_dir, model_name)
        if not os.path.isdir(model_dir):
            continue
            
        print(f"\nEvaluating metrics for {model_name}...")
        audio_files = glob.glob(os.path.join(model_dir, "*.wav"))
        
        for audio_path in tqdm(audio_files):
            text_id = os.path.basename(audio_path).replace(".wav", "")
            if text_id not in text_dict:
                continue
                
            ground_truth = text_dict[text_id]
            
            # Transcription
            transcription_result = asr_model.transcribe(audio_path, language="vi")
            hypothesis = transcription_result["text"].strip()
            
            # Clean text for jiwer (lowercase, remove punctuation)
            import re
            def clean_text(t):
                t = t.lower()
                t = re.sub(r'[^\w\s]', '', t)
                return t
                
            gt_clean = clean_text(ground_truth)
            hyp_clean = clean_text(hypothesis)
            
            # WER / CER
            wer = jiwer.wer(gt_clean, hyp_clean)
            cer = jiwer.cer(gt_clean, hyp_clean)
            
            # Acoustic Features
            duration, peak_amp, rms, silence_ratio = get_acoustic_features(audio_path)
            
            # Pitch Features
            f0_mean, pitch_var = get_pitch_features(audio_path)
            
            # Speaker Similarity
            if os.path.exists(args.ref_audio):
                spk_sim = compute_speaker_similarity(args.ref_audio, audio_path, speaker_model)
            else:
                spk_sim = 0.0
                
            results.append({
                "model": model_name,
                "text_id": text_id,
                "wer": wer,
                "cer": cer,
                "f0_mean": f0_mean,
                "pitch_variance": pitch_var,
                "duration": duration,
                "peak_amplitude": peak_amp,
                "rms_energy": rms,
                "silence_ratio": silence_ratio,
                "speaker_similarity": spk_sim,
                "asr_hypothesis": hypothesis
            })
            
    df = pd.DataFrame(results)
    
    # Merge with generation stats if exists
    stats_path = os.path.join(args.results_dir, "generation_stats.csv")
    if os.path.exists(stats_path):
        stats_df = pd.read_csv(stats_path)
        # Fix model naming difference (wrapper name vs dir name)
        stats_df['model_dir'] = stats_df['model'].apply(lambda x: x.replace("/", "_"))
        df = pd.merge(df, stats_df, left_on=["model", "text_id"], right_on=["model_dir", "text_id"], how="left")
        
    metrics_path = os.path.join(args.results_dir, "metrics.csv")
    df.to_csv(metrics_path, index=False)
    print(f"\nMetrics evaluation complete. Saved to {metrics_path}")

if __name__ == "__main__":
    main()
