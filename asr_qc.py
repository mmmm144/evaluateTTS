"""
ASR Quality Control script for TTS models
Test 2 main models: XTTS và VieNeu-TTS-0.3B-lora using sách.txt
"""
import os
import json
import argparse
import numpy as np
import pandas as pd
import whisper
from pathlib import Path
from tqdm import tqdm
from model_wrappers import XTTSWrapper, VieNeuLoraTTSWrapper
from utils.audio_utils import process_and_save_audio
import jiwer

def read_text_file(file_path, max_lines=None):
    """Read text from file and split into sentences"""
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Split by periods, question marks, exclamation marks
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if max_lines:
        sentences = sentences[:max_lines]
    
    return sentences

def generate_audio_for_text(model, text, output_path):
    """Generate audio from text using model"""
    try:
        audio, sr, latency, rtf = model.generate(text, output_path)
        if audio is None:
            return None, 0
        
        # Post-process audio
        processed_audio, final_sr = process_and_save_audio(
            audio=audio,
            sr=sr,
            output_path=output_path,
            target_sr=24000,
            target_lufs=-23.0,
            do_trim=True
        )
        
        return output_path, latency
    except Exception as e:
        print(f"Error generating audio for text: {e}")
        return None, 0

def transcribe_audio(audio_path, whisper_model, language="vi"):
    """Transcribe audio using Whisper"""
    try:
        result = whisper_model.transcribe(audio_path, language=language)
        return result["text"].strip()
    except Exception as e:
        print(f"Error transcribing audio: {e}")
        return ""

def compute_cer_wer(reference, hypothesis):
    """Compute Character Error Rate and Word Error Rate"""
    try:
        cer = jiwer.cer(reference, hypothesis)
        wer = jiwer.wer(reference, hypothesis)
        return cer, wer
    except Exception as e:
        print(f"Error computing metrics: {e}")
        return 1.0, 1.0

def main():
    parser = argparse.ArgumentParser(description="ASR Quality Control for TTS Models")
    parser.add_argument("--text_file", default="sách.txt", help="Path to text file")
    parser.add_argument("--output_dir", default="outputs_qc", help="Directory to save generated audio")
    parser.add_argument("--results_dir", default="results", help="Directory to save results")
    parser.add_argument("--whisper_model", default="small", help="Whisper model size (tiny, small, medium, large)")
    parser.add_argument("--max_lines", type=int, default=10, help="Max number of sentences to process")
    parser.add_argument("--device", default="cuda", help="Device to run on")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    
    # Load text
    print(f"[INFO] Loading text from {args.text_file}...")
    sentences = read_text_file(args.text_file, max_lines=args.max_lines)
    print(f"[INFO] Loaded {len(sentences)} sentences for QC")
    
    # Load Whisper model
    print(f"[INFO] Loading Whisper model ({args.whisper_model})...")
    whisper_asr = whisper.load_model(args.whisper_model, device=args.device)
    
    # Models to test
    models = [
        ("XTTS", XTTSWrapper(model_repo="aiMy144/XTTSv2VietAudiobook", device=args.device)),
        ("VieNeu-Lora", VieNeuLoraTTSWrapper(lora_repo="anyu205/VieNeu-TTS-0.3B-lora-aimy144-dataset", device=args.device)),
    ]
    
    qc_results = []
    
    for model_name, model_wrapper in models:
        print(f"\n{'='*60}")
        print(f"Testing {model_name}")
        print(f"{'='*60}")
        
        # Create output dir for this model
        model_out_dir = os.path.join(args.output_dir, model_name.replace(" ", "_").replace("-", "_"))
        os.makedirs(model_out_dir, exist_ok=True)
        
        # Load model
        try:
            print(f"[INFO] Loading {model_name} model...")
            model_wrapper.load_model()
        except Exception as e:
            print(f"[ERROR] Failed to load {model_name}: {e}")
            continue
        
        # Process each sentence
        for idx, sentence in enumerate(tqdm(sentences, desc=f"Processing {model_name}")):
            sentence = sentence.strip()
            if not sentence:
                continue
            
            audio_path = os.path.join(model_out_dir, f"sentence_{idx:03d}.wav")
            
            # Generate audio
            result_audio_path, latency = generate_audio_for_text(model_wrapper, sentence, audio_path)
            
            if result_audio_path is None:
                print(f"[WARN] Failed to generate audio for sentence {idx}: {sentence[:50]}")
                continue
            
            # Transcribe
            transcribed = transcribe_audio(result_audio_path, whisper_asr)
            
            # Compute metrics
            cer, wer = compute_cer_wer(sentence, transcribed)
            
            # Store results
            qc_results.append({
                "model": model_name,
                "sentence_idx": idx,
                "original_text": sentence,
                "transcribed_text": transcribed,
                "length": len(sentence),
                "cer": cer,
                "wer": wer,
                "latency_sec": latency,
                "match": "✓" if (cer == 0 and wer == 0) else "✗"
            })
    
    # Save results
    results_df = pd.DataFrame(qc_results)
    results_path = os.path.join(args.results_dir, "asr_qc_results.csv")
    results_df.to_csv(results_path, index=False, encoding='utf-8')
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"QC Summary")
    print(f"{'='*60}")
    
    summary_stats = []
    for model_name in [m[0] for m in models]:
        model_results = results_df[results_df['model'] == model_name]
        if len(model_results) > 0:
            avg_cer = model_results['cer'].mean()
            avg_wer = model_results['wer'].mean()
            perfect_matches = (model_results['match'] == '✓').sum()
            total = len(model_results)
            
            print(f"\n{model_name}:")
            print(f"  Avg CER: {avg_cer:.4f}")
            print(f"  Avg WER: {avg_wer:.4f}")
            print(f"  Perfect matches: {perfect_matches}/{total} ({100*perfect_matches/total:.1f}%)")
            print(f"  Avg Latency: {model_results['latency_sec'].mean():.2f}s")
            
            summary_stats.append({
                "model": model_name,
                "avg_cer": avg_cer,
                "avg_wer": avg_wer,
                "perfect_matches": perfect_matches,
                "total": total,
                "match_rate": 100*perfect_matches/total
            })
    
    # Save summary
    summary_df = pd.DataFrame(summary_stats)
    summary_path = os.path.join(args.results_dir, "asr_qc_summary.csv")
    summary_df.to_csv(summary_path, index=False, encoding='utf-8')
    
    print(f"\n[INFO] Results saved to {results_path}")
    print(f"[INFO] Summary saved to {summary_path}")
    print(f"[INFO] Audio files saved to {args.output_dir}")

if __name__ == "__main__":
    main()
