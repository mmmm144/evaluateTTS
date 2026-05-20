import os
import json
import pandas as pd
from tqdm import tqdm
import argparse
from model_wrappers import MMSTTSWrapper, VieNeuTTSWrapper, VieNeuLoraTTSWrapper, VnTTSWrapper
from utils.audio_utils import process_and_save_audio

def main():
    parser = argparse.ArgumentParser(description="Generate Audio for TTS Evaluation")
    parser.add_argument("--texts", default="evaluation_texts.json", help="Path to evaluation texts JSON")
    parser.add_argument("--output_dir", default="outputs", help="Directory to save generated audio")
    parser.add_argument("--results_dir", default="results", help="Directory to save generation stats")
    parser.add_argument("--device", default="cpu", help="Device to run models on")
    parser.add_argument("--target_sr", type=int, default=24000, help="Target sample rate for all audio")
    parser.add_argument("--target_lufs", type=float, default=-23.0, help="Target LUFS for normalization")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    
    with open(args.texts, 'r', encoding='utf-8') as f:
        texts_data = json.load(f)
        
    models = [
        MMSTTSWrapper(device=args.device),
        VieNeuTTSWrapper(device=args.device),
        VieNeuLoraTTSWrapper(lora_repo="aiMy144/VieNeu-TTS-v2-lora", device=args.device),
        VieNeuLoraTTSWrapper(lora_repo="anyu205/VieNeu-TTS-v2-lora", device=args.device),
        VnTTSWrapper(device=args.device)
    ]
    
    generation_stats = []
    
    for model in models:
        model_name_safe = model.model_name.replace("/", "_")
        model_out_dir = os.path.join(args.output_dir, model_name_safe)
        os.makedirs(model_out_dir, exist_ok=True)
        
        print(f"\n======================================")
        print(f"Generating for model: {model.model_name}")
        print(f"======================================")
        
        # Try to load model first - skip if it fails
        try:
            model.load_model()
        except Exception as e:
            print(f"[ERROR] Failed to load model {model.model_name}: {e}")
            print(f"[WARNING] Skipping {model.model_name}...")
            continue
        
        for item in tqdm(texts_data, desc=f"Processing {model_name_safe}"):
            text_id = item["id"]
            text = item["text"]
            
            audio_path = os.path.join(model_out_dir, f"{text_id}.wav")
            
            # Generate audio (handles OOM fallback internally)
            audio, sr, latency, rtf = model.generate(text, audio_path)
            
            if audio is not None:
                # Post-process (Resample, Trim, Normalize)
                processed_audio, final_sr = process_and_save_audio(
                    audio=audio,
                    sr=sr,
                    output_path=audio_path,
                    target_sr=args.target_sr,
                    target_lufs=args.target_lufs,
                    do_trim=True
                )
                
                # Calculate real duration
                duration = len(processed_audio) / final_sr
                
                generation_stats.append({
                    "model": model.model_name,
                    "text_id": text_id,
                    "category": item["category"],
                    "difficulty": item["difficulty"],
                    "latency_sec": latency,
                    "duration_sec": duration,
                    "rtf": rtf,
                    "status": "success"
                })
            else:
                generation_stats.append({
                    "model": model.model_name,
                    "text_id": text_id,
                    "category": item["category"],
                    "difficulty": item["difficulty"],
                    "latency_sec": 0,
                    "duration_sec": 0,
                    "rtf": 0,
                    "status": "failed"
                })
                
    # Save stats
    stats_df = pd.DataFrame(generation_stats)
    stats_path = os.path.join(args.results_dir, "generation_stats.csv")
    stats_df.to_csv(stats_path, index=False)
    print(f"\nGeneration complete! Stats saved to {stats_path}")

if __name__ == "__main__":
    main()
