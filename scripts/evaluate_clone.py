"""
Voice Cloning Evaluation Script.
Calculates speaker similarity, prosody, and timbre preservation against reference audio.
"""

import os
import json
import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm
import torch
import soundfile as sf
import librosa

from models import get_model
from evaluation import Logger, VoiceCloningEvaluator, AudioProcessor


def main():
    parser = argparse.ArgumentParser(description="Voice Cloning Evaluation")
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=[
            "aimy144/XTTSv2VietAudiobook",
            "facebook/mms-tts-vie",
            "anyu205/VieNeu-TTS-0.3B-lora-aimy144-dataset",
            "pnnbao-ump/VieNeu-TTS-v2"
        ],
        help="Models to evaluate"
    )
    parser.add_argument(
        "--ref-audio",
        type=str,
        default="female_hcm_01.wav",
        help="Path to reference speaker audio"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset/evaluation_texts.json",
        help="Path to test dataset"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs",
        help="Output directory"
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda", "mps"],
        default="cpu",
        help="Device to use"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Limit number of test texts per model"
    )

    args = parser.parse_args()
    
    output_dir = Path(args.output)
    log_dir = output_dir / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logger = Logger("evaluate_clone", log_dir)
    logger.info(f"Starting voice cloning evaluation...")
    
    # Check reference audio
    ref_path = Path(args.ref_audio)
    if not ref_path.exists():
        logger.error(f"Reference audio {args.ref_audio} not found!")
        return
        
    ref_audio_data, ref_sr = AudioProcessor.load_audio(str(ref_path))
    
    # Load dataset
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        logger.error(f"Dataset {args.dataset} not found!")
        return
        
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    # Get test texts (use various categories and lengths)
    test_texts = []
    for category, texts in data.get("test_sets", {}).items():
        for item in texts:
            test_texts.append(item["text"])
            if len(test_texts) >= args.limit:
                break
        if len(test_texts) >= args.limit:
            break
            
    logger.info(f"Loaded {len(test_texts)} evaluation texts")
    
    evaluator = VoiceCloningEvaluator()
    
    results = {}
    for model_name in args.models:
        logger.info(f"Evaluating cloning for {model_name}...")
        try:
            model = get_model(model_name, device=args.device)
            
            # Check if model supports voice cloning
            if not model.supports_cloning():
                logger.info(f"  Model {model_name} does NOT support voice cloning. Logging limitation.")
                # Save dummy result marking cloning not supported
                from evaluation.voice_cloning import CloningMetrics
                metrics = CloningMetrics(
                    reference_speaker="female_hcm_01",
                    test_text="Limitation test",
                    model_name=model_name,
                    cloning_method="none",
                    cloning_supported=False,
                    error_message="Model does not support speaker reference voice cloning."
                )
                evaluator.metrics.append(metrics)
                continue
                
            model.load()
            
            model_out_dir = output_dir / "audio" / model_name.lower().replace("/", "_").replace("-", "_")
            model_out_dir.mkdir(parents=True, exist_ok=True)
            
            for idx, text in enumerate(tqdm(test_texts, desc=f"Cloning {model_name}")):
                # Generate audio
                audio, sr = model.infer(text)
                
                if audio is None:
                    logger.warning(f"  Inference failed for model {model_name} on text {idx}")
                    continue
                    
                # Save generated audio
                out_path = model_out_dir / f"cloned_{idx:03d}.wav"
                AudioProcessor.save_audio(audio, str(out_path), sr)
                
                # Evaluate cloning metrics
                evaluator.evaluate_cloning(
                    reference_audio=ref_audio_data,
                    generated_audio=audio,
                    sr=sr,
                    model_name=model_name,
                    test_text=text,
                    reference_speaker="female_hcm_01"
                )
                
            model.unload()
            
        except Exception as e:
            logger.error(f"Failed during evaluation of {model_name}: {e}")
            continue
            
    # Save results
    metrics_out = output_dir / "metrics" / "voice_cloning_metrics.json"
    evaluator.save_metrics(metrics_out)
    
    summary = evaluator.get_summary()
    logger.info(f"Voice cloning evaluation complete! Summary: {summary}")


if __name__ == "__main__":
    main()
