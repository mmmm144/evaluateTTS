"""
ASR Quality Control Script.
Generates audio from sách.txt, transcribes via faster-whisper, and compares original vs ASR outputs.
Calculates CER, WER, tone differences, missing/extra words, and logs detailed errors.
"""

import os
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import re

from models import get_model
from evaluation import Logger, ASRQCEvaluator, AudioProcessor


def parse_sentences_from_file(file_path: Path, max_lines: int = None) -> list:
    """Read a text file and split it into clean sentences."""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
        
    # Split sentences by period, question mark, or exclamation mark followed by whitespace
    sentences = re.split(r'(?<=[.!?])\s+', content)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if max_lines:
        sentences = sentences[:max_lines]
        
    return sentences


def main():
    parser = argparse.ArgumentParser(description="ASR Quality Control Evaluation")
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=[
            "aimy144/XTTSv2VietAudiobook",
            "anyu205/VieNeu-TTS-0.3B-lora-aimy144-dataset"
        ],
        help="Primary models to run ASR QC"
    )
    parser.add_argument(
        "--text-file",
        type=str,
        default="sách.txt",  # Standard Vietnamese sách.txt
        help="Path to story text file"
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
        help="Device to run on"
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default="small",
        help="Whisper model size (tiny, small, medium)"
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=10,
        help="Max number of sentences to read from text file"
    )

    args = parser.parse_args()
    
    output_dir = Path(args.output)
    log_dir = output_dir / "logs"
    asr_dir = output_dir / "asr"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    asr_dir.mkdir(parents=True, exist_ok=True)
    
    logger = Logger("evaluate_asr_qc", log_dir)
    logger.info(f"Starting ASR Quality Control...")
    
    # Read text file
    text_path = Path(args.text_file)
    if not text_path.exists():
        # Fallback to books with different spelling variants
        text_path = Path("sách.txt")
        if not text_path.exists():
            logger.error(f"Story text file not found!")
            return
            
    sentences = parse_sentences_from_file(text_path, max_lines=args.max_lines)
    logger.info(f"Loaded {len(sentences)} sentences from {text_path} for ASR QC")
    
    # Initialize ASR QC Evaluator
    logger.info(f"Loading Whisper {args.whisper_model} on {args.device}...")
    evaluator = ASRQCEvaluator(asr_model=args.whisper_model, device=args.device)
    
    qc_details = []
    error_logs = []
    
    for model_name in args.models:
        logger.info(f"Running ASR QC on {model_name}...")
        try:
            model = get_model(model_name, device=args.device)
            model.load()
            
            model_out_dir = output_dir / "audio" / model_name.lower().replace("/", "_").replace("-", "_")
            model_out_dir.mkdir(parents=True, exist_ok=True)
            
            for idx, text in enumerate(tqdm(sentences, desc=f"QC {model_name}")):
                # Generate audio
                audio, sr = model.infer(text)
                
                if audio is None:
                    logger.warning(f"Inference failed for {model_name} on sentence {idx}")
                    continue
                    
                # Save generated WAV
                audio_filename = f"qc_{idx:03d}.wav"
                audio_path = model_out_dir / audio_filename
                AudioProcessor.save_audio(audio, str(audio_path), sr)
                
                # Perform ASR QC
                result = evaluator.evaluate_qc(
                    original_text=text,
                    generated_audio_path=str(audio_path),
                    model_name=model_name,
                    audio_data=audio,
                    sr=sr
                )
                
                qc_details.append({
                    "model": model_name,
                    "sentence_idx": idx,
                    "original_text": text,
                    "asr_output": result.asr_output,
                    "wer": result.wer_score,
                    "cer": result.cer_score,
                    "exact_match": result.exact_match,
                    "qc_score": result.qc_score,
                    "has_clipping": result.has_clipping,
                    "has_long_silence": result.has_long_silence,
                    "has_audio_cutoff": result.has_audio_cutoff
                })
                
                # Collect errors for report
                if not result.exact_match or result.wer_score > 0.0:
                    err_msg = f"Model: {model_name} | Sentence {idx}\n"
                    err_msg += f"  - Original: '{text}'\n"
                    err_msg += f"  - ASR Out:  '{result.asr_output}'\n"
                    if result.missing_words:
                        err_msg += f"  - Missing words: {result.missing_words}\n"
                    if result.extra_words:
                        err_msg += f"  - Extra words: {result.extra_words}\n"
                    if result.repeated_words:
                        err_msg += f"  - Duplicated words: {result.repeated_words}\n"
                    if result.wrong_tones:
                        err_msg += f"  - Wrong tones: {result.wrong_tones}\n"
                    if result.has_audio_cutoff:
                        err_msg += f"  - [WARNING] Audio cutoff detected (suspiciously short)\n"
                    err_msg += "\n"
                    error_logs.append(err_msg)
                    
            model.unload()
            
        except Exception as e:
            logger.error(f"Failed ASR QC for {model_name}: {e}")
            continue
            
    # Save CSV tables
    df_qc = pd.DataFrame(qc_details)
    df_qc.to_csv(asr_dir / "asr_qc_results.csv", index=False, encoding="utf-8")
    
    # Save error log text file
    error_txt_path = asr_dir / "asr_errors.txt"
    with open(error_txt_path, "w", encoding="utf-8") as f:
        f.writelines(error_logs)
        
    logger.info(f"Detailed ASR errors logged in {error_txt_path}")
    
    # Compile model averages
    summary_stats = []
    for model_name in args.models:
        model_df = df_qc[df_qc["model"] == model_name]
        if len(model_df) > 0:
            avg_cer = model_df["cer"].mean()
            avg_wer = model_df["wer"].mean()
            perfect_matches = model_df["exact_match"].sum()
            total = len(model_df)
            match_rate = perfect_matches / total if total > 0 else 0
            
            logger.info(f"QC Summary for {model_name}:")
            logger.info(f"  Avg CER: {avg_cer:.4%}")
            logger.info(f"  Avg WER: {avg_wer:.4%}")
            logger.info(f"  Match Rate: {match_rate:.2%} ({perfect_matches}/{total})")
            
            summary_stats.append({
                "model": model_name,
                "avg_cer": avg_cer,
                "avg_wer": avg_wer,
                "perfect_matches": perfect_matches,
                "total": total,
                "match_rate": match_rate
            })
            
    df_summary = pd.DataFrame(summary_stats)
    df_summary.to_csv(asr_dir / "asr_qc_summary.csv", index=False, encoding="utf-8")
    
    # Save failure analysis JSON (top failed sentences)
    failed_sentences = df_qc[df_qc["wer"] > 0.2].sort_values("wer", ascending=False).head(5)
    failure_list = []
    for _, row in failed_sentences.iterrows():
        failure_list.append({
            "model": row["model"],
            "sentence_idx": int(row["sentence_idx"]),
            "original_text": row["original_text"],
            "asr_output": row["asr_output"],
            "wer": float(row["wer"]),
            "cer": float(row["cer"])
        })
        
    with open(output_dir / "reports" / "failure_analysis.json", "w", encoding="utf-8") as f:
        json.dump(failure_list, f, indent=2, ensure_ascii=False)
        
    logger.info("ASR QC completed successfully.")


if __name__ == "__main__":
    main()
