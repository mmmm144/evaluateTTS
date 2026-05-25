"""
Main TTS Evaluation Script.
Evaluate all 4 models on various metrics.
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
from tqdm import tqdm
import time
import gc

# Local imports
from evaluation import (
    Logger,
    AudioProcessor,
    ResourceMonitor,
    MetricsCollector,
    TextNormalizer,
    TTSMetrics,
    cleanup_gpu,
    cleanup_mps,
    QualityEvaluator,
    VoiceCloningEvaluator,
    ASRQCEvaluator,
    AudioAnalyzer
)
from models import get_model


class TTSEvaluationPipeline:
    """Main evaluation pipeline."""
    
    def __init__(
        self,
        output_dir: Path = Path("outputs"),
        log_dir: Path = Path("outputs/logs"),
        device: str = "cpu"
    ):
        """
        Initialize evaluation pipeline.
        
        Args:
            output_dir: output directory
            log_dir: logging directory
            device: device to use ("cpu", "cuda", or "mps")
        """
        self.output_dir = Path(output_dir)
        self.log_dir = Path(log_dir)
        self.device = device
        
        # Create directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize logger
        self.logger = Logger("evaluation", self.log_dir)
        
        # Initialize collectors and evaluators
        self.metrics_collector = MetricsCollector(self.output_dir / "metrics")
        self.quality_evaluator = QualityEvaluator()
        self.cloning_evaluator = VoiceCloningEvaluator()
        self.audio_analyzer = AudioAnalyzer()
        self.asr_evaluator = None  # Initialize lazily
        
        self.logger.info(f"Evaluation pipeline initialized (device: {self.device})")
    
    def load_test_data(self, dataset_path: Path) -> Dict[str, List[Dict]]:
        """Load test dataset."""
        try:
            with open(dataset_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.logger.info(f"Loaded test dataset from {dataset_path}")
            if isinstance(data, list):
                return {"all": data}
            return data.get("test_sets", {})
        
        except Exception as e:
            self.logger.error(f"Failed to load dataset: {e}")
            return {}
    
    def evaluate_model(
        self,
        model_name: str,
        test_texts: List[str],
        run_asr_qc: bool = False,
        run_cloning: bool = False
    ) -> bool:
        """
        Evaluate a single model.
        
        Args:
            model_name: model identifier
            test_texts: list of test texts
            run_asr_qc: whether to run ASR QC
            run_cloning: whether to run voice cloning evaluation
        
        Returns:
            True if successful, False otherwise
        """
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"Evaluating model: {model_name}")
        self.logger.info(f"{'='*60}")
        
        try:
            # Load model
            self.logger.info(f"Loading model {model_name}...")
            model = get_model(model_name, device=self.device)
            model.load()
            
            # Create output directory for this model
            model_output_dir = self.output_dir / "audio" / self._sanitize_name(model_name)
            model_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Evaluate on test texts
            self.logger.info(f"Running inference on {len(test_texts)} test texts...")
            
            for i, text in enumerate(tqdm(test_texts, desc=f"Evaluating {model_name}")):
                try:
                    # Generate audio
                    resource_monitor = ResourceMonitor()
                    resource_monitor.start()
                    
                    start_time = time.time()
                    audio, sr = model.infer(text)
                    inference_time = time.time() - start_time
                    
                    resource_monitor.update()
                    peak_memory = resource_monitor.get_peak_memory()
                    
                    if audio is None:
                        self.logger.warning(f"Inference returned None for text: {text[:50]}")
                        continue
                    
                    # Save audio
                    audio_filename = f"{model_name.replace('/', '_')}_{i:03d}.wav"
                    audio_path = model_output_dir / audio_filename
                    AudioProcessor.save_audio(audio, str(audio_path), sr)
                    
                    # Calculate metrics
                    duration = AudioProcessor.calculate_duration(audio, sr)
                    volume_stats = AudioProcessor.calculate_volume_statistics(audio)
                    silence_duration, silence_regions = AudioProcessor.detect_silence(audio, sr)
                    clipping = AudioProcessor.detect_clipping(audio)
                    
                    # Create metrics object
                    char_count = len(text)
                    rtf = duration / inference_time if inference_time > 0 else 0
                    generation_time = inference_time  # Could be split further
                    
                    metrics = TTSMetrics(
                        model_name=model_name,
                        text=text,
                        inference_time=inference_time,
                        generation_time=generation_time,
                        output_duration=duration,
                        sample_rate=sr,
                        output_size_mb=audio.nbytes / 1024 / 1024,
                        char_count=char_count,
                        rtf=rtf,
                        peak_memory_mb=peak_memory,
                        noise_level=AudioProcessor.calculate_noise_level(audio, sr),
                        clipping_detected=clipping
                    )
                    
                    self.metrics_collector.add_metric(metrics)
                    
                    # Quality evaluation
                    quality_metrics = self.quality_evaluator.evaluate_audio(
                        audio, sr, text, model_name,
                        silence_regions, volume_stats
                    )
                    
                    # Audio analysis
                    analysis_result = self.audio_analyzer.analyze(
                        str(audio_path), model_name, text, sr
                    )
                    
                    if analysis_result.issues:
                        self.logger.warning(f"Issues found: {', '.join(analysis_result.issues)}")
                    
                    # Save spectrogram
                    spec_path = self.output_dir / "spectrograms" / f"{model_name.replace('/', '_')}_{i:03d}.png"
                    AudioProcessor.generate_spectrogram(audio, sr, str(spec_path))
                    
                except Exception as e:
                    self.logger.error(f"Error processing text {i}: {e}")
                    continue
                
                # Cleanup
                gc.collect()
                cleanup_gpu()
                cleanup_mps()
            
            # ASR QC evaluation (for all models if enabled)
            if run_asr_qc:
                self.logger.info(f"Running ASR QC for {model_name}...")
                self._evaluate_asr_qc(model, test_texts, model_name, model_output_dir)
            
            # Voice cloning evaluation
            if run_cloning and model.supports_cloning():
                self.logger.info(f"Running voice cloning evaluation for {model_name}...")
                self._evaluate_cloning(model, test_texts, model_name)
            
            # Unload model
            model.unload()
            del model
            gc.collect()
            
            self.logger.info(f"Model {model_name} evaluation complete")
            return True
        
        except Exception as e:
            self.logger.error(f"Model evaluation failed: {e}")
            return False
    
    def _evaluate_asr_qc(self, model, test_texts: List[str], 
                        model_name: str, output_dir: Path):
        """Run ASR QC evaluation."""
        try:
            if self.asr_evaluator is None:
                self.asr_evaluator = ASRQCEvaluator(
                    asr_model="small",
                    device=self.device
                )
            
            for i, text in enumerate(tqdm(test_texts[:10], desc="ASR QC")):  # Limit to first 10
                try:
                    audio_filename = f"{model_name.replace('/', '_')}_{i:03d}.wav"
                    audio_path = output_dir / audio_filename
                    
                    if not audio_path.exists():
                        continue
                    
                    # Load audio for analysis
                    audio, sr = AudioProcessor.load_audio(str(audio_path))
                    
                    # Run QC
                    result = self.asr_evaluator.evaluate_qc(
                        text, str(audio_path), model_name,
                        audio, sr
                    )
                    
                    if result.wer_score < 0.2:
                        self.logger.info(f"Text {i}: WER={result.wer_score:.2%} ✓")
                    else:
                        self.logger.warning(f"Text {i}: WER={result.wer_score:.2%} (errors: {result.missing_words})")
                
                except Exception as e:
                    self.logger.error(f"ASR QC failed for text {i}: {e}")
            
            # Save ASR results
            asr_output = self.output_dir / "asr" / f"asr_results_{model_name.replace('/', '_')}.json"
            self.asr_evaluator.save_results(asr_output)
        
        except Exception as e:
            self.logger.error(f"ASR QC evaluation failed: {e}")
    
    def _evaluate_cloning(self, model, test_texts: List[str], 
                         model_name: str):
        """Run voice cloning evaluation."""
        try:
            ref_path = Path("female_hcm_01.wav")
            if not ref_path.exists():
                self.logger.warning("Reference audio female_hcm_01.wav not found for cloning evaluation")
                return
                
            ref_audio, ref_sr = AudioProcessor.load_audio(str(ref_path))
            model_output_dir = self.output_dir / "audio" / self._sanitize_name(model_name)
            
            for i, text in enumerate(test_texts[:5]):  # Limit to first 5 for evaluation
                audio_filename = f"{model_name.replace('/', '_')}_{i:03d}.wav"
                audio_path = model_output_dir / audio_filename
                
                if not audio_path.exists():
                    continue
                    
                # Load generated audio
                gen_audio, gen_sr = AudioProcessor.load_audio(str(audio_path))
                
                # Evaluate cloning
                self.cloning_evaluator.evaluate_cloning(
                    reference_audio=ref_audio,
                    generated_audio=gen_audio,
                    sr=gen_sr,
                    model_name=model_name,
                    test_text=text,
                    reference_speaker="female_hcm_01"
                )
                
            # Save cloning metrics
            cloning_output = self.output_dir / "metrics" / "voice_cloning_metrics.json"
            self.cloning_evaluator.save_metrics(cloning_output)
            self.logger.info(f"Voice cloning evaluation complete for {model_name}")
            
        except Exception as e:
            self.logger.error(f"Voice cloning evaluation failed: {e}")
    
    def save_results(self):
        """Save all results."""
        self.logger.info("\nSaving results...")
        
        # Save metrics
        self.metrics_collector.save_json("metrics.json")
        self.metrics_collector.save_csv("metrics.csv")
        self.metrics_collector.save_summary("summary.json")
        
        # Save quality metrics
        quality_output = self.output_dir / "metrics" / "quality_metrics.json"
        self.quality_evaluator.save_metrics(quality_output)
        
        # Save audio analysis
        analysis_output = self.output_dir / "metrics" / "audio_analysis.json"
        self.audio_analyzer.save_results(analysis_output)
        
        self.logger.info(f"Results saved to {self.output_dir}")
    
    def _sanitize_name(self, name: str) -> str:
        """Sanitize model name for filename and match requested outputs structure."""
        name_lower = name.lower()
        if "xtts" in name_lower:
            return "xtts"
        elif "mms" in name_lower:
            return "mms"
        elif "lora" in name_lower:
            return "vieneu_lora"
        elif "vieneu" in name_lower:
            return "vieneu_base"
        return name_lower.replace("/", "_").replace("-", "_")
    
    def generate_summary_report(self):
        """Generate summary report."""
        self.logger.info("\nGenerating summary report...")
        
        summary = {
            "evaluation_date": str(Path.cwd()),
            "device": self.device,
            "quality_summary": self.quality_evaluator.get_summary(),
            "audio_analysis_summary": self.audio_analyzer.get_summary(),
        }
        
        if self.asr_evaluator:
            summary["asr_summary"] = self.asr_evaluator.get_summary()
        
        report_path = self.output_dir / "reports" / "summary_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        from evaluation.base import NpEncoder
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, cls=NpEncoder)
        
        self.logger.info(f"Summary report saved to {report_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="TTS Model Evaluation Pipeline")
    
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=[
            "aimy144/XTTSv2VietAudiobook",
            "anhnh2002/vnTTS",
            "facebook/mms-tts-vie",
            "anyu205/VieNeu-TTS-0.3B-lora-aimy144-dataset",
            "pnnbao-ump/VieNeu-TTS-v2"
        ],
        help="Models to evaluate"
    )
    
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset/evaluation_texts.json",
        help="Path to evaluation dataset"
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
        "--asr-qc",
        action="store_true",
        help="Run ASR QC evaluation"
    )
    
    parser.add_argument(
        "--cloning",
        action="store_true",
        help="Run voice cloning evaluation"
    )
    
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of test samples"
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = TTSEvaluationPipeline(
        output_dir=Path(args.output),
        device=args.device
    )
    
    # Load test data
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Error: Dataset not found at {dataset_path}")
        return
    
    test_sets = pipeline.load_test_data(dataset_path)
    
    # Prepare test texts
    test_texts = []
    for category, texts in test_sets.items():
        for item in texts:
            test_texts.append(item["text"])
            if args.limit and len(test_texts) >= args.limit:
                break
        if args.limit and len(test_texts) >= args.limit:
            break
    
    print(f"\nUsing {len(test_texts)} test texts")
    print(f"Evaluating {len(args.models)} models: {', '.join(args.models)}")
    print(f"Device: {args.device}\n")
    
    # Evaluate each model
    results = {}
    for model_name in args.models:
        success = pipeline.evaluate_model(
            model_name,
            test_texts,
            run_asr_qc=args.asr_qc,
            run_cloning=args.cloning
        )
        results[model_name] = "SUCCESS" if success else "FAILED"
    
    # Save results
    pipeline.save_results()
    pipeline.generate_summary_report()
    
    # Print summary
    print(f"\n{'='*60}")
    print("Evaluation Summary:")
    print(f"{'='*60}")
    for model_name, status in results.items():
        print(f"{model_name}: {status}")


if __name__ == "__main__":
    main()
