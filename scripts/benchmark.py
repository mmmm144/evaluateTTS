"""
Performance Benchmark Script.
Benchmarks all models on CPU performance metrics.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
from tqdm import tqdm

from models import get_model
from evaluation import Logger


class PerformanceBenchmark:
    """Benchmark model performance."""
    
    def __init__(self, output_dir: Path = Path("outputs/reports")):
        """Initialize benchmark."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = Logger("benchmark", Path("outputs/logs"))
        self.results = {}
    
    def benchmark_model(
        self,
        model_name: str,
        test_texts: List[str],
        device: str = "cpu"
    ) -> Dict:
        """
        Benchmark a single model.
        
        Args:
            model_name: model identifier
            test_texts: list of test texts
            device: device to use
        
        Returns:
            Benchmark results
        """
        self.logger.info(f"\nBenchmarking {model_name} on {device}...")
        
        try:
            model = get_model(model_name, device=device)
            model.load()
            
            results = {
                "model_name": model_name,
                "device": device,
                "total_samples": len(test_texts),
                "inference_times": [],
                "audio_durations": [],
                "rtfs": [],
                "output_sizes": []
            }
            
            for i, text in enumerate(tqdm(test_texts, desc=f"Benchmarking {model_name}")):
                try:
                    # Measure inference time
                    start = time.time()
                    audio, sr = model.infer(text)
                    inference_time = time.time() - start
                    
                    if audio is None:
                        self.logger.warning(f"Inference returned None for text {i}")
                        continue
                    
                    # Calculate metrics
                    audio_duration = len(audio) / sr
                    rtf = audio_duration / inference_time if inference_time > 0 else 0
                    output_size = audio.nbytes / 1024  # KB
                    
                    results["inference_times"].append(inference_time)
                    results["audio_durations"].append(audio_duration)
                    results["rtfs"].append(rtf)
                    results["output_sizes"].append(output_size)
                
                except Exception as e:
                    self.logger.error(f"Benchmark failed for text {i}: {e}")
                    continue
            
            # Calculate statistics
            if results["inference_times"]:
                results["stats"] = {
                    "avg_inference_time": float(np.mean(results["inference_times"])),
                    "std_inference_time": float(np.std(results["inference_times"])),
                    "min_inference_time": float(np.min(results["inference_times"])),
                    "max_inference_time": float(np.max(results["inference_times"])),
                    "avg_rtf": float(np.mean(results["rtfs"])),
                    "avg_audio_duration": float(np.mean(results["audio_durations"])),
                    "avg_output_size_kb": float(np.mean(results["output_sizes"]))
                }
            
            model.unload()
            del model
            
            self.results[model_name] = results
            return results
        
        except Exception as e:
            self.logger.error(f"Benchmark failed: {e}")
            return None
    
    def benchmark_all_models(
        self,
        models: List[str],
        test_texts: List[str],
        device: str = "cpu"
    ):
        """Benchmark all models."""
        for model_name in models:
            self.benchmark_model(model_name, test_texts, device)
    
    def compare_models(self) -> Dict:
        """Compare models by performance."""
        comparison = {
            "by_speed": [],  # sorted by inference time
            "by_rtf": [],    # sorted by RTF
            "by_size": []    # sorted by output size
        }
        
        # By speed (lower is better)
        by_speed = sorted(
            self.results.items(),
            key=lambda x: x[1].get("stats", {}).get("avg_inference_time", float("inf"))
        )
        comparison["by_speed"] = [
            {
                "model": model_name,
                "avg_inference_time": data.get("stats", {}).get("avg_inference_time"),
                "rank": i + 1
            }
            for i, (model_name, data) in enumerate(by_speed)
        ]
        
        # By RTF (higher is better)
        by_rtf = sorted(
            self.results.items(),
            key=lambda x: x[1].get("stats", {}).get("avg_rtf", 0),
            reverse=True
        )
        comparison["by_rtf"] = [
            {
                "model": model_name,
                "avg_rtf": data.get("stats", {}).get("avg_rtf"),
                "rank": i + 1
            }
            for i, (model_name, data) in enumerate(by_rtf)
        ]
        
        # By output size (smaller is better)
        by_size = sorted(
            self.results.items(),
            key=lambda x: x[1].get("stats", {}).get("avg_output_size_kb", float("inf"))
        )
        comparison["by_size"] = [
            {
                "model": model_name,
                "avg_output_size_kb": data.get("stats", {}).get("avg_output_size_kb"),
                "rank": i + 1
            }
            for i, (model_name, data) in enumerate(by_size)
        ]
        
        return comparison
    
    def save_results(self):
        """Save benchmark results."""
        # Save raw results
        from evaluation.base import NpEncoder
        results_path = self.output_dir / "benchmark_results.json"
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, cls=NpEncoder)
        
        self.logger.info(f"Results saved to {results_path}")
        
        # Save comparison
        comparison = self.compare_models()
        comparison_path = self.output_dir / "benchmark_comparison.json"
        with open(comparison_path, 'w', encoding='utf-8') as f:
            json.dump(comparison, f, indent=2, cls=NpEncoder)
        
        self.logger.info(f"Comparison saved to {comparison_path}")
    
    def print_summary(self):
        """Print benchmark summary."""
        print("\n" + "="*70)
        print("PERFORMANCE BENCHMARK SUMMARY")
        print("="*70)
        
        comparison = self.compare_models()
        
        print("\n🚀 Speed Ranking (lower is better):")
        print("-" * 70)
        for item in comparison["by_speed"]:
            print(f"  {item['rank']}. {item['model']}: {item['avg_inference_time']:.2f}s")
        
        print("\n⚡ RTF Ranking (higher is better):")
        print("-" * 70)
        for item in comparison["by_rtf"]:
            print(f"  {item['rank']}. {item['model']}: {item['avg_rtf']:.2f}x")
        
        print("\n💾 Output Size Ranking (smaller is better):")
        print("-" * 70)
        for item in comparison["by_size"]:
            print(f"  {item['rank']}. {item['model']}: {item['avg_output_size_kb']:.1f} KB")
        
        print("\n" + "="*70)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Model Performance Benchmark")
    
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
        help="Models to benchmark"
    )
    
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset/evaluation_texts.json",
        help="Dataset path"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/reports",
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
        default=20,
        help="Limit number of test samples"
    )
    
    args = parser.parse_args()
    
    # Load test data
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Error: Dataset not found at {dataset_path}")
        return
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Prepare test texts
    test_texts = []
    test_sets = {"all": data} if isinstance(data, list) else data.get("test_sets", {})
    for category, texts in test_sets.items():
        for item in texts:
            test_texts.append(item["text"])
            if len(test_texts) >= args.limit:
                break
        if len(test_texts) >= args.limit:
            break
    
    print(f"\nBenchmarking {len(args.models)} models on {len(test_texts)} test texts")
    print(f"Device: {args.device}\n")
    
    # Run benchmark
    benchmark = PerformanceBenchmark(Path(args.output))
    benchmark.benchmark_all_models(args.models, test_texts, args.device)
    benchmark.save_results()
    benchmark.print_summary()


if __name__ == "__main__":
    main()
