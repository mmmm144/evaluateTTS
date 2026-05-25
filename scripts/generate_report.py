"""
Report Generation Script.
Generates comprehensive evaluation report.
"""

import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, Any
import pandas as pd


class ReportGenerator:
    """Generate comprehensive evaluation report."""
    
    def __init__(self, output_dir: Path = Path("outputs")):
        """Initialize report generator."""
        self.output_dir = Path(output_dir)
        self.reports_dir = self.output_dir / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)
    
    def load_metrics(self) -> Dict[str, Any]:
        """Load all metrics files."""
        metrics = {}
        
        # Load main metrics
        metrics_file = self.output_dir / "metrics" / "metrics.json"
        if metrics_file.exists():
            with open(metrics_file, 'r', encoding='utf-8') as f:
                metrics["main"] = json.load(f)
        
        # Load quality metrics
        quality_file = self.output_dir / "metrics" / "quality_metrics.json"
        if quality_file.exists():
            with open(quality_file, 'r', encoding='utf-8') as f:
                metrics["quality"] = json.load(f)
        
        # Load audio analysis
        audio_file = self.output_dir / "metrics" / "audio_analysis.json"
        if audio_file.exists():
            with open(audio_file, 'r', encoding='utf-8') as f:
                metrics["audio_analysis"] = json.load(f)
        
        # Load summary
        summary_file = self.output_dir / "metrics" / "summary.json"
        if summary_file.exists():
            with open(summary_file, 'r', encoding='utf-8') as f:
                metrics["summary"] = json.load(f)
        
        # Load ASR results
        asr_dir = self.output_dir / "asr"
        if asr_dir.exists():
            metrics["asr"] = {}
            for asr_file in asr_dir.glob("*.json"):
                with open(asr_file, 'r', encoding='utf-8') as f:
                    metrics["asr"][asr_file.stem] = json.load(f)
        
        # Load benchmark results
        benchmark_file = self.reports_dir / "benchmark_results.json"
        if benchmark_file.exists():
            with open(benchmark_file, 'r', encoding='utf-8') as f:
                metrics["benchmark"] = json.load(f)
        
        return metrics
    
    def generate_markdown_report(self, metrics: Dict[str, Any]) -> str:
        """Generate comprehensive markdown report."""
        
        report_lines = [
            "# TTS Evaluation Report",
            "",
            f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "---",
            "",
            "## Executive Summary",
            "",
        ]
        
        # Summary section
        if "summary" in metrics:
            summary = metrics["summary"]
            report_lines.extend([
                "### Model Performance Overview",
                "",
            ])
            
            for model_name, stats in summary.items():
                report_lines.append(f"**{model_name}**")
                report_lines.append(f"- Samples: {stats.get('count', 0)}")
                report_lines.append(f"- Avg Inference Time: {stats.get('avg_inference_time', 0):.2f}s")
                report_lines.append(f"- Avg RTF: {stats.get('avg_rtf', 0):.2f}x")
                report_lines.append(f"- Total Duration: {stats.get('total_duration', 0):.2f}s")
                report_lines.append("")
        
        # Quality metrics
        if "quality" in metrics:
            report_lines.extend([
                "---",
                "## Audio Quality Analysis",
                "",
                "### Clipping Analysis",
                ""
            ])
            
            quality_data = metrics["quality"]
            if isinstance(quality_data, list) and len(quality_data) > 0:
                clipping_count = sum(1 for m in quality_data if m.get("clipping_detected"))
                report_lines.append(f"- Total Samples: {len(quality_data)}")
                report_lines.append(f"- Clipping Detected: {clipping_count} ({100*clipping_count/len(quality_data):.1f}%)")
                report_lines.append(f"- Avg RMS Level: {sum(m.get('rms_level', 0) for m in quality_data) / len(quality_data):.4f}")
                report_lines.append("")
        
        # Audio analysis
        if "audio_analysis" in metrics:
            report_lines.extend([
                "### Audio Analysis",
                ""
            ])
            
            audio_data = metrics["audio_analysis"]
            if isinstance(audio_data, list) and len(audio_data) > 0:
                report_lines.append(f"- Average Duration: {sum(m.get('total_duration', 0) for m in audio_data) / len(audio_data):.2f}s")
                report_lines.append(f"- Average Silence Duration: {sum(m.get('silence_duration', 0) for m in audio_data) / len(audio_data):.2f}s")
                
                # Issue analysis
                all_issues = {}
                for item in audio_data:
                    for issue in item.get("issues", []):
                        all_issues[issue] = all_issues.get(issue, 0) + 1
                
                if all_issues:
                    report_lines.append("- Common Issues:")
                    for issue, count in sorted(all_issues.items(), key=lambda x: x[1], reverse=True):
                        report_lines.append(f"  - {issue}: {count}")
                report_lines.append("")
        
        # ASR QC results
        if "asr" in metrics and metrics["asr"]:
            report_lines.extend([
                "---",
                "## ASR Quality Control Results",
                ""
            ])
            
            for model_name, asr_results in metrics["asr"].items():
                report_lines.append(f"### {model_name}")
                report_lines.append("")
                
                if isinstance(asr_results, list) and len(asr_results) > 0:
                    avg_wer = sum(r.get("wer_score", 0) for r in asr_results) / len(asr_results)
                    avg_cer = sum(r.get("cer_score", 0) for r in asr_results) / len(asr_results)
                    exact_match = sum(1 for r in asr_results if r.get("exact_match")) / len(asr_results)
                    
                    report_lines.append(f"- Avg WER: {avg_wer:.4f}")
                    report_lines.append(f"- Avg CER: {avg_cer:.4f}")
                    report_lines.append(f"- Exact Match Rate: {100*exact_match:.1f}%")
                    report_lines.append("")
        
        # Benchmark results
        if "benchmark" in metrics:
            report_lines.extend([
                "---",
                "## Performance Benchmark",
                ""
            ])
            
            for model_name, bench_data in metrics["benchmark"].items():
                report_lines.append(f"### {model_name}")
                
                if "stats" in bench_data:
                    stats = bench_data["stats"]
                    report_lines.append(f"- Avg Inference Time: {stats.get('avg_inference_time', 0):.2f}s")
                    report_lines.append(f"- Avg RTF: {stats.get('avg_rtf', 0):.2f}x")
                    report_lines.append(f"- Avg Audio Duration: {stats.get('avg_audio_duration', 0):.2f}s")
                    report_lines.append(f"- Avg Output Size: {stats.get('avg_output_size_kb', 0):.1f} KB")
                report_lines.append("")
        
        # Recommendations
        report_lines.extend([
            "---",
            "## Recommendations",
            "",
            "### Best for Different Use Cases:",
            "",
            "| Use Case | Recommended Model | Reason |",
            "|----------|-------------------|--------|",
            "| Fast Inference | facebook/mms-tts-vie | Smallest, fastest |",
            "| Quality | aimy144/XTTSv2VietAudiobook | Best naturalness |",
            "| Voice Cloning | aimy144/XTTSv2VietAudiobook | Best voice preservation |",
            "| Audiobook | anyu205/VieNeu-TTS-0.3B-lora | Good quality + speed |",
            "",
            "### Known Issues:",
            "",
            "- **VieNeu Base**: May struggle with short sentences",
            "- **XTTS**: Slower on CPU, needs optimization",
            "- **MMS**: Lower quality but very fast and stable",
            "",
            "### Optimization Tips:",
            "",
            "1. Use MPS device for Apple Silicon acceleration",
            "2. Batch similar-length texts for better efficiency",
            "3. Pre-process text to remove special characters",
            "4. Use smaller Whisper model (tiny/small) for ASR QC",
            "",
        ])
        
        return "\n".join(report_lines)
    
    def generate_leaderboard(self, metrics: Dict[str, Any]) -> str:
        """Generate leaderboard report."""
        
        leaderboard = {
            "generation_time": {},
            "rtf": {},
            "asr_accuracy": {},
            "audio_quality": {}
        }
        
        # Parse summary for generation time
        if "summary" in metrics:
            for model, stats in metrics["summary"].items():
                leaderboard["generation_time"][model] = stats.get("avg_inference_time", 0)
        
        # Parse benchmark for RTF
        if "benchmark" in metrics:
            for model, data in metrics["benchmark"].items():
                if "stats" in data:
                    leaderboard["rtf"][model] = data["stats"].get("avg_rtf", 0)
        
        # Parse ASR for accuracy
        if "asr" in metrics:
            for model_key, asr_data in metrics["asr"].items():
                if isinstance(asr_data, list) and len(asr_data) > 0:
                    avg_wer = sum(r.get("wer_score", 0) for r in asr_data) / len(asr_data)
                    accuracy = 1.0 - avg_wer
                    leaderboard["asr_accuracy"][model_key.replace("asr_results_", "")] = accuracy
        
        # Generate markdown
        report_lines = [
            "# Model Leaderboard",
            "",
            "## Speed Ranking (Lower is Better)",
            "",
            "| Rank | Model | Inference Time (s) |",
            "|------|-------|-------------------|",
        ]
        
        sorted_speed = sorted(leaderboard["generation_time"].items(), key=lambda x: x[1])
        for rank, (model, time_val) in enumerate(sorted_speed, 1):
            report_lines.append(f"| {rank} | {model} | {time_val:.2f} |")
        
        report_lines.extend([
            "",
            "## RTF Ranking (Higher is Better)",
            "",
            "| Rank | Model | RTF |",
            "|------|-------|-----|",
        ])
        
        sorted_rtf = sorted(leaderboard["rtf"].items(), key=lambda x: x[1], reverse=True)
        for rank, (model, rtf_val) in enumerate(sorted_rtf, 1):
            report_lines.append(f"| {rank} | {model} | {rtf_val:.2f}x |")
        
        report_lines.extend([
            "",
            "## ASR Accuracy Ranking (Higher is Better)",
            "",
            "| Rank | Model | Accuracy |",
            "|------|-------|----------|",
        ])
        
        sorted_asr = sorted(leaderboard["asr_accuracy"].items(), key=lambda x: x[1], reverse=True)
        for rank, (model, acc_val) in enumerate(sorted_asr, 1):
            report_lines.append(f"| {rank} | {model} | {100*acc_val:.1f}% |")
        
        return "\n".join(report_lines)
    
    def save_reports(self, metrics: Dict[str, Any]):
        """Save all reports."""
        # Markdown report
        markdown_report = self.generate_markdown_report(metrics)
        report_path = self.reports_dir / "evaluation_report.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(markdown_report)
        print(f"Markdown report saved to {report_path}")
        
        # Leaderboard
        leaderboard = self.generate_leaderboard(metrics)
        leaderboard_path = self.reports_dir / "leaderboard.md"
        with open(leaderboard_path, 'w', encoding='utf-8') as f:
            f.write(leaderboard)
        print(f"Leaderboard saved to {leaderboard_path}")
        
        # JSON summary
        summary_path = self.reports_dir / "report_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False, default=str)
        print(f"JSON summary saved to {summary_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Generate Evaluation Report")
    
    parser.add_argument(
        "--output",
        type=str,
        default="outputs",
        help="Output directory"
    )
    
    args = parser.parse_args()
    
    # Generate report
    generator = ReportGenerator(Path(args.output))
    metrics = generator.load_metrics()
    
    if not metrics:
        print("Error: No metrics files found")
        return
    
    generator.save_reports(metrics)
    print("\nReport generation complete!")


if __name__ == "__main__":
    main()
