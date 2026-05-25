"""
TTS Quality Evaluation Module.
Evaluates naturalness, pronunciation, tone accuracy, etc.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class QualityMetrics:
    """Quality metrics for TTS output."""
    text: str
    model_name: str
    
    # Audio quality metrics
    clipping_detected: bool
    peak_amplitude: float
    rms_level: float
    mean_amplitude: float
    
    # Silence metrics
    total_silence_duration: float
    silence_regions_count: int
    avg_silence_duration: float
    
    # Anomaly detection
    has_repetition: Optional[bool] = None
    has_missing_words: Optional[bool] = None
    has_hallucination: Optional[bool] = None
    
    # Subjective scores (1-5)
    naturalness_score: Optional[float] = None
    pronunciation_score: Optional[float] = None
    tone_accuracy_score: Optional[float] = None
    pause_handling_score: Optional[float] = None
    noise_level_score: Optional[float] = None  # 1 = very noisy, 5 = clean
    stability_score: Optional[float] = None
    emotion_consistency_score: Optional[float] = None
    audiobook_suitability_score: Optional[float] = None


class QualityEvaluator:
    """Evaluate TTS quality metrics."""
    
    def __init__(self):
        self.metrics: List[QualityMetrics] = []
    
    def evaluate_audio(
        self,
        audio_data: np.ndarray,
        sr: int,
        text: str,
        model_name: str,
        silence_regions: List[Tuple[float, float]],
        volume_stats: Dict[str, float]
    ) -> QualityMetrics:
        """Evaluate audio quality."""
        
        # Detect clipping
        clipping = np.max(np.abs(audio_data)) > 0.99
        
        # Calculate total silence
        total_silence = sum(end - start for start, end in silence_regions)
        avg_silence = total_silence / len(silence_regions) if silence_regions else 0
        
        metrics = QualityMetrics(
            text=text,
            model_name=model_name,
            clipping_detected=clipping,
            peak_amplitude=volume_stats['peak_amplitude'],
            rms_level=volume_stats['rms'],
            mean_amplitude=volume_stats['mean_amplitude'],
            total_silence_duration=total_silence,
            silence_regions_count=len(silence_regions),
            avg_silence_duration=avg_silence
        )
        
        self.metrics.append(metrics)
        return metrics
    
    def score_from_silence(self, total_silence: float, output_duration: float) -> float:
        """
        Score based on silence ratio.
        Ideal: 5-10% silence
        Good: 3-15%
        Bad: >30%
        """
        if output_duration == 0:
            return 1.0
        
        silence_ratio = total_silence / output_duration
        
        if silence_ratio < 0.03:
            return 3.0  # Too little silence
        elif silence_ratio < 0.05:
            return 5.0  # Ideal
        elif silence_ratio < 0.15:
            return 4.5  # Good
        elif silence_ratio < 0.30:
            return 3.0  # Acceptable
        else:
            return 1.0  # Too much silence
    
    def score_from_clipping(self, clipping_detected: bool) -> float:
        """Score from clipping detection."""
        return 1.0 if clipping_detected else 5.0
    
    def score_from_volume(self, rms_level: float) -> float:
        """
        Score from volume level.
        Ideal RMS: 0.1-0.2
        """
        if rms_level < 0.05:
            return 2.0  # Too quiet
        elif rms_level < 0.1:
            return 4.0  # Slightly quiet
        elif rms_level < 0.2:
            return 5.0  # Ideal
        elif rms_level < 0.3:
            return 4.5  # Slightly loud
        else:
            return 2.0  # Too loud
    
    def estimate_naturalness_score(self, metrics: QualityMetrics) -> float:
        """
        Estimate naturalness score (1-5) based on audio metrics.
        This is a heuristic until we have subjective scoring.
        """
        scores = []
        
        # Clipping penalty
        if metrics.clipping_detected:
            scores.append(1.0)
        else:
            scores.append(5.0)
        
        # Volume score
        scores.append(self.score_from_volume(metrics.rms_level))
        
        # Silence score
        # Assuming output_duration is available
        # For now, use a simple heuristic
        if metrics.total_silence_duration > 0:
            silence_ratio = metrics.total_silence_duration / (metrics.total_silence_duration + 10)  # rough estimate
            if silence_ratio > 0.3:
                scores.append(2.0)
            else:
                scores.append(4.0)
        else:
            scores.append(3.0)
        
        return float(np.mean(scores))
    
    def get_summary(self) -> Dict:
        """Get summary of metrics."""
        if not self.metrics:
            return {}
        
        summary = {
            "total_samples": len(self.metrics),
            "clipping_ratio": sum(1 for m in self.metrics if m.clipping_detected) / len(self.metrics),
            "avg_silence_duration": float(np.mean([m.total_silence_duration for m in self.metrics])),
            "avg_rms_level": float(np.mean([m.rms_level for m in self.metrics])),
            "avg_peak_amplitude": float(np.mean([m.peak_amplitude for m in self.metrics]))
        }
        
        return summary
    
    def save_metrics(self, output_path: Path):
        """Save metrics to JSON."""
        data = [
            {
                "text": m.text,
                "model_name": m.model_name,
                "clipping_detected": m.clipping_detected,
                "peak_amplitude": float(m.peak_amplitude),
                "rms_level": float(m.rms_level),
                "mean_amplitude": float(m.mean_amplitude),
                "total_silence_duration": float(m.total_silence_duration),
                "silence_regions_count": m.silence_regions_count,
                "avg_silence_duration": float(m.avg_silence_duration)
            }
            for m in self.metrics
        ]
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        from .base import NpEncoder
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, cls=NpEncoder)


class AnomalyDetector:
    """Detect anomalies in TTS output."""
    
    @staticmethod
    def detect_repetition(text: str, words_threshold: int = 3) -> Tuple[bool, List[str]]:
        """
        Detect if there are repeated words/phrases.
        Returns: (has_repetition, list of repeated phrases)
        """
        words = text.lower().split()
        repeated = []
        
        # Check for consecutive repeated words
        for i in range(len(words) - 1):
            if words[i] == words[i + 1]:
                repeated.append(words[i])
        
        # Check for repeated phrases
        for i in range(len(words) - words_threshold):
            phrase = ' '.join(words[i:i + words_threshold])
            if text.lower().count(phrase) > 1:
                repeated.append(phrase)
        
        return len(repeated) > 0, repeated
    
    @staticmethod
    def detect_missing_words(original_text: str, generated_text: str) -> Tuple[bool, List[str]]:
        """
        Simple heuristic: check if generated text is significantly shorter.
        Returns: (has_missing, [missing_indicators])
        """
        orig_words = set(original_text.lower().split())
        gen_words = set(generated_text.lower().split())
        
        missing = orig_words - gen_words
        
        return len(missing) > 0, list(missing)
    
    @staticmethod
    def detect_hallucination(original_text: str, generated_text: str) -> Tuple[bool, List[str]]:
        """
        Detect if generated text has extra words not in original.
        Returns: (has_hallucination, [extra_words])
        """
        orig_words = set(original_text.lower().split())
        gen_words = set(generated_text.lower().split())
        
        extra = gen_words - orig_words
        
        return len(extra) > 0, list(extra)


class ProsodicAnalyzer:
    """Analyze prosodic features."""
    
    @staticmethod
    def analyze_pitch_contour(audio_data: np.ndarray, sr: int) -> Dict[str, float]:
        """
        Analyze pitch contour using librosa.
        Returns statistics about pitch variation.
        """
        import librosa
        
        try:
            # Estimate pitch using PYIN
            f0, voiced_flag, voiced_probs = librosa.pyin(audio_data, sr=sr)
            
            # Remove NaN values
            f0_clean = f0[~np.isnan(f0)]
            
            if len(f0_clean) == 0:
                return {
                    "mean_f0": 0,
                    "std_f0": 0,
                    "min_f0": 0,
                    "max_f0": 0,
                    "f0_range": 0
                }
            
            return {
                "mean_f0": float(np.mean(f0_clean)),
                "std_f0": float(np.std(f0_clean)),
                "min_f0": float(np.min(f0_clean)),
                "max_f0": float(np.max(f0_clean)),
                "f0_range": float(np.max(f0_clean) - np.min(f0_clean))
            }
        except Exception as e:
            return {
                "mean_f0": 0,
                "std_f0": 0,
                "min_f0": 0,
                "max_f0": 0,
                "f0_range": 0,
                "error": str(e)
            }
    
    @staticmethod
    def analyze_energy_contour(audio_data: np.ndarray, sr: int) -> Dict[str, float]:
        """
        Analyze energy contour.
        Returns statistics about energy variation.
        """
        import librosa
        
        # Compute energy
        S = np.abs(librosa.stft(audio_data))
        energy = np.sqrt(np.sum(S ** 2, axis=0))
        
        return {
            "mean_energy": float(np.mean(energy)),
            "std_energy": float(np.std(energy)),
            "min_energy": float(np.min(energy)),
            "max_energy": float(np.max(energy)),
            "energy_range": float(np.max(energy) - np.min(energy))
        }
