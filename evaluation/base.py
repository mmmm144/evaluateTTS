"""
Base evaluation module for TTS models.
Provides common utilities, metrics calculation, and logging.
"""

import json
import os
import time
import logging
import psutil
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import soundfile as sf
import librosa


@dataclass
class TTSMetrics:
    """Metrics for TTS evaluation."""
    model_name: str
    text: str
    inference_time: float
    generation_time: float
    output_duration: float
    sample_rate: int
    output_size_mb: float
    char_count: int
    rtf: float  # Real-time factor
    peak_memory_mb: float
    naturalness_score: Optional[float] = None
    pronunciation_score: Optional[float] = None
    tone_accuracy_score: Optional[float] = None
    pause_handling_score: Optional[float] = None
    noise_level: Optional[float] = None
    clipping_detected: bool = False
    silence_duration: Optional[float] = None
    
    def to_dict(self) -> Dict:
        return asdict(self)


class Logger:
    """Custom logger for evaluation pipeline."""
    
    def __init__(self, name: str, log_dir: Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        
        # File handler
        fh = logging.FileHandler(
            self.log_dir / f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
        fh.setLevel(logging.DEBUG)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        self.logger.addHandler(fh)
        self.logger.addHandler(ch)
    
    def info(self, msg: str):
        self.logger.info(msg)
    
    def warning(self, msg: str):
        self.logger.warning(msg)
    
    def error(self, msg: str):
        self.logger.error(msg)
    
    def debug(self, msg: str):
        self.logger.debug(msg)


class AudioProcessor:
    """Audio processing utilities."""
    
    @staticmethod
    def load_audio(audio_path: str, sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """Load audio file."""
        try:
            y, sr_native = librosa.load(audio_path, sr=sr, mono=True)
            return y, sr if sr else sr_native
        except Exception as e:
            raise ValueError(f"Failed to load audio: {e}")
    
    @staticmethod
    def save_audio(audio_data: np.ndarray, output_path: str, sr: int):
        """Save audio file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        sf.write(output_path, audio_data, sr)
    
    @staticmethod
    def calculate_duration(audio_data: np.ndarray, sr: int) -> float:
        """Calculate audio duration in seconds."""
        return len(audio_data) / sr
    
    @staticmethod
    def detect_clipping(audio_data: np.ndarray, threshold: float = 0.99) -> bool:
        """Detect if audio is clipped (normalized to [-1, 1])."""
        max_val = np.max(np.abs(audio_data))
        return max_val > threshold
    
    @staticmethod
    def calculate_noise_level(audio_data: np.ndarray, sr: int, 
                             top_db: float = 40) -> float:
        """Calculate noise level using librosa."""
        s_db = librosa.power_to_db(np.abs(librosa.stft(audio_data)) ** 2)
        noise_db = np.min(s_db)
        return max(0, -noise_db)  # Return as positive dB
    
    @staticmethod
    def detect_silence(audio_data: np.ndarray, sr: int, 
                       top_db: float = 40) -> Tuple[float, List[Tuple[float, float]]]:
        """
        Detect silence in audio.
        Returns: total_silence_duration, list of (start, end) tuples in seconds
        """
        # Compute frame energy
        frame_length = sr // 20  # 50ms frames
        hop_length = frame_length // 2
        
        # Short-Time Fourier Transform
        S = np.abs(librosa.stft(audio_data, n_fft=2048, hop_length=hop_length))
        
        # Linear domain mean power per frame
        mean_power = np.mean(S ** 2, axis=0)
        
        # Energy in dB relative to peak frame power
        energy_db = librosa.power_to_db(mean_power, ref=np.max)
        
        # Find silent frames (below threshold)
        silent_frames = energy_db < -top_db
        
        # Convert frames to time
        times = librosa.frames_to_time(np.arange(len(silent_frames)), sr=sr, hop_length=hop_length)
        
        # Find continuous silence regions
        silence_regions = []
        in_silence = False
        silence_start = 0
        total_silence = 0
        
        for i, is_silent in enumerate(silent_frames):
            if is_silent and not in_silence:
                silence_start = times[i]
                in_silence = True
            elif not is_silent and in_silence:
                silence_end = times[i]
                duration = silence_end - silence_start
                if duration > 0.1:  # Only count silence > 100ms
                    silence_regions.append((silence_start, silence_end))
                    total_silence += duration
                in_silence = False
        
        if in_silence:
            silence_end = times[-1]
            duration = silence_end - silence_start
            if duration > 0.1:
                silence_regions.append((silence_start, silence_end))
                total_silence += duration
        
        return total_silence, silence_regions
    
    @staticmethod
    def generate_spectrogram(audio_data: np.ndarray, sr: int, 
                            output_path: str, title: str = "Spectrogram"):
        """Generate and save mel spectrogram."""
        import matplotlib.pyplot as plt
        
        # Compute mel-spectrogram
        S = librosa.feature.melspectrogram(y=audio_data, sr=sr, n_mels=128)
        S_db = librosa.power_to_db(S, ref=np.max)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 4))
        img = librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel', ax=ax)
        ax.set_title(title)
        fig.colorbar(img, ax=ax, format='%+2.0f dB')
        
        # Save
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close()
    
    @staticmethod
    def calculate_volume_statistics(audio_data: np.ndarray) -> Dict[str, float]:
        """Calculate volume statistics."""
        return {
            "mean_amplitude": float(np.mean(np.abs(audio_data))),
            "peak_amplitude": float(np.max(np.abs(audio_data))),
            "rms": float(np.sqrt(np.mean(audio_data ** 2))),
            "std_dev": float(np.std(audio_data))
        }


class ResourceMonitor:
    """Monitor resource usage during inference."""
    
    def __init__(self):
        self.process = psutil.Process()
        self.start_memory = 0
        self.peak_memory = 0
    
    def start(self):
        """Start monitoring."""
        self.process.memory_info()  # Initialize
        self.start_memory = self.process.memory_info().rss / 1024 / 1024  # MB
        self.peak_memory = self.start_memory
    
    def update(self):
        """Update peak memory usage."""
        current = self.process.memory_info().rss / 1024 / 1024
        self.peak_memory = max(self.peak_memory, current)
    
    def get_peak_memory(self) -> float:
        """Get peak memory in MB."""
        return self.peak_memory - self.start_memory


class NpEncoder(json.JSONEncoder):
    """Custom JSON encoder for NumPy types."""
    def default(self, obj):
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        try:
            return super(NpEncoder, self).default(obj)
        except TypeError:
            if hasattr(obj, "item"):
                return obj.item()
            raise


class MetricsCollector:
    """Collect and save metrics."""
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics: List[Dict] = []
    
    def add_metric(self, metric: TTSMetrics):
        """Add a metric."""
        self.metrics.append(metric.to_dict())
    
    def add_metrics_batch(self, metrics: List[TTSMetrics]):
        """Add multiple metrics."""
        self.metrics.extend([m.to_dict() for m in metrics])
    
    def save_json(self, filename: str = "metrics.json"):
        """Save metrics as JSON."""
        output_path = self.output_dir / filename
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.metrics, f, indent=2, ensure_ascii=False, cls=NpEncoder)
    
    def save_csv(self, filename: str = "metrics.csv"):
        """Save metrics as CSV."""
        import csv
        
        if not self.metrics:
            return
        
        output_path = self.output_dir / filename
        keys = self.metrics[0].keys()
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.metrics)
    
    def save_summary(self, filename: str = "summary.json"):
        """Save summary statistics."""
        if not self.metrics:
            return
        
        # Group by model
        by_model = {}
        for m in self.metrics:
            model = m['model_name']
            if model not in by_model:
                by_model[model] = []
            by_model[model].append(m)
        
        summary = {}
        for model, metrics in by_model.items():
            summary[model] = {
                "count": len(metrics),
                "avg_inference_time": float(np.mean([m['inference_time'] for m in metrics])),
                "avg_generation_time": float(np.mean([m['generation_time'] for m in metrics])),
                "avg_rtf": float(np.mean([m['rtf'] for m in metrics])),
                "avg_peak_memory_mb": float(np.mean([m['peak_memory_mb'] for m in metrics])),
                "total_duration": float(sum([m['output_duration'] for m in metrics]))
            }
        
        output_path = self.output_dir / filename
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, cls=NpEncoder)


class TextNormalizer:
    """Normalize Vietnamese text for TTS."""
    
    # Mapping for number to text
    DIGIT_MAP = {
        '0': 'không', '1': 'một', '2': 'hai', '3': 'ba',
        '4': 'bốn', '5': 'năm', '6': 'sáu', '7': 'bảy',
        '8': 'tám', '9': 'chín'
    }
    
    @staticmethod
    def normalize(text: str) -> str:
        """Normalize text for TTS."""
        # Remove extra spaces
        text = ' '.join(text.split())
        
        # Handle common abbreviations
        text = text.replace('Dr.', 'Tiến sĩ')
        text = text.replace('Dr', 'Tiến sĩ')
        text = text.replace('Mr.', 'Ông')
        text = text.replace('Mrs.', 'Bà')
        text = text.replace('Ms.', 'Cô')
        
        # Handle URLs and emails - remove them
        import re
        text = re.sub(r'http\S+|www\S+|[\w\.-]+@[\w\.-]+\.\w+', '[link]', text)
        
        return text


def cleanup_gpu():
    """Clean up GPU memory."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except:
        pass


def cleanup_mps():
    """Clean up MPS memory."""
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except:
        pass
