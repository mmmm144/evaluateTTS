"""
Audio Analysis Module.
Analyzes spectrograms, silence, clipping, and audio artifacts.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json
from pathlib import Path
import librosa
import soundfile as sf


@dataclass
class AudioAnalysisResult:
    """Result of audio analysis."""
    audio_path: str
    model_name: str
    text: str
    
    # Duration metrics
    total_duration: float
    speech_duration: float
    silence_duration: float
    
    # Volume metrics
    peak_amplitude: float
    rms_level: float
    mean_amplitude: float
    std_dev: float
    
    # Quality metrics
    clipping_detected: bool
    clipping_ratio: float
    
    # Frequency analysis
    mean_frequency: Optional[float] = None
    freq_bandwidth: Optional[float] = None
    
    # Issues detected
    issues: List[str] = None
    
    def __post_init__(self):
        if self.issues is None:
            self.issues = []


class AudioAnalyzer:
    """Analyze generated audio files."""
    
    def __init__(self):
        self.results: List[AudioAnalysisResult] = []
    
    def analyze(
        self,
        audio_path: str,
        model_name: str,
        text: str,
        sr: Optional[int] = None
    ) -> AudioAnalysisResult:
        """
        Analyze audio file.
        
        Args:
            audio_path: path to audio file
            model_name: name of TTS model
            text: original input text
            sr: sample rate (auto-detect if None)
        
        Returns:
            AudioAnalysisResult object
        """
        # Load audio
        try:
            audio_data, sr_actual = librosa.load(audio_path, sr=sr, mono=True)
        except Exception as e:
            raise ValueError(f"Failed to load audio {audio_path}: {e}")
        
        # Calculate duration
        total_duration = len(audio_data) / sr_actual
        
        # Detect silence
        silence_duration, _ = self._detect_silence(audio_data, sr_actual)
        speech_duration = total_duration - silence_duration
        
        # Volume metrics
        peak_amplitude = float(np.max(np.abs(audio_data)))
        rms_level = float(np.sqrt(np.mean(audio_data ** 2)))
        mean_amplitude = float(np.mean(np.abs(audio_data)))
        std_dev = float(np.std(audio_data))
        
        # Clipping detection
        clipping_samples = np.sum(np.abs(audio_data) > 0.99)
        clipping_ratio = clipping_samples / len(audio_data)
        clipping_detected = clipping_ratio > 0.01  # More than 1%
        
        # Frequency analysis
        mean_freq, freq_bw = self._analyze_frequency(audio_data, sr_actual)
        
        # Detect issues
        issues = self._detect_issues(
            audio_data, sr_actual, total_duration, silence_duration,
            clipping_detected, peak_amplitude, rms_level, text
        )
        
        result = AudioAnalysisResult(
            audio_path=audio_path,
            model_name=model_name,
            text=text,
            total_duration=total_duration,
            speech_duration=speech_duration,
            silence_duration=silence_duration,
            peak_amplitude=peak_amplitude,
            rms_level=rms_level,
            mean_amplitude=mean_amplitude,
            std_dev=std_dev,
            clipping_detected=clipping_detected,
            clipping_ratio=clipping_ratio,
            mean_frequency=mean_freq,
            freq_bandwidth=freq_bw,
            issues=issues
        )
        
        self.results.append(result)
        return result
    
    def _detect_silence(self, audio_data: np.ndarray, sr: int,
                        top_db: float = 40) -> Tuple[float, List[Tuple[float, float]]]:
        """
        Detect silence regions.
        Returns: (total_silence_duration, list of (start, end) times)
        """
        # Compute frame energy
        frame_length = sr // 20  # 50ms frames
        hop_length = frame_length // 2
        
        S = np.abs(librosa.stft(audio_data, n_fft=2048, hop_length=hop_length))
        
        # Linear domain mean power per frame
        mean_power = np.mean(S ** 2, axis=0)
        
        # Energy in dB relative to peak frame power
        energy_db = librosa.power_to_db(mean_power, ref=np.max)
        
        silent_frames = energy_db < -top_db
        times = librosa.frames_to_time(np.arange(len(silent_frames)), sr=sr, hop_length=hop_length)
        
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
                if duration > 0.1:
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
    
    def _analyze_frequency(self, audio_data: np.ndarray, sr: int) -> Tuple[Optional[float], Optional[float]]:
        """
        Analyze frequency content.
        Returns: (mean_frequency, frequency_bandwidth)
        """
        try:
            # Compute spectral centroid and bandwidth
            centroid = librosa.feature.spectral_centroid(y=audio_data, sr=sr)
            bandwidth = librosa.feature.spectral_bandwidth(y=audio_data, sr=sr)
            
            mean_freq = float(np.mean(centroid))
            freq_bw = float(np.mean(bandwidth))
            
            return mean_freq, freq_bw
        
        except Exception:
            return None, None
    
    def _detect_issues(
        self,
        audio_data: np.ndarray,
        sr: int,
        total_duration: float,
        silence_duration: float,
        clipping_detected: bool,
        peak_amplitude: float,
        rms_level: float,
        text: str
    ) -> List[str]:
        """Detect audio issues."""
        issues = []
        
        # Check for clipping
        if clipping_detected:
            issues.append("Audio clipping detected")
        
        # Check for excessive volume
        if peak_amplitude < 0.1:
            issues.append("Volume too low")
        elif peak_amplitude > 0.95 and not clipping_detected:
            issues.append("Volume very high (near clipping)")
        
        # Check for RMS level
        if rms_level < 0.01:
            issues.append("Very low RMS level")
        
        # Check for silence ratio
        if total_duration > 0:
            silence_ratio = silence_duration / total_duration
            if silence_ratio > 0.3:
                issues.append(f"Excessive silence ({silence_ratio:.1%})")
            elif silence_ratio < 0.02 and total_duration > 2:
                issues.append("Insufficient silence/pauses")
        
        # Check duration vs text
        word_count = len(text.split())
        expected_duration = word_count * 0.4  # ~150 ms per word
        
        if total_duration < expected_duration * 0.5:
            issues.append("Audio suspiciously short (may be truncated)")
        elif total_duration > expected_duration * 3:
            issues.append("Audio very long (many pauses or repetitions)")
        
        # Check for amplitude variation
        if rms_level < 0.05 and peak_amplitude > 0.3:
            issues.append("Inconsistent amplitude (possible dropout)")
        
        return issues
    
    def generate_spectrogram(
        self,
        audio_path: str,
        output_path: str,
        title: Optional[str] = None
    ):
        """Generate and save spectrogram."""
        try:
            import matplotlib.pyplot as plt
            
            # Load audio
            audio_data, sr = librosa.load(audio_path, mono=True)
            
            # Compute mel-spectrogram
            S = librosa.feature.melspectrogram(y=audio_data, sr=sr, n_mels=128)
            S_db = librosa.power_to_db(S, ref=np.max)
            
            # Create figure
            fig, ax = plt.subplots(figsize=(14, 5))
            img = librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel', ax=ax)
            
            if title is None:
                title = f"Spectrogram - {Path(audio_path).stem}"
            ax.set_title(title, fontsize=14)
            
            fig.colorbar(img, ax=ax, format='%+2.0f dB')
            
            # Save
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=100, bbox_inches='tight')
            plt.close()
        
        except Exception as e:
            print(f"Failed to generate spectrogram: {e}")
    
    def generate_waveform(
        self,
        audio_path: str,
        output_path: str,
        title: Optional[str] = None
    ):
        """Generate and save waveform."""
        try:
            import matplotlib.pyplot as plt
            
            # Load audio
            audio_data, sr = librosa.load(audio_path, mono=True)
            
            # Create figure
            fig, ax = plt.subplots(figsize=(14, 4))
            
            times = np.arange(len(audio_data)) / sr
            ax.plot(times, audio_data, linewidth=0.5)
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Amplitude')
            
            if title is None:
                title = f"Waveform - {Path(audio_path).stem}"
            ax.set_title(title, fontsize=14)
            
            ax.grid(True, alpha=0.3)
            
            # Save
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=100, bbox_inches='tight')
            plt.close()
        
        except Exception as e:
            print(f"Failed to generate waveform: {e}")
    
    def get_summary(self) -> Dict:
        """Get summary of analysis."""
        if not self.results:
            return {}
        
        summary = {
            "total_samples": len(self.results),
            "avg_duration": float(np.mean([r.total_duration for r in self.results])),
            "avg_rms_level": float(np.mean([r.rms_level for r in self.results])),
            "avg_peak_amplitude": float(np.mean([r.peak_amplitude for r in self.results])),
            "clipping_ratio": float(sum(1 for r in self.results if r.clipping_detected) / len(self.results)),
            "avg_issues_per_sample": float(np.mean([len(r.issues) for r in self.results])),
            "common_issues": self._get_common_issues()
        }
        
        return summary
    
    def _get_common_issues(self) -> Dict[str, int]:
        """Get count of common issues."""
        issue_counts = {}
        
        for result in self.results:
            for issue in result.issues:
                issue_counts[issue] = issue_counts.get(issue, 0) + 1
        
        # Sort by count
        return dict(sorted(issue_counts.items(), key=lambda x: x[1], reverse=True))
    
    def save_results(self, output_path: Path):
        """Save analysis results to JSON."""
        data = [
            {
                "audio_path": r.audio_path,
                "model_name": r.model_name,
                "text": r.text,
                "total_duration": r.total_duration,
                "speech_duration": r.speech_duration,
                "silence_duration": r.silence_duration,
                "peak_amplitude": r.peak_amplitude,
                "rms_level": r.rms_level,
                "mean_amplitude": r.mean_amplitude,
                "std_dev": r.std_dev,
                "clipping_detected": r.clipping_detected,
                "clipping_ratio": r.clipping_ratio,
                "mean_frequency": r.mean_frequency,
                "freq_bandwidth": r.freq_bandwidth,
                "issues": r.issues
            }
            for r in self.results
        ]
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        from .base import NpEncoder
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, cls=NpEncoder)
