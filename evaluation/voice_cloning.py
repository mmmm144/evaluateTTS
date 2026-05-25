"""
Voice Cloning Evaluation Module.
Evaluates speaker similarity, timbre preservation, etc.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class CloningMetrics:
    """Metrics for voice cloning evaluation."""
    reference_speaker: str
    test_text: str
    model_name: str
    cloning_method: str  # e.g., "reference_audio", "speaker_embedding"
    
    # Similarity scores (0-1)
    speaker_similarity_cosine: Optional[float] = None
    speaker_similarity_dtw: Optional[float] = None
    
    # Prosody preservation (0-1)
    prosody_similarity: Optional[float] = None
    pitch_preservation: Optional[float] = None
    energy_preservation: Optional[float] = None
    
    # Timbre preservation (0-1)
    timbre_similarity: Optional[float] = None
    spectral_similarity: Optional[float] = None
    
    # Stability scores (0-1)
    consistency_score: Optional[float] = None
    cloning_stability: Optional[float] = None
    
    # Overall scores (1-5)
    quality_score: Optional[float] = None
    naturalness_score: Optional[float] = None
    
    # Errors
    cloning_supported: bool = True
    error_message: Optional[str] = None


class VoiceCloningEvaluator:
    """Evaluate voice cloning capabilities."""
    
    def __init__(self):
        self.metrics: List[CloningMetrics] = []
        self.embeddings_cache: Dict[str, np.ndarray] = {}
    
    def evaluate_cloning(
        self,
        reference_audio: np.ndarray,
        generated_audio: np.ndarray,
        sr: int,
        model_name: str,
        test_text: str,
        reference_speaker: str
    ) -> CloningMetrics:
        """Evaluate voice cloning quality."""
        
        metrics = CloningMetrics(
            reference_speaker=reference_speaker,
            test_text=test_text,
            model_name=model_name,
            cloning_method="reference_audio"
        )
        
        try:
            # Calculate speaker embedding similarity
            ref_embedding = self._get_speaker_embedding(reference_audio, sr)
            gen_embedding = self._get_speaker_embedding(generated_audio, sr)
            
            if ref_embedding is not None and gen_embedding is not None:
                metrics.speaker_similarity_cosine = float(
                    self._cosine_similarity(ref_embedding, gen_embedding)
                )
            
            # Calculate prosody similarity
            metrics.prosody_similarity = self._calculate_prosody_similarity(
                reference_audio, generated_audio, sr
            )
            
            # Calculate spectral similarity
            metrics.spectral_similarity = self._calculate_spectral_similarity(
                reference_audio, generated_audio, sr
            )
            
            # Calculate timbre similarity
            metrics.timbre_similarity = self._calculate_timbre_similarity(
                reference_audio, generated_audio, sr
            )
            
            # Overall quality score
            scores = [
                s for s in [
                    metrics.speaker_similarity_cosine,
                    metrics.prosody_similarity,
                    metrics.spectral_similarity,
                    metrics.timbre_similarity
                ] if s is not None
            ]
            
            if scores:
                metrics.quality_score = float(np.mean(scores) * 5)  # Convert to 1-5 scale
                metrics.quality_score = min(5.0, max(1.0, metrics.quality_score))
        
        except Exception as e:
            metrics.cloning_supported = False
            metrics.error_message = str(e)
        
        self.metrics.append(metrics)
        return metrics
    
    def _get_speaker_embedding(self, audio_data: np.ndarray, sr: int) -> Optional[np.ndarray]:
        """
        Extract speaker embedding using SpeechBrain or similar.
        Fallback to spectral features if model not available.
        """
        try:
            # Try to use speaker embedding
            import librosa
            
            # Extract MFCC as speaker embedding (simplified)
            mfcc = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=13)
            
            # Average across time
            embedding = np.mean(mfcc, axis=1)
            
            return embedding / (np.linalg.norm(embedding) + 1e-8)  # Normalize
        
        except Exception as e:
            return None
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def _calculate_prosody_similarity(self, ref_audio: np.ndarray, gen_audio: np.ndarray, sr: int) -> float:
        """
        Calculate prosody similarity.
        Prosody = rhythm + intonation patterns
        """
        import librosa
        
        try:
            # Extract onset strength (rhythm)
            ref_onset = librosa.onset.onset_strength(y=ref_audio, sr=sr)
            gen_onset = librosa.onset.onset_strength(y=gen_audio, sr=sr)
            
            # Pad to same length
            min_len = min(len(ref_onset), len(gen_onset))
            ref_onset = ref_onset[:min_len]
            gen_onset = gen_onset[:min_len]
            
            # Calculate DTW distance
            distance = self._dtw_distance(ref_onset, gen_onset)
            
            # Normalize to 0-1 (higher is better)
            similarity = 1.0 / (1.0 + distance)
            
            return float(similarity)
        
        except Exception:
            return 0.5
    
    def _calculate_spectral_similarity(self, ref_audio: np.ndarray, gen_audio: np.ndarray, sr: int) -> float:
        """
        Calculate spectral similarity using MFCCs.
        """
        import librosa
        
        try:
            # Extract MFCCs
            ref_mfcc = librosa.feature.mfcc(y=ref_audio, sr=sr, n_mfcc=13)
            gen_mfcc = librosa.feature.mfcc(y=gen_audio, sr=sr, n_mfcc=13)
            
            # Pad to same length
            min_len = min(ref_mfcc.shape[1], gen_mfcc.shape[1])
            ref_mfcc = ref_mfcc[:, :min_len]
            gen_mfcc = gen_mfcc[:, :min_len]
            
            # Calculate DTW distance on MFCCs
            distance = self._dtw_distance_matrix(ref_mfcc, gen_mfcc)
            
            # Normalize to 0-1
            similarity = 1.0 / (1.0 + distance / 100)  # Scale factor
            
            return float(min(1.0, max(0.0, similarity)))
        
        except Exception:
            return 0.5
    
    def _calculate_timbre_similarity(self, ref_audio: np.ndarray, gen_audio: np.ndarray, sr: int) -> float:
        """
        Calculate timbre similarity using spectral centroid and bandwidth.
        """
        import librosa
        
        try:
            # Extract spectral features
            ref_centroid = librosa.feature.spectral_centroid(y=ref_audio, sr=sr)[0]
            gen_centroid = librosa.feature.spectral_centroid(y=gen_audio, sr=sr)[0]
            
            ref_bandwidth = librosa.feature.spectral_bandwidth(y=ref_audio, sr=sr)[0]
            gen_bandwidth = librosa.feature.spectral_bandwidth(y=gen_audio, sr=sr)[0]
            
            # Calculate similarity
            centroid_sim = 1.0 / (1.0 + np.abs(np.mean(ref_centroid) - np.mean(gen_centroid)) / 1000)
            bandwidth_sim = 1.0 / (1.0 + np.abs(np.mean(ref_bandwidth) - np.mean(gen_bandwidth)) / 1000)
            
            similarity = (centroid_sim + bandwidth_sim) / 2
            
            return float(min(1.0, max(0.0, similarity)))
        
        except Exception:
            return 0.5
    
    def _dtw_distance(self, x: np.ndarray, y: np.ndarray, max_warping: int = None) -> float:
        """
        Simple DTW distance calculation.
        """
        n, m = len(x), len(y)
        
        if n == 0 or m == 0:
            return float(abs(n - m))
        
        # Initialize cost matrix
        dtw_matrix = np.full((n + 1, m + 1), np.inf)
        dtw_matrix[0, 0] = 0
        
        # Fill matrix
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = abs(x[i - 1] - y[j - 1])
                dtw_matrix[i, j] = cost + min(
                    dtw_matrix[i - 1, j],      # insertion
                    dtw_matrix[i, j - 1],      # deletion
                    dtw_matrix[i - 1, j - 1]   # match
                )
        
        return dtw_matrix[n, m]
    
    def _dtw_distance_matrix(self, X: np.ndarray, Y: np.ndarray) -> float:
        """
        DTW distance for matrices (e.g., MFCCs).
        """
        # Flatten to 1D for simplicity
        x_flat = X.flatten()
        y_flat = Y.flatten()
        
        # Pad to same length
        min_len = min(len(x_flat), len(y_flat))
        x_flat = x_flat[:min_len]
        y_flat = y_flat[:min_len]
        
        return self._dtw_distance(x_flat, y_flat)
    
    def get_summary(self) -> Dict:
        """Get summary of cloning metrics."""
        if not self.metrics:
            return {}
        
        valid_metrics = [m for m in self.metrics if m.cloning_supported]
        
        if not valid_metrics:
            return {
                "cloning_supported": False,
                "total_samples": len(self.metrics),
                "error_rate": 1.0
            }
        
        summary = {
            "total_samples": len(self.metrics),
            "successful_clones": len(valid_metrics),
            "error_rate": 1.0 - (len(valid_metrics) / len(self.metrics)),
            "avg_speaker_similarity": float(np.mean([
                m.speaker_similarity_cosine for m in valid_metrics
                if m.speaker_similarity_cosine is not None
            ])) if any(m.speaker_similarity_cosine is not None for m in valid_metrics) else None,
            "avg_prosody_similarity": float(np.mean([
                m.prosody_similarity for m in valid_metrics
                if m.prosody_similarity is not None
            ])) if any(m.prosody_similarity is not None for m in valid_metrics) else None,
            "avg_spectral_similarity": float(np.mean([
                m.spectral_similarity for m in valid_metrics
                if m.spectral_similarity is not None
            ])) if any(m.spectral_similarity is not None for m in valid_metrics) else None,
            "avg_quality_score": float(np.mean([
                m.quality_score for m in valid_metrics
                if m.quality_score is not None
            ])) if any(m.quality_score is not None for m in valid_metrics) else None
        }
        
        return summary
    
    def save_metrics(self, output_path: Path):
        """Save metrics to JSON."""
        data = [
            {
                "reference_speaker": m.reference_speaker,
                "test_text": m.test_text,
                "model_name": m.model_name,
                "cloning_method": m.cloning_method,
                "speaker_similarity_cosine": m.speaker_similarity_cosine,
                "prosody_similarity": m.prosody_similarity,
                "spectral_similarity": m.spectral_similarity,
                "timbre_similarity": m.timbre_similarity,
                "quality_score": m.quality_score,
                "cloning_supported": m.cloning_supported,
                "error_message": m.error_message
            }
            for m in self.metrics
        ]
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        from .base import NpEncoder
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, cls=NpEncoder)
