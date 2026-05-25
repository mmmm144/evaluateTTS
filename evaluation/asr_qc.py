"""
ASR Quality Control Module.
Evaluates TTS output using ASR (Automatic Speech Recognition).
Uses faster-whisper for CPU-friendly inference.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json
from pathlib import Path
from jiwer import wer, cer


@dataclass
class ASRQCResult:
    """Result of ASR QC."""
    model_name: str
    original_text: str
    generated_audio_path: str
    asr_output: str
    
    # Metrics
    wer_score: float
    cer_score: float
    exact_match: bool
    
    # Error types
    missing_words: List[str]
    extra_words: List[str]
    repeated_words: List[str]
    wrong_tones: List[str]  # Detected tone errors
    
    # Quality issues
    has_clipping: bool = False
    has_long_silence: bool = False
    has_audio_cutoff: bool = False
    
    # Overall score (1-5)
    qc_score: Optional[float] = None


class ASRQCEvaluator:
    """Evaluate TTS quality using ASR."""
    
    def __init__(self, asr_model: str = "tiny", device: str = "cpu"):
        """
        Initialize ASR QC evaluator.
        
        Args:
            asr_model: whisper model size ("tiny", "small", "medium")
            device: "cpu", "cuda", or "mps"
        """
        self.asr_model = asr_model
        self.device = device
        self.results: List[ASRQCResult] = []
        self._init_whisper()
    
    def _init_whisper(self):
        """Initialize faster-whisper model."""
        try:
            from faster_whisper import WhisperModel
            
            # Select device: faster-whisper (ctranslate2) does not support mps, fallback to cpu
            whisper_device = "cpu" if self.device == "mps" else self.device
            compute_type = "int8" if whisper_device == "cpu" else "float16"
            
            self.whisper = WhisperModel(
                self.asr_model,
                device=whisper_device,
                compute_type=compute_type
            )
            self.has_whisper = True
        except ImportError:
            self.whisper = None
            self.has_whisper = False
    
    def transcribe_audio(self, audio_path: str, language: str = "vi") -> Optional[str]:
        """
        Transcribe audio using faster-whisper.
        
        Args:
            audio_path: path to audio file
            language: language code (default: "vi" for Vietnamese)
        
        Returns:
            Transcribed text or None if transcription fails
        """
        if not self.has_whisper:
            return None
        
        try:
            segments, info = self.whisper.transcribe(
                audio_path,
                language=language,
                beam_size=5
            )
            
            # Concatenate all segments
            text = " ".join([segment.text for segment in segments])
            
            return text.strip()
        
        except Exception as e:
            return None
    
    def evaluate_qc(
        self,
        original_text: str,
        generated_audio_path: str,
        model_name: str,
        audio_data: Optional[np.ndarray] = None,
        sr: Optional[int] = None
    ) -> ASRQCResult:
        """
        Evaluate TTS output using ASR.
        
        Args:
            original_text: original input text
            generated_audio_path: path to generated audio
            model_name: name of TTS model
            audio_data: optional audio data for analysis
            sr: sample rate of audio
        
        Returns:
            ASRQCResult object
        """
        # Transcribe audio
        asr_output = self.transcribe_audio(generated_audio_path)
        
        if asr_output is None:
            asr_output = ""
        
        # Normalize texts
        original_norm = self._normalize_text(original_text)
        asr_norm = self._normalize_text(asr_output)
        
        # Calculate metrics
        wer_score = self._calculate_wer(original_norm, asr_norm)
        cer_score = self._calculate_cer(original_norm, asr_norm)
        exact_match = original_norm == asr_norm
        
        # Detect error types
        missing_words, extra_words, repeated_words = self._detect_word_errors(
            original_norm, asr_norm
        )
        wrong_tones = self._detect_tone_errors(original_text, asr_output)
        
        # Check audio quality issues
        has_clipping = False
        has_long_silence = False
        has_audio_cutoff = False
        
        if audio_data is not None and sr is not None:
            has_clipping = np.max(np.abs(audio_data)) > 0.99
            
            # Check for long silence at end
            if len(audio_data) > sr:  # At least 1 second
                last_second = audio_data[-sr:]
                if np.max(np.abs(last_second)) < 0.01:
                    has_long_silence = True
            
            # Check if audio is significantly shorter than expected
            # (rough heuristic: expected ~100ms per word)
            expected_duration = len(original_norm.split()) * 0.1
            actual_duration = len(audio_data) / sr if sr > 0 else 0
            
            if actual_duration < expected_duration * 0.5:
                has_audio_cutoff = True
        
        # Calculate overall QC score
        qc_score = self._calculate_qc_score(
            wer_score, cer_score, exact_match,
            has_clipping, has_long_silence, has_audio_cutoff,
            len(missing_words) > 0, len(extra_words) > 0
        )
        
        result = ASRQCResult(
            model_name=model_name,
            original_text=original_text,
            generated_audio_path=generated_audio_path,
            asr_output=asr_output,
            wer_score=wer_score,
            cer_score=cer_score,
            exact_match=exact_match,
            missing_words=missing_words,
            extra_words=extra_words,
            repeated_words=repeated_words,
            wrong_tones=wrong_tones,
            has_clipping=has_clipping,
            has_long_silence=has_long_silence,
            has_audio_cutoff=has_audio_cutoff,
            qc_score=qc_score
        )
        
        self.results.append(result)
        return result
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text for comparison."""
        # Lowercase
        text = text.lower()
        
        # Remove extra spaces
        text = ' '.join(text.split())
        
        # Remove punctuation (but keep diacritics)
        import re
        text = re.sub(r'[,.!?;:]', '', text)
        
        return text
    
    def _calculate_wer(self, original: str, asr_output: str) -> float:
        """Calculate Word Error Rate."""
        try:
            return wer(original, asr_output)
        except:
            # Fallback: simple calculation
            orig_words = original.split()
            asr_words = asr_output.split()
            
            if len(orig_words) == 0:
                return 1.0 if len(asr_words) > 0 else 0.0
            
            # Simple edit distance approximation
            errors = max(abs(len(orig_words) - len(asr_words)), 0)
            
            return errors / len(orig_words)
    
    def _calculate_cer(self, original: str, asr_output: str) -> float:
        """Calculate Character Error Rate."""
        try:
            return cer(original, asr_output)
        except:
            # Fallback
            if len(original) == 0:
                return 1.0 if len(asr_output) > 0 else 0.0
            
            # Simple edit distance
            errors = max(abs(len(original) - len(asr_output)), 0)
            
            return errors / len(original)
    
    def _detect_word_errors(self, original: str, asr_output: str) -> Tuple[List[str], List[str], List[str]]:
        """Detect missing words, extra words, and repeated words."""
        orig_words = original.split()
        asr_words = asr_output.split()
        
        missing = []
        extra = []
        repeated = []
        
        # Simple approach: check for words in original but not in output
        orig_set = set(orig_words)
        asr_set = set(asr_words)
        
        missing = list(orig_set - asr_set)
        extra = list(asr_set - orig_set)
        
        # Check for repeated words in ASR output
        for i in range(len(asr_words) - 1):
            if asr_words[i] == asr_words[i + 1]:
                if asr_words[i] not in repeated:
                    repeated.append(asr_words[i])
        
        return missing, extra, repeated
    
    def _detect_tone_errors(self, original: str, asr_output: str) -> List[str]:
        """
        Detect tone errors in Vietnamese text.
        Compares diacritical marks.
        """
        # Vietnamese tone marks
        tone_marks = {
            'á': 'a', 'à': 'a', 'ả': 'a', 'ã': 'a', 'ạ': 'a',
            'é': 'e', 'è': 'e', 'ẻ': 'e', 'ẽ': 'e', 'ẹ': 'e',
            'ó': 'o', 'ò': 'o', 'ỏ': 'o', 'õ': 'o', 'ọ': 'o',
            'ú': 'u', 'ù': 'u', 'ủ': 'u', 'ũ': 'u', 'ụ': 'u',
            'í': 'i', 'ì': 'i', 'ỉ': 'i', 'ĩ': 'i', 'ị': 'i',
            'ý': 'y', 'ỳ': 'y', 'ỷ': 'y', 'ỹ': 'y', 'ỵ': 'y'
        }
        
        errors = []
        orig_words = original.lower().split()
        asr_words = asr_output.lower().split()
        
        for orig_word, asr_word in zip(orig_words, asr_words):
            if orig_word != asr_word:
                # Check if it's just a tone mark difference
                orig_base = ''.join(tone_marks.get(c, c) for c in orig_word)
                asr_base = ''.join(tone_marks.get(c, c) for c in asr_word)
                
                if orig_base == asr_base:
                    errors.append(f"{orig_word} -> {asr_word}")
        
        return errors
    
    def _calculate_qc_score(
        self,
        wer: float,
        cer: float,
        exact_match: bool,
        has_clipping: bool,
        has_long_silence: bool,
        has_audio_cutoff: bool,
        has_missing: bool,
        has_extra: bool
    ) -> float:
        """
        Calculate overall QC score (1-5).
        Higher is better.
        """
        score = 5.0
        
        # WER penalty
        if wer < 0.1:
            score -= 0
        elif wer < 0.2:
            score -= 0.5
        elif wer < 0.3:
            score -= 1.0
        elif wer < 0.5:
            score -= 1.5
        else:
            score -= 2.0
        
        # Exact match bonus
        if exact_match:
            score += 0.5
        
        # Audio quality penalties
        if has_clipping:
            score -= 1.0
        if has_long_silence:
            score -= 0.5
        if has_audio_cutoff:
            score -= 1.5
        if has_missing:
            score -= 0.5
        if has_extra:
            score -= 0.3
        
        return float(max(1.0, min(5.0, score)))
    
    def get_summary(self) -> Dict:
        """Get summary of ASR QC results."""
        if not self.results:
            return {}
        
        summary = {
            "total_samples": len(self.results),
            "avg_wer": float(np.mean([r.wer_score for r in self.results])),
            "avg_cer": float(np.mean([r.cer_score for r in self.results])),
            "exact_match_rate": float(sum(1 for r in self.results if r.exact_match) / len(self.results)),
            "avg_qc_score": float(np.mean([r.qc_score for r in self.results if r.qc_score])),
            "clipping_rate": float(sum(1 for r in self.results if r.has_clipping) / len(self.results)),
            "cutoff_rate": float(sum(1 for r in self.results if r.has_audio_cutoff) / len(self.results)),
            "models": {}
        }
        
        # Group by model
        by_model = {}
        for r in self.results:
            if r.model_name not in by_model:
                by_model[r.model_name] = []
            by_model[r.model_name].append(r)
        
        for model, results in by_model.items():
            summary["models"][model] = {
                "count": len(results),
                "avg_wer": float(np.mean([r.wer_score for r in results])),
                "avg_cer": float(np.mean([r.cer_score for r in results])),
                "exact_match_rate": float(sum(1 for r in results if r.exact_match) / len(results))
            }
        
        return summary
    
    def save_results(self, output_path: Path):
        """Save ASR QC results to JSON."""
        data = [
            {
                "model_name": r.model_name,
                "original_text": r.original_text,
                "asr_output": r.asr_output,
                "wer_score": r.wer_score,
                "cer_score": r.cer_score,
                "exact_match": r.exact_match,
                "missing_words": r.missing_words,
                "extra_words": r.extra_words,
                "repeated_words": r.repeated_words,
                "wrong_tones": r.wrong_tones,
                "has_clipping": r.has_clipping,
                "has_long_silence": r.has_long_silence,
                "has_audio_cutoff": r.has_audio_cutoff,
                "qc_score": r.qc_score
            }
            for r in self.results
        ]
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        from .base import NpEncoder
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, cls=NpEncoder)
