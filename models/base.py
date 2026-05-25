"""
Base Model Wrapper.
Provides interface for TTS model inference.
"""

import numpy as np
import torch
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any
from pathlib import Path
import time


class BaseTTSModel(ABC):
    """Base class for TTS model wrappers."""
    
    def __init__(self, model_name: str, device: str = "cpu"):
        """
        Initialize model.
        
        Args:
            model_name: name/identifier of model
            device: "cpu", "cuda", or "mps"
        """
        self.model_name = model_name
        self.device = self._select_device(device)
        self.model = None
        self.processor = None
        self.loaded = False
    
    def _select_device(self, device: str) -> str:
        """Select appropriate device."""
        if device == "cuda":
            if torch.cuda.is_available():
                return "cuda"
            else:
                print("CUDA not available, falling back to CPU")
                return "cpu"
        
        elif device == "mps":
            if torch.backends.mps.is_available():
                return "mps"
            else:
                print("MPS not available, falling back to CPU")
                return "cpu"
        
        return "cpu"
    
    @abstractmethod
    def load(self, **kwargs):
        """Load model."""
        pass
    
    @abstractmethod
    def infer(self, text: str, **kwargs) -> Tuple[np.ndarray, int]:
        """
        Generate speech from text.
        
        Args:
            text: input text
            **kwargs: model-specific parameters
        
        Returns:
            (audio_data, sample_rate)
        """
        pass
    
    @abstractmethod
    def unload(self):
        """Unload model from memory."""
        pass
    
    def cleanup(self):
        """Clean up resources."""
        self.unload()
        
        # Clean up GPU/MPS memory
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            try:
                torch.mps.empty_cache()
            except:
                pass
                
    def supports_cloning(self) -> bool:
        """Check if model supports voice cloning."""
        return False
    
    def _to_device(self, model):
        """Move model to appropriate device."""
        if self.device == "cpu":
            return model.cpu()
        elif self.device == "cuda":
            return model.cuda()
        elif self.device == "mps":
            return model.to("mps")
        return model


class TextToSpeechGenerator(BaseTTSModel):
    """Generic text-to-speech generator."""
    
    def infer_batch(
        self,
        texts: list,
        **kwargs
    ) -> list:
        """
        Generate speech for multiple texts.
        
        Args:
            texts: list of input texts
            **kwargs: model-specific parameters
        
        Returns:
            list of (audio_data, sample_rate) tuples
        """
        results = []
        
        for text in texts:
            try:
                audio, sr = self.infer(text, **kwargs)
                results.append((audio, sr))
            except Exception as e:
                print(f"Error generating speech for '{text}': {e}")
                results.append((None, None))
        
        return results
    
    def get_available_voices(self) -> list:
        """Get list of available voices/speakers."""
        return []
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "loaded": self.loaded
        }


class VoiceCloningModel(TextToSpeechGenerator):
    """TTS model with voice cloning support."""
    
    def clone_voice(
        self,
        reference_audio: np.ndarray,
        text: str,
        sr: int = 22050,
        **kwargs
    ) -> Tuple[Optional[np.ndarray], Optional[int]]:
        """
        Generate speech with voice cloning from reference audio.
        
        Args:
            reference_audio: reference audio (numpy array)
            text: text to generate
            sr: sample rate of reference audio
            **kwargs: additional parameters
        
        Returns:
            (audio_data, sample_rate) or (None, None) if not supported
        """
        raise NotImplementedError("Voice cloning not supported for this model")
    
    def supports_cloning(self) -> bool:
        """Check if model supports voice cloning."""
        return False


class MultiSpeakerTTS(TextToSpeechGenerator):
    """TTS model with multiple speaker support."""
    
    def infer_with_speaker(
        self,
        text: str,
        speaker_id: int = 0,
        **kwargs
    ) -> Tuple[np.ndarray, int]:
        """
        Generate speech with specific speaker.
        
        Args:
            text: input text
            speaker_id: speaker identifier
            **kwargs: model-specific parameters
        
        Returns:
            (audio_data, sample_rate)
        """
        raise NotImplementedError("Multi-speaker not supported for this model")
    
    def get_speaker_count(self) -> int:
        """Get number of available speakers."""
        return 0
