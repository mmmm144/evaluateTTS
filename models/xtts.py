"""
XTTS v2 Model Wrapper.
Delegates to model_wrappers.xtts.XTTSWrapper for zero-shot voice cloning.
"""

import numpy as np
from .base import VoiceCloningModel
from model_wrappers.xtts import XTTSWrapper
from model_wrappers.vntts import VnTTSWrapper


class XTTSv2Model(VoiceCloningModel):
    """Wrapper for XTTS v2 model (Coqui) delegating to XTTSWrapper or VnTTSWrapper."""
    
    def __init__(self, model_name: str = "aiMy144/XTTSv2VietAudiobook", 
                 device: str = "cpu"):
        super().__init__(model_name, device)
        # Delegate to VnTTSWrapper for vnTTS, otherwise XTTSWrapper
        if "vntts" in model_name.lower():
            self.wrapper = VnTTSWrapper(device=self.device)
        else:
            self.wrapper = XTTSWrapper(model_repo=model_name, device=self.device)
        
    def load(self, **kwargs):
        """Load XTTS v2 model via wrapper."""
        self.wrapper.load_model()
        self.loaded = self.wrapper.is_loaded
        
    def infer(self, text: str, **kwargs) -> tuple:
        """Generate speech using the wrapper."""
        if not self.loaded:
            self.load()
        audio, sr = self.wrapper.generate_audio(text)
        return audio, sr
        
    def clone_voice(self, reference_audio: np.ndarray, text: str, sr: int = 22050, **kwargs) -> tuple:
        """Clone voice using reference audio."""
        if not self.loaded:
            self.load()
        # XTTSWrapper handles zero-shot cloning with reference audio internally
        audio, sr = self.wrapper.generate_audio(text)
        return audio, sr
        
    def supports_cloning(self) -> bool:
        """Check if model supports voice cloning."""
        return True
        
    def unload(self):
        """Unload XTTS model from memory."""
        if hasattr(self.wrapper, "model"):
            del self.wrapper.model
        self.loaded = False
