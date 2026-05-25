"""
VieNeu TTS Model Wrapper.
Delegates to model_wrappers.vieneu.VieNeuTTSWrapper or model_wrappers.vieneu_lora.VieNeuLoraTTSWrapper.
"""

import numpy as np
from .base import VoiceCloningModel
from model_wrappers.vieneu import VieNeuTTSWrapper
from model_wrappers.vieneu_lora import VieNeuLoraTTSWrapper


class VieNeuModel(VoiceCloningModel):
    """Wrapper for VieNeu TTS model (base or LoRA-tuned) delegating to wrappers."""
    
    def __init__(self, 
                 model_name: str = "pnnbao-ump/VieNeu-TTS-v2",
                 device: str = "cpu",
                 use_lora: bool = False,
                 lora_path: str = None):
        super().__init__(model_name, device)
        
        # Determine if we should load the LoRA version
        # Either use_lora is True, or model_name specifies the LoRA repo
        is_lora = use_lora or "lora" in model_name.lower()
        
        if is_lora:
            self.wrapper = VieNeuLoraTTSWrapper(lora_repo=model_name, device=self.device)
        else:
            self.wrapper = VieNeuTTSWrapper(device=self.device)
            
    def load(self, **kwargs):
        """Load VieNeu base or LoRA model."""
        self.wrapper.load_model()
        self.loaded = self.wrapper.is_loaded
        
    def infer(self, text: str, **kwargs) -> tuple:
        """Generate speech via wrapper."""
        if not self.loaded:
            self.load()
        audio, sr = self.wrapper.generate_audio(text)
        return audio, sr
        
    def supports_cloning(self) -> bool:
        """VieNeu has limited voice cloning support in wrapper."""
        return False
        
    def unload(self):
        """Unload model from memory."""
        if hasattr(self.wrapper, "model"):
            del self.wrapper.model
        self.loaded = False
