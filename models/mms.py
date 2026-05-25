"""
Meta MMS TTS Model Wrapper.
Delegates to model_wrappers.mms.MMSTTSWrapper.
"""

import numpy as np
from .base import MultiSpeakerTTS
from model_wrappers.mms import MMSTTSWrapper


class MMSTTSModel(MultiSpeakerTTS):
    """Wrapper for Meta MMS TTS model delegating to MMSTTSWrapper."""
    
    def __init__(self, model_name: str = "facebook/mms-tts-vie", 
                 device: str = "cpu"):
        super().__init__(model_name, device)
        self.wrapper = MMSTTSWrapper(device=self.device)
        
    def load(self, **kwargs):
        """Load MMS model via wrapper."""
        self.wrapper.load_model()
        self.loaded = self.wrapper.is_loaded
        
    def infer(self, text: str, **kwargs) -> tuple:
        """Generate speech using MMS wrapper."""
        if not self.loaded:
            self.load()
        audio, sr = self.wrapper.generate_audio(text)
        return audio, sr
        
    def infer_with_speaker(self, text: str, speaker_id: int = 0, **kwargs) -> tuple:
        """Generate speech with specific speaker."""
        return self.infer(text)
        
    def get_speaker_count(self) -> int:
        """Get number of available speakers."""
        return 1
        
    def unload(self):
        """Unload MMS model from memory."""
        if hasattr(self.wrapper, "model"):
            del self.wrapper.model
        if hasattr(self.wrapper, "tokenizer"):
            del self.wrapper.tokenizer
        self.loaded = False
