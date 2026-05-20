from .base import BaseTTSWrapper
import numpy as np
import tempfile
import os
import librosa

class VieNeuTTSWrapper(BaseTTSWrapper):
    def __init__(self, device=None):
        super().__init__("pnnbao-ump/VieNeu-TTS-v2", device)
        self.ref_audio = "female_hcm_01.wav"
        self.ref_text = "Tác phẩm dự thi bảo đảm tính khoa học, tính đảng, tính chiến đấu, tính định hướng."
        
    def load_model(self):
        try:
            from vieneu import Vieneu
            # Initialize with full neucodec support if available
            try:
                self.model = Vieneu(backbone_repo=self.model_name, backbone_device=self.device, codec_repo="neuphonic/neucodec", gguf_filename=None)
            except TypeError:
                self.model = Vieneu(model_name=self.model_name, device=self.device, codec_repo="neuphonic/neucodec", gguf_filename=None)
        except ImportError:
            raise RuntimeError("Please install vieneu package: pip install vieneu")
            
    def generate_audio(self, text):
        import torch
        with torch.inference_mode():
            # Use voice cloning with ref audio (optimized parameters from testing)
            audio_output = self.model.infer(
                text=text,
                ref_audio=self.ref_audio,
                ref_text=self.ref_text,
                temperature=0.5,  # Lower temperature = more stable/less repetitive
                top_k=50,  # Default, good balance
                silence_p=0.15,  # Default inter-chunk silence
                apply_watermark=False  # Slightly improves quality
            )
                
        # The return type of infer might be tensor or numpy array
        if isinstance(audio_output, tuple):
            audio = audio_output[0]
            sr = audio_output[1] if len(audio_output) > 1 else 24000
        else:
            audio = audio_output
            sr = 24000
            
        if hasattr(audio, 'cpu'):
            audio = audio.cpu().numpy()
            
        if len(audio.shape) > 1:
            audio = audio.squeeze()
            
        return audio, sr
