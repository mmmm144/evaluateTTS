from .base import BaseTTSWrapper
import torch
import numpy as np
import os
from huggingface_hub import snapshot_download

class VnTTSWrapper(BaseTTSWrapper):
    def __init__(self, device=None):
        super().__init__("anhnh2002/vnTTS", device)
        self.ref_audio = "female_hcm_01.wav"
        
    def load_model(self):
        print(f"[{self.model_name}] Downloading model checkpoint...")
        checkpoint_dir = snapshot_download(repo_id=self.model_name)
        
        # Load XTTS using Coqui TTS.api.TTS
        from TTS.api import TTS
        
        use_gpu = False
        if self.device == "cuda":
            use_gpu = True
        elif self.device is None or self.device == "auto":
            use_gpu = torch.cuda.is_available()
            
        print(f"[{self.model_name}] Initializing TTS from {checkpoint_dir} with gpu={use_gpu}...")
        self.tts = TTS(
            model_path=checkpoint_dir, 
            config_path=os.path.join(checkpoint_dir, "config.json"), 
            gpu=use_gpu
        )
        
    def generate_audio(self, text):
        # Determine sample rate from synthesizer/config if available
        sr = 24000
        if hasattr(self, 'tts') and hasattr(self.tts, 'synthesizer'):
            syn = self.tts.synthesizer
            if hasattr(syn, 'output_sample_rate'):
                sr = syn.output_sample_rate
            elif hasattr(syn, 'tts_config') and hasattr(syn.tts_config, 'audio'):
                sr = getattr(syn.tts_config.audio, 'sample_rate', 24000)
                
        # Synthesize audio to list of floats
        audio_list = self.tts.tts(
            text=text, 
            speaker_wav=self.ref_audio, 
            language="vi"
        )
        audio = np.array(audio_list, dtype=np.float32)
        
        if len(audio.shape) > 1:
            audio = audio.squeeze()
            
        return audio, sr
