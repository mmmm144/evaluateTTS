from .base import BaseTTSWrapper
import numpy as np
import os

class VieNeuLoraTTSWrapper(BaseTTSWrapper):
    def __init__(self, lora_repo="aiMy144/VieNeu-TTS-v2-lora", device=None):
        super().__init__(lora_repo, device)
        self.base_model = "pnnbao-ump/VieNeu-TTS-v2"
        self.ref_audio = "female_hcm_01.wav"
        self.ref_text = "Tác phẩm dự thi bảo đảm tính khoa học, tính đảng, tính chiến đấu, tính định hướng."
        
    def load_model(self):
        try:
            from vieneu import Vieneu
            # Since 'anyu205/VieNeu-TTS-0.3B-lora-aimy144-dataset' is a full model, load it as backbone directly.
            # Real PEFT adapters contain adapter_config.json, which this model does not.
            if "anyu205" in self.model_name or "aimy144-dataset" in self.model_name:
                print(f"[{self.model_name}] Loading as a full fine-tuned backbone model...")
                try:
                    self.model = Vieneu(backbone_repo=self.model_name, backbone_device=self.device, codec_repo="neuphonic/neucodec", gguf_filename=None)
                except TypeError:
                    self.model = Vieneu(model_name=self.model_name, device=self.device, codec_repo="neuphonic/neucodec", gguf_filename=None)
            else:
                # Standard base model loading with adapter
                try:
                    self.model = Vieneu(backbone_repo=self.base_model, backbone_device=self.device, codec_repo="neuphonic/neucodec", gguf_filename=None)
                except TypeError:
                    self.model = Vieneu(model_name=self.base_model, device=self.device, codec_repo="neuphonic/neucodec", gguf_filename=None)
                print(f"[{self.model_name}] Loading LoRA adapter...")
                self.model.load_lora_adapter(self.model_name)
        except ImportError:
            raise RuntimeError("Please install vieneu package: pip install vieneu")
            
    def generate_audio(self, text):
        import torch
        with torch.inference_mode():
            audio_output = self.model.infer(
                text=text,
                temperature=0.5,  # Stable generation
                top_k=50,  # Default
                max_chars=256,  # Default single-chunk limit for natural prosody
                silence_p=0.15,  # Default
                apply_watermark=False
            )
                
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
