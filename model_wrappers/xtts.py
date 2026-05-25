from .base import BaseTTSWrapper
import torch
import numpy as np

class XTTSWrapper(BaseTTSWrapper):
    def __init__(self, model_repo="aiMy144/XTTSv2VietAudiobook", device=None):
        super().__init__(model_repo, device)
        self.model_repo = model_repo
        self.ref_audio = "female_hcm_01.wav"
        
    def load_model(self):
        try:
            from TTS.api import TTS
        except ImportError:
            raise RuntimeError("Please install TTS library: pip install TTS")
        
        # Load XTTS model
        # The model_repo can be a local path or huggingface model ID
        try:
            self.model = TTS(
                model_name=self.model_repo,
                gpu=(self.device == "cuda"),
                progress_bar=True,
                in_memory=False
            )
        except Exception as e:
            # Fallback: try with gpt-tts if XTTS not available
            print(f"[{self.model_name}] Falling back to XTTS v2 from default path...")
            self.model = TTS(
                model_name="xtts",
                gpu=(self.device == "cuda"),
                progress_bar=True,
                in_memory=False
            )
        
    def generate_audio(self, text):
        import torch
        
        with torch.inference_mode():
            # XTTS requires speaker_wav for voice cloning
            try:
                audio = self.model.tts(
                    text=text,
                    speaker_wav=self.ref_audio,
                    language="vi"
                )
            except Exception as e:
                print(f"[{self.model_name}] Error during inference: {e}")
                # Fallback to basic generation
                audio = self.model.tts(text=text, language="vi")
        
        # audio is typically returned as a numpy array
        if isinstance(audio, torch.Tensor):
            audio = audio.cpu().numpy()
        
        if isinstance(audio, list):
            audio = np.array(audio)
        
        if len(audio.shape) > 1:
            audio = audio.squeeze()
        
        # Default sample rate for TTS library
        sr = 24000
        return audio, sr
