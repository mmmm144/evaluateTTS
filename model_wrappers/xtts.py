from .base import BaseTTSWrapper
import torch
import numpy as np
import os
from huggingface_hub import snapshot_download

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
        
        # Load XTTS model by downloading snapshot first since it's a HF repo
        try:
            print(f"[{self.model_name}] Downloading model checkpoint...")
            checkpoint_dir = snapshot_download(repo_id=self.model_repo)
            
            # Custom XTTS fine-tunes often have embedding shape mismatch because vocab.json
            # was saved with only dataset chars (255) instead of standard multilingual/expanded size (9435).
            # We copy the matching expanded vocab.json to fix this size mismatch.
            try:
                from huggingface_hub import hf_hub_download
                import shutil
                print(f"[{self.model_name}] Resolving vocabulary size mismatch...")
                vocab_path = hf_hub_download(repo_id="Nhat1106/xtts-vietnamese", filename="vocab.json")
                shutil.copy(vocab_path, os.path.join(checkpoint_dir, "vocab.json"))
                print(f"[{self.model_name}] Vocabulary successfully mapped to expanded size (9435).")
            except Exception as ve:
                print(f"[{self.model_name}] Vocab matching skipped: {ve}")
            
            use_gpu = False
            if self.device == "cuda":
                use_gpu = True
            elif self.device is None or self.device == "auto":
                use_gpu = torch.cuda.is_available()
                
            print(f"[{self.model_name}] Initializing TTS from {checkpoint_dir} with gpu={use_gpu}...")
            self.model = TTS(
                model_path=checkpoint_dir, 
                config_path=os.path.join(checkpoint_dir, "config.json"), 
                gpu=use_gpu
            )
        except Exception as e:
            # Fallback: try standard Coqui XTTS v2 name from Coqui manager
            print(f"[{self.model_name}] Falling back to standard Coqui XTTS v2... Reason: {e}")
            self.model = TTS(
                model_name="tts_models/multilingual/multi-dataset/xtts_v2",
                gpu=False,
                progress_bar=True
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
