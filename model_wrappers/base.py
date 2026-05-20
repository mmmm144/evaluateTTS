import time
import torch
import traceback

class BaseTTSWrapper:
    def __init__(self, model_name, device=None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.is_loaded = False
        
    def load_model(self):
        """Load model weights and move to device. Must be implemented by subclasses."""
        raise NotImplementedError
        
    def generate_audio(self, text):
        """Generate audio from text. Returns (audio_numpy_array, sample_rate). Must be implemented."""
        raise NotImplementedError

    def generate(self, text, output_path):
        """
        Wrapper around generate_audio that handles:
        - Lazy loading
        - Measuring latency
        - OOM fallback
        - Saving audio via common pipeline
        """
        if not self.is_loaded:
            print(f"[{self.model_name}] Loading model on {self.device}...")
            try:
                self.load_model()
                self.is_loaded = True
            except Exception as e:
                print(f"[{self.model_name}] Failed to load model: {traceback.format_exc()}")
                return None, 0, 0, 0

        start_time = time.time()
        try:
            audio, sr = self.generate_audio(text)
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and self.device != "cpu":
                print(f"[{self.model_name}] OOM Error! Falling back to CPU...")
                self.device = "cpu"
                try:
                    self.load_model()
                    audio, sr = self.generate_audio(text)
                except Exception as e2:
                    print(f"[{self.model_name}] CPU fallback failed: {traceback.format_exc()}")
                    return None, 0, 0, 0
            else:
                print(f"[{self.model_name}] Inference Error: {traceback.format_exc()}")
                return None, 0, 0, 0
        except Exception as e:
            print(f"[{self.model_name}] Unexpected Error: {traceback.format_exc()}")
            return None, 0, 0, 0
                
        latency = time.time() - start_time
        
        # Calculate RTF (Real Time Factor) = Processing Time / Audio Duration
        duration = len(audio) / sr if sr > 0 else 0
        rtf = latency / duration if duration > 0 else 0
        
        # We will save the audio in the main generate.py using audio_utils
        return audio, sr, latency, rtf
