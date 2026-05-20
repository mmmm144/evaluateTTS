from .base import BaseTTSWrapper
import torch
from transformers import VitsModel, AutoTokenizer
import numpy as np

class MMSTTSWrapper(BaseTTSWrapper):
    def __init__(self, device=None):
        super().__init__("mms-tts-vie", device)
        self.model_id = "facebook/mms-tts-vie"
        
    def load_model(self):
        self.model = VitsModel.from_pretrained(self.model_id).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        
    def generate_audio(self, text):
        text = text.lower()
        inputs = self.tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            output = self.model(**inputs).waveform
            
        audio = output.squeeze().cpu().numpy()
        sr = self.model.config.sampling_rate
        return audio, sr
