"""
TTS Model Wrappers Package.
"""

from .base import (
    BaseTTSModel,
    TextToSpeechGenerator,
    VoiceCloningModel,
    MultiSpeakerTTS
)

from .xtts import XTTSv2Model
from .mms import MMSTTSModel
from .vieneu import VieNeuModel

__all__ = [
    "BaseTTSModel",
    "TextToSpeechGenerator",
    "VoiceCloningModel",
    "MultiSpeakerTTS",
    "XTTSv2Model",
    "MMSTTSModel",
    "VieNeuModel"
]


def get_model(model_name: str, device: str = "cpu", **kwargs):
    """
    Get TTS model by name.
    
    Args:
        model_name: model identifier
        device: "cpu", "cuda", or "mps"
        **kwargs: model-specific parameters
    
    Returns:
        Initialized model wrapper
    """
    
    # Map model names to wrapper classes
    models = {
        "xtts": XTTSv2Model,
        "aimy144/xttsv2vietaudiobook": XTTSv2Model,
        "anhnh2002/vntts": XTTSv2Model,
        "mms": MMSTTSModel,
        "facebook/mms-tts-vie": MMSTTSModel,
        "vieneu": VieNeuModel,
        "pnnbao-ump/vieneu-tts-v2": VieNeuModel,
        "vieneu-lora": VieNeuModel,
        "anyu205/vieneu-tts-0.3b-lora-aimy144-dataset": VieNeuModel,
    }
    
    # Normalize model name
    model_key = model_name.lower().replace("_", "-")
    
    # Find matching model class
    model_class = None
    for key, cls in models.items():
        if model_key.endswith(key) or model_key == key:
            model_class = cls
            break
    
    if model_class is None:
        raise ValueError(f"Unknown model: {model_name}")
    
    # Create and return model instance
    return model_class(model_name=model_name, device=device, **kwargs)
