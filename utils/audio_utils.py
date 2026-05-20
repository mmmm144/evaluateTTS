import librosa
import soundfile as sf
import pyloudnorm as pyln
import numpy as np
import os

def load_audio(file_path, sr=22050):
    """Load audio file and resample if necessary."""
    audio, current_sr = librosa.load(file_path, sr=sr)
    return audio, sr

def save_audio(file_path, audio, sr=22050):
    """Save audio array to file."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    sf.write(file_path, audio, sr, subtype='PCM_16')

def trim_silence(audio, top_db=30):
    """Trim silence from the beginning and end of the audio."""
    trimmed_audio, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed_audio

def normalize_loudness(audio, sr, target_lufs=-23.0):
    """Normalize loudness of audio to a target LUFS value."""
    meter = pyln.Meter(sr) # create BS.1770 meter
    
    # Check if audio is long enough for loudness measurement (block_size = 0.4s)
    min_samples = int(sr * 0.4)
    if len(audio) < min_samples:
        return audio
    
    loudness = meter.integrated_loudness(audio)
    
    # Check if loudness is -inf (silent audio)
    if np.isinf(loudness):
        return audio
        
    loudness_normalized_audio = pyln.normalize.loudness(audio, loudness, target_lufs)
    return loudness_normalized_audio

def process_and_save_audio(audio, sr, output_path, target_sr=22050, target_lufs=-23.0, do_trim=True):
    """Complete audio post-processing pipeline: Resample -> Trim -> Normalize -> Save."""
    # Ensure standard sample rate
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
        
    if len(audio.shape) > 1:
        audio = librosa.to_mono(audio.T)
        
    if do_trim:
        audio = trim_silence(audio)
        
    audio = normalize_loudness(audio, sr, target_lufs)
    
    # Avoid clipping
    max_amp = np.max(np.abs(audio))
    if max_amp > 1.0:
        audio = audio / max_amp
        
    save_audio(output_path, audio, sr)
    return audio, sr
