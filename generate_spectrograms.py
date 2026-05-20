import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

def generate_spectrogram_plot(ref_path, vntts_path, anyu_path, sentence_id, sentence_text, output_path, is_best_case=False):
    # Check if files exist
    paths = [ref_path, vntts_path, anyu_path]
    for p in paths:
        if not os.path.exists(p):
            print(f"[ERROR] Audio file not found for {sentence_id}: {p}")
            return False
            
    print(f"Loading audio files for {sentence_id}...")
    y_ref, sr_ref = librosa.load(ref_path, sr=None)
    y_vn, sr_vn = librosa.load(vntts_path, sr=None)
    y_anyu, sr_anyu = librosa.load(anyu_path, sr=None)
    
    # Trim silence using standard librosa settings to focus on voice parts
    y_ref, _ = librosa.effects.trim(y_ref, top_db=30)
    y_vn, _ = librosa.effects.trim(y_vn, top_db=30)
    y_anyu, _ = librosa.effects.trim(y_anyu, top_db=30)
    
    print(f"Computing Mel-spectrograms for {sentence_id}...")
    n_fft = 2048
    hop_length = 512
    n_mels = 128
    
    # Mel power spectrograms
    S_ref = librosa.feature.melspectrogram(y=y_ref, sr=sr_ref, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    S_vn = librosa.feature.melspectrogram(y=y_vn, sr=sr_vn, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    S_anyu = librosa.feature.melspectrogram(y=y_anyu, sr=sr_anyu, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    
    # Convert to log scale (dB)
    log_S_ref = librosa.power_to_db(S_ref, ref=np.max)
    log_S_vn = librosa.power_to_db(S_vn, ref=np.max)
    log_S_anyu = librosa.power_to_db(S_anyu, ref=np.max)
    
    # Set up matplotlib style
    plt.rcParams.update({
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'figure.titlesize': 14,
        'figure.dpi': 150
    })
    
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), sharex=False)
    
    case_type = "Best Case Scenario (Context-Stabilized)" if is_best_case else "Short Sentence Scenario (Acoustic Instability)"
    fig.suptitle(f"Spectrogram Comparison ({case_type})\nSentence: '{sentence_text}'", fontweight='bold', y=0.98)
    
    # Plot Reference Spectrogram
    img1 = librosa.display.specshow(
        log_S_ref, sr=sr_ref, hop_length=hop_length, x_axis='time', y_axis='mel', 
        fmax=8000, ax=axes[0], cmap='magma'
    )
    axes[0].set_title("1. Reference Speaker Voice (female_hcm_01.wav) - Clean Accent & Pronunciation", fontweight='semibold')
    axes[0].set_ylabel("Frequency (Hz)")
    axes[0].set_xlabel("")
    fig.colorbar(img1, ax=axes[0], format="%+2.0f dB", label="Intensity")
    
    # Plot VNTTS Spectrogram
    img2 = librosa.display.specshow(
        log_S_vn, sr=sr_vn, hop_length=hop_length, x_axis='time', y_axis='mel', 
        fmax=8000, ax=axes[1], cmap='magma'
    )
    axes[1].set_title("2. VNTTS Voice Cloned Output (anhnh2002_vnTTS) - Natural Cadence & Constant Pitch Harmonics", fontweight='semibold')
    axes[1].set_ylabel("Frequency (Hz)")
    axes[1].set_xlabel("")
    fig.colorbar(img2, ax=axes[1], format="%+2.0f dB", label="Intensity")
    
    # Plot anyu205 Spectrogram
    img3 = librosa.display.specshow(
        log_S_anyu, sr=sr_anyu, hop_length=hop_length, x_axis='time', y_axis='mel', 
        fmax=8000, ax=axes[2], cmap='magma'
    )
    
    if is_best_case:
        anyu_title = "3. VieNeu LoRA Output (anyu205/VieNeu-TTS-v2-lora) - Excellent Formants, Low Noise & Stable Voice Cloning"
    else:
        anyu_title = "3. VieNeu LoRA Output (anyu205/VieNeu-TTS-v2-lora) - Fragmentation, Acoustic Noise & Truncated Speech"
        
    axes[2].set_title(anyu_title, fontweight='semibold')
    axes[2].set_ylabel("Frequency (Hz)")
    axes[2].set_xlabel("Time (seconds)")
    fig.colorbar(img3, ax=axes[2], format="%+2.0f dB", label="Intensity")
    
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    print(f"Spectrogram comparison figure successfully saved to: {output_path}")
    return True

def main():
    ref_path = "female_hcm_01.wav"
    plots_dir = "results/plots"
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. Short sentence (unstable case for anyu205)
    short_vntts = "outputs/anhnh2002_vnTTS/short_01.wav"
    short_anyu = "outputs/anyu205_VieNeu-TTS-v2-lora/short_01.wav"
    short_output = os.path.join(plots_dir, "spectrogram_comparison_short.png")
    generate_spectrogram_plot(
        ref_path=ref_path,
        vntts_path=short_vntts,
        anyu_path=short_anyu,
        sentence_id="short_01",
        sentence_text="Xin chào, bạn khỏe không?",
        output_path=short_output,
        is_best_case=False
    )
    
    # 2. Best sentence (num_03 - stable case for anyu205)
    best_vntts = "outputs/anhnh2002_vnTTS/num_03.wav"
    best_anyu = "outputs/anyu205_VieNeu-TTS-v2-lora/num_03.wav"
    best_output = os.path.join(plots_dir, "spectrogram_comparison_best.png")
    generate_spectrogram_plot(
        ref_path=ref_path,
        vntts_path=best_vntts,
        anyu_path=best_anyu,
        sentence_id="num_03",
        sentence_text="Dân số Việt Nam năm 2023 ước tính khoảng 100,3 triệu người.",
        output_path=best_output,
        is_best_case=True
    )

if __name__ == "__main__":
    main()
