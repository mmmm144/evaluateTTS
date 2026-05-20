import os
import pandas as pd
import argparse
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_file", default="results/metrics.csv")
    parser.add_argument("--plots_dir", default="results/plots")
    parser.add_argument("--report_file", default="results/report.md")
    args = parser.parse_args()
    
    if not os.path.exists(args.metrics_file):
        print(f"Metrics file {args.metrics_file} not found. Run evaluate_metrics.py first.")
        return
        
    df = pd.read_csv(args.metrics_file)
    
    # Rename model_x or model_y to model if necessary (resolves pandas merge suffixes)
    if 'model' not in df.columns:
        if 'model_x' in df.columns:
            df = df.rename(columns={'model_x': 'model'})
        elif 'model_y' in df.columns:
            df = df.rename(columns={'model_y': 'model'})
    
    # Create plots directory
    os.makedirs(args.plots_dir, exist_ok=True)
    
    # Set high-quality styling
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        'font.size': 11,
        'axes.labelsize': 11,
        'axes.titlesize': 13,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'figure.titlesize': 15,
        'figure.dpi': 150
    })
    
    # Define a consistent high-contrast, modern color palette
    colors = sns.color_palette("muted")
    
    # 1. CER/WER plot
    plt.figure(figsize=(10, 5))
    melted_df = df.melt(id_vars=['model'], value_vars=['cer', 'wer'], var_name='Metric', value_name='Error Rate')
    melted_df['Metric'] = melted_df['Metric'].str.upper()
    
    sns.barplot(
        data=melted_df, 
        x='model', 
        y='Error Rate', 
        hue='Metric', 
        palette='Blues_d',
        errorbar='ci'
    )
    plt.title('Character & Word Error Rate (CER/WER) by Model\n(Lower is Better, Assessed using OpenAI Whisper)')
    plt.xlabel('Model')
    plt.ylabel('Error Rate')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(args.plots_dir, 'cer_wer_comparison.png'), dpi=300)
    plt.close()
    
    # 2. RTF plot
    plt.figure(figsize=(10, 5))
    rtf_df = df.dropna(subset=['rtf'])
    
    # If RTF has massive differences (e.g. MMS is 0.01 vs VieNeu is 15.0), log scale helps visualize clearly
    log_scale = False
    if rtf_df['rtf'].max() / (rtf_df['rtf'].min() + 1e-5) > 20:
        log_scale = True
        
    sns.barplot(
        data=rtf_df,
        x='model',
        y='rtf',
        palette='Oranges_d',
        errorbar='ci'
    )
    
    title_suffix = " (Log Scale)" if log_scale else ""
    plt.title(f'Real Time Factor (RTF) by Model{title_suffix}\n(Lower is Better, CPU Inference)')
    plt.xlabel('Model')
    plt.ylabel('RTF (Gen Duration / Audio Duration)')
    
    if log_scale:
        plt.yscale('log')
        
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(args.plots_dir, 'rtf_comparison.png'), dpi=300)
    plt.close()
    
    # 3. Speaker Similarity plot
    plt.figure(figsize=(10, 5))
    sim_df = df.dropna(subset=['speaker_similarity'])
    sns.barplot(
        data=sim_df,
        x='model',
        y='speaker_similarity',
        palette='Greens_d',
        errorbar='ci'
    )
    plt.title('Speaker Similarity to Reference (female_hcm_01.wav)\n(Higher is Better, Cosine Similarity of ECAPA-TDNN embeddings)')
    plt.xlabel('Model')
    plt.ylabel('Cosine Similarity')
    plt.ylim(0, 1.0)
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(args.plots_dir, 'speaker_similarity_comparison.png'), dpi=300)
    plt.close()
    
    # 4. F0 Mean Boxplot
    plt.figure(figsize=(10, 5))
    f0_df = df[df['f0_mean'] > 0]
    sns.boxplot(
        data=f0_df,
        x='model',
        y='f0_mean',
        palette='Purples_d'
    )
    plt.title('Fundamental Frequency (F0) Distribution by Model\n(Extracted using Parselmouth/Praat)')
    plt.xlabel('Model')
    plt.ylabel('F0 Pitch (Hz)')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(args.plots_dir, 'f0_mean_comparison.png'), dpi=300)
    plt.close()
    
    # Calculate aggregated metrics
    summary = df.groupby('model').agg({
        'cer': 'mean',
        'wer': 'mean',
        'rtf': 'mean',
        'speaker_similarity': 'mean',
        'f0_mean': 'mean',
        'pitch_variance': 'mean'
    }).round(4).reset_index()
    
    report_content = f"""# Vietnamese TTS Evaluation Report

## Objective Metrics Summary

This report provides an automated benchmark of the generated audio for Vietnamese Text-to-Speech models.

### Average Metrics by Model

{summary.to_markdown(index=False)}

## Visualizations

### Character and Word Error Rate (CER/WER)
Lower is better. Assessed using OpenAI Whisper.
![CER/WER](plots/cer_wer_comparison.png)

### Real Time Factor (RTF)
Lower is better. Measures generation speed relative to audio duration on CPU.
![RTF](plots/rtf_comparison.png)

### Speaker Similarity
Higher is better. Computed using ECAPA-TDNN embeddings cosine similarity between generated audio and reference audio.
![Speaker Similarity](plots/speaker_similarity_comparison.png)

### Mean Fundamental Frequency (F0)
Shows the pitch distribution across generated samples for different models.
![F0 Mean](plots/f0_mean_comparison.png)

## Evaluation Details
- **Hardware**: CPU Inference
- **Audio Processing**: All outputs are normalized to -23 LUFS and resampled to 24000Hz for a fair comparison.
- **ASR**: Whisper Medium model.
- **Dataset**: `evaluation_texts.json` with 50 diverse sentences covering numbers, English-mixed, difficult pronunciations, and various sentence lengths.
"""
    
    with open(args.report_file, 'w', encoding='utf-8') as f:
        f.write(report_content)
        
    print(f"Report and plots successfully generated! Report saved to {args.report_file}")

if __name__ == "__main__":
    main()

