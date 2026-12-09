#!/usr/bin/env python3
"""
Validation Framework: Compare all algorithm versions
Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrices, t-tests
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)
from sklearn.metrics.pairwise import cosine_similarity
from scipy import signal, stats
import librosa
import warnings

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).parent.parent
REAL_DIR = PROJECT_ROOT / "audio/real"
AI_DIR = PROJECT_ROOT / "audio/ai_covers"
OUT_DIR = PROJECT_ROOT / "output"
OUT_DIR.mkdir(exist_ok=True)

print("=" * 80)
print("VALIDATION FRAMEWORK: Algorithm Comparison")
print("=" * 80)

# ============================================================================
# VERSION 1: BASELINE (MFCC only)
# ============================================================================
def baseline_mfcc(audio_path, sr=16000):
    """Baseline: Simple MFCC"""
    try:
        y, _ = librosa.load(audio_path, sr=sr, mono=True)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        return mfcc.mean(axis=1)
    except:
        return None

# ============================================================================
# VERSION 2: OPTIMIZED (5-method fast)
# ============================================================================
def optimized_5method(audio_path, sr=16000):
    """Optimized: 5-method fast version"""
    try:
        y, _ = librosa.load(audio_path, sr=sr, mono=True)

        features = []

        # Method 1: Low freq energy
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, n_fft=1024, hop_length=256)
        S_db = librosa.power_to_db(S, ref=np.max)
        mel_freq = librosa.mel_frequencies(n_mels=64, fmin=0, fmax=sr//2)
        low_freq_bins = np.where(mel_freq <= 2000)[0]
        S_low = S_db[low_freq_bins, :]
        features.extend([
            np.var(S_low),
            np.mean(S_low),
            np.sum(S_low > np.mean(S_low)) / S_low.size
        ])

        # Method 2: Vibrato
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
        onset_fft = np.abs(np.fft.fft(onset_env))
        freqs = np.fft.fftfreq(len(onset_env), 512/sr)
        vibrato_band = np.where((freqs >= 3) & (freqs <= 8))[0]
        vibrato_energy = np.sum(onset_fft[vibrato_band])
        total_energy = np.sum(onset_fft)
        features.extend([
            vibrato_energy / (total_energy + 1e-8),
            np.var(onset_env),
            np.mean(onset_env)
        ])

        # Method 3: Energy decay
        frame_length = int(0.1 * sr)
        hop_length = int(0.05 * sr)
        frame_energy = []
        for start in range(0, len(y) - frame_length, hop_length):
            frame = y[start:start + frame_length]
            energy = np.sqrt(np.sum(frame**2))
            frame_energy.append(energy)
        frame_energy = np.array(frame_energy)
        frame_energy = frame_energy / (np.max(frame_energy) + 1e-8)
        frame_diffs = np.diff(frame_energy)
        features.extend([
            np.var(frame_diffs),
            1.0 - np.std(frame_energy),
            np.sum(np.abs(frame_diffs)) / len(frame_diffs)
        ])

        # Method 4: Noise floor
        D = librosa.stft(y, n_fft=1024, hop_length=256)
        S = np.abs(D)
        S_db = librosa.power_to_db(S, ref=np.max)
        noise_floor = np.percentile(S_db, 15, axis=1).mean()
        signal_level = np.mean(S_db)
        features.extend([
            signal_level - noise_floor,
            noise_floor,
            np.mean(S_db[:8, :]) - np.mean(S_db[8:, :])
        ])

        # Method 5: Phase coherence (simplified)
        D = librosa.stft(y, n_fft=512, hop_length=128)
        phase = np.angle(D)
        phase_diff = np.diff(phase, axis=1)
        phase_coherence = np.mean(np.abs(phase_diff))
        features.extend([
            phase_coherence,
            np.std(phase_coherence),
            np.mean(np.abs(D))
        ])

        return np.array(features)
    except:
        return None

# ============================================================================
# ENSEMBLE: Combine baseline + optimized
# ============================================================================
def ensemble_method(audio_path, sr=16000):
    """Ensemble: Baseline MFCC (13) + Optimized features (16)"""
    try:
        baseline = baseline_mfcc(audio_path, sr)
        optimized = optimized_5method(audio_path, sr)
        if baseline is not None and optimized is not None:
            return np.concatenate([baseline, optimized])
        return None
    except:
        return None

# ============================================================================
# LOAD DATA
# ============================================================================
print("\n1. Loading audio data...")

real_files = sorted(REAL_DIR.glob("*.wav"))
ai_files = sorted(AI_DIR.glob("*.wav"))

print(f"   Real songs: {len(real_files)}")
print(f"   AI covers: {len(ai_files)}")

# ============================================================================
# EXTRACT FEATURES FOR ALL VERSIONS
# ============================================================================
print("\n2. Extracting features (all versions)...")

results = {
    'baseline': {'real': [], 'ai': [], 'labels': []},
    'optimized': {'real': [], 'ai': [], 'labels': []},
    'ensemble': {'real': [], 'ai': [], 'labels': []}
}

# Real songs
for f in real_files:
    print(f"   {f.name}...", end=" ", flush=True)

    baseline = baseline_mfcc(f)
    optimized = optimized_5method(f)
    ensemble = ensemble_method(f)

    if all([baseline is not None, optimized is not None, ensemble is not None]):
        results['baseline']['real'].append(baseline)
        results['optimized']['real'].append(optimized)
        results['ensemble']['real'].append(ensemble)
        results['baseline']['labels'].append(1)
        results['optimized']['labels'].append(1)
        results['ensemble']['labels'].append(1)
        print("✓")
    else:
        print("✗")

# AI covers
for f in ai_files:
    print(f"   {f.name}...", end=" ", flush=True)

    baseline = baseline_mfcc(f)
    optimized = optimized_5method(f)
    ensemble = ensemble_method(f)

    if all([baseline is not None, optimized is not None, ensemble is not None]):
        results['baseline']['ai'].append(baseline)
        results['optimized']['ai'].append(optimized)
        results['ensemble']['ai'].append(ensemble)
        results['baseline']['labels'].append(0)
        results['optimized']['labels'].append(0)
        results['ensemble']['labels'].append(0)
        print("✓")
    else:
        print("✗")

# ============================================================================
# SCORE EACH METHOD
# ============================================================================
print("\n3. Computing similarity scores...")

metrics = {}

for method_name in ['baseline', 'optimized', 'ensemble']:
    print(f"\n   {method_name.upper()}:")

    real_embs = np.array(results[method_name]['real'])
    ai_embs = np.array(results[method_name]['ai'])
    labels = np.array(results[method_name]['labels'])

    # Build profile from real songs
    profile = np.mean(real_embs, axis=0)

    # Score all tracks
    all_embs = np.vstack([real_embs, ai_embs])
    scores = []
    for emb in all_embs:
        score = cosine_similarity(emb.reshape(1, -1), profile.reshape(1, -1))[0, 0]
        scores.append(score)

    scores = np.array(scores)
    real_scores = scores[:len(real_embs)]
    ai_scores = scores[len(real_embs):]

    # Compute metrics
    separation = np.mean(real_scores) - np.mean(ai_scores)

    # For classification: use threshold
    threshold = (np.mean(real_scores) + np.mean(ai_scores)) / 2
    predictions = (scores > threshold).astype(int)

    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, zero_division=0)
    recall = recall_score(labels, predictions, zero_division=0)
    f1 = f1_score(labels, predictions, zero_division=0)

    # ROC-AUC (using scores as probabilities)
    scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
    roc_auc = roc_auc_score(labels, scores_norm)

    # Confusion matrix
    cm = confusion_matrix(labels, predictions)

    # t-test: separation significance
    t_stat, p_value = stats.ttest_ind(real_scores, ai_scores)

    metrics[method_name] = {
        'separation': separation,
        'real_mean': np.mean(real_scores),
        'ai_mean': np.mean(ai_scores),
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        't_statistic': t_stat,
        'p_value': p_value,
        'real_scores': real_scores,
        'ai_scores': ai_scores,
        'scores': scores,
        'scores_norm': scores_norm
    }

    print(f"      Separation: {separation:.4f}")
    print(f"      Accuracy: {accuracy:.3f} | Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}")
    print(f"      ROC-AUC: {roc_auc:.3f}")
    print(f"      t-test p-value: {p_value:.2e} {'***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else 'ns'}")

# ============================================================================
# GENERATE REPORT
# ============================================================================
print("\n4. Generating report...")

report = "# VALIDATION FRAMEWORK RESULTS\n\n"
report += "## Summary Comparison\n\n"

comparison_data = []
for method in ['baseline', 'optimized', 'ensemble']:
    m = metrics[method]
    comparison_data.append({
        'Method': method.upper(),
        'Separation': f"{m['separation']:.4f}",
        'Real Score': f"{m['real_mean']:.4f}",
        'AI Score': f"{m['ai_mean']:.4f}",
        'Accuracy': f"{m['accuracy']:.3f}",
        'Precision': f"{m['precision']:.3f}",
        'Recall': f"{m['recall']:.3f}",
        'F1': f"{m['f1']:.3f}",
        'ROC-AUC': f"{m['roc_auc']:.3f}",
        'p-value': f"{m['p_value']:.2e}"
    })

comparison_df = pd.DataFrame(comparison_data)
report += comparison_df.to_markdown(index=False)
report += "\n\n"

report += "## Confusion Matrices\n\n"
for method in ['baseline', 'optimized', 'ensemble']:
    m = metrics[method]
    cm = m['confusion_matrix']
    report += f"### {method.upper()}\n"
    report += f"```\n"
    report += f"              Predicted\n"
    report += f"           AI    Real\n"
    report += f"Actual AI  {cm[0,0]:3d}   {cm[0,1]:3d}\n"
    report += f"       Real {cm[1,0]:3d}   {cm[1,1]:3d}\n"
    report += f"```\n"
    report += f"Sensitivity (Real Detection): {cm[1,1]/(cm[1,0]+cm[1,1]):.1%}\n"
    report += f"Specificity (AI Detection): {cm[0,0]/(cm[0,0]+cm[0,1]):.1%}\n\n"

report += "## Key Findings\n\n"
best_method = max(metrics.items(), key=lambda x: x[1]['f1'])[0]
report += f"✅ **Best overall method**: {best_method.upper()} (F1={metrics[best_method]['f1']:.3f})\n"

best_separation = max(metrics.items(), key=lambda x: x[1]['separation'])[0]
report += f"✅ **Best separation**: {best_separation.upper()} (gap={metrics[best_separation]['separation']:.4f})\n"

report += f"\n**Improvement Over Baseline**:\n"
for method in ['optimized', 'ensemble']:
    baseline_sep = metrics['baseline']['separation']
    method_sep = metrics[method]['separation']
    improvement = (method_sep - baseline_sep) / baseline_sep * 100 if baseline_sep != 0 else 0
    report += f"- {method.upper()}: +{improvement:.1f}% separation improvement\n"

# Save report
report_path = OUT_DIR / "VALIDATION_RESULTS.md"
with open(report_path, 'w') as f:
    f.write(report)

print(f"   ✓ Report saved: {report_path}")

# ============================================================================
# VISUALIZATIONS
# ============================================================================
print("\n5. Creating visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Algorithm Validation: Baseline vs Optimized vs Ensemble', fontsize=16, fontweight='bold')

for idx, method in enumerate(['baseline', 'optimized', 'ensemble']):
    m = metrics[method]

    # Score distribution
    ax = axes[0, idx]
    ax.hist(m['real_scores'], bins=5, alpha=0.6, label='Real', color='green', edgecolor='black')
    ax.hist(m['ai_scores'], bins=5, alpha=0.6, label='AI', color='red', edgecolor='black')
    ax.set_xlabel('Similarity Score')
    ax.set_ylabel('Count')
    ax.set_title(f'{method.upper()}\nSeparation: {m["separation"]:.4f}')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # ROC Curve
    ax = axes[1, idx]
    fpr, tpr, _ = roc_curve(results[method]['labels'], m['scores_norm'])
    ax.plot(fpr, tpr, lw=2, label=f'ROC-AUC: {m["roc_auc"]:.3f}')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'{method.upper()}\nAccuracy: {m["accuracy"]:.3f} | F1: {m["f1"]:.3f}')
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
viz_path = OUT_DIR / "validation_comparison.png"
plt.savefig(viz_path, dpi=150, bbox_inches='tight')
print(f"   ✓ Visualizations saved: {viz_path}")
plt.close()

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("VALIDATION COMPLETE")
print("=" * 80)
print(f"\n📊 Results saved to: {OUT_DIR}")
print(f"   - {report_path}")
print(f"   - {viz_path}")
print(f"\n✅ Best method: {best_method.upper()}")
print(f"   Separation: {metrics[best_method]['separation']:.4f}")
print(f"   Accuracy: {metrics[best_method]['accuracy']:.3f}")
print(f"   F1-Score: {metrics[best_method]['f1']:.3f}")
print("=" * 80)
