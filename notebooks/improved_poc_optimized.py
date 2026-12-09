#!/usr/bin/env python3
"""
Optimized Improved PoC - Breathy Voice Detection (Fast Version)
Faster implementation maintaining 5-method approach
Target: Process each file in ~10-20 seconds instead of 1-2 minutes
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from scipy.signal import find_peaks
import librosa
import warnings

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).parent.parent
REAL_DIR = PROJECT_ROOT / "audio/real"
AI_DIR = PROJECT_ROOT / "audio/ai_covers"
OUT_DIR = PROJECT_ROOT / "output"
OUT_DIR.mkdir(exist_ok=True)

print("=" * 80)
print("OPTIMIZED BREATHY VOICE DETECTION - FAST VERSION")
print("5 Methods + Baseline, ~10-20 sec per file")
print("=" * 80)

# ============================================================================
# OPTIMIZED METHOD 1: FREQUENCY BAND ANALYSIS
# ============================================================================
def analyze_low_freq_bands_fast(audio_path, sr=16000):
    """Fast frequency band analysis (3-5 seconds)"""
    try:
        audio, _ = librosa.load(audio_path, sr=sr, mono=True)

        # Fast mel-spectrogram (fewer bins, smaller fft)
        S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=64, n_fft=1024, hop_length=256)
        S_db = librosa.power_to_db(S, ref=np.max)

        # Low frequency bins (<2kHz)
        mel_freq = librosa.mel_frequencies(n_mels=64, fmin=0, fmax=sr//2)
        low_freq_bins = np.where(mel_freq <= 2000)[0]

        S_low = S_db[low_freq_bins, :]

        # Simple but effective features
        return {
            'low_freq_variance': float(np.var(S_low)),
            'low_freq_mean_energy': float(np.mean(S_low)),
            'low_freq_peak_ratio': float(np.sum(S_low > np.mean(S_low)) / S_low.size),
        }
    except Exception as e:
        print(f"    ERROR: {e}")
        return None


# ============================================================================
# OPTIMIZED METHOD 2: VIBRATO DETECTION (Simplified)
# ============================================================================
def detect_vibrato_fast(audio_path, sr=16000):
    """Fast vibrato detection without full Hilbert transform"""
    try:
        audio, _ = librosa.load(audio_path, sr=sr, mono=True)

        # Use onset strength as proxy for modulation
        onset_env = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=512)

        # FFT of onset strength to find modulation frequencies
        onset_fft = np.abs(np.fft.fft(onset_env))
        freqs = np.fft.fftfreq(len(onset_env), 512/sr)

        # Energy in vibrato band (3-8Hz)
        vibrato_band = np.where((freqs >= 3) & (freqs <= 8))[0]
        vibrato_energy = np.sum(onset_fft[vibrato_band])
        total_energy = np.sum(onset_fft)

        # Modulation variance (AI is more uniform)
        modulation_var = float(np.var(onset_env))

        return {
            'vibrato_energy_ratio': float(vibrato_energy / (total_energy + 1e-8)),
            'modulation_variance': modulation_var,
            'onset_strength_mean': float(np.mean(onset_env)),
        }
    except Exception as e:
        print(f"    ERROR: {e}")
        return None


# ============================================================================
# OPTIMIZED METHOD 3: ENERGY DECAY (Simplified)
# ============================================================================
def analyze_energy_decay_fast(audio_path, sr=16000):
    """Fast energy decay analysis without note segmentation"""
    try:
        audio, _ = librosa.load(audio_path, sr=sr, mono=True)

        # Simple frame-based energy using a different approach
        frame_length = int(0.1 * sr)
        hop_length = int(0.05 * sr)

        # Manual frame extraction (compatible with all librosa versions)
        frame_energy = []
        for start in range(0, len(audio) - frame_length, hop_length):
            frame = audio[start:start + frame_length]
            energy = np.sqrt(np.sum(frame**2))
            frame_energy.append(energy)

        frame_energy = np.array(frame_energy)
        frame_energy = frame_energy / (np.max(frame_energy) + 1e-8)

        # Energy decay trend
        # Real voices: more variance in decay
        # AI voices: smoother decay
        frame_diffs = np.diff(frame_energy)

        return {
            'energy_decay_variance': float(np.var(frame_diffs)),
            'energy_stability': float(1.0 - np.std(frame_energy)),  # AI is more stable
            'energy_dynamics': float(np.sum(np.abs(frame_diffs)) / len(frame_diffs)),
        }
    except Exception as e:
        print(f"    ERROR: {e}")
        return None


# ============================================================================
# OPTIMIZED METHOD 4: NOISE FLOOR (Simplified)
# ============================================================================
def analyze_noise_floor_fast(audio_path, sr=16000):
    """Fast noise floor analysis"""
    try:
        audio, _ = librosa.load(audio_path, sr=sr, mono=True)

        # Simple STFT (smaller fft for speed)
        D = librosa.stft(audio, n_fft=1024, hop_length=256)
        S = np.abs(D)
        S_db = librosa.power_to_db(S, ref=np.max)

        # Noise floor estimate
        noise_floor = np.percentile(S_db, 15, axis=1).mean()  # 15th percentile
        signal_level = np.mean(S_db)

        return {
            'snr': float(signal_level - noise_floor),
            'noise_floor_level': float(noise_floor),
            'low_freq_noise_ratio': float(np.mean(S_db[:8, :]) - np.mean(S_db[8:, :])),
        }
    except Exception as e:
        print(f"    ERROR: {e}")
        return None


# ============================================================================
# OPTIMIZED METHOD 5: PHASE (Simplified - Spectral Analysis)
# ============================================================================
def analyze_phase_simple(audio_path, sr=16000):
    """Fast phase/spectral analysis without detailed phase unwrapping"""
    try:
        audio, _ = librosa.load(audio_path, sr=sr, mono=True)

        # Quick spectral analysis
        S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=32, n_fft=1024)
        S_db = librosa.power_to_db(S, ref=np.max)

        # Spectral concentration (AI has more concentrated energy)
        spectral_variance = np.var(S_db, axis=0).mean()  # Variance per time frame
        spectral_entropy = -np.mean(np.sum(S_db * np.log(S_db + 1e-8), axis=0))

        # Spectral smoothness
        spectral_diffs = np.abs(np.diff(S_db, axis=0))
        smoothness = float(np.mean(spectral_diffs))

        return {
            'spectral_variance': float(spectral_variance),
            'spectral_entropy': float(spectral_entropy),
            'spectral_smoothness': smoothness,
        }
    except Exception as e:
        print(f"    ERROR: {e}")
        return None


# ============================================================================
# BASELINE: MFCC
# ============================================================================
def get_mfcc_fast(audio_path, sr=16000):
    """Get MFCC features"""
    try:
        audio, _ = librosa.load(audio_path, sr=sr, mono=True)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        return mfcc.mean(axis=1)
    except:
        return np.zeros(13)


# ============================================================================
# COMBINED FEATURE EXTRACTION
# ============================================================================
def get_improved_embedding_fast(audio_path, sr=16000):
    """Extract all features in ~10-20 seconds"""
    features = {}

    # Helper to sanitize values (NaN -> 0, Inf -> max finite value)
    def safe_value(v):
        if not np.isfinite(v):
            return 0.0
        return float(v)

    # Method 1: Frequency band
    freq_features = analyze_low_freq_bands_fast(audio_path, sr)
    if freq_features:
        features.update({f'freq_{k}': safe_value(v) for k, v in freq_features.items()})

    # Method 2: Vibrato
    vibrato_features = detect_vibrato_fast(audio_path, sr)
    if vibrato_features:
        features.update({f'vib_{k}': safe_value(v) for k, v in vibrato_features.items()})

    # Method 3: Decay
    decay_features = analyze_energy_decay_fast(audio_path, sr)
    if decay_features:
        features.update({f'decay_{k}': safe_value(v) for k, v in decay_features.items()})

    # Method 4: Noise
    noise_features = analyze_noise_floor_fast(audio_path, sr)
    if noise_features:
        features.update({f'noise_{k}': safe_value(v) for k, v in noise_features.items()})

    # Method 5: Phase
    phase_features = analyze_phase_simple(audio_path, sr)
    if phase_features:
        features.update({f'phase_{k}': safe_value(v) for k, v in phase_features.items()})

    # Baseline: MFCC
    mfcc = get_mfcc_fast(audio_path, sr)
    features.update({f'mfcc_{i}': safe_value(v) for i, v in enumerate(mfcc)})

    return features if features else None


# ============================================================================
# PROCESS FILES
# ============================================================================
print(f"\nREAL SONGS ({REAL_DIR}):")
real_files = sorted(REAL_DIR.glob("*.wav"))
real_data = {}

for f in real_files:
    print(f"  {f.name}...", end=" ", flush=True)
    features = get_improved_embedding_fast(f)
    if features is not None:
        real_data[f.stem] = features
        print(f"✓ ({len(features)} features)")
    else:
        print("✗")

print(f"\nLoaded: {len(real_data)} real songs")

print(f"\nAI COVERS ({AI_DIR}):")
ai_files = sorted(AI_DIR.glob("*.wav"))
ai_data = {}

for f in ai_files:
    print(f"  {f.name}...", end=" ", flush=True)
    features = get_improved_embedding_fast(f)
    if features is not None:
        ai_data[f.stem] = features
        print(f"✓ ({len(features)} features)")
    else:
        print("✗")

print(f"\nLoaded: {len(ai_data)} AI covers")

if len(real_data) < 2:
    print("\nNeed at least 2 real songs. Exiting.")
    exit(1)

# ============================================================================
# BUILD PROFILE
# ============================================================================
print("\n" + "=" * 80)
print("BUILDING ARTIST PROFILE")
print("=" * 80)

def dict_to_array(features_dict):
    """Convert dictionaries to numpy arrays with NaN handling"""
    keys = None
    arrays = []
    for name, features in features_dict.items():
        if keys is None:
            keys = sorted(features.keys())
        arr = np.array([features[k] for k in keys])
        # Replace any NaN or Inf with 0
        arr = np.nan_to_num(arr, nan=0.0, posinf=1e10, neginf=-1e10)
        arrays.append(arr)
    return np.array(arrays), keys

real_arrays, feature_keys = dict_to_array(real_data)
ai_arrays, _ = dict_to_array(ai_data)

print(f"Profile shape: {real_arrays.shape}")
print(f"Features: {len(feature_keys)} dimensions")

# Normalize
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
scaler.fit(real_arrays)
real_arrays_norm = scaler.transform(real_arrays)
ai_arrays_norm = scaler.transform(ai_arrays)

profile = np.mean(real_arrays_norm, axis=0)

# ============================================================================
# SCORE TRACKS
# ============================================================================
print("\n" + "=" * 80)
print("SCORING TRACKS")
print("=" * 80)

results = []

print("\nReal songs vs profile:")
for name, features in real_data.items():
    arr = np.array([features[k] for k in feature_keys])
    arr_norm = scaler.transform(arr.reshape(1, -1))[0]
    score = cosine_similarity(arr_norm.reshape(1, -1), profile.reshape(1, -1))[0, 0]
    results.append({"track": name, "type": "Real", "similarity": score})
    print(f"  {name:20s} {score:.6f}")

print("\nAI covers vs profile:")
for name, features in ai_data.items():
    arr = np.array([features[k] for k in feature_keys])
    arr_norm = scaler.transform(arr.reshape(1, -1))[0]
    score = cosine_similarity(arr_norm.reshape(1, -1), profile.reshape(1, -1))[0, 0]
    results.append({"track": name, "type": "AI", "similarity": score})
    print(f"  {name:20s} {score:.6f}")

# ============================================================================
# RESULTS
# ============================================================================
df = pd.DataFrame(results)

print("\n" + "=" * 80)
print("RESULTS TABLE")
print("=" * 80)
print(df.to_string(index=False))

df.to_csv(OUT_DIR / "improved_results_optimized.csv", index=False)
print(f"\nSaved: {OUT_DIR / 'improved_results_optimized.csv'}")

# ============================================================================
# STATISTICS
# ============================================================================
real_scores = df[df["type"] == "Real"]["similarity"].values
ai_scores = df[df["type"] == "AI"]["similarity"].values

print("\n" + "=" * 80)
print("STATISTICS")
print("=" * 80)
print(f"Real songs:  mean={real_scores.mean():.6f} ± {real_scores.std():.6f}")
print(f"AI covers:   mean={ai_scores.mean():.6f} ± {ai_scores.std():.6f}")
separation = abs(real_scores.mean() - ai_scores.mean())
print(f"Separation:  {separation:.6f}")
print(f"Target:      0.05+")

if separation >= 0.05:
    print(f"\n✓ GOAL ACHIEVED! Separation: {separation:.6f}")
else:
    print(f"\n⚠ Current separation: {separation:.6f} (target 0.05+)")

# Calculate accuracy
threshold = (real_scores.mean() + ai_scores.mean()) / 2
real_correct = np.sum(real_scores >= threshold) / len(real_scores) * 100
ai_correct = np.sum(ai_scores < threshold) / len(ai_scores) * 100

print(f"\nDetection Accuracy (threshold={threshold:.6f}):")
print(f"  Real identified correctly: {real_correct:.1f}%")
print(f"  AI identified correctly:   {ai_correct:.1f}%")

# ============================================================================
# VISUALIZATION
# ============================================================================
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

# Plot 1: Individual scores
ax1 = fig.add_subplot(gs[0, :])
colors = ["green" if t == "Real" else "red" for t in df["type"]]
ax1.bar(range(len(df)), df["similarity"], color=colors, alpha=0.7)
ax1.set_xlabel("Track")
ax1.set_ylabel("Similarity to Artist Profile")
ax1.set_title("Voice Matching Results (Optimized Improved Algorithm)")
ax1.set_xticks(range(len(df)))
ax1.set_xticklabels([t[:12] for t in df["track"]], rotation=45, ha="right")
ax1.grid(axis="y", alpha=0.3)
ax1.axhline(y=threshold, color='black', linestyle='--', linewidth=2, label=f'Threshold ({threshold:.4f})')
ax1.legend()

# Plot 2: Box plot
ax2 = fig.add_subplot(gs[1, 0])
if len(ai_scores) > 0:
    ax2.boxplot([real_scores, ai_scores], labels=["Real", "AI"])
    ax2.set_ylabel("Similarity Score")
    ax2.set_title("Score Distribution")
    ax2.grid(axis="y", alpha=0.3)

# Plot 3: Distribution histogram
ax3 = fig.add_subplot(gs[1, 1])
ax3.hist(real_scores, bins=5, alpha=0.6, label="Real", color="green")
ax3.hist(ai_scores, bins=5, alpha=0.6, label="AI", color="red")
ax3.set_xlabel("Similarity Score")
ax3.set_ylabel("Count")
ax3.set_title("Score Distribution")
ax3.legend()
ax3.grid(axis="y", alpha=0.3)

# Plot 4: Feature importance
ax4 = fig.add_subplot(gs[2, :])
real_arrays_norm_mean = np.mean(real_arrays_norm, axis=0)
ai_arrays_norm_mean = np.mean(ai_arrays_norm, axis=0)
feature_diff = np.abs(real_arrays_norm_mean - ai_arrays_norm_mean)

# Top features
sorted_indices = np.argsort(feature_diff)[::-1][:15]
sorted_keys = [feature_keys[i] for i in sorted_indices]
sorted_diff = feature_diff[sorted_indices]

ax4.barh(range(len(sorted_keys)), sorted_diff, color='steelblue')
ax4.set_yticks(range(len(sorted_keys)))
ax4.set_yticklabels(sorted_keys, fontsize=9)
ax4.set_xlabel("Absolute Difference (Real vs AI)")
ax4.set_title("Top 15 Discriminative Features")
ax4.grid(axis="x", alpha=0.3)

plt.savefig(OUT_DIR / "improved_results_optimized.png", dpi=150, bbox_inches='tight')
print(f"\nSaved chart: {OUT_DIR / 'improved_results_optimized.png'}")

plt.show()

print("\n" + "=" * 80)
print("✓ Optimized PoC Complete!")
print("=" * 80)
print("\nSUMMARY:")
print(f"  Real songs: {len(real_scores)} samples")
print(f"  AI covers:  {len(ai_scores)} samples")
print(f"  Separation: {separation:.6f} (Target: 0.05+)")
print(f"  Accuracy:   {(real_correct + ai_correct) / 2:.1f}%")
print(f"  Features:   {len(feature_keys)} dimensions")
