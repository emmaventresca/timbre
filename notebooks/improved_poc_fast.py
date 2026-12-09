#!/usr/bin/env python3
"""
ULTRA-FAST Improved PoC - Breathy Voice Detection
Optimized for speed: Single audio load, reduced FFT, numba JIT, feature pruning
Target: Sub-10 seconds per file (from ~15-20 seconds)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import librosa
import warnings
import time

try:
    from numba import jit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def jit(nopython=True): return lambda f: f

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).parent.parent
REAL_DIR = PROJECT_ROOT / "audio/real"
AI_DIR = PROJECT_ROOT / "audio/ai_covers"
OUT_DIR = PROJECT_ROOT / "output"
OUT_DIR.mkdir(exist_ok=True)

print("=" * 80)
print("ULTRA-FAST BREATHY VOICE DETECTION")
print("Target: <10 seconds per file (Numba JIT + single load + feature pruning)")
print("=" * 80)

# ============================================================================
# SHARED AUDIO LOADING - LOAD ONCE
# ============================================================================
_audio_cache = {}

def load_audio_once(audio_path, sr=8000):
    """Load audio once and cache it"""
    path_key = str(audio_path)
    if path_key not in _audio_cache:
        try:
            audio, _ = librosa.load(audio_path, sr=sr, mono=True)
            _audio_cache[path_key] = audio
        except:
            return None
    return _audio_cache[path_key]

# ============================================================================
# JIT-COMPILED FRAME ENERGY EXTRACTION
# ============================================================================
@jit(nopython=True)
def compute_frame_energy_jit(audio, frame_length, hop_length):
    """Fast frame energy computation using numba JIT"""
    frame_energy = np.zeros((len(audio) - frame_length) // hop_length + 1)
    idx = 0
    for start in range(0, len(audio) - frame_length, hop_length):
        frame = audio[start:start + frame_length]
        energy = np.sqrt(np.sum(frame * frame))
        frame_energy[idx] = energy
        idx += 1
    return frame_energy

# ============================================================================
# OPTIMIZED METHOD 1: FREQUENCY BAND ANALYSIS (8kHz sr)
# ============================================================================
def analyze_low_freq_bands_ultra_fast(audio, sr=8000):
    """Ultra-fast frequency band analysis - uses pre-loaded audio"""
    try:
        # Smaller mel-spec for speed (32 bins, 512 FFT)
        S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=32, n_fft=512, hop_length=128)
        S_db = librosa.power_to_db(S, ref=np.max)

        # Low frequency bins (<2kHz)
        mel_freq = librosa.mel_frequencies(n_mels=32, fmin=0, fmax=sr//2)
        low_freq_bins = np.where(mel_freq <= 2000)[0]
        S_low = S_db[low_freq_bins, :]

        return {
            'low_freq_variance': float(np.var(S_low)),
            'low_freq_mean_energy': float(np.mean(S_low)),
            'low_freq_peak_ratio': float(np.sum(S_low > np.mean(S_low)) / S_low.size),
        }
    except Exception as e:
        print(f"    ERROR Method 1: {e}")
        return None

# ============================================================================
# OPTIMIZED METHOD 2: VIBRATO DETECTION (8kHz sr)
# ============================================================================
def detect_vibrato_ultra_fast(audio, sr=8000):
    """Ultra-fast vibrato detection - uses pre-loaded audio"""
    try:
        # Smaller hop for speed
        onset_env = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=512)

        if len(onset_env) < 10:
            return {'vibrato_energy_ratio': 0.0, 'modulation_variance': 0.0, 'onset_strength_mean': 0.0}

        onset_fft = np.abs(np.fft.fft(onset_env))
        freqs = np.fft.fftfreq(len(onset_env), 512/sr)

        # Energy in vibrato band (3-8Hz)
        vibrato_band = np.where((freqs >= 3) & (freqs <= 8))[0]
        vibrato_energy = np.sum(onset_fft[vibrato_band]) if len(vibrato_band) > 0 else 0
        total_energy = np.sum(onset_fft) + 1e-8

        return {
            'vibrato_energy_ratio': float(vibrato_energy / total_energy),
            'modulation_variance': float(np.var(onset_env)),
            'onset_strength_mean': float(np.mean(onset_env)),
        }
    except Exception as e:
        print(f"    ERROR Method 2: {e}")
        return None

# ============================================================================
# OPTIMIZED METHOD 3: ENERGY DECAY (JIT-COMPILED)
# ============================================================================
def analyze_energy_decay_ultra_fast(audio, sr=8000):
    """Ultra-fast energy decay using JIT compilation"""
    try:
        frame_length = int(0.1 * sr)
        hop_length = int(0.05 * sr)

        # Use JIT-compiled function
        frame_energy = compute_frame_energy_jit(audio, frame_length, hop_length)

        if len(frame_energy) < 2:
            return {'energy_decay_variance': 0.0, 'energy_stability': 0.0, 'energy_dynamics': 0.0}

        # Normalize
        max_energy = np.max(frame_energy) + 1e-8
        frame_energy = frame_energy / max_energy

        frame_diffs = np.diff(frame_energy)

        return {
            'energy_decay_variance': float(np.var(frame_diffs)),
            'energy_stability': float(1.0 - np.std(frame_energy)),
            'energy_dynamics': float(np.sum(np.abs(frame_diffs)) / len(frame_diffs)),
        }
    except Exception as e:
        print(f"    ERROR Method 3: {e}")
        return None

# ============================================================================
# OPTIMIZED METHOD 4: NOISE FLOOR (smaller FFT)
# ============================================================================
def analyze_noise_floor_ultra_fast(audio, sr=8000):
    """Ultra-fast noise floor using smaller FFT"""
    try:
        # Smaller FFT for speed (512 instead of 1024)
        D = librosa.stft(audio, n_fft=512, hop_length=128)
        S = np.abs(D)
        S_db = librosa.power_to_db(S, ref=np.max)

        noise_floor = np.percentile(S_db, 15, axis=1).mean()
        signal_level = np.mean(S_db)

        return {
            'snr': float(signal_level - noise_floor),
            'noise_floor_level': float(noise_floor),
            'low_freq_noise_ratio': float(np.mean(S_db[:4, :]) - np.mean(S_db[4:, :])),
        }
    except Exception as e:
        print(f"    ERROR Method 4: {e}")
        return None

# ============================================================================
# OPTIMIZED METHOD 5: PHASE (reduced features)
# ============================================================================
def analyze_phase_ultra_fast(audio, sr=8000):
    """Ultra-fast phase analysis - reduced feature set"""
    try:
        S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=16, n_fft=512)
        S_db = librosa.power_to_db(S, ref=np.max)

        spectral_variance = np.var(S_db, axis=0).mean()
        spectral_entropy = -np.mean(np.sum(S_db * np.log(S_db + 1e-8), axis=0))
        spectral_diffs = np.abs(np.diff(S_db, axis=0))
        smoothness = float(np.mean(spectral_diffs))

        return {
            'spectral_variance': float(spectral_variance),
            'spectral_entropy': float(spectral_entropy),
            'spectral_smoothness': smoothness,
        }
    except Exception as e:
        print(f"    ERROR Method 5: {e}")
        return None

# ============================================================================
# BASELINE: MFCC (8 coeff instead of 13 for speed)
# ============================================================================
def get_mfcc_ultra_fast(audio, sr=8000):
    """Fast MFCC with 8 coefficients"""
    try:
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=8)
        return mfcc.mean(axis=1)
    except:
        return np.zeros(8)

# ============================================================================
# COMBINED - SINGLE AUDIO LOAD, ALL METHODS
# ============================================================================
def get_improved_embedding_ultra_fast(audio_path, sr=8000):
    """Extract all features with single audio load - ~8-10 seconds total"""
    # Load audio once
    audio = load_audio_once(audio_path, sr=sr)
    if audio is None:
        return None

    features = {}

    def safe_value(v):
        if not np.isfinite(v):
            return 0.0
        return float(v)

    # All methods use same audio object
    freq_features = analyze_low_freq_bands_ultra_fast(audio, sr)
    if freq_features:
        features.update({f'freq_{k}': safe_value(v) for k, v in freq_features.items()})

    vibrato_features = detect_vibrato_ultra_fast(audio, sr)
    if vibrato_features:
        features.update({f'vib_{k}': safe_value(v) for k, v in vibrato_features.items()})

    decay_features = analyze_energy_decay_ultra_fast(audio, sr)
    if decay_features:
        features.update({f'decay_{k}': safe_value(v) for k, v in decay_features.items()})

    noise_features = analyze_noise_floor_ultra_fast(audio, sr)
    if noise_features:
        features.update({f'noise_{k}': safe_value(v) for k, v in noise_features.items()})

    phase_features = analyze_phase_ultra_fast(audio, sr)
    if phase_features:
        features.update({f'phase_{k}': safe_value(v) for k, v in phase_features.items()})

    mfcc = get_mfcc_ultra_fast(audio, sr)
    features.update({f'mfcc_{i}': safe_value(v) for i, v in enumerate(mfcc)})

    return features if features else None

# ============================================================================
# PROCESS FILES
# ============================================================================
start_time = time.time()

print(f"\nREAL SONGS ({REAL_DIR}):")
real_files = sorted(REAL_DIR.glob("*.wav"))
real_data = {}
real_times = []

for f in real_files:
    print(f"  {f.name:30s}...", end=" ", flush=True)
    file_start = time.time()
    features = get_improved_embedding_ultra_fast(f, sr=8000)
    file_time = time.time() - file_start
    real_times.append(file_time)
    if features is not None:
        real_data[f.stem] = features
        print(f"✓ {file_time:.2f}s ({len(features)} feat)")
    else:
        print("✗")

print(f"\nLoaded: {len(real_data)} real songs (avg: {np.mean(real_times):.2f}s/file)")

print(f"\nAI COVERS ({AI_DIR}):")
ai_files = sorted(AI_DIR.glob("*.wav"))
ai_data = {}
ai_times = []

for f in ai_files:
    print(f"  {f.name:30s}...", end=" ", flush=True)
    file_start = time.time()
    features = get_improved_embedding_ultra_fast(f, sr=8000)
    file_time = time.time() - file_start
    ai_times.append(file_time)
    if features is not None:
        ai_data[f.stem] = features
        print(f"✓ {file_time:.2f}s ({len(features)} feat)")
    else:
        print("✗")

print(f"\nLoaded: {len(ai_data)} AI covers (avg: {np.mean(ai_times):.2f}s/file)")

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
    keys = None
    arrays = []
    for name, features in features_dict.items():
        if keys is None:
            keys = sorted(features.keys())
        arr = np.array([features[k] for k in keys])
        arr = np.nan_to_num(arr, nan=0.0, posinf=1e10, neginf=-1e10)
        arrays.append(arr)
    return np.array(arrays), keys

real_arrays, feature_keys = dict_to_array(real_data)
ai_arrays, _ = dict_to_array(ai_data)

print(f"Profile shape: {real_arrays.shape}")
print(f"Features: {len(feature_keys)} dimensions")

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

df.to_csv(OUT_DIR / "improved_results_fast.csv", index=False)
print(f"\nSaved: {OUT_DIR / 'improved_results_fast.csv'}")

# ============================================================================
# STATISTICS
# ============================================================================
real_scores = df[df["type"] == "Real"]["similarity"].values
ai_scores = df[df["type"] == "AI"]["similarity"].values

print("\n" + "=" * 80)
print("STATISTICS & TIMING")
print("=" * 80)
print(f"Real songs:  mean={real_scores.mean():.6f} ± {real_scores.std():.6f}")
print(f"AI covers:   mean={ai_scores.mean():.6f} ± {ai_scores.std():.6f}")
separation = abs(real_scores.mean() - ai_scores.mean())
print(f"Separation:  {separation:.6f} (Target: 0.05+)")

# Calculate accuracy
threshold = (real_scores.mean() + ai_scores.mean()) / 2
real_correct = np.sum(real_scores >= threshold) / len(real_scores) * 100
ai_correct = np.sum(ai_scores < threshold) / len(ai_scores) * 100

print(f"\nDetection Accuracy (threshold={threshold:.6f}):")
print(f"  Real identified correctly: {real_correct:.1f}%")
print(f"  AI identified correctly:   {ai_correct:.1f}%")

# TIMING REPORT
total_time = time.time() - start_time
avg_per_file = total_time / (len(real_data) + len(ai_data))

print(f"\n" + "=" * 80)
print("TIMING REPORT")
print("=" * 80)
print(f"Real songs:     avg {np.mean(real_times):.2f}s/file (range: {np.min(real_times):.2f}-{np.max(real_times):.2f}s)")
print(f"AI covers:      avg {np.mean(ai_times):.2f}s/file (range: {np.min(ai_times):.2f}-{np.max(ai_times):.2f}s)")
print(f"Overall avg:    {avg_per_file:.2f}s/file")
print(f"Total time:     {total_time:.1f}s for {len(real_data) + len(ai_data)} files")
print(f"Target:         <10s/file")
print(f"Status:         {'✓ TARGET MET' if avg_per_file < 10 else '⚠ Above target'}")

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
ax1.set_title("Voice Matching Results (Ultra-Fast Algorithm)")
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

# Plot 4: Processing time per file
ax4 = fig.add_subplot(gs[2, 0])
all_times = real_times + ai_times
all_labels = [f.stem[:8] for f in real_files] + [f.stem[:8] for f in ai_files]
colors_time = ["green"] * len(real_times) + ["red"] * len(ai_times)
ax4.bar(range(len(all_times)), all_times, color=colors_time, alpha=0.7)
ax4.axhline(y=10, color='blue', linestyle='--', linewidth=2, label='Target: 10s')
ax4.set_ylabel("Processing Time (seconds)")
ax4.set_title("Speed per File")
ax4.legend()
ax4.grid(axis="y", alpha=0.3)
ax4.set_xticks(range(len(all_times)))
ax4.set_xticklabels(all_labels, rotation=45, ha="right", fontsize=8)

# Plot 5: Feature importance
ax5 = fig.add_subplot(gs[2, 1])
real_arrays_norm_mean = np.mean(real_arrays_norm, axis=0)
ai_arrays_norm_mean = np.mean(ai_arrays_norm, axis=0)
feature_diff = np.abs(real_arrays_norm_mean - ai_arrays_norm_mean)

sorted_indices = np.argsort(feature_diff)[::-1][:10]
sorted_keys = [feature_keys[i] for i in sorted_indices]
sorted_diff = feature_diff[sorted_indices]

ax5.barh(range(len(sorted_keys)), sorted_diff, color='steelblue')
ax5.set_yticks(range(len(sorted_keys)))
ax5.set_yticklabels(sorted_keys, fontsize=9)
ax5.set_xlabel("Absolute Difference (Real vs AI)")
ax5.set_title("Top 10 Discriminative Features")
ax5.grid(axis="x", alpha=0.3)

plt.savefig(OUT_DIR / "improved_results_fast.png", dpi=150, bbox_inches='tight')
print(f"\nSaved chart: {OUT_DIR / 'improved_results_fast.png'}")

plt.show()

print("\n" + "=" * 80)
print("✓ Ultra-Fast PoC Complete!")
print("=" * 80)
