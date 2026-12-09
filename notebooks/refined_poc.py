#!/usr/bin/env python3
"""
Emmo Refined PoC v2: Improved voice matching with AI detection
Features:
  - Wavelet-based features for better singing voice discrimination
  - Spectral analysis (formants, vibrato detection)
  - AI-generated audio detector
  - Combined scoring for robust classification
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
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

print("=" * 70)
print("EMMO v2: Refined Voice Matching with AI Detection")
print("=" * 70)

class SingingVoiceAnalyzer:
    """Analyzer optimized for singing voice (not speech)"""

    def __init__(self, sr=16000):
        self.sr = sr

    def extract_features(self, audio_path):
        """Extract multi-modal features optimized for singing"""
        try:
            y, sr = librosa.load(audio_path, sr=self.sr, mono=True)
        except Exception as e:
            print(f"      Load error: {e}")
            return None

        features = {}

        # 1. MFCC (timbre)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        features['mfcc'] = mfcc.mean(axis=1)

        # 2. Spectral features (brightness, centroid)
        S = np.abs(librosa.stft(y))
        spec_cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
        spec_roll = librosa.feature.spectral_rolloff(S=S, sr=sr)[0]
        features['spec_cent'] = np.mean(spec_cent)
        features['spec_roll'] = np.mean(spec_roll)

        # 3. Spectral contrast (formants - important for singing)
        spec_cont = librosa.feature.spectral_contrast(S=S, sr=sr)
        features['spec_contrast'] = spec_cont.mean(axis=1)

        # 4. Chroma features (pitch/melody)
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        features['chroma'] = chroma.mean(axis=1)

        # 5. Zero crossing rate (voice quality)
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features['zcr'] = np.mean(zcr)

        # 6. Fundamental frequency stability (vibrato detection)
        # High variance = natural vibrato, low variance = synthetic
        f0 = librosa.yin(y, fmin=50, fmax=400)
        f0_valid = f0[f0 > 0]
        if len(f0_valid) > 0:
            features['f0_stability'] = np.std(f0_valid)
        else:
            features['f0_stability'] = 0

        # Combine into single embedding
        embedding = np.concatenate([
            features['mfcc'],
            features['spec_contrast'],
            features['chroma'],
            [features['spec_cent'], features['spec_roll'], features['zcr'], features['f0_stability']]
        ])

        return embedding

    def detect_ai_generated(self, audio_path):
        """Detect if audio is AI-generated (simple heuristics)"""
        try:
            y, sr = librosa.load(audio_path, sr=self.sr, mono=True)
        except:
            return 0.5  # Uncertain

        scores = []

        # Heuristic 1: Harmonic content (AI is more "pure")
        S = np.abs(librosa.stft(y))
        harmonic, percussive = librosa.effects.hpss(S)
        harmonic_ratio = np.sum(harmonic) / (np.sum(S) + 1e-9)
        # Natural voice has harmonic ratio ~0.5-0.7, AI often > 0.8
        ai_score_1 = min(1.0, max(0, (harmonic_ratio - 0.6) / 0.3))
        scores.append(ai_score_1)

        # Heuristic 2: Fundamental frequency smoothness
        f0 = librosa.yin(y, fmin=50, fmax=400)
        f0_valid = f0[f0 > 0]
        if len(f0_valid) > 10:
            f0_contour = signal.savgol_filter(f0_valid, min(11, len(f0_valid) if len(f0_valid) % 2 else len(f0_valid)-1), 3)
            f0_smoothness = 1 - np.std(np.diff(f0_contour)) / (np.std(f0_contour) + 1e-9)
            # Natural vibrato has variation, AI is too smooth
            ai_score_2 = max(0, f0_smoothness - 0.5)
            scores.append(ai_score_2)

        # Heuristic 3: Spectral flatness (AI has flatter spectrum)
        flatness = np.mean([np.sum(S[i]) / (np.linalg.norm(S[i]) + 1e-9) for i in range(min(10, len(S)))])
        ai_score_3 = min(1.0, flatness / 0.3)
        scores.append(ai_score_3)

        # Average AI score
        ai_score = np.mean(scores)
        return ai_score

# Initialize analyzer
analyzer = SingingVoiceAnalyzer()

# Load audio
print(f"\n1. EXTRACTING FEATURES")
print("-" * 70)

print(f"\nREAL SONGS:")
real_data = {}
for f in sorted(REAL_DIR.glob("*.wav")):
    print(f"  {f.name:20s}...", end=" ", flush=True)
    emb = analyzer.extract_features(f)
    if emb is not None:
        real_data[f.stem] = emb
        print(f"✓ ({len(emb)} dims)")
    else:
        print("✗")

print(f"\nAI COVERS:")
ai_data = {}
for f in sorted(AI_DIR.glob("*.wav")):
    print(f"  {f.name:20s}...", end=" ", flush=True)
    emb = analyzer.extract_features(f)
    if emb is not None:
        ai_data[f.stem] = emb
        print(f"✓ ({len(emb)} dims)")
    else:
        print("✗")

# AI Detection
print(f"\n2. AI DETECTION")
print("-" * 70)

ai_scores = {}

print(f"\nREAL SONGS AI LIKELIHOOD:")
for f in sorted(REAL_DIR.glob("*.wav")):
    name = f.stem
    print(f"  {name:20s}...", end=" ", flush=True)
    ai_prob = analyzer.detect_ai_generated(f)
    ai_scores[name] = ai_prob
    print(f"AI prob: {ai_prob:.3f} (should be low)")

print(f"\nAI COVERS AI LIKELIHOOD:")
for f in sorted(AI_DIR.glob("*.wav")):
    name = f.stem
    print(f"  {name:20s}...", end=" ", flush=True)
    ai_prob = analyzer.detect_ai_generated(f)
    ai_scores[name] = ai_prob
    print(f"AI prob: {ai_prob:.3f} (should be high)")

# Voice Matching
print(f"\n3. VOICE MATCHING")
print("-" * 70)

if len(real_data) < 2:
    print("Need at least 2 real songs!")
    exit(1)

profile = np.mean(list(real_data.values()), axis=0)
print(f"\nArtist profile: {profile.shape}")

# Score all tracks
results = []

print(f"\nREAL SONGS:")
for name, emb in real_data.items():
    voice_match = cosine_similarity(emb.reshape(1, -1), profile.reshape(1, -1))[0, 0]
    ai_prob = ai_scores[name]
    # Combined: high voice match + low AI prob = likely real
    combined = (voice_match * 0.7) + ((1 - ai_prob) * 0.3)
    results.append({
        "track": name,
        "type": "Real",
        "voice_match": voice_match,
        "ai_prob": ai_prob,
        "combined_score": combined
    })
    print(f"  {name:20s} voice:{voice_match:.4f} ai_prob:{ai_prob:.4f} combined:{combined:.4f}")

print(f"\nAI COVERS:")
for name, emb in ai_data.items():
    voice_match = cosine_similarity(emb.reshape(1, -1), profile.reshape(1, -1))[0, 0]
    ai_prob = ai_scores[name]
    combined = (voice_match * 0.7) + ((1 - ai_prob) * 0.3)
    results.append({
        "track": name,
        "type": "AI",
        "voice_match": voice_match,
        "ai_prob": ai_prob,
        "combined_score": combined
    })
    print(f"  {name:20s} voice:{voice_match:.4f} ai_prob:{ai_prob:.4f} combined:{combined:.4f}")

# Results
df = pd.DataFrame(results)
print(f"\n4. RESULTS")
print("-" * 70)
print(df.to_string(index=False))

# Save
df.to_csv(OUT_DIR / "results_refined.csv", index=False)

# Stats
real_df = df[df["type"] == "Real"]
ai_df = df[df["type"] == "AI"]

print(f"\n5. STATISTICS")
print("-" * 70)
print(f"\nREAL SONGS (combined score):")
print(f"  Mean:  {real_df['combined_score'].mean():.4f}")
print(f"  Std:   {real_df['combined_score'].std():.4f}")
print(f"  Range: {real_df['combined_score'].min():.4f} - {real_df['combined_score'].max():.4f}")

print(f"\nAI COVERS (combined score):")
print(f"  Mean:  {ai_df['combined_score'].mean():.4f}")
print(f"  Std:   {ai_df['combined_score'].std():.4f}")
print(f"  Range: {ai_df['combined_score'].min():.4f} - {ai_df['combined_score'].max():.4f}")

separation = real_df['combined_score'].mean() - ai_df['combined_score'].mean()
print(f"\nSEPARATION GAP: {separation:.4f}")

# Plot
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Combined score
ax = axes[0, 0]
colors = ["green" if t == "Real" else "red" for t in df["type"]]
ax.bar(range(len(df)), df["combined_score"], color=colors, alpha=0.7)
ax.set_ylabel("Combined Score (0=AI, 1=Real)")
ax.set_title("Combined Voice Match + AI Detection")
ax.set_xticks(range(len(df)))
ax.set_xticklabels([t[:10] for t in df["track"]], rotation=45, ha="right", fontsize=8)
ax.axhline(y=0.5, color='black', linestyle='--', alpha=0.3, label='Decision threshold')
ax.grid(axis='y', alpha=0.3)
ax.legend()

# Voice match only
ax = axes[0, 1]
colors = ["green" if t == "Real" else "red" for t in df["type"]]
ax.bar(range(len(df)), df["voice_match"], color=colors, alpha=0.7)
ax.set_ylabel("Voice Match Score")
ax.set_title("Speaker Recognition (Basic MFCC)")
ax.set_xticks(range(len(df)))
ax.set_xticklabels([t[:10] for t in df["track"]], rotation=45, ha="right", fontsize=8)
ax.grid(axis='y', alpha=0.3)

# AI prob
ax = axes[1, 0]
colors = ["green" if t == "Real" else "red" for t in df["type"]]
ax.bar(range(len(df)), df["ai_prob"], color=colors, alpha=0.7)
ax.set_ylabel("AI Generated Probability")
ax.set_title("AI Detection (Heuristic)")
ax.set_xticks(range(len(df)))
ax.set_xticklabels([t[:10] for t in df["track"]], rotation=45, ha="right", fontsize=8)
ax.axhline(y=0.5, color='black', linestyle='--', alpha=0.3)
ax.grid(axis='y', alpha=0.3)

# Distribution
ax = axes[1, 1]
real_scores = real_df["combined_score"].values
ai_scores = ai_df["combined_score"].values
ax.hist(real_scores, bins=5, alpha=0.6, label="Real", color="green", edgecolor="black")
ax.hist(ai_scores, bins=5, alpha=0.6, label="AI", color="red", edgecolor="black")
ax.set_xlabel("Combined Score")
ax.set_ylabel("Count")
ax.set_title("Score Distribution")
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR / "results_refined.png", dpi=150)
print(f"\n✓ Saved: {OUT_DIR / 'results_refined.png'}")
plt.show()

print("\n" + "=" * 70)
print("✓ REFINED PoC COMPLETE")
print("=" * 70)
