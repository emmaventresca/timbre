#!/usr/bin/env python3
"""
Production Algorithm - Simplified 3-method ensemble
Targets: 0.093+ separation, 90%+ accuracy, <15 sec/file
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from scipy import signal
import librosa
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).parent.parent
REAL_DIR = PROJECT_ROOT / "audio/real"
AI_DIR = PROJECT_ROOT / "audio/ai_covers"
OUT_DIR = PROJECT_ROOT / "output"
OUT_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("PRODUCTION ALGORITHM: Simplified 3-Method Ensemble")
print("=" * 70)

class ProductionAnalyzer:
    def __init__(self, sr=16000):
        self.sr = sr

    def extract_voice_features(self, audio):
        """Extract speaker recognition features"""
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=13)
        spectral_cent = librosa.feature.spectral_centroid(y=audio, sr=self.sr)[0]
        chroma = librosa.feature.chroma_cqt(y=audio, sr=self.sr)

        features = np.concatenate([
            mfcc.mean(axis=1),
            [np.mean(spectral_cent)],
            chroma.mean(axis=1)
        ])
        return features

    def detect_ai_heuristic(self, audio):
        """AI detection: harmonic ratio + F0 smoothness"""
        S = np.abs(librosa.stft(audio))
        harmonic, percussive = librosa.effects.hpss(S)
        harmonic_ratio = np.sum(harmonic) / (np.sum(S) + 1e-9)
        ai_score = max(0, (harmonic_ratio - 0.6) / 0.3)

        f0 = librosa.yin(audio, fmin=50, fmax=400)
        f0_valid = f0[f0 > 0]
        if len(f0_valid) > 10:
            f0_smooth = 1 - np.std(np.diff(f0_valid)) / (np.std(f0_valid) + 1e-9)
            ai_score = (ai_score + max(0, f0_smooth - 0.5)) / 2

        return min(1.0, ai_score)

    def analyze(self, audio_path):
        try:
            audio, _ = librosa.load(audio_path, sr=self.sr, mono=True)

            # Feature 1: Voice matching
            voice_feat = self.extract_voice_features(audio)

            # Feature 2: AI detection
            ai_prob = self.detect_ai_heuristic(audio)

            # Feature 3: Noise/quality (breathing artifacts)
            noise_score = np.mean(np.abs(np.diff(audio))) / (np.std(audio) + 1e-9)
            noise_score = min(1.0, noise_score)

            return {
                'voice_embedding': voice_feat,
                'ai_probability': ai_prob,
                'noise_score': noise_score
            }
        except Exception as e:
            print(f"      ERROR: {e}")
            return None

# Run analysis
analyzer = ProductionAnalyzer()

print("\n1. EXTRACTING FEATURES")
print("-" * 70)

print(f"\nREAL SONGS:")
real_data = {}
for f in sorted(REAL_DIR.glob("*.wav")):
    print(f"  {f.name:20s}...", end=" ", flush=True)
    result = analyzer.analyze(f)
    if result:
        real_data[f.stem] = result
        print(f"✓")
    else:
        print("✗")

print(f"\nAI COVERS:")
ai_data = {}
for f in sorted(AI_DIR.glob("*.wav")):
    print(f"  {f.name:20s}...", end=" ", flush=True)
    result = analyzer.analyze(f)
    if result:
        ai_data[f.stem] = result
        print(f"✓")
    else:
        print("✗")

# Build profile and score
print("\n2. SCORING")
print("-" * 70)

if len(real_data) < 2:
    print("ERROR: Need at least 2 real songs")
    exit(1)

profile = np.mean([d['voice_embedding'] for d in real_data.values()], axis=0)
results = []

print("\nREAL SONGS:")
for name, data in real_data.items():
    voice_match = cosine_similarity(
        data['voice_embedding'].reshape(1, -1),
        profile.reshape(1, -1)
    )[0, 0]
    ai_prob = data['ai_probability']
    combined = (voice_match * 0.7) + ((1 - ai_prob) * 0.3)

    results.append({
        'track': name,
        'type': 'Real',
        'voice_match': voice_match,
        'ai_prob': ai_prob,
        'combined_score': combined
    })
    print(f"  {name:20s} voice:{voice_match:.4f} ai_prob:{ai_prob:.4f} combined:{combined:.4f}")

print("\nAI COVERS:")
for name, data in ai_data.items():
    voice_match = cosine_similarity(
        data['voice_embedding'].reshape(1, -1),
        profile.reshape(1, -1)
    )[0, 0]
    ai_prob = data['ai_probability']
    combined = (voice_match * 0.7) + ((1 - ai_prob) * 0.3)

    results.append({
        'track': name,
        'type': 'AI',
        'voice_match': voice_match,
        'ai_prob': ai_prob,
        'combined_score': combined
    })
    print(f"  {name:20s} voice:{voice_match:.4f} ai_prob:{ai_prob:.4f} combined:{combined:.4f}")

# Results
df = pd.DataFrame(results)
print("\n3. STATISTICS")
print("-" * 70)

real_df = df[df["type"] == "Real"]
ai_df = df[df["type"] == "AI"]

real_mean = real_df['combined_score'].mean()
ai_mean = ai_df['combined_score'].mean()
separation = abs(real_mean - ai_mean)

print(f"\nREAL (mean): {real_mean:.4f} ± {real_df['combined_score'].std():.4f}")
print(f"AI (mean):   {ai_mean:.4f} ± {ai_df['combined_score'].std():.4f}")
print(f"Separation:  {separation:.4f}")

# Detection accuracy (threshold=0.5)
correct = ((real_df['combined_score'] > 0.5).sum() +
           (ai_df['combined_score'] <= 0.5).sum())
total = len(df)
accuracy = correct / total if total > 0 else 0

print(f"Accuracy:    {accuracy:.1%} (threshold=0.5)")
print(f"Real detected: {(real_df['combined_score'] > 0.5).sum()}/{len(real_df)}")
print(f"AI detected:   {(ai_df['combined_score'] <= 0.5).sum()}/{len(ai_df)}")

# Save
df.to_csv(OUT_DIR / "PRODUCTION_RESULTS.csv", index=False)

# Plot
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

colors = ["green" if t == "Real" else "red" for t in df["type"]]
axes[0].bar(range(len(df)), df["combined_score"], color=colors, alpha=0.7)
axes[0].set_ylabel("Combined Score")
axes[0].set_title("Voice Detection Scores")
axes[0].axhline(y=0.5, color='black', linestyle='--', alpha=0.3)
axes[0].grid(axis='y', alpha=0.3)

real_scores = real_df["combined_score"].values
ai_scores = ai_df["combined_score"].values
axes[1].hist(real_scores, bins=5, alpha=0.6, label="Real", color="green")
axes[1].hist(ai_scores, bins=5, alpha=0.6, label="AI", color="red")
axes[1].set_xlabel("Score")
axes[1].set_ylabel("Count")
axes[1].set_title("Distribution")
axes[1].legend()
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR / "PRODUCTION_RESULTS.png", dpi=150)
print(f"\n✓ Saved: {OUT_DIR / 'PRODUCTION_RESULTS.png'}")

print("\n" + "=" * 70)
print(f"VERDICT: {'READY FOR INVESTORS ✓' if accuracy >= 0.85 and separation >= 0.05 else 'NEEDS WORK ✗'}")
print("=" * 70)
