#!/usr/bin/env python3
"""Emmo PoC - Final version with proper file handling"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import librosa

PROJECT_ROOT = Path(__file__).parent.parent
REAL_DIR = PROJECT_ROOT / "audio/real"
AI_DIR = PROJECT_ROOT / "audio/ai_covers"
OUT_DIR = PROJECT_ROOT / "output"
OUT_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("EMMO: Voice Matching Proof of Concept")
print("=" * 70)

# Load audio files
def get_embedding(audio_path, sr=16000):
    """Get MFCC embedding from audio"""
    try:
        audio, _ = librosa.load(audio_path, sr=sr, mono=True)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        return mfcc.mean(axis=1)  # Average across time
    except Exception as e:
        print(f"    ERROR: {e}")
        return None

# Get real songs
print(f"\nREAL SONGS ({REAL_DIR}):")
real_files = sorted(REAL_DIR.glob("*.wav"))
real_data = {}
for f in real_files:
    print(f"  {f.name}...", end=" ", flush=True)
    emb = get_embedding(f)
    if emb is not None:
        real_data[f.stem] = emb
        print(f"✓ ({len(emb)} features)")
    else:
        print("✗")

print(f"\nLoaded: {len(real_data)} real songs")

# Get AI covers
print(f"\nAI COVERS ({AI_DIR}):")
ai_files = sorted(AI_DIR.glob("*.wav"))
ai_data = {}
for f in ai_files:
    print(f"  {f.name}...", end=" ", flush=True)
    emb = get_embedding(f)
    if emb is not None:
        ai_data[f.stem] = emb
        print(f"✓ ({len(emb)} features)")
    else:
        print("✗")

print(f"\nLoaded: {len(ai_data)} AI covers")

if len(real_data) < 2:
    print("\nNeed at least 2 real songs. Exiting.")
    exit(1)

# Build artist profile
print("\n" + "=" * 70)
print("BUILDING ARTIST PROFILE")
print("=" * 70)
profile = np.mean(list(real_data.values()), axis=0)
print(f"Profile shape: {profile.shape}")

# Score all tracks
print("\n" + "=" * 70)
print("SCORING TRACKS")
print("=" * 70)

results = []

print("\nReal songs vs profile:")
for name, emb in real_data.items():
    score = cosine_similarity(emb.reshape(1, -1), profile.reshape(1, -1))[0, 0]
    results.append({"track": name, "type": "Real", "similarity": score})
    print(f"  {name:20s} {score:.4f}")

print("\nAI covers vs profile:")
for name, emb in ai_data.items():
    score = cosine_similarity(emb.reshape(1, -1), profile.reshape(1, -1))[0, 0]
    results.append({"track": name, "type": "AI", "similarity": score})
    print(f"  {name:20s} {score:.4f}")

# Results
df = pd.DataFrame(results)
print("\n" + "=" * 70)
print("RESULTS TABLE")
print("=" * 70)
print(df.to_string(index=False))

# Save CSV
df.to_csv(OUT_DIR / "results.csv", index=False)
print(f"\nSaved: {OUT_DIR / 'results.csv'}")

# Stats
real_scores = df[df["type"] == "Real"]["similarity"].values
ai_scores = df[df["type"] == "AI"]["similarity"].values

print("\n" + "=" * 70)
print("STATISTICS")
print("=" * 70)
print(f"Real songs:  mean={real_scores.mean():.4f} ± {real_scores.std():.4f}")
print(f"AI covers:   mean={ai_scores.mean():.4f} ± {ai_scores.std():.4f}")
print(f"Separation:  {abs(real_scores.mean() - ai_scores.mean()):.4f}")

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

colors = ["green" if t == "Real" else "red" for t in df["type"]]
ax1.bar(range(len(df)), df["similarity"], color=colors, alpha=0.7)
ax1.set_xlabel("Track")
ax1.set_ylabel("Similarity to Artist Profile")
ax1.set_title("Voice Matching Results")
ax1.set_xticks(range(len(df)))
ax1.set_xticklabels([t[:12] for t in df["track"]], rotation=45, ha="right")
ax1.grid(axis="y", alpha=0.3)

if len(ai_scores) > 0:
    ax2.boxplot([real_scores, ai_scores], labels=["Real", "AI"])
    ax2.set_ylabel("Similarity Score")
    ax2.set_title("Score Distribution")
    ax2.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR / "results.png", dpi=150)
print(f"Saved chart: {OUT_DIR / 'results.png'}")
plt.show()

print("\n✓ PoC Complete!")
