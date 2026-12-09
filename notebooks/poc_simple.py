"""
Emmo PoC - Simplified version using numpy/scipy only (no librosa)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# Try to use audioread + scipy
try:
    import scipy.io.wavfile
    HAS_SCIPY_WAV = True
except:
    HAS_SCIPY_WAV = False

try:
    import librosa
    HAS_LIBROSA = True
except:
    HAS_LIBROSA = False

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
AUDIO_DIR = PROJECT_ROOT / "audio"
REAL_SONGS_DIR = AUDIO_DIR / "real"
AI_COVERS_DIR = AUDIO_DIR / "ai_covers"
OUTPUT_DIR = PROJECT_ROOT / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("EMMO PoC: Voice Matching")
print("=" * 60)
print(f"Real songs: {REAL_SONGS_DIR}")
print(f"AI covers: {AI_COVERS_DIR}")

# Try importing scipy's signal processing
try:
    from scipy import signal
    HAS_SCIPY_SIGNAL = True
except:
    HAS_SCIPY_SIGNAL = False

# Fallback: use subprocess to extract audio
import subprocess
import tempfile
import os

class SimpleAudioAnalyzer:
    """Simple audio analyzer using Python builtins + scipy"""

    def __init__(self):
        self.embeddings = {}
        self.sr = 16000

    def try_load_audio(self, audio_path):
        """Try loading audio using available methods"""
        audio = None
        sr = self.sr

        # Method 1: Try librosa if available
        if HAS_LIBROSA:
            try:
                audio, sr = librosa.load(audio_path, sr=self.sr, mono=True)
                print(f"  Loaded with librosa: {len(audio)} samples")
                return audio, sr
            except Exception as e:
                print(f"  Librosa failed: {e}")

        # Method 2: Try wave + scipy
        if audio_path.suffix == '.wav':
            try:
                sr, audio = scipy.io.wavfile.read(audio_path)
                if audio.dtype != np.float32:
                    audio = audio.astype(np.float32) / 32768.0
                print(f"  Loaded with scipy: {len(audio)} samples")
                return audio, sr
            except Exception as e:
                print(f"  Scipy failed: {e}")

        # Method 3: Try audioread + numpy
        try:
            import audioread
            with audioread.audio_open(str(audio_path)) as f:
                sr = f.samplerate
                mono_audio = []
                for buf in f:
                    # Convert byte buffer to numpy array
                    samples = np.frombuffer(buf, dtype=np.int16)
                    mono_audio.append(samples)
                if mono_audio:
                    audio = np.concatenate(mono_audio).astype(np.float32) / 32768.0
                    print(f"  Loaded with audioread: {len(audio)} samples")
                    return audio, sr
        except Exception as e:
            print(f"  Audioread failed: {e}")

        # Method 4: Try using subprocess with sox or other tools
        return None, sr

    def get_mfcc_simple(self, audio, n_mfcc=13, n_fft=2048):
        """Compute MFCC features using scipy if available"""
        if audio is None or len(audio) == 0:
            return None

        try:
            if HAS_SCIPY_SIGNAL:
                # Compute spectrogram
                f, t, Sxx = signal.spectrogram(audio, fs=self.sr, nperseg=n_fft)

                # Mel-scale the spectrogram (simple version)
                # For now, just use the spectrogram directly as a feature
                # Average over time
                features = np.mean(Sxx, axis=1)
                # Normalize
                features = (features - np.mean(features)) / (np.std(features) + 1e-9)
                # Take first n_mfcc features
                return features[:n_mfcc]
            else:
                # Very simple fallback: just use raw audio statistics
                return np.array([
                    np.mean(audio),
                    np.std(audio),
                    np.max(audio),
                    np.min(audio),
                    np.mean(np.abs(audio)),
                    np.std(np.abs(audio))
                ])
        except Exception as e:
            print(f"    Error computing MFCC: {e}")
            return None

    def get_embedding(self, audio_path, name=None):
        """Get embedding for audio file"""
        if name is None:
            name = Path(audio_path).stem

        print(f"Processing: {name}")

        # Load audio
        audio, sr = self.try_load_audio(audio_path)

        if audio is None:
            print(f"  Could not load audio")
            return None

        # Get features
        features = self.get_mfcc_simple(audio)

        if features is None:
            print(f"  Could not extract features")
            return None

        # Pad/trim to consistent size
        target_size = 13
        if len(features) < target_size:
            features = np.pad(features, (0, target_size - len(features)))
        else:
            features = features[:target_size]

        self.embeddings[name] = features
        print(f"  Embedding: shape {features.shape}, mean={np.mean(features):.4f}")
        return features

    def compare(self, name1, name2):
        """Compare two embeddings"""
        if name1 not in self.embeddings or name2 not in self.embeddings:
            return None

        emb1 = self.embeddings[name1].reshape(1, -1)
        emb2 = self.embeddings[name2].reshape(1, -1)

        return cosine_similarity(emb1, emb2)[0, 0]

    def test(self, real_names, ai_names=None):
        """Test voice matching"""
        # Build profile from real songs
        real_embeddings = [self.embeddings[n] for n in real_names if n in self.embeddings]

        if not real_embeddings:
            print("No real embeddings found")
            return None

        profile = np.mean(real_embeddings, axis=0)

        results = []

        # Score real songs
        for name in real_names:
            if name in self.embeddings:
                sim = cosine_similarity(
                    self.embeddings[name].reshape(1, -1),
                    profile.reshape(1, -1)
                )[0, 0]
                results.append({'track': name, 'type': 'Real', 'similarity': sim})

        # Score AI covers
        if ai_names:
            for name in ai_names:
                if name in self.embeddings:
                    sim = cosine_similarity(
                        self.embeddings[name].reshape(1, -1),
                        profile.reshape(1, -1)
                    )[0, 0]
                    results.append({'track': name, 'type': 'AI Cover', 'similarity': sim})

        return pd.DataFrame(results)


# Main
analyzer = SimpleAudioAnalyzer()

# Get real songs
real_audio_files = sorted(REAL_SONGS_DIR.glob("*.*"))
real_songs = [f.stem for f in real_audio_files if f.suffix in ['.mp3', '.wav', '.webm', '.m4a', '.ogg']]

print(f"\nFound {len(real_songs)} real songs")

# Extract embeddings from real songs
print("\n" + "=" * 60)
print("EXTRACTING EMBEDDINGS FROM REAL SONGS")
print("=" * 60)
for song in real_songs:
    audio_path = REAL_SONGS_DIR / f"{song}.{real_audio_files[real_songs.index(song)].suffix.lstrip('.')}"
    analyzer.get_embedding(audio_path, name=song)

# Get AI covers
ai_audio_files = sorted(AI_COVERS_DIR.glob("*.*"))
ai_covers = [f.stem for f in ai_audio_files if f.suffix in ['.mp3', '.wav', '.webm', '.m4a', '.ogg']]

if ai_covers:
    print(f"\nFound {len(ai_covers)} AI covers")
    print("\n" + "=" * 60)
    print("EXTRACTING EMBEDDINGS FROM AI COVERS")
    print("=" * 60)
    for cover in ai_covers:
        audio_path = AI_COVERS_DIR / f"{cover}.{ai_audio_files[ai_covers.index(cover)].suffix.lstrip('.')}"
        analyzer.get_embedding(audio_path, name=cover)

# Test matching
print("\n" + "=" * 60)
print("TESTING VOICE MATCHING")
print("=" * 60)

results_df = analyzer.test(real_songs, ai_covers)

if results_df is not None and len(results_df) > 0:
    print("\nResults:")
    print(results_df.to_string(index=False))

    # Save
    results_df.to_csv(OUTPUT_DIR / "voice_matching_results.csv", index=False)
    print(f"\nSaved to: {OUTPUT_DIR / 'voice_matching_results.csv'}")

    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = ['green' if t == 'Real' else 'red' for t in results_df['type']]
    ax.bar(range(len(results_df)), results_df['similarity'], color=colors, alpha=0.7)
    ax.set_xlabel('Track')
    ax.set_ylabel('Similarity to Artist Profile')
    ax.set_title('Voice Matching: Real vs AI Covers')
    ax.set_xticks(range(len(results_df)))
    ax.set_xticklabels([t[:15] for t in results_df['track']], rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "voice_matching_results.png", dpi=150)
    print(f"Saved chart to: {OUTPUT_DIR / 'voice_matching_results.png'}")
    plt.show()

    # Stats
    real_sims = results_df[results_df['type'] == 'Real']['similarity'].values
    ai_sims = results_df[results_df['type'] == 'AI Cover']['similarity'].values

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Real songs: mean={real_sims.mean():.4f} ± {real_sims.std():.4f}")
    if len(ai_sims) > 0:
        print(f"AI covers:  mean={ai_sims.mean():.4f} ± {ai_sims.std():.4f}")
        print(f"Separation: {abs(real_sims.mean() - ai_sims.mean()):.4f}")
else:
    print("No results to display")
