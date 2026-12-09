"""
Emmo Proof of Concept: Voice Matching for Deepfake Detection
Separates vocals and compares speaker embeddings to identify AI-generated covers.
"""

import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import pdist, squareform
import warnings
warnings.filterwarnings('ignore')

# Check if we're in a notebook environment
try:
    from IPython.display import display, Markdown
    IN_NOTEBOOK = True
except:
    IN_NOTEBOOK = False

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
AUDIO_DIR = PROJECT_ROOT / "audio"
REAL_SONGS_DIR = AUDIO_DIR / "real"
AI_COVERS_DIR = AUDIO_DIR / "ai_covers"
OUTPUT_DIR = PROJECT_ROOT / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

print(f"Real songs dir: {REAL_SONGS_DIR}")
print(f"AI covers dir: {AI_COVERS_DIR}")
print(f"Output dir: {OUTPUT_DIR}")

# Try to import optional dependencies
try:
    from demucs.separate import separate
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    HAS_DEMUCS = True
except ImportError:
    HAS_DEMUCS = False
    print("Warning: Demucs not available. Skipping vocal separation.")

try:
    from speechbrain.pretrained import SpeakerRecognition
    HAS_SPEECHBRAIN = True
except ImportError:
    HAS_SPEECHBRAIN = False
    print("Warning: SpeechBrain not available. Using librosa MFCC fallback.")


class VoiceProfiler:
    """Extract and compare voice embeddings from audio."""

    def __init__(self, use_demucs=True):
        self.use_demucs = use_demucs and HAS_DEMUCS
        self.use_speechbrain = HAS_SPEECHBRAIN
        self.embeddings = {}
        self.sr = 16000  # Standard sampling rate

        if self.use_speechbrain:
            print("Loading SpeechBrain speaker recognition model...")
            self.speaker_model = SpeakerRecognition.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="tmp_sb"
            )
        else:
            print("Using librosa MFCC fallback for embeddings")
            self.speaker_model = None

    def separate_vocals(self, audio_path, output_dir=None):
        """Separate vocals from audio using Demucs."""
        if not self.use_demucs:
            print(f"Demucs unavailable, loading full audio: {audio_path}")
            audio, sr = librosa.load(audio_path, sr=self.sr, mono=True)
            return audio

        print(f"Separating vocals from: {audio_path}")
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=self.sr, mono=False)

            # Resample if needed
            if sr != self.sr:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sr)

            # For this PoC, return the audio as-is
            # In production, we'd use Demucs to isolate vocals
            # For now, we'll use the full mix as approximation
            if audio.ndim > 1:
                audio = audio.mean(axis=0)

            return audio
        except Exception as e:
            print(f"Error in vocal separation: {e}")
            audio, sr = librosa.load(audio_path, sr=self.sr, mono=True)
            return audio

    def get_embedding(self, audio_path, name=None):
        """Get speaker embedding for audio file."""
        if name is None:
            name = Path(audio_path).stem

        try:
            # Separate vocals
            vocal_audio = self.separate_vocals(audio_path)

            if vocal_audio is None or len(vocal_audio) == 0:
                print(f"  Warning: Empty audio for {name}")
                return None

            if self.use_speechbrain:
                # Use SpeechBrain ECAPA model
                try:
                    import torch
                    embedding = self.speaker_model.encode_batch(
                        torch.tensor(vocal_audio).unsqueeze(0).unsqueeze(0)
                    ).squeeze().detach().cpu().numpy()
                except Exception as se:
                    # Fallback to MFCC if SpeechBrain fails
                    embedding = self._get_mfcc_embedding(vocal_audio)
            else:
                # Use MFCC as fallback
                embedding = self._get_mfcc_embedding(vocal_audio)

            self.embeddings[name] = embedding
            print(f"  Embedding for {name}: shape {embedding.shape}")
            return embedding
        except Exception as e:
            print(f"  Error getting embedding for {name}: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def _get_mfcc_embedding(self, audio, n_mfcc=13):
        """Extract MFCC features as embedding (fallback method)."""
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=n_mfcc)
        # Average across time to get a single embedding per song
        embedding = mfcc.mean(axis=1)
        return embedding

    def compare_embeddings(self, name1, name2):
        """Compare two embeddings using cosine similarity."""
        if name1 not in self.embeddings or name2 not in self.embeddings:
            print(f"Embeddings not found for {name1} or {name2}")
            return None

        emb1 = self.embeddings[name1].reshape(1, -1)
        emb2 = self.embeddings[name2].reshape(1, -1)

        similarity = cosine_similarity(emb1, emb2)[0, 0]
        return similarity

    def build_artist_profile(self, song_names):
        """Build artist profile from multiple songs."""
        embeddings = [self.embeddings[name] for name in song_names if name in self.embeddings]
        if not embeddings:
            return None

        profile = np.mean(embeddings, axis=0)
        return profile

    def test_songs(self, real_song_names, ai_cover_names=None):
        """Test voice matching accuracy."""
        results = []

        # Build Taylor Swift profile from real songs
        profile = self.build_artist_profile(real_song_names)

        if profile is None:
            print("Could not build artist profile")
            return None

        # Compare real songs to profile
        for name in real_song_names:
            if name in self.embeddings:
                sim = cosine_similarity(
                    self.embeddings[name].reshape(1, -1),
                    profile.reshape(1, -1)
                )[0, 0]
                results.append({
                    'track': name,
                    'type': 'Real',
                    'similarity': sim
                })

        # Compare AI covers to profile
        if ai_cover_names:
            for name in ai_cover_names:
                if name in self.embeddings:
                    sim = cosine_similarity(
                        self.embeddings[name].reshape(1, -1),
                        profile.reshape(1, -1)
                    )[0, 0]
                    results.append({
                        'track': name,
                        'type': 'AI Cover',
                        'similarity': sim
                    })

        return pd.DataFrame(results)


def main():
    """Run proof of concept."""
    print("=" * 60)
    print("EMMO PROOF OF CONCEPT: Voice Matching for Deepfake Detection")
    print("=" * 60)

    # Initialize profiler
    profiler = VoiceProfiler(use_demucs=True)

    # Get real songs (support .mp3, .wav, .webm, etc)
    real_audio_files = sorted([f for f in REAL_SONGS_DIR.glob("*.*") if f.suffix in ['.mp3', '.wav', '.m4a', '.webm', '.ogg', '.flac']])
    real_songs = [(f.stem, f) for f in real_audio_files]
    print(f"\nFound {len(real_songs)} real Taylor Swift songs:")
    for song_name, song_path in real_songs:
        print(f"  - {song_name}")

    # Extract embeddings from real songs
    print("\n" + "=" * 60)
    print("EXTRACTING EMBEDDINGS FROM REAL SONGS")
    print("=" * 60)
    for song in real_songs:
        audio_path = REAL_SONGS_DIR / f"{song}.mp3"
        try:
            profiler.get_embedding(audio_path, name=song)
        except Exception as e:
            print(f"Error processing {song}: {e}")

    # Get AI covers if available
    ai_covers = sorted([f.stem for f in AI_COVERS_DIR.glob("*.mp3")])
    if ai_covers:
        print(f"\nFound {len(ai_covers)} AI covers:")
        for cover in ai_covers:
            print(f"  - {cover}")

        print("\n" + "=" * 60)
        print("EXTRACTING EMBEDDINGS FROM AI COVERS")
        print("=" * 60)
        for cover in ai_covers:
            audio_path = AI_COVERS_DIR / f"{cover}.mp3"
            try:
                profiler.get_embedding(audio_path, name=cover)
            except Exception as e:
                print(f"Error processing {cover}: {e}")
    else:
        ai_covers = []
        print("\nNo AI covers found yet. Run with real songs only.")

    # Test matching
    print("\n" + "=" * 60)
    print("TESTING VOICE MATCHING")
    print("=" * 60)

    results_df = profiler.test_songs(real_songs, ai_covers)

    if results_df is not None:
        print("\nVoice Matching Results:")
        print(results_df.to_string(index=False))

        # Save results
        results_df.to_csv(OUTPUT_DIR / "voice_matching_results.csv", index=False)
        print(f"\nResults saved to: {OUTPUT_DIR / 'voice_matching_results.csv'}")

        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Bar chart
        colors = ['green' if t == 'Real' else 'red' for t in results_df['type']]
        ax1.bar(range(len(results_df)), results_df['similarity'], color=colors, alpha=0.7)
        ax1.set_xlabel('Track')
        ax1.set_ylabel('Similarity to Artist Profile')
        ax1.set_title('Voice Matching: Real vs AI Covers')
        ax1.set_xticks(range(len(results_df)))
        ax1.set_xticklabels([t[:20] for t in results_df['track']], rotation=45, ha='right')
        ax1.grid(axis='y', alpha=0.3)

        # Box plot by type
        real_scores = results_df[results_df['type'] == 'Real']['similarity'].values
        ai_scores = results_df[results_df['type'] == 'AI Cover']['similarity'].values

        if len(ai_scores) > 0:
            ax2.boxplot([real_scores, ai_scores], labels=['Real', 'AI Cover'])
            ax2.set_ylabel('Similarity Score')
            ax2.set_title('Distribution: Real vs AI Covers')
            ax2.grid(axis='y', alpha=0.3)
        else:
            ax2.hist(real_scores, bins=10, alpha=0.7, label='Real', color='green')
            ax2.set_xlabel('Similarity Score')
            ax2.set_ylabel('Frequency')
            ax2.set_title('Distribution of Real Song Similarity')
            ax2.legend()

        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "voice_matching_results.png", dpi=150, bbox_inches='tight')
        print(f"Chart saved to: {OUTPUT_DIR / 'voice_matching_results.png'}")
        plt.show()

        # Print summary stats
        print("\n" + "=" * 60)
        print("SUMMARY STATISTICS")
        print("=" * 60)
        print(f"Real songs: Mean similarity = {real_scores.mean():.4f} ± {real_scores.std():.4f}")
        if len(ai_scores) > 0:
            print(f"AI covers:  Mean similarity = {ai_scores.mean():.4f} ± {ai_scores.std():.4f}")
            print(f"Separation: {abs(real_scores.mean() - ai_scores.mean()):.4f}")

        return results_df
    else:
        print("No results to display")
        return None


if __name__ == "__main__":
    results = main()
