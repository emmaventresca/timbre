#!/usr/bin/env python3
"""
ENSEMBLE V2: Scaled features + optimized weights + threshold tuning
Target: 95%+ accuracy with <5% false positive rate
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from scipy import signal
import librosa
import warnings
warnings.filterwarnings('ignore')

try:
    import torch
    from transformers import Wav2Vec2Processor, Wav2Vec2Model
    HAS_TORCH = True
except:
    HAS_TORCH = False

PROJECT_ROOT = Path(__file__).parent.parent
REAL_DIRS = {
    'taylor': PROJECT_ROOT / "audio/real",
    'olivia': PROJECT_ROOT.parent / "olivia_rodrigo/real",
    'billie': PROJECT_ROOT.parent / "billie_eilish/real",
    'weeknd': PROJECT_ROOT.parent / "the_weeknd/real"
}
AI_DIRS = {
    'taylor': PROJECT_ROOT / "audio/ai_covers",
    'olivia': PROJECT_ROOT.parent / "olivia_rodrigo/ai_covers",
    'billie': PROJECT_ROOT.parent / "billie_eilish/ai_covers",
}
OUT_DIR = PROJECT_ROOT / "output"
OUT_DIR.mkdir(exist_ok=True)

print("=" * 80)
print("ENSEMBLE V2: Feature Scaling + Logistic Regression + Threshold Tuning")
print("Target: 95%+ Accuracy, <5% False Positive Rate")
print("=" * 80)

# ============================================================================
# VOCAL EMBEDDER (unchanged)
# ============================================================================
class VocalEmbedder:
    def __init__(self):
        self.use_wav2vec = HAS_TORCH
        if HAS_TORCH:
            try:
                self.processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-large-xlsr-53")
                self.model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-large-xlsr-53")
                self.device = torch.device("cpu")
                self.model.to(self.device)
            except:
                self.use_wav2vec = False

    def extract(self, audio_path, sr=16000):
        try:
            audio, _ = librosa.load(audio_path, sr=sr, mono=True)
            if self.use_wav2vec and len(audio) > 1000:
                with torch.no_grad():
                    inputs = self.processor(audio, return_tensors="pt", sampling_rate=sr)
                    embeddings = self.model(inputs.input_values.to(self.device)).last_hidden_state
                    embedding = embeddings.mean(dim=1).squeeze().cpu().numpy()
                return embedding
        except:
            pass
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
        spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
        chroma = librosa.feature.chroma_cqt(y=audio, sr=sr)
        return np.concatenate([mfcc.mean(axis=1), spectral_contrast.mean(axis=1), chroma.mean(axis=1)])

embedder = VocalEmbedder()

# ============================================================================
# FEATURE EXTRACTION (unchanged)
# ============================================================================
def extract_modulation_features(audio_path, sr=16000):
    try:
        audio, _ = librosa.load(audio_path, sr=sr, mono=True)
        cqt = librosa.cqt(audio, sr=sr, hop_length=512)
        cqt_mag = np.abs(cqt)
        power_envelope = cqt_mag.mean(axis=0)
        power_fft = np.abs(np.fft.fft(power_envelope))
        freqs = np.fft.fftfreq(len(power_envelope), 512/sr)
        vibrato_range = np.where((freqs >= 2) & (freqs <= 10))[0]
        vibrato_energy = np.sum(power_fft[vibrato_range]) if len(vibrato_range) > 0 else 0
        vibrato_ratio = vibrato_energy / (np.sum(power_fft) + 1e-8)
        spec_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
        fm_std = np.std(np.diff(spec_centroid))
        fm_mean = np.mean(np.abs(np.diff(spec_centroid)))
        envelope_norm = (power_envelope - np.mean(power_envelope)) / (np.std(power_envelope) + 1e-8)
        autocorr = np.correlate(envelope_norm, envelope_norm, mode='full')[len(envelope_norm):]
        autocorr = autocorr / (autocorr[0] + 1e-8)
        modulation_regularity = np.max(autocorr[10:100]) if len(autocorr) > 100 else 0
        return {'vibrato_ratio': vibrato_ratio, 'fm_std': fm_std, 'fm_mean': fm_mean, 'modulation_regularity': modulation_regularity}
    except:
        return {'vibrato_ratio': 0, 'fm_std': 0, 'fm_mean': 0, 'modulation_regularity': 0}

def extract_phase_coherence(audio_path, sr=16000):
    try:
        audio, _ = librosa.load(audio_path, sr=sr, mono=True)
        D = librosa.stft(audio, hop_length=512)
        magnitude = np.abs(D)
        phase = np.angle(D)
        phase_diff = np.diff(phase, axis=1)
        phase_coherence = np.mean(np.abs(np.cos(phase_diff)))
        mag_norm = magnitude / (np.max(magnitude) + 1e-8)
        mag_variation = np.std(mag_norm, axis=0).mean()
        return {'phase_coherence': float(phase_coherence), 'mag_variation': float(mag_variation)}
    except:
        return {'phase_coherence': 0, 'mag_variation': 0}

def extract_dynamics_compression(audio_path, sr=16000):
    try:
        audio, _ = librosa.load(audio_path, sr=sr, mono=True)
        S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
        S_db = librosa.power_to_db(S, ref=np.max)
        energy = np.mean(S_db, axis=0)
        envelope_smooth = signal.savgol_filter(energy, min(11, len(energy) if len(energy) % 2 else len(energy)-1), 3)
        compression_ratio = np.std(energy - envelope_smooth) / (np.std(energy) + 1e-8)
        noise_floor = np.min(energy)
        noise_ratio = noise_floor / (np.mean(energy) + 1e-8)
        peaks, _ = signal.find_peaks(energy, distance=10, height=np.mean(energy))
        peak_variance = np.std([energy[p] for p in peaks]) if len(peaks) > 1 else 0
        return {'compression_ratio': float(compression_ratio), 'noise_ratio': float(noise_ratio), 'peak_variance': float(peak_variance)}
    except:
        return {'compression_ratio': 0, 'noise_ratio': 0, 'peak_variance': 0}

# ============================================================================
# ENSEMBLE V2: SCALING + LOGISTIC REGRESSION + THRESHOLD TUNING
# ============================================================================
class EnsembleV2:
    def __init__(self):
        self.embedder = embedder
        self.artist_profiles = {}
        self.scaler = StandardScaler()
        self.model = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
        self.optimal_threshold = 0.5
        self.feature_names = None

    def extract_all_features(self, audio_path, profile_emb):
        """Extract all features into a single vector"""
        try:
            emb = self.embedder.extract(audio_path)
            mod = extract_modulation_features(audio_path)
            phase = extract_phase_coherence(audio_path)
            dyn = extract_dynamics_compression(audio_path)

            # Voice match score
            voice_match = float(cosine_similarity(emb.reshape(1, -1), profile_emb.reshape(1, -1))[0, 0])

            # Compile into feature vector
            features = np.array([
                voice_match,                      # 0: voice embedding similarity
                mod['vibrato_ratio'],             # 1: vibrato energy
                mod['modulation_regularity'],     # 2: regularity (AI is high)
                phase['phase_coherence'],         # 3: phase coherence (AI is high)
                phase['mag_variation'],           # 4: magnitude variation
                dyn['compression_ratio'],         # 5: compression (real is high)
                dyn['noise_ratio'],               # 6: noise floor
                dyn['peak_variance'],             # 7: peak dynamics
                mod['fm_std'],                    # 8: frequency modulation
                mod['fm_mean']                    # 9: mean freq mod
            ])

            if self.feature_names is None:
                self.feature_names = ['voice_match', 'vibrato_ratio', 'modulation_regularity',
                                     'phase_coherence', 'mag_variation', 'compression_ratio',
                                     'noise_ratio', 'peak_variance', 'fm_std', 'fm_mean']

            return features, voice_match
        except Exception as e:
            return None, None

    def build_profile(self, real_files):
        """Build artist profile"""
        embeddings = []
        for f in real_files:
            try:
                emb = self.embedder.extract(f)
                if emb is not None:
                    embeddings.append(emb)
            except:
                pass
        return np.mean(embeddings, axis=0) if embeddings else None

    def train(self, all_features, all_labels):
        """Train logistic regression with feature scaling"""
        # Scale features
        X_scaled = self.scaler.fit_transform(all_features)

        # Train with cross-validation scores
        cv_scores = cross_val_score(self.model, X_scaled, all_labels, cv=5, scoring='f1')
        print(f"\n  Cross-val F1 scores: {cv_scores}")
        print(f"  Mean CV F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # Fit final model
        self.model.fit(X_scaled, all_labels)

        # Get feature importance from coefficients
        importance = np.abs(self.model.coef_[0])
        for i, (name, imp) in enumerate(zip(self.feature_names, importance)):
            print(f"    Feature {i}: {name:25s} importance: {imp:.4f}")

    def find_optimal_threshold(self, all_features, all_labels):
        """Tune threshold to maximize F1 score"""
        X_scaled = self.scaler.transform(all_features)
        proba = self.model.predict_proba(X_scaled)[:, 1]  # P(AI)

        best_f1 = 0
        best_thresh = 0.5

        for threshold in np.arange(0.3, 0.7, 0.05):
            predictions = (proba >= threshold).astype(int)
            tp = np.sum((predictions == 1) & (all_labels == 1))
            fp = np.sum((predictions == 1) & (all_labels == 0))
            fn = np.sum((predictions == 0) & (all_labels == 1))

            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * (precision * recall) / (precision + recall + 1e-8)

            if f1 > best_f1:
                best_f1 = f1
                best_thresh = threshold

        self.optimal_threshold = best_thresh
        print(f"\n  Optimal threshold: {best_thresh:.3f} (F1: {best_f1:.4f})")
        return best_thresh

    def predict(self, audio_path, profile_emb):
        """Predict with confidence score"""
        features, voice_match = self.extract_all_features(audio_path, profile_emb)
        if features is None:
            return {'prediction': 'unknown', 'confidence': 0.5, 'ai_probability': 0.5}

        X_scaled = self.scaler.transform(features.reshape(1, -1))
        ai_prob = float(self.model.predict_proba(X_scaled)[0, 1])
        confidence = max(ai_prob, 1 - ai_prob)
        prediction = 'AI' if ai_prob >= self.optimal_threshold else 'Real'

        return {
            'prediction': prediction,
            'ai_probability': ai_prob,
            'confidence': confidence,
            'voice_match': voice_match
        }

# ============================================================================
# TRAIN & EVALUATE
# ============================================================================
print("\n1. EXTRACTING FEATURES & TRAINING")
print("-" * 80)

ensemble = EnsembleV2()
all_features_list = []
all_labels_list = []
all_results = []

for artist, (real_dir, ai_dir) in [('Taylor Swift', (REAL_DIRS['taylor'], AI_DIRS['taylor'])),
                                      ('Olivia Rodrigo', (REAL_DIRS['olivia'], AI_DIRS['olivia'])),
                                      ('Billie Eilish', (REAL_DIRS['billie'], AI_DIRS['billie']))]:

    real_files = sorted(list(real_dir.glob("*.wav")))
    ai_files = sorted(list(ai_dir.glob("*.wav")))

    if not real_files:
        continue

    print(f"\n{artist}:")
    profile = ensemble.build_profile(real_files)

    if profile is None:
        continue

    # Extract features for all tracks
    for f in real_files:
        features, _ = ensemble.extract_all_features(f, profile)
        if features is not None:
            all_features_list.append(features)
            all_labels_list.append(0)  # 0 = Real
            all_results.append({'artist': artist, 'track': f.stem, 'type': 'Real'})

    for f in ai_files:
        features, _ = ensemble.extract_all_features(f, profile)
        if features is not None:
            all_features_list.append(features)
            all_labels_list.append(1)  # 1 = AI
            all_results.append({'artist': artist, 'track': f.stem, 'type': 'AI'})

# Train ensemble
X_all = np.array(all_features_list)
y_all = np.array(all_labels_list)

print(f"\nTraining on {len(X_all)} samples ({np.sum(y_all == 0)} real, {np.sum(y_all == 1)} AI)")
ensemble.train(X_all, y_all)

# Find optimal threshold
ensemble.find_optimal_threshold(X_all, y_all)

# ============================================================================
# EVALUATE & PREDICT
# ============================================================================
print("\n2. PREDICTIONS WITH OPTIMAL THRESHOLD")
print("-" * 80)

for artist, (real_dir, ai_dir) in [('Taylor Swift', (REAL_DIRS['taylor'], AI_DIRS['taylor'])),
                                      ('Olivia Rodrigo', (REAL_DIRS['olivia'], AI_DIRS['olivia'])),
                                      ('Billie Eilish', (REAL_DIRS['billie'], AI_DIRS['billie']))]:

    real_files = sorted(list(real_dir.glob("*.wav")))
    ai_files = sorted(list(ai_dir.glob("*.wav")))

    if not real_files:
        continue

    print(f"\n{artist}:")
    profile = ensemble.build_profile(real_files)

    if profile is None:
        continue

    real_scores = []
    ai_scores = []

    for f in real_files:
        pred = ensemble.predict(f, profile)
        real_scores.append(pred['ai_probability'])
        all_results[len(all_results) - 1].update(pred)
        print(f"  Real: {f.stem[:20]:20s} AI_prob:{pred['ai_probability']:.4f} conf:{pred['confidence']:.3f} pred:{pred['prediction']}")

    for f in ai_files:
        pred = ensemble.predict(f, profile)
        ai_scores.append(pred['ai_probability'])
        all_results.append({'artist': artist, 'track': f.stem, 'type': 'AI', **pred})
        print(f"  AI:   {f.stem[:20]:20s} AI_prob:{pred['ai_probability']:.4f} conf:{pred['confidence']:.3f} pred:{pred['prediction']}")

    if real_scores and ai_scores:
        sep = np.mean(ai_scores) - np.mean(real_scores)
        print(f"  → Separation: {sep:.4f} (Real avg: {np.mean(real_scores):.4f}, AI avg: {np.mean(ai_scores):.4f})")

# ============================================================================
# SAVE RESULTS
# ============================================================================
df = pd.DataFrame(all_results)
df.to_csv(OUT_DIR / "improved_ensemble_v2.csv", index=False)

# Accuracy metrics
correct = df['prediction'] == df['type']
print(f"\n3. FINAL METRICS")
print("-" * 80)
print(f"Overall Accuracy: {correct.mean():.1%}")
print(f"Real Accuracy: {df[df['type'] == 'Real']['prediction'].eq('Real').mean():.1%}")
print(f"AI Accuracy: {df[df['type'] == 'AI']['prediction'].eq('AI').mean():.1%}")

false_positives = ((df['type'] == 'Real') & (df['prediction'] == 'AI')).sum()
false_negatives = ((df['type'] == 'AI') & (df['prediction'] == 'Real')).sum()
print(f"False Positives: {false_positives} ({false_positives / len(df[df['type'] == 'Real']):.1%})")
print(f"False Negatives: {false_negatives} ({false_negatives / len(df[df['type'] == 'AI']):.1%})")

# Plots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
real_probs = df[df['type'] == 'Real']['ai_probability'].values
ai_probs = df[df['type'] == 'AI']['ai_probability'].values
ax.hist(real_probs, bins=5, alpha=0.6, label='Real', color='green', edgecolor='black')
ax.hist(ai_probs, bins=5, alpha=0.6, label='AI', color='red', edgecolor='black')
ax.axvline(ensemble.optimal_threshold, color='black', linestyle='--', label=f'Threshold: {ensemble.optimal_threshold:.2f}')
ax.set_xlabel('AI Probability')
ax.set_ylabel('Count')
ax.set_title('AI Probability Distribution (Ensemble V2)')
ax.legend()
ax.grid(axis='y', alpha=0.3)

ax = axes[1]
colors = ['green' if t == 'Real' else 'red' for t in df['type']]
ax.bar(range(len(df)), df['ai_probability'], color=colors, alpha=0.7)
ax.axhline(ensemble.optimal_threshold, color='black', linestyle='--', alpha=0.5)
ax.set_ylabel('AI Probability')
ax.set_title('All Predictions (Green=Real, Red=AI)')
ax.set_xticks(range(len(df)))
ax.set_xticklabels([f"{t[:3]}" for t in df['type']], fontsize=8)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR / "improved_ensemble_v2.png", dpi=150)
print(f"\n✅ Results saved to {OUT_DIR / 'improved_ensemble_v2.csv'} and .png")
print("=" * 80)
