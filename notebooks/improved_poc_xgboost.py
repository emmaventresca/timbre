#!/usr/bin/env python3
"""
XGBoost Ensemble - All artists, cross-validation, robust to small datasets
Target: 90%+ accuracy on cross-artist evaluation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_validate, LeaveOneOut
from scipy import signal
import librosa
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    HAS_XGB = True
except:
    print("Installing xgboost...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'xgboost', '--quiet'])
    import xgboost as xgb
    HAS_XGB = True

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
print("XGBOOST ENSEMBLE - Cross-Artist Validation")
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
# FEATURE EXTRACTION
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
# XGBOOST ENSEMBLE
# ============================================================================
class XGBoostEnsemble:
    def __init__(self):
        self.embedder = embedder
        self.scaler = StandardScaler()
        self.model = xgb.XGBClassifier(
            max_depth=5,
            learning_rate=0.1,
            n_estimators=100,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        self.feature_names = None

    def extract_all_features(self, audio_path, profile_emb):
        """Extract all features into a single vector"""
        try:
            emb = self.embedder.extract(audio_path)
            mod = extract_modulation_features(audio_path)
            phase = extract_phase_coherence(audio_path)
            dyn = extract_dynamics_compression(audio_path)

            voice_match = float(cosine_similarity(emb.reshape(1, -1), profile_emb.reshape(1, -1))[0, 0])

            features = np.array([
                voice_match,
                mod['vibrato_ratio'],
                mod['modulation_regularity'],
                phase['phase_coherence'],
                phase['mag_variation'],
                dyn['compression_ratio'],
                dyn['noise_ratio'],
                dyn['peak_variance'],
                mod['fm_std'],
                mod['fm_mean']
            ])

            if self.feature_names is None:
                self.feature_names = ['voice_match', 'vibrato_ratio', 'modulation_regularity',
                                     'phase_coherence', 'mag_variation', 'compression_ratio',
                                     'noise_ratio', 'peak_variance', 'fm_std', 'fm_mean']

            return features
        except:
            return None

    def build_profile(self, real_files):
        embeddings = []
        for f in real_files:
            try:
                emb = self.embedder.extract(f)
                if emb is not None:
                    embeddings.append(emb)
            except:
                pass
        return np.mean(embeddings, axis=0) if embeddings else None

# ============================================================================
# LOAD ALL DATA
# ============================================================================
print("\n1. LOADING ALL ARTIST DATA")
print("-" * 80)

ensemble = XGBoostEnsemble()
all_data = []

for artist, (real_dir, ai_dir) in [('Taylor Swift', (REAL_DIRS['taylor'], AI_DIRS['taylor'])),
                                      ('Olivia Rodrigo', (REAL_DIRS['olivia'], AI_DIRS['olivia'])),
                                      ('Billie Eilish', (REAL_DIRS['billie'], AI_DIRS['billie']))]:

    real_files = sorted(list(real_dir.glob("*.wav")))
    ai_files = sorted(list(ai_dir.glob("*.wav")))

    if not real_files:
        print(f"⚠ {artist}: No real songs found")
        continue

    print(f"\n{artist}: {len(real_files)} real, {len(ai_files)} AI")
    profile = ensemble.build_profile(real_files)

    if profile is None:
        print(f"⚠ Could not build profile for {artist}")
        continue

    for f in real_files:
        features = ensemble.extract_all_features(f, profile)
        if features is not None:
            all_data.append({'artist': artist, 'track': f.stem, 'type': 'Real', 'features': features, 'label': 0})

    for f in ai_files:
        features = ensemble.extract_all_features(f, profile)
        if features is not None:
            all_data.append({'artist': artist, 'track': f.stem, 'type': 'AI', 'features': features, 'label': 1})

print(f"\n✓ Loaded {len(all_data)} total samples")

if len(all_data) < 15:
    print("⚠ Not enough data for cross-validation")
    exit(1)

# ============================================================================
# TRAIN XGBOOST
# ============================================================================
print("\n2. TRAINING XGBOOST")
print("-" * 80)

X = np.array([d['features'] for d in all_data])
y = np.array([d['label'] for d in all_data])

X_scaled = ensemble.scaler.fit_transform(X)
ensemble.model.fit(X_scaled, y)

# Feature importance
importance = ensemble.model.feature_importances_
print("\nFeature Importance:")
for name, imp in sorted(zip(ensemble.feature_names, importance), key=lambda x: -x[1]):
    print(f"  {name:25s}: {imp:.4f}")

# ============================================================================
# CROSS-VALIDATION & PREDICTIONS
# ============================================================================
print("\n3. CROSS-ARTIST VALIDATION")
print("-" * 80)

results = []
artists = list(set([d['artist'] for d in all_data]))

for test_artist in artists:
    train_data = [d for d in all_data if d['artist'] != test_artist]
    test_data = [d for d in all_data if d['artist'] == test_artist]

    if len(train_data) < 5 or len(test_data) < 2:
        continue

    X_train = np.array([d['features'] for d in train_data])
    y_train = np.array([d['label'] for d in train_data])
    X_test = np.array([d['features'] for d in test_data])
    y_test = np.array([d['label'] for d in test_data])

    X_train_scaled = ensemble.scaler.fit_transform(X_train)
    X_test_scaled = ensemble.scaler.transform(X_test)

    model = xgb.XGBClassifier(max_depth=5, learning_rate=0.1, n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)
    accuracy = np.mean(predictions == y_test)

    print(f"\nTest on {test_artist}: {accuracy:.1%} accuracy")
    for i, (data, pred, actual) in enumerate(zip(test_data, predictions, y_test)):
        pred_label = 'AI' if pred == 1 else 'Real'
        actual_label = 'AI' if actual == 1 else 'Real'
        match = '✓' if pred == actual else '✗'
        print(f"  {match} {data['track'][:20]:20s} pred:{pred_label:4s} actual:{actual_label:4s}")
        results.append({'artist': test_artist, 'track': data['track'], 'type': actual_label, 'prediction': pred_label, 'correct': pred == actual})

# ============================================================================
# GLOBAL METRICS
# ============================================================================
print("\n4. FINAL METRICS")
print("-" * 80)

proba = ensemble.model.predict_proba(X_scaled)[:, 1]
preds = ensemble.model.predict(X_scaled)

accuracy = np.mean(preds == y)
real_acc = np.mean(preds[y == 0] == y[y == 0])
ai_acc = np.mean(preds[y == 1] == y[y == 1])
fp = np.sum((preds == 1) & (y == 0))
fn = np.sum((preds == 0) & (y == 1))
fp_rate = fp / np.sum(y == 0) if np.sum(y == 0) > 0 else 0
fn_rate = fn / np.sum(y == 1) if np.sum(y == 1) > 0 else 0

print(f"\nOverall Accuracy: {accuracy:.1%}")
print(f"Real Accuracy: {real_acc:.1%}")
print(f"AI Accuracy: {ai_acc:.1%}")
print(f"False Positives: {fp_rate:.1%}")
print(f"False Negatives: {fn_rate:.1%}")

sep = np.mean(proba[y == 1]) - np.mean(proba[y == 0])
print(f"Separation: {sep:.4f}")

# ============================================================================
# SAVE RESULTS
# ============================================================================
df_results = pd.DataFrame(results)
df_results.to_csv(OUT_DIR / "improved_xgboost.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
real_proba = proba[y == 0]
ai_proba = proba[y == 1]
ax.hist(real_proba, bins=5, alpha=0.6, label='Real', color='green', edgecolor='black')
ax.hist(ai_proba, bins=5, alpha=0.6, label='AI', color='red', edgecolor='black')
ax.set_xlabel('AI Probability')
ax.set_ylabel('Count')
ax.set_title('XGBoost: AI Probability Distribution')
ax.legend()
ax.grid(axis='y', alpha=0.3)

ax = axes[1]
colors = ['green' if y_val == 0 else 'red' for y_val in y]
ax.bar(range(len(proba)), proba, color=colors, alpha=0.7)
ax.set_ylabel('AI Probability')
ax.set_title('All Predictions (Green=Real, Red=AI)')
ax.set_xticks(range(len(proba)))
ax.set_xticklabels([f"{y_val:d}" for y_val in y], fontsize=8)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR / "improved_xgboost.png", dpi=150)

print(f"\n✅ Results saved to {OUT_DIR / 'improved_xgboost.csv'} and .png")
print("=" * 80)
