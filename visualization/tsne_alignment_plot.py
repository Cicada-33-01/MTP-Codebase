import os
import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader
from transformers import AutoConfig, AutoFeatureExtractor, AutoModel
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import RobustScaler
import time
import math
from torch.nn.utils import spectral_norm
from pathlib import Path
import json
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing


if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    
# === CONFIG ===
SAMPLE_RATE = 16000
BATCH_SIZE = 32
EPOCHS = 50
AUDIO_SECONDS = 1
MAX_LEN = int(SAMPLE_RATE * AUDIO_SECONDS)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

MODEL_NAME = "mispeech/dasheng-base"

PROTOCOL_2019 = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.train.trn.txt"
FLAC_2019 = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_train\flac"
PROTOCOL_2021 = r"E:\big data\ASVspoof2021_PA_eval_part01\ASVspoof2021_PA_eval\subset_cm.txt"
FLAC_2021 = r"E:\big data\ASVspoof2021_PA_eval_part01\ASVspoof2021_PA_eval\flac"

# Augmentation storage path
AUGMENTED_DATA_DIR = r"E:\augmented_asvspoof_8x"
AUGMENTED_TRAIN_DIR = os.path.join(AUGMENTED_DATA_DIR, "train")
AUGMENTED_METADATA = os.path.join(AUGMENTED_DATA_DIR, "metadata.json")

SAMPLE_CAP = 200
SAMPLE_CAP_2019 = 3000
SAMPLE_CAP_EVAL = 200
TRAIN_DASHENG = True
DASHENG_USE_PRETRAINED = True
DASHENG_RANDOMIZE_WEIGHTS = False   # Set to True to randomly reinit a fraction of pretrained weights
DASHENG_RANDOMIZE_FRACTION = 0.05   # Fraction of weight tensors to randomize (0.10 = 10%)
DASHENG_DROPOUT = True
DASHENG_DROPOUT_P = 0.5

# Augmentation multiplier
AUGMENT_MULTIPLIER = 5

# === CONTINUE TRAINING CONFIG ===
CONTINUE_TRAINING = True          # Set to True to resume from checkpoint
CONTINUE_FROM_EPOCH = 6          # Which epoch to resume from
CONTINUE_MODEL_DIR = f"dasheng_epoch_{CONTINUE_FROM_EPOCH}"
CONTINUE_CLASSIFIER_PATH = f"classifier_epoch_{CONTINUE_FROM_EPOCH}.pt"

# === FAST AUGMENTATION CONFIG ===
NUM_WORKERS = 8  # Use 10 of your 11 cores
SHARD_SIZE = 512  # Samples per shard file (much faster than per-file)
RIR_BANK_SIZE = 64  # Precomputed RIRs to reuse
RIR_MAX_LEN = 8192  # Cap RIR length for speed

# Set to True to regenerate augmented data, False to use existing
REGENERATE_AUGMENTED_DATA = False


# =============================================================================
# PRECOMPUTED RIR BANK (generated once per worker process)
# =============================================================================

_RIR_BANK = None  # Will be initialized per-process


def _generate_single_rir(rt60, sr=16000, max_len=8192):
    """Generate a single synthetic RIR."""
    length = min(int(rt60 * sr) + 1024, max_len)
    decay_rate = 6.91 / (rt60 * sr)
    t = torch.arange(0, length, dtype=torch.float32)
    envelope = torch.exp(-decay_rate * t)
    noise = torch.randn(length)
    
    # Early reflections
    early_ref_samples = min(int(0.05 * sr), length - 1)
    early_reflections = torch.zeros(length)
    num_early = random.randint(3, 8)
    for _ in range(num_early):
        pos = random.randint(max(1, int(0.002 * sr)), max(2, early_ref_samples))
        if pos < length:
            early_reflections[pos] = random.uniform(0.2, 0.8) * random.choice([1, -1])
    
    rir = torch.zeros(length)
    rir[0] = 1.0
    rir += early_reflections
    rir += 0.3 * noise * envelope
    rir = rir / (rir.abs().max() + 1e-8)
    return rir


def _init_rir_bank():
    """Initialize RIR bank once per process (lazy)."""
    global _RIR_BANK
    if _RIR_BANK is not None:
        return
    
    _RIR_BANK = []
    rt60_values = np.linspace(0.15, 1.2, RIR_BANK_SIZE)
    for rt60 in rt60_values:
        rir = _generate_single_rir(rt60, SAMPLE_RATE, RIR_MAX_LEN)
        _RIR_BANK.append(rir)


def _get_random_rir():
    """Get a random precomputed RIR."""
    _init_rir_bank()
    return random.choice(_RIR_BANK)


# =============================================================================
# FAST AUGMENTATION FUNCTIONS
# =============================================================================

def aug_reverb_fast(waveform, wet_level=None):
    """Fast reverb using precomputed RIR bank."""
    if wet_level is None:
        wet_level = random.uniform(0.15, 0.65)
    
    rir = _get_random_rir()
    
    # Conv1d
    w = waveform.unsqueeze(0).unsqueeze(0)  # (1, 1, T)
    r = rir.unsqueeze(0).unsqueeze(0)        # (1, 1, K)
    pad = r.shape[-1] - 1
    w_padded = F.pad(w, (pad, 0))
    reverbed = F.conv1d(w_padded, r.flip(-1)).squeeze()[:waveform.shape[0]]
    
    # Energy normalization
    orig_e = waveform.pow(2).mean().sqrt().clamp_min(1e-8)
    rev_e = reverbed.pow(2).mean().sqrt().clamp_min(1e-8)
    reverbed = reverbed * (orig_e / rev_e)
    
    return (1 - wet_level) * waveform + wet_level * reverbed


def aug_lowpass(waveform, cutoff=None):
    """Apply lowpass filter."""
    if cutoff is None:
        cutoff = random.uniform(1700, 6500)
    return torchaudio.functional.lowpass_biquad(waveform, SAMPLE_RATE, cutoff)


def aug_highpass(waveform, cutoff=None):
    """Apply highpass filter."""
    if cutoff is None:
        cutoff = random.uniform(300, 3500)
    return torchaudio.functional.highpass_biquad(waveform, SAMPLE_RATE, cutoff)


def aug_bandstop_fast(waveform, center_freq=None, bandwidth=None):
    """Fast bandstop using biquad if available, else simple notch."""
    if center_freq is None:
        center_freq = random.uniform(500, 4000)
    if bandwidth is None:
        bandwidth = random.uniform(200, 800)
    
    Q = max(0.5, min(center_freq / max(bandwidth, 1), 10.0))
    
    # Try torchaudio bandreject if available (fast)
    if hasattr(torchaudio.functional, 'bandreject_biquad'):
        return torchaudio.functional.bandreject_biquad(waveform, SAMPLE_RATE, center_freq, Q)
    
    # Fallback: simple two-biquad approximation
    low_cut = max(50, center_freq - bandwidth / 2)
    high_cut = min(7900, center_freq + bandwidth / 2)
    
    # Crude but fast: lowpass below band + highpass above band, average
    lp = torchaudio.functional.lowpass_biquad(waveform, SAMPLE_RATE, low_cut)
    hp = torchaudio.functional.highpass_biquad(waveform, SAMPLE_RATE, high_cut)
    return 0.5 * (lp + hp)


def aug_eq_chain_fast(waveform):
    """Fast EQ chain."""
    out = waveform
    if random.random() < 0.6:
        out = aug_lowpass(out, cutoff=random.uniform(3000, 7800))
    if random.random() < 0.5:
        out = aug_highpass(out, cutoff=random.uniform(30, 300))
    if random.random() < 0.4:
        out = aug_bandstop_fast(out)
    return out


def aug_hard_clip(waveform, threshold=None):
    """Hard clipping."""
    if threshold is None:
        threshold = random.uniform(0.15, 0.85)
    clipped = waveform.clamp(-threshold, threshold)
    return clipped / max(threshold, 1e-6)


def aug_soft_clip(waveform, drive=None):
    """Soft clipping (tanh)."""
    if drive is None:
        drive = random.uniform(1.2, 4.0)
    return torch.tanh(drive * waveform)


def aug_clipping(waveform):
    """Random clipping."""
    if random.random() < 0.5:
        return aug_hard_clip(waveform)
    else:
        return aug_soft_clip(waveform)


def aug_downsample_upsample_fast(waveform, target_sr=None):
    """Codec-ish degradation: downsample then upsample."""
    if target_sr is None:
        target_sr = random.choice([5000, 6000, 8000, 9500, 11025, 12000])
    
    down = torchaudio.functional.resample(waveform, SAMPLE_RATE, target_sr)
    up = torchaudio.functional.resample(down, target_sr, SAMPLE_RATE)
    
    # Match length
    if up.shape[0] > waveform.shape[0]:
        up = up[:waveform.shape[0]]
    elif up.shape[0] < waveform.shape[0]:
        up = F.pad(up, (0, waveform.shape[0] - up.shape[0]))
    return up


def aug_quantization(waveform, bits=None):
    """Quantization noise."""
    if bits is None:
        bits = random.choice([6, 7, 8, 10, 12])
    levels = 2 ** bits
    return torch.round(waveform * levels) / levels


def aug_codec_chain_fast(waveform):
    """Fast codec-ish chain."""
    out = waveform
    if random.random() < 0.7:
        out = aug_downsample_upsample_fast(out)
    if random.random() < 0.5:
        out = aug_quantization(out)
    if random.random() < 0.6:
        out = aug_lowpass(out, cutoff=random.uniform(3500, 7000))
    return out


def aug_white_noise(waveform, snr_db=None):
    """Add white noise."""
    if snr_db is None:
        snr_db = random.uniform(5, 30)
    sig_power = waveform.pow(2).mean().clamp_min(1e-12)
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = torch.randn_like(waveform) * noise_power.sqrt()
    return waveform + noise


def aug_colored_noise_fast(waveform, snr_db=None, color='pink'):
    """
    Fast colored noise using biquad filters instead of FFT.
    """
    if snr_db is None:
        snr_db = random.uniform(8, 28)
    
    N = waveform.shape[0]
    noise = torch.randn(N)
    
    if color == 'pink':
        # Approximate pink noise: lowpass white noise
        noise = torchaudio.functional.lowpass_biquad(noise, SAMPLE_RATE, random.uniform(1000, 4000))
        noise = torchaudio.functional.highpass_biquad(noise, SAMPLE_RATE, random.uniform(20, 100))
    elif color == 'brown':
        # Approximate brown: cumsum + highpass to remove DC
        noise = torch.cumsum(noise, dim=0)
        noise = noise - noise.mean()
        noise = torchaudio.functional.highpass_biquad(noise, SAMPLE_RATE, 20)
    
    # Normalize noise energy
    noise = noise / (noise.pow(2).mean().sqrt().clamp_min(1e-8))
    
    sig_power = waveform.pow(2).mean().clamp_min(1e-12)
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = noise * noise_power.sqrt()
    
    return waveform + noise


def aug_noise_fast(waveform, snr_db=None):
    """Add random noise (white, pink, or brown) - fast version."""
    noise_type = random.choice(['white', 'pink', 'brown'])
    if noise_type == 'white':
        return aug_white_noise(waveform, snr_db)
    else:
        return aug_colored_noise_fast(waveform, snr_db, color=noise_type)


def aug_time_mask(waveform, num_masks=None, max_mask_ratio=0.65):
    """Drop short segments."""
    if num_masks is None:
        num_masks = random.randint(1, 4)
    
    L = waveform.shape[0]
    out = waveform.clone()
    
    for _ in range(num_masks):
        mask_len = int(random.uniform(0.02, max_mask_ratio / num_masks) * L)
        mask_len = max(1, min(mask_len, L // 5))
        start = random.randint(0, max(0, L - mask_len))
        out[start:start + mask_len] = 0.0
    return out


def aug_random_gain(waveform, gain_db=None):
    """Random gain."""
    if gain_db is None:
        gain_db = random.uniform(-10, 8)
    gain = 10 ** (gain_db / 20.0)
    return (waveform * gain).clamp(-1.0, 1.0)


def aug_polarity_invert(waveform):
    """Polarity inversion."""
    return -waveform


def aug_random_crop(waveform, target_len):
    """Random crop from waveform."""
    L = waveform.shape[0]
    if L <= target_len:
        return F.pad(waveform, (0, target_len - L))
    start = random.randint(0, L - target_len)
    return waveform[start:start + target_len]


def normalize_waveform(waveform):
    """Normalize waveform to [-1, 1]."""
    max_val = waveform.abs().max()
    if max_val > 1e-6:
        waveform = waveform / max_val
    return waveform.clamp(-1.0, 1.0)


# =============================================================================
# FAST 6x AUGMENTATION PIPELINE
# =============================================================================

def create_augmentations_fast(waveform_full, label, target_len, multiplier=6):
    """
    Create augmented versions using fast augmentation functions.
    Returns list of (waveform, label) tuples.
    """
    samples = []
    
    def safe_aug(func, w, *args, **kwargs):
        try:
            return func(w, *args, **kwargs)
        except Exception:
            return w.clone()
    
    # 1. Original with random crop
    crop1 = aug_random_crop(waveform_full, target_len)
    crop1 = normalize_waveform(crop1)
    samples.append((crop1, label))
    
    if multiplier >= 2:
        # 2. Random crop + reverb
        crop2 = aug_random_crop(waveform_full, target_len)
        crop2 = safe_aug(aug_reverb_fast, crop2, wet_level=random.uniform(0.2, 0.5))
        crop2 = safe_aug(aug_random_gain, crop2)
        crop2 = normalize_waveform(crop2)
        samples.append((crop2, label))
    
    if multiplier >= 3:
        # 3. Random crop + EQ + noise
        crop3 = aug_random_crop(waveform_full, target_len)
        crop3 = safe_aug(aug_eq_chain_fast, crop3)
        crop3 = safe_aug(aug_noise_fast, crop3, snr_db=random.uniform(12, 25))
        crop3 = normalize_waveform(crop3)
        samples.append((crop3, label))
    
    if multiplier >= 4:
        # 4. Random crop + codec degradation
        crop4 = aug_random_crop(waveform_full, target_len)
        crop4 = safe_aug(aug_codec_chain_fast, crop4)
        crop4 = safe_aug(aug_random_gain, crop4)
        crop4 = normalize_waveform(crop4)
        samples.append((crop4, label))
    
    if multiplier >= 5:
        # 5. Random crop + clipping + reverb
        crop5 = aug_random_crop(waveform_full, target_len)
        crop5 = safe_aug(aug_clipping, crop5)
        crop5 = safe_aug(aug_reverb_fast, crop5, wet_level=random.uniform(0.15, 0.4))
        crop5 = normalize_waveform(crop5)
        samples.append((crop5, label))
    
    if multiplier >= 6:
        # 6. Random crop + noise + time mask
        crop6 = aug_random_crop(waveform_full, target_len)
        crop6 = safe_aug(aug_noise_fast, crop6, snr_db=random.uniform(8, 18))
        crop6 = safe_aug(aug_time_mask, crop6)
        crop6 = safe_aug(aug_random_gain, crop6)
        crop6 = normalize_waveform(crop6)
        samples.append((crop6, label))
    
    if multiplier >= 7:
        # 7. Random crop + polarity + bandstop
        crop7 = aug_random_crop(waveform_full, target_len)
        if random.random() < 0.5:
            crop7 = aug_polarity_invert(crop7)
        crop7 = safe_aug(aug_bandstop_fast, crop7)
        crop7 = safe_aug(aug_random_gain, crop7)
        crop7 = normalize_waveform(crop7)
        samples.append((crop7, label))
    
    if multiplier >= 8:
        # 8. Random crop + full chain (codec + reverb + noise)
        crop8 = aug_random_crop(waveform_full, target_len)
        crop8 = safe_aug(aug_codec_chain_fast, crop8)
        crop8 = safe_aug(aug_reverb_fast, crop8, wet_level=random.uniform(0.2, 0.45))
        crop8 = safe_aug(aug_noise_fast, crop8, snr_db=random.uniform(15, 25))
        crop8 = normalize_waveform(crop8)
        samples.append((crop8, label))
    
    if multiplier >= 9:
        # 9. Different random crop + light augmentation
        crop9 = aug_random_crop(waveform_full, target_len)
        if random.random() < 0.5:
            crop9 = safe_aug(aug_lowpass, crop9, cutoff=random.uniform(5000, 7500))
        if random.random() < 0.4:
            crop9 = safe_aug(aug_white_noise, crop9, snr_db=random.uniform(20, 30))
        crop9 = normalize_waveform(crop9)
        samples.append((crop9, label))
    
    if multiplier >= 10:
        # 10. Another random crop + medium augmentation
        crop10 = aug_random_crop(waveform_full, target_len)
        crop10 = safe_aug(aug_reverb_fast, crop10, wet_level=random.uniform(0.3, 0.6))
        crop10 = safe_aug(aug_eq_chain_fast, crop10)
        crop10 = normalize_waveform(crop10)
        samples.append((crop10, label))
    
    return samples[:multiplier]


# =============================================================================
# WORKER FUNCTION FOR MULTIPROCESSING
# =============================================================================

def _worker_process_file(args):
    """
    Worker function: process one file, return augmented tensors.
    Must be top-level for Windows multiprocessing.
    """
    idx, file_path, label, multiplier, target_len = args
    
    # Per-worker random seed
    seed = 42 + idx * 7
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    
    try:
        waveform, sr = torchaudio.load(file_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
        waveform = waveform.squeeze()
        
        if waveform.shape[0] < SAMPLE_RATE:
            waveform = F.pad(waveform, (0, SAMPLE_RATE - waveform.shape[0]))
        
        samples = create_augmentations_fast(waveform, label, target_len, multiplier)
        
        waveforms = torch.stack([s[0] for s in samples], dim=0)
        labels = torch.tensor([s[1] for s in samples], dtype=torch.long)
        
        return (idx, waveforms, labels, file_path)
    
    except Exception as e:
        return None


def _flush_shard(shard_items, shard_path):
    """Save a shard (list of samples) to disk."""
    waveforms = torch.stack([x['waveform'] for x in shard_items], dim=0)
    labels = torch.tensor([x['label'] for x in shard_items], dtype=torch.long)
    metas = [x['meta'] for x in shard_items]
    torch.save({'waveforms': waveforms, 'labels': labels, 'metas': metas}, shard_path)


# =============================================================================
# FAST PARALLEL AUGMENTATION + SHARDED STORAGE
# =============================================================================

def generate_and_save_augmented_data_fast(entries, output_dir, multiplier=6):
    """
    Generate augmented data using multiprocessing and save as shards.
    Much faster than single-process + per-file saves.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"FAST PARALLEL AUGMENTATION")
    print(f"{'='*60}")
    print(f"Original samples: {len(entries)}")
    print(f"Target samples: {len(entries) * multiplier}")
    print(f"Workers: {NUM_WORKERS}")
    print(f"Shard size: {SHARD_SIZE}")
    print(f"Output: {output_dir}")
    
    # Prepare tasks
    tasks = [
        (i, fp, lab, multiplier, MAX_LEN)
        for i, (fp, lab) in enumerate(entries)
    ]
    
    metadata = []
    shard_items = []
    shard_idx = 0
    total_written = 0
    
    # Process in parallel
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = [executor.submit(_worker_process_file, t) for t in tasks]
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Augmenting"):
            result = future.result()
            if result is None:
                continue
            
            idx, waveforms, labels, orig_path = result
            
            # Add each augmented sample to shard buffer
            for j in range(waveforms.shape[0]):
                shard_items.append({
                    'waveform': waveforms[j],
                    'label': int(labels[j].item()),
                    'meta': {'original': orig_path, 'aug_idx': j}
                })
                
                # Flush shard when full
                if len(shard_items) >= SHARD_SIZE:
                    shard_path = os.path.join(output_dir, f"shard_{shard_idx:05d}.pt")
                    _flush_shard(shard_items, shard_path)
                    
                    for k in range(len(shard_items)):
                        metadata.append({'shard': shard_path, 'index': k})
                    
                    total_written += len(shard_items)
                    shard_items = []
                    shard_idx += 1
    
    # Flush remaining
    if shard_items:
        shard_path = os.path.join(output_dir, f"shard_{shard_idx:05d}.pt")
        _flush_shard(shard_items, shard_path)
        for k in range(len(shard_items)):
            metadata.append({'shard': shard_path, 'index': k})
        total_written += len(shard_items)
    
    # Save metadata
    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f)
    
    print(f"\nAugmentation complete!")
    print(f"Total samples: {len(metadata)}")
    print(f"Shards written: {shard_idx + 1}")
    print(f"Metadata: {metadata_path}")
    
    return metadata


def load_augmented_metadata(metadata_path):
    """Load metadata for pre-generated augmented data."""
    with open(metadata_path, 'r') as f:
        return json.load(f)


# =============================================================================
# SHARD-AWARE DATASET (fast loading with caching)
# =============================================================================

class PreAugmentedDataset(Dataset):
    """Dataset for shard-based pre-generated augmented data."""
    
    def __init__(self, metadata):
        self.metadata = metadata
        self._cache_path = None
        self._cache_data = None
    
    def __len__(self):
        return len(self.metadata)
    
    def _load_shard(self, shard_path):
        if self._cache_path != shard_path:
            self._cache_data = torch.load(shard_path, map_location='cpu')
            self._cache_path = shard_path
        return self._cache_data
    
    def __getitem__(self, idx):
        item = self.metadata[idx]
        try:
            shard = self._load_shard(item['shard'])
            i = item['index']
            waveform = shard['waveforms'][i]
            label = shard['labels'][i].item()
            
            if waveform.shape[0] > MAX_LEN:
                waveform = waveform[:MAX_LEN]
            elif waveform.shape[0] < MAX_LEN:
                waveform = F.pad(waveform, (0, MAX_LEN - waveform.shape[0]))
            
            return waveform, label
        except Exception as e:
            print(f"Error loading item {idx}: {e}")
            return None


class ASVDataset(Dataset):
    """Original dataset (for evaluation, no augmentation)."""
    
    def __init__(self, entries, max_len):
        self.entries = entries
        self.max_len = max_len

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        file_path, label = self.entries[idx]
        try:
            waveform, sr = torchaudio.load(file_path)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
            waveform = waveform.squeeze()
            if waveform.shape[0] < self.max_len:
                waveform = F.pad(waveform, (0, self.max_len - waveform.shape[0]))
            else:
                waveform = waveform[:self.max_len]
            return waveform, label
        except Exception:
            return None


# =============================================================================
# MODEL AND TRAINING UTILITIES
# =============================================================================

def randomize_fraction_of_weights(model, fraction=0.10):
    """
    Randomly reinitialize `fraction` of the model's weight tensors using Xavier uniform.
    Only targets 2-D+ parameter tensors (weight matrices, not biases/norms).
    """
    param_list = [
        (name, param)
        for name, param in model.named_parameters()
        if param.requires_grad and param.ndim >= 2
    ]
    n_to_randomize = max(1, int(len(param_list) * fraction))
    selected = random.sample(param_list, n_to_randomize)
    with torch.no_grad():
        for name, param in selected:
            nn.init.xavier_uniform_(param)
            print(f"  Randomized: {name} {tuple(param.shape)}")
    print(f"Randomized {n_to_randomize}/{len(param_list)} weight tensors ({fraction*100:.0f}%)")


class  AttentionPooling(nn.Module):
    """Single-head scaled dot-product attention pooling over the time dimension."""
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, hidden):  # hidden: (B, T, D)
        scores = self.attn(hidden)          # (B, T, 1)
        weights = torch.softmax(scores, dim=1)  # (B, T, 1)
        pooled = (weights * hidden).sum(dim=1)  # (B, D)
        return pooled


class DaShengClassifier(nn.Module):
    def __init__(self, base_model, feature_extractor, dasheng_dropout=True, dasheng_dropout_p=0.2):
        super().__init__()
        self.dasheng = base_model
        self.dasheng_dropout = dasheng_dropout
        self.dasheng_dropout_layer = nn.Dropout(dasheng_dropout_p)
        
        # Dynamically get hidden size using provided feature_extractor
        dummy_waveform = torch.randn(16000)
        inputs = feature_extractor(dummy_waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        input_values = inputs["input_values"].to(next(base_model.parameters()).device)
        with torch.no_grad():
            outputs = base_model(input_values=input_values)
        if hasattr(outputs, "hidden_states"):
            hidden_size = outputs.hidden_states.shape[-1]
        else:
            hidden_size = outputs.last_hidden_state.shape[-1]
        
        self.attention_pool = AttentionPooling(hidden_size)

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            spectral_norm(nn.Linear(hidden_size, 512), n_power_iterations=12),
            nn.GELU(),
            nn.Dropout(0.5),
            spectral_norm(nn.Linear(512, 256), n_power_iterations=10),
            nn.GELU(),
            nn.Dropout(0.4),
            spectral_norm(nn.Linear(256, 64), n_power_iterations=8),
            nn.GELU(),
            nn.Dropout(0.3),
            spectral_norm(nn.Linear(64, 2), n_power_iterations=6)
        )
    
    def forward(self, input_values):
        outputs = self.dasheng(input_values=input_values)
        if hasattr(outputs, "hidden_states"):
            hidden = outputs.hidden_states
        else:
            hidden = outputs.last_hidden_state
        
        pooled = self.attention_pool(hidden)  # (B, D)

        if self.dasheng_dropout:
            pooled = self.dasheng_dropout_layer(pooled)
        
        logits = self.classifier(pooled)
        return logits, pooled


def compute_direction_vector(embeddings, labels):
    spoof_mask = labels == 0
    bona_mask = labels == 1
    spoof_center = embeddings[spoof_mask].mean(dim=0)
    bona_center = embeddings[bona_mask].mean(dim=0)
    direction = bona_center - spoof_center
    return direction / torch.norm(direction)


def direction_alignment_score(dir_2019, dir_2021):
    cos_sim = F.cosine_similarity(dir_2019.unsqueeze(0), dir_2021.unsqueeze(0))
    return cos_sim.item()


def extract_embeddings(model, loader, feature_extractor):
    model.eval()
    all_embs = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            waveforms, labels = batch
            inputs = feature_extractor(waveforms, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            input_values = inputs.input_values.to(DEVICE)
            _, pooled = model(input_values=input_values)
            all_embs.append(pooled)
            all_labels.extend(labels)
    
    if not all_embs:
        return torch.tensor([]), torch.tensor([])
    return torch.cat(all_embs, dim=0), torch.tensor(all_labels).to(DEVICE)


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def parse_asvspoof2021(protocol_file, flac_dir):
    entries = []
    with open(protocol_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            file_id = parts[1]
            label_str = parts[9]
            label = 1 if label_str == 'bonafide' else 0
            file_path = os.path.join(flac_dir, file_id + '.flac')
            if os.path.exists(file_path):
                entries.append((file_path, label))
    return entries


def parse_asvspoof2019(protocol_file, flac_dir):
    entries = []
    with open(protocol_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            file_id = parts[1]
            label_str = parts[-1]
            file_path = os.path.join(flac_dir, file_id + ".flac")
            if not os.path.exists(file_path):
                continue
            label = 1 if label_str == "bonafide" else 0
            entries.append((file_path, label))
    return entries


def custom_collate(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    waveforms, labels = zip(*batch)
    waveforms = torch.stack(waveforms)
    if waveforms.ndim == 3 and waveforms.shape[1] == 1:
        waveforms = waveforms.squeeze(1)
    return waveforms, torch.tensor(labels)


def cap_sample(entries, cap):
    bona = [e for e in entries if e[1] == 1]
    spoof = [e for e in entries if e[1] == 0]
    return random.sample(bona, min(len(bona), cap)) + \
           random.sample(spoof, min(len(spoof), 6*cap))


def cap_sample_2(entries, cap):
    bona = [e for e in entries if e[1] == 1]
    spoof = [e for e in entries if e[1] == 0]
    return random.sample(bona, min(len(bona), cap)) + \
           random.sample(spoof, min(len(spoof), 6*cap))


def load_feature_extractor_safely(model_dir: str, fallback_model_name: str):
    """
    Try loading feature extractor from checkpoint folder.
    If missing, fall back to the base HF model.
    """
    try:
        return AutoFeatureExtractor.from_pretrained(model_dir, trust_remote_code=True)
    except Exception as e:
        print(f"[WARN] Could not load feature extractor from '{model_dir}'. Falling back to '{fallback_model_name}'.")
        return AutoFeatureExtractor.from_pretrained(fallback_model_name, trust_remote_code=True)


# =============================================================================
# MAIN
# =============================================================================

def main():
    # Fix random seeds after multiprocessing
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    
    print("="*60)
    print("LOADING DATASETS")
    print("="*60)
    
    entries_2019 = parse_asvspoof2019(PROTOCOL_2019, FLAC_2019)
    entries_2019 = cap_sample_2(entries_2019, SAMPLE_CAP_2019)
    random.shuffle(entries_2019)

    entries_2019_eval = parse_asvspoof2019(PROTOCOL_2019, FLAC_2019)
    entries_2019_eval = cap_sample(entries_2019_eval, SAMPLE_CAP_EVAL)
    random.shuffle(entries_2019_eval)
    
    entries_2021 = parse_asvspoof2021(PROTOCOL_2021, FLAC_2021)
    entries_2021 = cap_sample(entries_2021, SAMPLE_CAP)
    
    print(f"Training samples (original): {len(entries_2019)}")
    print(f"Eval 2019 samples: {len(entries_2019_eval)}")
    print(f"Eval 2021 samples: {len(entries_2021)}")
    
    # ==========================================================================
    # STEP 1: Generate or load pre-augmented data (FAST)
    # ==========================================================================
    
    metadata_path = os.path.join(AUGMENTED_TRAIN_DIR, "metadata.json")
    
    if REGENERATE_AUGMENTED_DATA or not os.path.exists(metadata_path):
        print("\n" + "="*60)
        print("GENERATING AUGMENTED DATA (FAST - PARALLEL + SHARDED)")
        print("="*60)
        
        if os.path.exists(AUGMENTED_TRAIN_DIR):
            import shutil
            shutil.rmtree(AUGMENTED_TRAIN_DIR)
        
        train_metadata = generate_and_save_augmented_data_fast(
            entries_2019, 
            AUGMENTED_TRAIN_DIR, 
            multiplier=AUGMENT_MULTIPLIER
        )
    else:
        print("\n" + "="*60)
        print("LOADING PRE-GENERATED AUGMENTED DATA")
        print("="*60)
        train_metadata = load_augmented_metadata(metadata_path)
        print(f"Loaded {len(train_metadata)} augmented samples")
    
    # ==========================================================================
    # STEP 2: Create data loaders
    # ==========================================================================
    
    print(f"\nTraining samples (after {AUGMENT_MULTIPLIER}x augmentation): {len(train_metadata)}")
    
    train_dataset = PreAugmentedDataset(train_metadata)
    eval_2019_dataset = ASVDataset(entries_2019_eval, MAX_LEN)
    eval_2021_dataset = ASVDataset(entries_2021, MAX_LEN)
    
    # Can use workers now since we're reading shards (not thousands of tiny files)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=custom_collate, num_workers=2, pin_memory=True
    )
    eval_2019_loader = DataLoader(
        eval_2019_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate
    )
    eval_2021_loader = DataLoader(
        eval_2021_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate
    )
    
    # ==========================================================================
    # STEP 3: Initialize model (with optional checkpoint loading)
    # ==========================================================================
    
    print("\n" + "="*60)
    print("INITIALIZING MODEL")
    print("="*60)
    print(f"DaSheng pretrained init: {DASHENG_USE_PRETRAINED}")
    
    # Determine starting epoch
    if CONTINUE_TRAINING:
        start_epoch = CONTINUE_FROM_EPOCH
        print(f"CONTINUING TRAINING FROM EPOCH {CONTINUE_FROM_EPOCH}")
        
        # Check if checkpoint exists
        if not os.path.exists(CONTINUE_MODEL_DIR):
            raise FileNotFoundError(f"Checkpoint model dir not found: {CONTINUE_MODEL_DIR}")
        if not os.path.exists(CONTINUE_CLASSIFIER_PATH):
            raise FileNotFoundError(f"Checkpoint classifier not found: {CONTINUE_CLASSIFIER_PATH}")
        
        # Load feature extractor (try checkpoint first, fallback to base)
        feature_extractor = load_feature_extractor_safely(CONTINUE_MODEL_DIR, MODEL_NAME)
        
        # Load backbone from checkpoint
        base_model = AutoModel.from_pretrained(CONTINUE_MODEL_DIR, trust_remote_code=True)
        print(f"Loaded backbone from: {CONTINUE_MODEL_DIR}")
        
        # Create model
        model = DaShengClassifier(
            base_model, 
            feature_extractor,
            dasheng_dropout=DASHENG_DROPOUT, 
            dasheng_dropout_p=DASHENG_DROPOUT_P
        ).to(DEVICE)
        
        # Load classifier weights
        model.classifier.load_state_dict(torch.load(CONTINUE_CLASSIFIER_PATH, map_location=DEVICE))
        print(f"Loaded classifier from: {CONTINUE_CLASSIFIER_PATH}")
        
    else:
        start_epoch = 0
        print("STARTING FRESH TRAINING")
        
        # Feature extractor still comes from the model repo. The backbone can be
        # either pretrained weights or a fresh random initialization.
        feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME, trust_remote_code=True)
        if DASHENG_USE_PRETRAINED:
            base_model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)
            print(f"Loaded pretrained DaSheng weights: {MODEL_NAME}")
            if DASHENG_RANDOMIZE_WEIGHTS:
                print(f"Randomizing {DASHENG_RANDOMIZE_FRACTION*100:.0f}% of pretrained weights...")
                randomize_fraction_of_weights(base_model, fraction=DASHENG_RANDOMIZE_FRACTION)
        else:
            config = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True)
            base_model = AutoModel.from_config(config, trust_remote_code=True)
            print(f"Initialized DaSheng with random weights from config: {MODEL_NAME}")
        
        model = DaShengClassifier(
            base_model, 
            feature_extractor,
            dasheng_dropout=DASHENG_DROPOUT, 
            dasheng_dropout_p=DASHENG_DROPOUT_P
        ).to(DEVICE)
    
    # Set up trainable params
    for param in model.dasheng.parameters():
        param.requires_grad = TRAIN_DASHENG
    
    if TRAIN_DASHENG:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        print("Training full model (DaSheng + Classifier)")
    else:
        optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-5)
        print("Freezing DaSheng, training only classifier")
    
    weights = torch.tensor([1.0, 8.0]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    
    alignment_scores = []
    train_losses = []
    train_accs = []
    
    # === SCALER FOR MIXED PRECISION TRAINING ===
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))
    
    # ==========================================================================
    # STEP 4: Training loop
    # ==========================================================================
    
    print("\n" + "="*60)
    print(f"TRAINING WITH {AUGMENT_MULTIPLIER}x AUGMENTED DATA")
    print(f"Starting from epoch {start_epoch + 1}, training until epoch {EPOCHS}")
    print("="*60)
    
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for batch in pbar:
            if batch is None:
                continue
            
            waveforms, labels = batch
            labels = labels.to(DEVICE)
            
            inputs = feature_extractor(waveforms, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            input_values = inputs["input_values"].to(DEVICE)
            
            optimizer.zero_grad(set_to_none=True)
            
            # --- CHANGED: torch.cuda.amp.autocast -> torch.amp.autocast ---
            with torch.amp.autocast(
                device_type="cuda" if DEVICE.type == "cuda" else "cpu",
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda"),
            ):
                logits, pooled = model(input_values=input_values)
                loss = criterion(logits, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{correct/max(total,1):.3f}'})
        
        avg_loss = total_loss / max(len(train_loader), 1)
        acc = correct / total if total > 0 else 0
        train_losses.append(avg_loss)
        train_accs.append(acc)
        
        # Evaluate direction alignment
        emb_2019, labels_2019 = extract_embeddings(model, eval_2019_loader, feature_extractor)
        emb_2021, labels_2021 = extract_embeddings(model, eval_2021_loader, feature_extractor)
        
        if len(emb_2019) > 0 and len(emb_2021) > 0:
            dir_2019 = compute_direction_vector(emb_2019, labels_2019)
            dir_2021 = compute_direction_vector(emb_2021, labels_2021)
            alignment_score = direction_alignment_score(dir_2019, dir_2021)
        else:
            alignment_score = 0.0
        alignment_scores.append(alignment_score)
        
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Acc={acc:.4f}, Alignment={alignment_score:.4f}")
        
        # Save checkpoint every epoch
        torch.save(model.classifier.state_dict(), f"classifier_epoch_{epoch+1}.pt")
        if TRAIN_DASHENG:
            model.dasheng.save_pretrained(f"dasheng_epoch_{epoch+1}")
            feature_extractor.save_pretrained(f"dasheng_epoch_{epoch+1}")
        print(f"  Checkpoint saved!")
    
    # ==========================================================================
    # STEP 5: Final Visualization
    # ==========================================================================
    
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    actual_epochs_trained = len(train_losses)
    epoch_range = range(start_epoch + 1, start_epoch + actual_epochs_trained + 1)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].plot(epoch_range, train_losses, 'b-o', markersize=3)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss'); axes[0].grid(True)
    
    axes[1].plot(epoch_range, train_accs, 'g-o', markersize=3)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training Accuracy'); axes[1].grid(True)
    
    axes[2].plot(epoch_range, alignment_scores, 'r-o', markersize=3)
    axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('Alignment')
    axes[2].set_title('Direction Alignment'); axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=200)
    plt.show()
    
    # t-SNE
    if len(emb_2019) > 0 and len(emb_2021) > 0:
        emb_all = torch.cat([emb_2019, emb_2021], dim=0).cpu().numpy()
        labels_all = torch.cat([labels_2019, labels_2021], dim=0).cpu().numpy()
        domain_all = np.array([0]*len(labels_2019) + [1]*len(labels_2021))
        
        scaler = RobustScaler()
        emb_scaled = scaler.fit_transform(emb_all)
        
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        emb_tsne = tsne.fit_transform(emb_scaled)
        
        group = labels_all + 2*domain_all
        colors = ['red', 'blue', 'orange', 'green']
        labels_text = ['Spoof 2019', 'Bonafide 2019', 'Spoof 2021', 'Bonafide 2021']
        
        plt.figure(figsize=(10, 8))
        for i in range(4):
            mask = group == i
            plt.scatter(emb_tsne[mask, 0], emb_tsne[mask, 1],
                       alpha=0.6, label=labels_text[i], color=colors[i], s=30)
        plt.legend()
        plt.title(f"t-SNE ({AUGMENT_MULTIPLIER}x Augmented)")
        plt.savefig("tsne_augmented.png", dpi=200)
        plt.show()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"Final Alignment: {alignment_scores[-1]:.4f}")
    print(f"Best Alignment: {max(alignment_scores):.4f}")
    print(f"Augmented data at: {AUGMENTED_DATA_DIR}")


if __name__ == "__main__":
    # Required for Windows multiprocessing
    multiprocessing.freeze_support()
    main()