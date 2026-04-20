import os
os.environ["SPEECHBRAIN_LOCAL_DOWNLOAD_STRATEGY"] = "copy"
import shutil
import numpy as np
import random
from pathlib import Path
import contextlib
import io
import threading
import hashlib

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchaudio
from transformers import AutoModel, AutoFeatureExtractor
from sklearn.metrics import accuracy_score, roc_curve

# --- NEW: optional loaders + ffmpeg repair ---
import subprocess

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    import librosa
except ImportError:
    librosa = None

# If a file is still unrecoverable after all attempts, return zeros (so it isn't dropped).
RETURN_ZEROS_ON_FAIL = True
# Limit noisy prints
_MAX_FAIL_PRINTS = 20
_fail_print_count = 0

def _to_mono_1d(waveform: torch.Tensor) -> torch.Tensor:
    # Accept [T], [C,T], [T,C]
    if waveform.ndim == 1:
        return waveform
    if waveform.ndim == 2:
        # If shape looks like [T, C], transpose
        if waveform.shape[0] > waveform.shape[1] and waveform.shape[1] <= 8:
            waveform = waveform.transpose(0, 1)
        return waveform.mean(dim=0)
    # Unexpected shape: flatten conservatively
    return waveform.reshape(-1)

def _try_torchaudio(path: str):
    with contextlib.redirect_stderr(io.StringIO()):
        w, sr = torchaudio.load(path)  # w: [C, T]
    w = w.to(torch.float32)
    return w, sr

def _try_soundfile(path: str):
    if sf is None:
        raise RuntimeError("soundfile not installed")
    data, sr = sf.read(path, always_2d=True)  # [T, C]
    w = torch.from_numpy(data).to(torch.float32).transpose(0, 1)  # [C, T]
    return w, sr

def _try_librosa(path: str):
    if librosa is None:
        raise RuntimeError("librosa not installed")
    # mono=False returns shape (n,) or (channels, n)
    y, sr = librosa.load(path, sr=None, mono=False)
    w = torch.from_numpy(np.asarray(y)).to(torch.float32)
    if w.ndim == 1:
        w = w.unsqueeze(0)  # [1, T]
    # librosa gives [C, T]
    return w, sr

def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None

def _ffmpeg_reencode_inplace(path: str) -> bool:
    """
    Re-encode to FLAC in-place (writes to temp then replaces original).
    This does NOT create a new dataset copy; it overwrites the bad file.
    """
    if not _ffmpeg_available():
        return False
    tmp = path + ".ffmpegtmp"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", path,
        "-c:a", "flac",
        tmp,
    ]
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp, path)
        return True
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        return False

# === CONFIG ===
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dasheng_model_name = "mispeech/dasheng-0.6"
sampling_rate = 16000
BATCH_SIZE = 32
EPOCHS = 25
SEED = 42

# --- Resume training from best checkpoint ---
RESUME_FROM_BEST = False
BEST_WEIGHTS_PATH = "best_dasheng_only_classifier.pt"
BEST_CHECKPOINT_PATH = "best_dasheng_only_classifier_ckpt.pt"

# --- Subsampling ---
TRAIN_AUDIO_LIMIT = 100_500
TEST_AUDIO_LIMIT = 10_000
SUBSAMPLE_SHUFFLE = True

# --- ASVspoof 2019 paths ---
PROTOCOL_TRAIN = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.train.trn.txt"
FLAC_TRAIN = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_train\flac"
PROTOCOL_DEV = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.dev.trl.txt"
FLAC_DEV = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_dev\flac"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def parse_protocol(protocol_path, flac_dir):
    """Parse ASVspoof 2019 protocol file."""
    entries = []
    if not os.path.exists(protocol_path):
        print(f"Protocol file not found: {protocol_path}")
        return entries
    with open(protocol_path, 'r') as f:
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


def load_audio(file_path, target_sr=16000, target_len=16000):
    """Load and preprocess audio. Never returns None unless RETURN_ZEROS_ON_FAIL is False."""
    global _fail_print_count

    # 0) cache
    cached = _cache_load(file_path, target_sr, target_len)
    if cached is not None:
        return cached

    def _postprocess(waveform_ct: torch.Tensor, sr: int) -> torch.Tensor:
        # waveform_ct: [C,T] or [T] etc
        waveform = _to_mono_1d(waveform_ct)
        if sr != target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, target_sr)
        if waveform.numel() < target_len:
            pad = target_len - waveform.numel()
            waveform = torch.nn.functional.pad(waveform, (0, pad))
        else:
            waveform = waveform[:target_len]
        return waveform

    # 1) torchaudio
    try:
        w, sr = _try_torchaudio(file_path)
        out = _postprocess(w, sr)
        _cache_save(file_path, target_sr, target_len, out)
        return out
    except Exception as e_torch:
        pass

    # 2) soundfile
    try:
        w, sr = _try_soundfile(file_path)
        out = _postprocess(w, sr)
        _cache_save(file_path, target_sr, target_len, out)
        return out
    except Exception as e_sf:
        pass

    # 3) librosa
    try:
        w, sr = _try_librosa(file_path)
        out = _postprocess(w, sr)
        _cache_save(file_path, target_sr, target_len, out)
        return out
    except Exception as e_lb:
        pass

    # 4) ffmpeg repair then retry torchaudio
    repaired = _ffmpeg_reencode_inplace(file_path)
    if repaired:
        try:
            w, sr = _try_torchaudio(file_path)
            out = _postprocess(w, sr)
            _cache_save(file_path, target_sr, target_len, out)
            return out
        except Exception:
            pass

    # 5) Unrecoverable
    if _fail_print_count < _MAX_FAIL_PRINTS:
        _fail_print_count += 1
        print(
            f"[load_audio] Unrecoverable audio: {file_path}\n"
            f"  torchaudio error: {repr(e_torch)}\n"
            f"  soundfile error: {repr(e_sf)}\n"
            f"  librosa error: {repr(e_lb)}\n"
            f"  ffmpeg attempted: {repaired} (available={_ffmpeg_available()})"
        )

    if RETURN_ZEROS_ON_FAIL:
        print("FAILLLLLL")
        return torch.zeros(target_len, dtype=torch.float32)

    return None


# --- Audio disk cache (speeds up repeated epochs) ---
ENABLE_AUDIO_DISK_CACHE = True
AUDIO_CACHE_DIR = r"D:\Samsung Research paper HELL YEAH\code\_audio_cache_16k_16000"
AUDIO_CACHE_SAVE_DTYPE = torch.float32

def _cache_key(file_path: str, target_sr: int, target_len: int) -> str:
    try:
        st = os.stat(file_path)
        sig = f"{file_path}|{st.st_mtime_ns}|{st.st_size}|{target_sr}|{target_len}"
    except Exception:
        sig = f"{file_path}|NA|NA|{target_sr}|{target_len}"
    return hashlib.md5(sig.encode("utf-8")).hexdigest()

def _cache_path_for(file_path: str, target_sr: int, target_len: int) -> str:
    key = _cache_key(file_path, target_sr, target_len)
    return os.path.join(AUDIO_CACHE_DIR, f"{key}.pt")

def _cache_load(file_path: str, target_sr: int, target_len: int):
    if not ENABLE_AUDIO_DISK_CACHE:
        return None
    try:
        os.makedirs(AUDIO_CACHE_DIR, exist_ok=True)
        cpath = _cache_path_for(file_path, target_sr, target_len)
        if os.path.exists(cpath):
            t = torch.load(cpath, map_location="cpu")
            if isinstance(t, torch.Tensor) and t.numel() == target_len:
                return t.to(torch.float32)
    except Exception:
        pass
    return None

def _cache_save(file_path: str, target_sr: int, target_len: int, waveform_1d: torch.Tensor):
    if not ENABLE_AUDIO_DISK_CACHE:
        return
    try:
        os.makedirs(AUDIO_CACHE_DIR, exist_ok=True)
        cpath = _cache_path_for(file_path, target_sr, target_len)
        if os.path.exists(cpath):
            return
        tmp = cpath + f".tmp.{os.getpid()}"
        torch.save(waveform_1d.detach().cpu().to(AUDIO_CACHE_SAVE_DTYPE), tmp)
        os.replace(tmp, cpath)
    except Exception:
        try:
            if "tmp" in locals() and os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass


class AudioDataset(Dataset):
    _load_count = 0
    _lock = threading.Lock()

    def __init__(self, entries, target_sr=16000, target_len=16000):
        self.entries = entries
        self.target_sr = target_sr
        self.target_len = target_len

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        file_path, label = self.entries[idx]
        waveform = load_audio(file_path, self.target_sr, self.target_len)
        with AudioDataset._lock:
            AudioDataset._load_count += 1
            if AudioDataset._load_count % 100 == 0:
                print(f"Loaded {AudioDataset._load_count} audio files...")
        return waveform, label, file_path


def audio_collate_fn(batch):
    """Drop samples where waveform is None (decode failed)."""
    valid = [(w, l, p) for (w, l, p) in batch if w is not None]
    if len(valid) == 0:
        return torch.empty(0), torch.empty(0, dtype=torch.long), []
    waveforms = torch.stack([w for (w, _, _) in valid], dim=0)
    labels = torch.tensor([l for (_, l, _) in valid], dtype=torch.long)
    paths = [p for (_, _, p) in valid]
    return waveforms, labels, paths


def compute_eer(labels, scores):
    """Compute Equal Error Rate."""
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
    return eer * 100, thresholds[eer_idx]


class DashengOnlyClassifier(nn.Module):
    """Simple baseline: Dasheng embeddings + MLP classifier (no speaker encoder)."""
    def __init__(self, dasheng_model, dasheng_extractor, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.dasheng = dasheng_model
        self.extractor = dasheng_extractor
        
        # Infer Dasheng embedding dimension
        with torch.no_grad():
            dummy_wave = torch.zeros(1, 16000).to(next(dasheng_model.parameters()).device)
            feats = self.extractor(dummy_wave.cpu().numpy(), sampling_rate=16000, return_tensors="pt")
            for k in feats:
                feats[k] = feats[k].to(dummy_wave.device)
            out = self.dasheng(**feats)
            if hasattr(out, "last_hidden_state"):
                emb_dim_dasheng = out.last_hidden_state.shape[-1]
            elif hasattr(out, "hidden_states"):
                emb_dim_dasheng = out.hidden_states.shape[-1]
            else:
                raise RuntimeError("Cannot infer Dasheng embedding dimension.")
        
        self.emb_dim_dasheng = emb_dim_dasheng
        print(f"Dasheng embedding dimension: {emb_dim_dasheng}")
        
        # Simple MLP classifier
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim_dasheng, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, waveforms):
        device = waveforms.device
        
        # Extract Dasheng embeddings
        feats = self.extractor(waveforms.cpu().numpy(), sampling_rate=16000, return_tensors="pt")
        for k in feats:
            feats[k] = feats[k].to(device)
        out = self.dasheng(**feats)
        
        if hasattr(out, "last_hidden_state"):
            dasheng_emb = out.last_hidden_state.mean(dim=1)
        elif hasattr(out, "hidden_states"):
            dasheng_emb = out.hidden_states.mean(dim=1)
        else:
            raise RuntimeError("Dasheng output missing hidden states")
        dasheng_emb = nn.functional.normalize(dasheng_emb, dim=1)
        # Classify
        logits = self.classifier(dasheng_emb).squeeze(-1)
        return logits


# --- Main training loop ---
if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    print("=" * 60)
    print("CONTROL TEST: Dasheng Only (No Speaker Embeddings)")
    print("=" * 60)

    # --- Parse datasets ---
    print("\nParsing protocols...")
    train_entries = parse_protocol(PROTOCOL_TRAIN, FLAC_TRAIN)
    dev_entries = parse_protocol(PROTOCOL_DEV, FLAC_DEV)

    rng = random.Random(SEED)
    if SUBSAMPLE_SHUFFLE:
        rng.shuffle(train_entries)
        rng.shuffle(dev_entries)
    train_entries = train_entries[: min(TRAIN_AUDIO_LIMIT, len(train_entries))]
    test_entries = dev_entries[: min(TEST_AUDIO_LIMIT, len(dev_entries))]
    print(f"Train (subsampled): {len(train_entries)}, Test (subsampled): {len(test_entries)}")

    # --- Create audio dataloaders ---
    train_audio_ds = AudioDataset(train_entries, sampling_rate, sampling_rate)
    test_audio_ds = AudioDataset(test_entries, sampling_rate, sampling_rate)
    train_audio_loader = DataLoader(
        train_audio_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=audio_collate_fn, drop_last=True, num_workers=0
    )
    test_audio_loader = DataLoader(
        test_audio_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=audio_collate_fn
    )

    # --- Load Dasheng model ---
    print("\nLoading Dasheng model...")
    dasheng_extractor = AutoFeatureExtractor.from_pretrained(dasheng_model_name, trust_remote_code=True)
    dasheng_model = AutoModel.from_pretrained(dasheng_model_name, outputdim=None, trust_remote_code=True)
    dasheng_model = dasheng_model.to(DEVICE)

    # --- Build model (Dasheng only) ---
    model = DashengOnlyClassifier(
        dasheng_model, dasheng_extractor, hidden_dim=128, dropout=0.3
    ).to(DEVICE)

    # --- Unfreeze Dasheng for training ---
    for p in model.dasheng.parameters():
        p.requires_grad = True

    # --- Optimizer ---
    optimizer = optim.AdamW([
        {"params": model.dasheng.parameters(), "lr": 1e-5},
        {"params": model.classifier.parameters(), "lr": 2e-4},
    ])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.BCEWithLogitsLoss()

    # --- Optionally resume from best ---
    start_epoch = 1
    best_test_eer = 100.0
    best_epoch = 0

    if RESUME_FROM_BEST:
        if os.path.exists(BEST_CHECKPOINT_PATH):
            ckpt = torch.load(BEST_CHECKPOINT_PATH, map_location=DEVICE)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            best_test_eer = float(ckpt.get("best_test_eer", 100.0))
            best_epoch = int(ckpt.get("best_epoch", 0))
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            print(f"[resume] Loaded checkpoint: {BEST_CHECKPOINT_PATH} (next epoch={start_epoch})")
        elif os.path.exists(BEST_WEIGHTS_PATH):
            model.load_state_dict(torch.load(BEST_WEIGHTS_PATH, map_location=DEVICE))
            print(f"[resume] Loaded weights only: {BEST_WEIGHTS_PATH} (optimizer/scheduler reset)")
        else:
            print("[resume] No saved best model/checkpoint found; starting from scratch.")

    # --- Training loop ---
    print("\n=== Training (Dasheng Only - Control Test) ===\n")

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        for waveforms, labels, _ in train_audio_loader:
            if (isinstance(waveforms, torch.Tensor) and waveforms.numel() == 0) or waveforms.size(0) == 1:
                continue
            waveforms = waveforms.to(DEVICE)
            labels = labels.to(DEVICE).float()
            
            optimizer.zero_grad()
            logits = model(waveforms)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * waveforms.size(0)
            preds = (torch.sigmoid(logits) > 0.5).long()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(train_audio_loader.dataset)
        acc = accuracy_score(all_labels, all_preds)

        # --- Evaluate ---
        model.eval()
        total_loss = 0
        all_scores = []
        all_labels = []
        
        with torch.no_grad():
            for waveforms, labels, _ in test_audio_loader:
                if (isinstance(waveforms, torch.Tensor) and waveforms.numel() == 0) or waveforms.size(0) == 1:
                    continue
                waveforms = waveforms.to(DEVICE)
                labels = labels.to(DEVICE).float()
                logits = model(waveforms)
                loss = criterion(logits, labels)
                total_loss += loss.item() * waveforms.size(0)
                scores = torch.sigmoid(logits).cpu().numpy()
                all_scores.extend(scores)
                all_labels.extend(labels.cpu().numpy())
        
        avg_test_loss = total_loss / len(test_audio_loader.dataset)
        all_scores = np.array(all_scores)
        all_labels = np.array(all_labels)
        preds = (all_scores > 0.5).astype(int)
        test_acc = accuracy_score(all_labels, preds)
        test_eer, test_thresh = compute_eer(all_labels, all_scores)

        print(f"Epoch {epoch:02d} | Train Loss: {avg_loss:.4f}, Acc: {acc:.4f} | "
              f"Test Loss: {avg_test_loss:.4f}, Acc: {test_acc:.4f}, EER: {test_eer:.2f}%")

        if test_eer < best_test_eer:
            best_test_eer = test_eer
            best_epoch = epoch

            # Save weights
            torch.save(model.state_dict(), BEST_WEIGHTS_PATH)

            # Save full checkpoint
            torch.save(
                {
                    "epoch": epoch,
                    "best_epoch": best_epoch,
                    "best_test_eer": float(best_test_eer),
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "config": {
                        "dasheng_model_name": dasheng_model_name,
                        "BATCH_SIZE": BATCH_SIZE,
                        "TRAIN_AUDIO_LIMIT": TRAIN_AUDIO_LIMIT,
                        "TEST_AUDIO_LIMIT": TEST_AUDIO_LIMIT,
                        "SEED": SEED,
                    },
                },
                BEST_CHECKPOINT_PATH,
            )

        scheduler.step()

    print(f"\nBest Test EER: {best_test_eer:.2f}% at epoch {best_epoch}")

    # --- Final evaluation on test set ---
    print("\n=== Final Evaluation on Test Set ===")
    if os.path.exists(BEST_CHECKPOINT_PATH):
        ckpt = torch.load(BEST_CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(torch.load(BEST_WEIGHTS_PATH, map_location=DEVICE))

    model.eval()

    total_loss = 0
    all_scores = []
    all_labels = []
    
    with torch.no_grad():
        for waveforms, labels, _ in test_audio_loader:
            if (isinstance(waveforms, torch.Tensor) and waveforms.numel() == 0) or waveforms.size(0) == 1:
                continue
            waveforms = waveforms.to(DEVICE)
            labels = labels.to(DEVICE).float()
            logits = model(waveforms)
            loss = criterion(logits, labels)
            total_loss += loss.item() * waveforms.size(0)
            scores = torch.sigmoid(logits).cpu().numpy()
            all_scores.extend(scores)
            all_labels.extend(labels.cpu().numpy())
    
    avg_test_loss = total_loss / len(test_audio_loader.dataset)
    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)
    preds = (all_scores > 0.5).astype(int)
    test_acc = accuracy_score(all_labels, preds)
    test_eer, test_thresh = compute_eer(all_labels, all_scores)

    print(f"\nTest Accuracy: {test_acc:.4f}")
    print(f"Test EER: {test_eer:.2f}%")
    print(f"Test Threshold: {test_thresh:.4f}")

    # --- Save results ---
    results = {
        "model_type": "dasheng_only_control",
        "best_test_eer": best_test_eer,
        "best_epoch": best_epoch,
        "test_acc": test_acc,
        "test_eer": test_eer,
        "test_threshold": test_thresh,
        "train_audio_limit": TRAIN_AUDIO_LIMIT,
        "test_audio_limit": TEST_AUDIO_LIMIT,
    }

    with open("dasheng_only_classifier_results.txt", "w") as f:
        for k, v in results.items():
            f.write(f"{k}: {v}\n")

    print("\n" + "=" * 60)
    print("CONTROL TEST COMPLETE")
    print("=" * 60)
    print("\nResults saved to dasheng_only_classifier_results.txt")
    print(f"Model saved to {BEST_WEIGHTS_PATH}")