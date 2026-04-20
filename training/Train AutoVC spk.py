import os
import sys
import shutil
import random
import hashlib
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_curve, accuracy_score

# ----------------------------
# CONFIG
# ----------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Path to the AutoVC BL checkpoint (speaker encoder)
DVECTOR_CKPT_PATH = r"D:\Samsung Research paper HELL YEAH\code\Eval on 2019 eval\AutoVC\3000000-BL.ckpt"
AUTOVC_DIR = r"D:\Samsung Research paper HELL YEAH\code\Eval on 2019 eval\AutoVC"

# ASVspoof 2019 (PA) train/dev
PROTOCOL_TRAIN = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.train.trn.txt"
FLAC_TRAIN = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_train\flac"
PROTOCOL_DEV = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.dev.trl.txt"
FLAC_DEV = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_dev\flac"

SAMPLING_RATE = 16000
TARGET_LEN = 16000  # 1 second (pad/crop)
BATCH_SIZE = 32
EPOCHS = 20
LR = 2e-4
WEIGHT_DECAY = 1e-4

# Limits (optional)
TRAIN_LIMIT = 50_000  # set None for full
DEV_LIMIT = 5_000
SHUFFLE_BEFORE_SUBSAMPLE = True

# Checkpointing
CHECKPOINT_DIR = r"D:\Samsung Research paper HELL YEAH\code\checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
BEST_WEIGHTS_PATH = os.path.join(CHECKPOINT_DIR, "best_autovc_dvector_bl_classifier.pt")

# ----------------------------
# Utilities
# ----------------------------
def safe_torch_save(obj, path: str):
    """Atomic torch.save to reduce Windows corruption/locking issues."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + f".tmp.{os.getpid()}"
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
        return
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
    # fallback legacy
    torch.save(obj, tmp, _use_new_zipfile_serialization=False)
    os.replace(tmp, path)

def compute_eer(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2
    return float(eer * 100.0), float(thresholds[idx])

def parse_protocol(protocol_path, flac_dir):
    entries = []
    if not os.path.exists(protocol_path):
        raise FileNotFoundError(protocol_path)
    with open(protocol_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            file_id = parts[1]
            label_str = parts[-1]
            wav_path = os.path.join(flac_dir, file_id + ".flac")
            if not os.path.exists(wav_path):
                continue
            label = 1 if label_str == "bonafide" else 0
            entries.append((wav_path, label))
    return entries

def load_audio_1d(path: str, target_sr=16000, target_len=16000):
    try:
        w, sr = torchaudio.load(path)  # [C,T]
        w = w.to(torch.float32)
        if w.ndim == 2:
            w = w.mean(dim=0)  # mono [T]
        if sr != target_sr:
            w = torchaudio.functional.resample(w, sr, target_sr)
        if w.numel() < target_len:
            w = torch.nn.functional.pad(w, (0, target_len - w.numel()))
        else:
            w = w[:target_len]
        return w
    except Exception:
        return None

class AudioDataset(Dataset):
    def __init__(self, entries, target_sr=16000, target_len=16000):
        self.entries = entries
        self.target_sr = target_sr
        self.target_len = target_len

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        path, label = self.entries[idx]
        w = load_audio_1d(path, self.target_sr, self.target_len)
        return w, label

def collate_drop_failed(batch):
    valid = [(w, y) for (w, y) in batch if w is not None]
    if not valid:
        return torch.empty(0), torch.empty(0)
    waveforms = torch.stack([w for (w, _) in valid], dim=0)  # [B,T]
    labels = torch.tensor([y for (_, y) in valid], dtype=torch.float32)  # [B]
    return waveforms, labels

def _strip_prefix(state_dict, prefixes=("module.", "model.", "dvector.", "net.")):
    out = {}
    for k, v in state_dict.items():
        nk = k
        for p in prefixes:
            if nk.startswith(p):
                nk = nk[len(p):]
        out[nk] = v
    return out

def load_dvector_from_ckpt(ckpt_path: str, device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(ckpt_path)

    ckpt = torch.load(ckpt_path, map_location="cpu")

    # common layouts: Lightning: {"state_dict": ...}, others: {"model_state_dict": ...}, or raw sd
    if isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        sd = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt and isinstance(ckpt["model_state_dict"], dict):
        sd = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        sd = ckpt
    else:
        raise RuntimeError(f"Unrecognized checkpoint format keys={list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt)}")

    sd = _strip_prefix(sd)

    # Import D_VECTOR from your AutoVC folder
    if AUTOVC_DIR not in sys.path:
        sys.path.insert(0, AUTOVC_DIR)
    from model_bl import D_VECTOR  # from: ...\AutoVC\model_bl.py

    dvec = D_VECTOR(num_layers=3, dim_input=40, dim_cell=256, dim_emb=64)
    missing, unexpected = dvec.load_state_dict(sd, strict=False)

    print(f"[ckpt] loaded {ckpt_path}")
    if missing:
        print(f"[ckpt] missing keys (showing up to 20): {missing[:20]}")
    if unexpected:
        print(f"[ckpt] unexpected keys (showing up to 20): {unexpected[:20]}")

    dvec.to(device)
    dvec.eval()
    for p in dvec.parameters():
        p.requires_grad = False
    return dvec

# ----------------------------
# Model: Frozen D_VECTOR + classifier head
# ----------------------------
class FrozenDVectorClassifier(nn.Module):
    def __init__(self, dvector: nn.Module, sample_rate=16000, n_mfcc=40, hidden=128, dropout=0.3):
        super().__init__()
        self.dvector = dvector

        # MFCC -> shape: [B, n_mfcc, frames]
        self.mfcc = torchaudio.transforms.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            melkwargs={
                "n_fft": 400,
                "hop_length": 160,
                "n_mels": 40,
                "center": True,
                "power": 2.0,
            },
        )

        emb_dim = 64  # D_VECTOR dim_emb in model_bl.py
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, waveforms_1d: torch.Tensor):
        """
        waveforms_1d: [B, T] float32
        returns logits: [B]
        """
        # keep transforms on same device
        if next(self.mfcc.parameters(), None) is not None:
            self.mfcc = self.mfcc.to(waveforms_1d.device)

        feats = self.mfcc(waveforms_1d)          # [B, 40, frames]
        feats = feats.transpose(1, 2).contiguous()  # [B, frames, 40]

        with torch.no_grad():
            emb = self.dvector(feats)  # [B, 64], normalized

        logits = self.classifier(emb).squeeze(-1)
        return logits

# ----------------------------
# Train / Eval
# ----------------------------
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_labels, all_scores = [], []
    for waveforms, labels in loader:
        if isinstance(waveforms, torch.Tensor) and waveforms.numel() == 0:
            continue
        waveforms = waveforms.to(device)
        labels = labels.to(device)
        logits = model(waveforms)
        scores = torch.sigmoid(logits)
        all_labels.extend(labels.detach().cpu().numpy().tolist())
        all_scores.extend(scores.detach().cpu().numpy().tolist())

    all_labels = np.asarray(all_labels, dtype=np.int64)
    all_scores = np.asarray(all_scores, dtype=np.float32)
    if len(all_labels) == 0:
        return {"acc": 0.0, "eer": 100.0, "thr": 0.5}

    preds = (all_scores > 0.5).astype(np.int64)
    acc = float(accuracy_score(all_labels, preds) * 100.0)
    eer, thr = compute_eer(all_labels, all_scores)
    return {"acc": acc, "eer": eer, "thr": thr}

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total = 0.0
    n = 0
    for waveforms, labels in loader:
        if isinstance(waveforms, torch.Tensor) and waveforms.numel() == 0:
            continue
        waveforms = waveforms.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(waveforms)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        bs = waveforms.size(0)
        total += float(loss.item()) * bs
        n += bs
    return total / max(n, 1)

if __name__ == "__main__":
    print(f"DEVICE: {DEVICE}")

    train_entries = parse_protocol(PROTOCOL_TRAIN, FLAC_TRAIN)
    dev_entries = parse_protocol(PROTOCOL_DEV, FLAC_DEV)

    if SHUFFLE_BEFORE_SUBSAMPLE:
        rng = random.Random(SEED)
        rng.shuffle(train_entries)
        rng.shuffle(dev_entries)

    if TRAIN_LIMIT is not None:
        train_entries = train_entries[: min(TRAIN_LIMIT, len(train_entries))]
    if DEV_LIMIT is not None:
        dev_entries = dev_entries[: min(DEV_LIMIT, len(dev_entries))]

    print(f"Train samples: {len(train_entries)}")
    print(f"Dev samples:   {len(dev_entries)}")

    train_ds = AudioDataset(train_entries, SAMPLING_RATE, TARGET_LEN)
    dev_ds = AudioDataset(dev_entries, SAMPLING_RATE, TARGET_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=collate_drop_failed)
    dev_loader = DataLoader(dev_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_drop_failed)

    dvector = load_dvector_from_ckpt(DVECTOR_CKPT_PATH, DEVICE)
    model = FrozenDVectorClassifier(dvector, sample_rate=SAMPLING_RATE, n_mfcc=40, hidden=128, dropout=0.3).to(DEVICE)

    # Only classifier params train
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in params):,}")

    optimizer = optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()

    best_eer = 100.0
    for epoch in range(1, EPOCHS + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        dev_metrics = evaluate(model, dev_loader, DEVICE)

        print(
            f"Epoch {epoch:02d} | train_loss={tr_loss:.4f} | "
            f"dev_acc={dev_metrics['acc']:.2f}% dev_eer={dev_metrics['eer']:.2f}% thr={dev_metrics['thr']:.4f}"
        )

        if dev_metrics["eer"] < best_eer:
            best_eer = dev_metrics["eer"]
            safe_torch_save(model.state_dict(), BEST_WEIGHTS_PATH)
            print(f"  saved best -> {BEST_WEIGHTS_PATH} (best_eer={best_eer:.2f}%)")