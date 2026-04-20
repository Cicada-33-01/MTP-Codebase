import os
os.environ["SPEECHBRAIN_LOCAL_DOWNLOAD_STRATEGY"] = "copy"
import shutil
import numpy as np
import random
from pathlib import Path
import contextlib
import io

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchaudio
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt

import speechbrain
import speechbrain.utils.fetching as sb_fetching

# --- Monkey-patch SpeechBrain to force copy instead of symlink ---
def copy_instead_of_symlink(src, dst, strategy):
    dst = Path(dst)
    src = Path(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    shutil.copy2(src, dst)
    return dst

sb_fetching.link_with_strategy = copy_instead_of_symlink

# --- Set local SpeechBrain model directory ---
local_sb_model_dir = r"D:\Samsung Research paper HELL YEAH\code\pretrained_models\spkrec-ecapa-voxceleb"
if not os.path.exists(local_sb_model_dir):
    raise FileNotFoundError(f"Local SpeechBrain ECAPA-TDNN model directory not found: {local_sb_model_dir}")

custom_py_path = os.path.join(local_sb_model_dir, "custom.py")
if not os.path.exists(custom_py_path):
    with open(custom_py_path, "w", encoding="utf-8") as f:
        f.write("# Auto-created for SpeechBrain on Windows.\n")

from speechbrain.inference.speaker import EncoderClassifier

# === CONFIG ===
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sampling_rate = 16000
SEED = 42

# Training hyperparameters
NUM_EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
HIDDEN_DIM = 128
DROPOUT = 0.3

# --- NEW: limit how many TRAIN samples you train on ---
TRAIN_LIMIT = 10_000
TRAIN_LIMIT_SHUFFLE = True  # deterministic via SEED

# --- NEW: limit how many dev samples you evaluate on ---
DEV_EVAL_LIMIT = 2_000
DEV_EVAL_SHUFFLE = True  # deterministic via SEED

# --- ASVspoof 2019 paths ---
PROTOCOL_2019_TRAIN = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.train.trn.txt"
FLAC_2019_TRAIN = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_train\flac"
PROTOCOL_2019_DEV = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.dev.trl.txt"
FLAC_2019_DEV = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_dev\flac"

# Model save path
MODEL_SAVE_PATH = "best_ecapa_only_classifier.pt"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def parse_protocol_2019(protocol_path, flac_dir):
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
    """Load and preprocess audio. Return None if loading fails."""
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            waveform, sr = torchaudio.load(file_path)
        waveform = waveform.mean(dim=0)
        if sr != target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, target_sr)
        if waveform.size(0) < target_len:
            pad = target_len - waveform.size(0)
            waveform = torch.nn.functional.pad(waveform, (0, pad))
        else:
            waveform = waveform[:target_len]
        return waveform
    except Exception:
        return None


class ASVspoofDataset(Dataset):
    """Dataset for ASVspoof with on-the-fly audio loading."""
    def __init__(self, entries, target_sr=16000, target_len=16000):
        self.entries = entries
        self.target_sr = target_sr
        self.target_len = target_len
    
    def __len__(self):
        return len(self.entries)
    
    def __getitem__(self, idx):
        file_path, label = self.entries[idx]
        waveform = load_audio(file_path, self.target_sr, self.target_len)
        
        # If loading fails, return zeros (will be handled)
        if waveform is None:
            waveform = torch.zeros(self.target_len)
        
        return waveform, torch.tensor(label, dtype=torch.float32)


class ECAPAClassifier(nn.Module):
    """Classifier on top of frozen ECAPA-TDNN embeddings."""
    def __init__(self, speaker_encoder, emb_dim, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.speaker_encoder = speaker_encoder
        self.emb_dim = emb_dim
        
        # Freeze ECAPA-TDNN
        for param in self.speaker_encoder.parameters():
            param.requires_grad = False
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
    
    def get_embeddings(self, waveforms):
        """Extract frozen ECAPA-TDNN embeddings."""
        with torch.no_grad():
            self.speaker_encoder.eval()
            embeddings = self.speaker_encoder.encode_batch(waveforms)
            embeddings = embeddings.squeeze(1)
        return embeddings
    
    def forward(self, waveforms):
        embeddings = self.get_embeddings(waveforms)
        logits = self.classifier(embeddings).squeeze(-1)
        return logits


def compute_eer(labels, scores):
    """
    Compute Equal Error Rate (EER).
    
    Args:
        labels: Ground truth binary labels (1=bonafide, 0=spoof)
        scores: Prediction scores (higher = more likely bonafide)
    
    Returns:
        eer: Equal Error Rate as a percentage
        threshold: Threshold at which EER occurs
    """
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    
    # Find where FPR and FNR intersect
    eer_threshold_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_threshold_idx] + fnr[eer_threshold_idx]) / 2
    eer_threshold = thresholds[eer_threshold_idx]
    
    return eer * 100, eer_threshold


def evaluate(model, dataloader, criterion, device):
    """Evaluate model and compute loss, accuracy, and EER."""
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_scores = []
    all_preds = []
    
    with torch.no_grad():
        for waveforms, labels in dataloader:
            waveforms = waveforms.to(device)
            labels = labels.to(device)
            
            logits = model(waveforms)
            loss = criterion(logits, labels)
            
            total_loss += loss.item() * waveforms.size(0)
            
            # Sigmoid for scores
            scores = torch.sigmoid(logits)
            preds = (scores > 0.5).float()
            
            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(scores.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
    
    all_labels = np.array(all_labels)
    all_scores = np.array(all_scores)
    all_preds = np.array(all_preds)
    
    avg_loss = total_loss / len(dataloader.dataset)
    accuracy = (all_preds == all_labels).mean() * 100
    eer, eer_threshold = compute_eer(all_labels, all_scores)
    
    return avg_loss, accuracy, eer, eer_threshold


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    
    for batch_idx, (waveforms, labels) in enumerate(dataloader):
        waveforms = waveforms.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        logits = model(waveforms)
        loss = criterion(logits, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * waveforms.size(0)
        
        if (batch_idx + 1) % 50 == 0:
            print(f"    Batch [{batch_idx + 1}/{len(dataloader)}], Loss: {loss.item():.4f}")
    
    avg_loss = total_loss / len(dataloader.dataset)
    return avg_loss


def plot_training_curves(train_losses, dev_losses, dev_eers, dev_accs):
    """Plot training curves."""
    epochs = range(1, len(train_losses) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Loss curves
    axes[0, 0].plot(epochs, train_losses, 'b-o', label='Train Loss', linewidth=2, markersize=6)
    axes[0, 0].plot(epochs, dev_losses, 'r-s', label='Dev Loss', linewidth=2, markersize=6)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # EER curve
    axes[0, 1].plot(epochs, dev_eers, 'g-^', label='Dev EER', linewidth=2, markersize=6)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('EER (%)', fontsize=12)
    axes[0, 1].set_title('Equal Error Rate (EER) - Lower is Better', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Mark best EER
    best_eer_idx = np.argmin(dev_eers)
    axes[0, 1].plot(epochs[best_eer_idx], dev_eers[best_eer_idx], 'r*', 
                    markersize=15, label=f'Best EER: {dev_eers[best_eer_idx]:.2f}%')
    axes[0, 1].legend(fontsize=10)
    
    # Accuracy curve
    axes[1, 0].plot(epochs, dev_accs, 'm-d', label='Dev Accuracy', linewidth=2, markersize=6)
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1, 0].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Combined view: EER and Accuracy
    ax2 = axes[1, 1]
    ax2_twin = ax2.twinx()
    
    line1 = ax2.plot(epochs, dev_eers, 'g-^', label='EER', linewidth=2, markersize=6)
    line2 = ax2_twin.plot(epochs, dev_accs, 'm-d', label='Accuracy', linewidth=2, markersize=6)
    
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('EER (%)', fontsize=12, color='g')
    ax2_twin.set_ylabel('Accuracy (%)', fontsize=12, color='m')
    ax2.set_title('EER vs Accuracy', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='g')
    ax2_twin.tick_params(axis='y', labelcolor='m')
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, fontsize=10, loc='center right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ecapa_training_curves.png', dpi=300, bbox_inches='tight')
    print("\nTraining curves saved to ecapa_training_curves.png")
    plt.close()


if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    print(f"\n=== Training Configuration ===")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Weight Decay: {WEIGHT_DECAY}")
    print(f"Hidden Dim: {HIDDEN_DIM}")
    print(f"Dropout: {DROPOUT}")

    # --- Parse datasets ---
    print("\n=== Loading Datasets ===")
    train_entries = parse_protocol_2019(PROTOCOL_2019_TRAIN, FLAC_2019_TRAIN)
    dev_entries = parse_protocol_2019(PROTOCOL_2019_DEV, FLAC_2019_DEV)

    # --- NEW: subsample TRAIN set for faster training ---
    if TRAIN_LIMIT_SHUFFLE:
        rng = random.Random(SEED)
        rng.shuffle(train_entries)
    train_entries = train_entries[: min(TRAIN_LIMIT, len(train_entries))]

    # --- subsample dev set for evaluation ---
    if DEV_EVAL_SHUFFLE:
        rng = random.Random(SEED)
        rng.shuffle(dev_entries)
    dev_entries = dev_entries[: min(DEV_EVAL_LIMIT, len(dev_entries))]

    print(f"Train samples (used): {len(train_entries)}")
    print(f"Dev samples (eval):  {len(dev_entries)}")
    
    # Count classes
    train_bonafide = sum(1 for e in train_entries if e[1] == 1)
    train_spoof = sum(1 for e in train_entries if e[1] == 0)
    dev_bonafide = sum(1 for e in dev_entries if e[1] == 1)
    dev_spoof = sum(1 for e in dev_entries if e[1] == 0)
    
    print(f"\nTrain: Bonafide={train_bonafide}, Spoof={train_spoof}")
    print(f"Dev: Bonafide={dev_bonafide}, Spoof={dev_spoof}")

    # --- Create datasets and dataloaders ---
    train_dataset = ASVspoofDataset(train_entries, sampling_rate, sampling_rate)
    dev_dataset = ASVspoofDataset(dev_entries, sampling_rate, sampling_rate)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    dev_loader = DataLoader(
        dev_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )

    # --- Load ECAPA-TDNN ---
    print("\n=== Loading ECAPA-TDNN Speaker Encoder ===")
    speaker_encoder = EncoderClassifier.from_hparams(
        source=local_sb_model_dir,
        savedir=local_sb_model_dir,
        run_opts={"device": DEVICE},
        overrides={"pretrained_path": local_sb_model_dir.replace("\\", "/")},
    )
    
    # Infer embedding dimension
    with torch.no_grad():
        dummy_wave = torch.zeros(1, sampling_rate).to(DEVICE)
        emb = speaker_encoder.encode_batch(dummy_wave)
        emb_dim = emb.squeeze(1).shape[-1]
    
    print(f"ECAPA-TDNN embedding dimension: {emb_dim}")

    # --- Build model ---
    print("\n=== Building Model ===")
    model = ECAPAClassifier(speaker_encoder, emb_dim, HIDDEN_DIM, DROPOUT).to(DEVICE)
    
    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {total_params - trainable_params:,}")

    # --- Setup training ---
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, verbose=True
    )

    # --- Training loop ---
    print("\n=== Starting Training ===")
    
    train_losses = []
    dev_losses = []
    dev_eers = []
    dev_accs = []
    best_eer = float('inf')
    
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{NUM_EPOCHS}")
        print(f"{'='*60}")
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        
        # Evaluate on dev set
        dev_loss, dev_acc, dev_eer, eer_threshold = evaluate(model, dev_loader, criterion, DEVICE)
        
        # Store metrics
        train_losses.append(train_loss)
        dev_losses.append(dev_loss)
        dev_eers.append(dev_eer)
        dev_accs.append(dev_acc)
        
        # Learning rate scheduling
        scheduler.step(dev_eer)
        
        # Print epoch summary
        print(f"\n--- Epoch {epoch} Summary ---")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Dev Loss: {dev_loss:.4f}")
        print(f"Dev Accuracy: {dev_acc:.2f}%")
        print(f"Dev EER: {dev_eer:.2f}% (threshold: {eer_threshold:.4f})")
        
        # Save best model
        if dev_eer < best_eer:
            best_eer = dev_eer
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"✓ New best EER! Model saved to {MODEL_SAVE_PATH}")
        
        print(f"Best EER so far: {best_eer:.2f}%")

    # --- Final results ---
    print("\n" + "="*60)
    print("TRAINING COMPLETED")
    print("="*60)
    print(f"\nBest Dev EER: {best_eer:.2f}%")
    print(f"Best model saved to: {MODEL_SAVE_PATH}")
    
    # Plot training curves
    print("\n=== Generating Training Curves ===")
    plot_training_curves(train_losses, dev_losses, dev_eers, dev_accs)
    
    # Print final epoch-wise summary
    print("\n=== Epoch-wise EER Summary ===")
    print(f"{'Epoch':<8} {'Train Loss':<12} {'Dev Loss':<12} {'Dev Acc (%)':<12} {'Dev EER (%)':<12}")
    print("-" * 60)
    for i in range(len(train_losses)):
        print(f"{i+1:<8} {train_losses[i]:<12.4f} {dev_losses[i]:<12.4f} "
              f"{dev_accs[i]:<12.2f} {dev_eers[i]:<12.2f}")
    
    print("\n✓ All done!")
