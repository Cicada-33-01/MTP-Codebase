import os
import numpy as np
import random
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
from transformers import AutoFeatureExtractor, AutoModel
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import RobustScaler
import time
from torch.nn.utils import spectral_norm

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# === CONFIG ===
SAMPLE_RATE = 16000
BATCH_SIZE = 16
EPOCHS = 50
AUDIO_SECONDS = 1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

MODEL_NAME = "mispeech/dasheng-0.6B"

PROTOCOL_2019 = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.eval.trl.txt"
FLAC_2019 = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_eval\flac"
PROTOCOL_2021 = r"E:\big data\ASVspoof2021_PA_eval_part01\ASVspoof2021_PA_eval\subset_cm.txt"
FLAC_2021 = r"E:\big data\ASVspoof2021_PA_eval_part01\ASVspoof2021_PA_eval\flac"

SAMPLE_CAP = 200
SAMPLE_CAP_2019 = 803
SAMPLE_CAP_EVAL = 300
CONTINUE_TRAINING = False
TRAIN_DASHENG = True       # Set to True if you want to train DaSheng, False to freeze it
DASHENG_DROPOUT = True     # Set to True to enable dropout in DaSheng, False to disable
DASHENG_DROPOUT_P = 0.3
RANDOM_SEGMENT = True      # Set to True to use a random 1-sec segment; False uses the start of the audio

def compute_direction_vector(embeddings, labels):
    """Compute average direction from spoof to bonafide samples"""
    spoof_mask = labels == 0
    bona_mask = labels == 1
    
    spoof_center = embeddings[spoof_mask].mean(dim=0)
    bona_center = embeddings[bona_mask].mean(dim=0)
    
    direction = bona_center - spoof_center
    # Normalize the direction vector
    return direction / torch.norm(direction)

def direction_alignment_score(dir_2019, dir_2021):
    """Compute cosine similarity between two direction vectors"""
    cos_sim = torch.nn.functional.cosine_similarity(dir_2019.unsqueeze(0), 
                                                  dir_2021.unsqueeze(0))
    return cos_sim.item()

def extract_embeddings(model, loader, feature_extractor):
    """Extract embeddings for all samples in loader"""
    model.eval()
    all_embs = []
    all_labels = []

    num = 0
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            num += 1
            if num % 100 == 0:
                time.sleep(1)
            waveforms, labels = batch
            waveforms = waveforms.cpu()
            inputs = feature_extractor([w.cpu().numpy() for w in waveforms],
                                       sampling_rate=SAMPLE_RATE,
                                       return_tensors="pt")
            input_values = inputs.input_values.to(DEVICE)
            outputs = model.dasheng(input_values=input_values)
            hidden = outputs.hidden_states  # (B, T, D)
            mean = hidden.mean(dim=1)
            emb = mean
            all_embs.append(emb)
            all_labels.extend(labels)
    return torch.cat(all_embs, dim=0), torch.tensor(all_labels).to(DEVICE)

# === Dataset and Model Classes ===
class ASVDataset(Dataset):
    def __init__(self, entries, max_len, random_segment=False):
        self.entries = entries
        self.max_len = max_len
        self.random_segment = random_segment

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

            if self.random_segment:
                # Pick a random start point; pad first if audio is shorter than max_len
                if waveform.shape[0] < self.max_len:
                    waveform = torch.cat([waveform, torch.zeros(self.max_len - waveform.shape[0])])
                max_start = waveform.shape[0] - self.max_len
                start = random.randint(0, max_start) if max_start > 0 else 0
                waveform = waveform[start : start + self.max_len]
            else:
                # Original behaviour: take from the start, pad if needed
                if waveform.shape[0] < self.max_len:
                    waveform = torch.cat([waveform, torch.zeros(self.max_len - waveform.shape[0])])
                else:
                    waveform = waveform[:self.max_len]

            return waveform, label
        except Exception:
            return None

class DaShengClassifier(torch.nn.Module):
    def __init__(self, base_model, dasheng_dropout=True, dasheng_dropout_p=0.2):
        super().__init__()
        self.dasheng = base_model
        self.dasheng_dropout = dasheng_dropout
        self.dasheng_dropout_layer = torch.nn.Dropout(dasheng_dropout_p)
        from transformers import AutoFeatureExtractor
        feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME, trust_remote_code=True)
        dummy_waveform = torch.randn(16000)  # 1 second
        inputs = feature_extractor(dummy_waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        input_values = inputs["input_values"].to(next(base_model.parameters()).device)
        with torch.no_grad():
            outputs = base_model(input_values=input_values)
        if hasattr(outputs, "hidden_states"):
            hidden_size = outputs.hidden_states.shape[-1]
        else:
            hidden_size = outputs.last_hidden_state.shape[-1]
        self.classifier = torch.nn.Sequential(
            torch.nn.LayerNorm(hidden_size),
            spectral_norm(torch.nn.Linear(hidden_size, 128)),
            torch.nn.GELU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(128, 2)
        )
    def forward(self, input_values):
        outputs = self.dasheng(input_values=input_values)
        if hasattr(outputs, "hidden_states"):
            hidden = outputs.hidden_states  # (B, T, D)
            mean = hidden.mean(dim=1)
            pooled = mean
        else:
            hidden = outputs.last_hidden_state  # (B, T, D)
            mean = hidden.mean(dim=1)
            pooled = mean
        if self.dasheng_dropout:
            pooled = self.dasheng_dropout_layer(pooled)
        logits = self.classifier(pooled)
        return logits, pooled

# === Utility Functions ===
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
    # Squeeze channel dimension if present
    if waveforms.ndim == 3 and waveforms.shape[1] == 1:
        waveforms = waveforms.squeeze(1)
    return waveforms, torch.tensor(labels)

def bonafide_pull_loss(pooled, labels):
    """
    pooled: (B, D) embeddings
    labels: (B,) where bonafide = 1
    """
    bona_mask = labels == 1
    bona_emb = pooled[bona_mask]

    if bona_emb.size(0) < 2:
        return torch.tensor(0.0, device=pooled.device)

    # Compute pairwise distances
    diff = bona_emb.unsqueeze(1) - bona_emb.unsqueeze(0)
    dist_matrix = torch.norm(diff, dim=2)

    # Only upper triangle (avoid double counting + zero diagonal)
    pull_loss = dist_matrix.triu(diagonal=1)
    pull_loss = pull_loss[pull_loss > 0].mean()

    return pull_loss


def cap_sample(entries, cap):
    bona = [e for e in entries if e[1] == 1]
    spoof = [e for e in entries if e[1] == 0]
    return random.sample(bona, min(len(bona), cap)) + \
           random.sample(spoof, min(len(spoof), (6*cap)))

def cap_sample_2(entries, cap):
    bona = [e for e in entries if e[1] == 1]
    spoof = [e for e in entries if e[1] == 0]
    return random.sample(bona, min(len(bona), cap)) + \
           random.sample(spoof, min(len(spoof), (6*cap)))

def find_latest_model_dir(prefix="dasheng_classifier_epoch_"):
    dirs = [d for d in os.listdir() if d.startswith(prefix)]
    epochs = []
    for d in dirs:
        try:
            epoch_num = int(d.split("_")[-1])
            epochs.append((epoch_num, d))
        except ValueError:
            continue
    if not epochs:
        return None, 0
    epochs.sort(reverse=True)
    return epochs[0][1], epochs[0][0]

# === Main Training and Evaluation ===
def main():
    max_len = SAMPLE_RATE * AUDIO_SECONDS
    
    # Load and prepare datasets
    entries_2019 = parse_asvspoof2019(PROTOCOL_2019, FLAC_2019)
    entries_2019 = cap_sample_2(entries_2019, SAMPLE_CAP_2019)
    random.shuffle(entries_2019)

    entries_2019_eval = parse_asvspoof2019(PROTOCOL_2019, FLAC_2019)
    entries_2019_eval = cap_sample(entries_2019_eval, SAMPLE_CAP_EVAL)
    random.shuffle(entries_2019_eval)
    
    entries_2021 = parse_asvspoof2021(PROTOCOL_2021, FLAC_2021)
    entries_2021 = cap_sample(entries_2021, SAMPLE_CAP)
    
    # Pass RANDOM_SEGMENT into datasets; eval sets always use fixed start for consistency
    train_dataset = ASVDataset(entries_2019, max_len, random_segment=RANDOM_SEGMENT)
    eval_2019_dataset = ASVDataset(entries_2019_eval, max_len, random_segment=False)
    eval_2021_dataset = ASVDataset(entries_2021, max_len, random_segment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, 
                            shuffle=True, collate_fn=custom_collate)
    eval_2019_loader = DataLoader(eval_2019_dataset, batch_size=BATCH_SIZE, 
                                shuffle=False, collate_fn=custom_collate)
    eval_2021_loader = DataLoader(eval_2021_dataset, batch_size=BATCH_SIZE, 
                                shuffle=False, collate_fn=custom_collate)
    
    start_epoch = 0
    if CONTINUE_TRAINING:
        RESUME_EPOCH = 5
        model_dir = f"dasheng_classifier_epoch_eval_{RESUME_EPOCH}"
        classifier_path = f"dasheng_classifier_head_epoch_eval_{RESUME_EPOCH}.pt"
        if os.path.exists(model_dir) and os.path.exists(classifier_path):
            print(f"Continuing training from {model_dir} (epoch {RESUME_EPOCH})")
            feature_extractor = AutoFeatureExtractor.from_pretrained(model_dir,trust_remote_code=True)
            base_model = AutoModel.from_pretrained(model_dir,trust_remote_code=True)
            model = DaShengClassifier(base_model, dasheng_dropout=DASHENG_DROPOUT, dasheng_dropout_p=DASHENG_DROPOUT_P).to(DEVICE)
            model.classifier.load_state_dict(torch.load(classifier_path, map_location=DEVICE))
            start_epoch = RESUME_EPOCH
        else:
            print(f"Checkpoint for epoch {RESUME_EPOCH} not found, starting from scratch.")
            feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME, trust_remote_code=True)
            base_model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)
            model = DaShengClassifier(base_model, dasheng_dropout=DASHENG_DROPOUT, dasheng_dropout_p=DASHENG_DROPOUT_P).to(DEVICE)
    else:
        print("Starting training from scratch.")
        feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME, trust_remote_code=True)
        base_model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)
        model = DaShengClassifier(base_model, dasheng_dropout=DASHENG_DROPOUT, dasheng_dropout_p=DASHENG_DROPOUT_P).to(DEVICE)
    
    # Control DaSheng training
    for param in model.dasheng.parameters():
        param.requires_grad = TRAIN_DASHENG
    
    # Only include DaSheng parameters in optimizer if training enabled
    if TRAIN_DASHENG:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    else:
        print("Freezing DaSheng backbone, training only classifier")
        optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-7)
    
    weights = torch.tensor([1.0, 7.0]).to(DEVICE)  # Adjust weights as needed
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    alignment_scores = []

    sleepin = 20
    if(TRAIN_DASHENG):
        sleepin = 100
    for epoch in range(start_epoch, EPOCHS):
        # Training
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        num = 0
        for batch in train_loader:
            num += 1
            print(num)
            if num % sleepin == 0:
                print(num)
                time.sleep(1)
            if batch is None:
                continue
            
            waveforms, labels = batch
            labels = labels.to(DEVICE)

            inputs = feature_extractor(waveforms, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            input_values = inputs["input_values"].to(DEVICE)
            logits, pooled = model(input_values=input_values)
            ce_loss = criterion(logits, labels)

            loss = ce_loss 

            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        # Evaluate direction alignment
        emb_2019, labels_2019 = extract_embeddings(model, eval_2019_loader, 
                                                 feature_extractor)
        emb_2021, labels_2021 = extract_embeddings(model, eval_2021_loader, 
                                                 feature_extractor)
        
        dir_2019 = compute_direction_vector(emb_2019, labels_2019)
        dir_2021 = compute_direction_vector(emb_2021, labels_2021)
        
        alignment_score = direction_alignment_score(dir_2019, dir_2021)
        alignment_scores.append(alignment_score)
        
        # Print metrics
        acc = correct / total if total > 0 else 0
        print(f"Epoch {epoch+1}/{EPOCHS}")
        print(f"Training - Loss: {total_loss/len(train_loader):.4f}, Acc: {acc:.4f}")
        print(f"Direction Alignment Score: {alignment_score:.4f}")
        
        # Save model
        torch.save(model.classifier.state_dict(), f"dasheng_classifier_head_epoch_eval_{epoch+1}.pt")
        if TRAIN_DASHENG:
            model.dasheng.save_pretrained(f"dasheng_classifier_epoch_eval_{epoch+1}")
            feature_extractor.save_pretrained(f"dasheng_classifier_epoch_eval_{epoch+1}")
    
    # Plot alignment scores
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, EPOCHS + 1), alignment_scores, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Direction Alignment Score')
    plt.title('Dataset Direction Alignment Over Training')
    plt.grid(True)
    plt.savefig('direction_alignment_scores.png')
    plt.show()

    # === t-SNE Visualization With and Without RobustScaler ===
    emb_all = torch.cat([emb_2019, emb_2021], dim=0).cpu().numpy()
    labels_all = torch.cat([labels_2019, labels_2021], dim=0).cpu().numpy()
    domain_all = np.array([0]*len(labels_2019) + [1]*len(labels_2021))  # 0: 2019, 1: 2021

    # t-SNE without scaling
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    emb_tsne = tsne.fit_transform(emb_all)

    # t-SNE with RobustScaler
    scaler = RobustScaler()
    emb_scaled = scaler.fit_transform(emb_all)
    emb_tsne_scaled = tsne.fit_transform(emb_scaled)

    # Color map: 0=spoof2019, 1=bonafide2019, 2=spoof2021, 3=bonafide2021
    group = labels_all + 2*domain_all
    colors = ['red', 'blue', 'orange', 'green']
    labels_text = ['Spoof 2019', 'Bonafide 2019', 'Spoof 2021', 'Bonafide 2021']

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.title("t-SNE without RobustScaler")
    for i in range(4):
        plt.scatter(
            emb_tsne[group==i, 0], emb_tsne[group==i, 1],
            alpha=0.5, label=labels_text[i], color=colors[i], s=20
        )
    plt.legend()
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")

    plt.subplot(1, 2, 2)
    plt.title("t-SNE with RobustScaler")
    for i in range(4):
        plt.scatter(
            emb_tsne_scaled[group==i, 0], emb_tsne_scaled[group==i, 1],
            alpha=0.5, label=labels_text[i], color=colors[i], s=20
        )
    plt.legend()
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")

    plt.tight_layout()
    plt.savefig("tsne_robust_scaler_comparison.png", dpi=200)
    plt.show()

if __name__ == "__main__":
    main()