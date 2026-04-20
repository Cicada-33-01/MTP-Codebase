import os
import numpy as np
import random
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from time import sleep


random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
# === CONFIG ===
SAMPLE_RATE = 16000
BATCH_SIZE = 4
EPOCHS = 20
AUDIO_SECONDS = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

PROTOCOL_2019 = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.train.trn.txt"
FLAC_2019 = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_train\flac"
PROTOCOL_2019_EVAL = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.eval.trl.txt"
FLAC_2019_EVAL = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_eval\flac"

SAMPLE_CAP_2019 = 3000
SAMPLE_CAP_2019_e = 1000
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
    
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            waveforms, labels = batch
            waveforms = waveforms.to(DEVICE)
            inputs = feature_extractor([w.cpu().numpy() for w in waveforms], 
                                     sampling_rate=SAMPLE_RATE, 
                                     return_tensors="pt", 
                                     padding=True)
            input_values = inputs.input_values.to(DEVICE)
            outputs = model.wav2vec2(input_values)
            emb = outputs.last_hidden_state.mean(dim=1)
            all_embs.append(emb)
            all_labels.extend(labels)
            
    return torch.cat(all_embs, dim=0), torch.tensor(all_labels).to(DEVICE)

# === Dataset and Model Classes ===
class ASVDataset(Dataset):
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
                waveform = torch.cat([waveform, torch.zeros(self.max_len - waveform.shape[0])])
            else:
                waveform = waveform[:self.max_len]
            return waveform, label
        except Exception:
            return None

class Wav2Vec2Classifier(torch.nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.wav2vec2 = base_model
        self.classifier = torch.nn.Linear(self.wav2vec2.config.hidden_size, 2)

    def forward(self, input_values):
        outputs = self.wav2vec2(input_values)
        pooled = outputs.last_hidden_state.mean(dim=1)
        logits = self.classifier(pooled)
        return logits, pooled

# === Utility Functions ===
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
    return torch.stack(waveforms), torch.tensor(labels)

def cap_sample(entries, cap):
    bona = [e for e in entries if e[1] == 1]
    spoof = [e for e in entries if e[1] == 0]
    return random.sample(bona, min(len(bona), cap)) + \
           random.sample(spoof, min(len(spoof), (6*cap)))

# === Main Training and Evaluation ===
def main():
    max_len = SAMPLE_RATE * AUDIO_SECONDS

    # Load and prepare datasets
    entries_2019_train = parse_asvspoof2019(PROTOCOL_2019, FLAC_2019)
    entries_2019_train = cap_sample(entries_2019_train, SAMPLE_CAP_2019)
    random.shuffle(entries_2019_train)

    entries_2019_eval = parse_asvspoof2019(PROTOCOL_2019_EVAL, FLAC_2019_EVAL)
    entries_2019_eval = cap_sample(entries_2019_eval, SAMPLE_CAP_2019_e)

    train_dataset = ASVDataset(entries_2019_train, max_len)
    eval_2019_dataset = ASVDataset(entries_2019_eval, max_len)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=custom_collate)
    eval_2019_loader = DataLoader(eval_2019_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate)

    # Initialize model and training components
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base-960h")
    base_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h", use_safetensors=True)
    model = Wav2Vec2Classifier(base_model).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    criterion = torch.nn.CrossEntropyLoss()

    best_eval_acc = 0.0

    for epoch in range(EPOCHS):
        # Training
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        for batch_idx, batch in enumerate(train_loader):
            if batch is None:
                continue
            print(f"Processing batch {batch_idx + 1}/{len(train_loader)}")
            waveforms, labels = batch
            waveforms = waveforms.to(DEVICE)
            labels = labels.to(DEVICE)
            inputs = feature_extractor([w.cpu().numpy() for w in waveforms], sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
            input_values = inputs.input_values.to(DEVICE)
            logits, _ = model(input_values)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            if batch_idx % 100 == 0:
                sleep(1)

        train_acc = correct / total if total > 0 else 0
        print(f"Epoch {epoch+1}/{EPOCHS}")
        print(f"Training - Loss: {total_loss/len(train_loader):.4f}, Acc: {train_acc:.4f}")

        # Evaluation on 2019 eval
        model.eval()
        eval_correct = 0
        eval_total = 0
        for batch_idx, batch in enumerate(eval_2019_loader):
            if batch is None:
                continue
            waveforms, labels = batch
            waveforms = waveforms.to(DEVICE)
            labels = labels.to(DEVICE)
            inputs = feature_extractor([w.cpu().numpy() for w in waveforms], sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
            input_values = inputs.input_values.to(DEVICE)
            logits, _ = model(input_values)
            preds = logits.argmax(dim=1)
            eval_correct += (preds == labels).sum().item()
            eval_total += labels.size(0)

        eval_acc = eval_correct / eval_total if eval_total > 0 else 0
        print(f"Eval 2019 - Acc: {eval_acc:.4f}")

        # Save model if best eval accuracy
        if eval_acc > best_eval_acc:
            best_eval_acc = eval_acc
            model_save_path = f"wav2vec2_classifier_best_eval_acc_epoch_{epoch+1}.pt"
            torch.save(model.state_dict(), model_save_path)
            print(f"Saved best model to {model_save_path}")

if __name__ == "__main__":
    main()