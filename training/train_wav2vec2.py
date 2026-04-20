import os
import torch
import torchaudio
import numpy as np
from torch.utils.data import DataLoader, Dataset
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
from Tsne_of_wav2vec2_with_direction import ASVDataset, custom_collate, parse_asvspoof2019

SAMPLE_RATE = 16000
AUDIO_SECONDS = 4
BATCH_SIZE = 4
EPOCHS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROTOCOL_2019_TRAIN = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.train.trn.txt"
PROTOCOL_2019_VAL = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.dev.trl.txt"
FLAC_2019_TRAIN = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_train\flac"
FLAC_2019_VAL = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_dev\flac"

MODEL_NAME = "facebook/wav2vec2-large-xlsr-53"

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

def train_epoch(model, loader, optimizer, criterion, feature_extractor):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for batch_idx, batch in enumerate(loader):
        if batch is None:
            continue
        waveforms, labels = batch
        waveforms = waveforms.to(DEVICE)
        labels = labels.to(DEVICE)
        inputs = feature_extractor([w.cpu().numpy() for w in waveforms], 
                                   sampling_rate=SAMPLE_RATE, 
                                   return_tensors="pt", 
                                   padding=True)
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
        # Monitor every 100 batches
        if (batch_idx + 1) % 100 == 0:
            running_acc = correct / total if total > 0 else 0
            running_loss = total_loss / (batch_idx + 1)
            print(f"Batch {batch_idx+1}: Running Loss: {running_loss:.4f}, Running Acc: {running_acc:.4f}")
    acc = correct / total if total > 0 else 0
    return total_loss / len(loader), acc

def eval_epoch(model, loader, criterion, feature_extractor):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            waveforms, labels = batch
            waveforms = waveforms.to(DEVICE)
            labels = labels.to(DEVICE)
            inputs = feature_extractor([w.cpu().numpy() for w in waveforms], 
                                       sampling_rate=SAMPLE_RATE, 
                                       return_tensors="pt", 
                                       padding=True)
            input_values = inputs.input_values.to(DEVICE)
            logits, _ = model(input_values)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    acc = correct / total if total > 0 else 0
    return total_loss / len(loader), acc

def compute_class_weights(entries):
    labels = [entry[1] for entry in entries]  # Assuming label is at index 2
    labels = np.array(labels)
    classes, counts = np.unique(labels, return_counts=True)
    weights = counts.sum() / (len(classes) * counts)
    # Ensure weights are in the order [bonafide, spoof]
    weight_dict = dict(zip(classes, weights))
    return torch.tensor([weight_dict[0], weight_dict[1]], dtype=torch.float32).to(DEVICE)

def main():
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
    base_model = Wav2Vec2Model.from_pretrained(MODEL_NAME)
    model = Wav2Vec2Classifier(base_model).to(DEVICE)

    # Prepare datasets
    max_len = SAMPLE_RATE * AUDIO_SECONDS
    entries_train = parse_asvspoof2019(PROTOCOL_2019_TRAIN, FLAC_2019_TRAIN)
    entries_val = parse_asvspoof2019(PROTOCOL_2019_VAL, FLAC_2019_VAL)
    train_dataset = ASVDataset(entries_train, max_len)
    val_dataset = ASVDataset(entries_val, max_len)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=custom_collate)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate)

    # Compute class weights for imbalanced dataset
    class_weights = compute_class_weights(entries_train)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    best_val_acc = 0
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, feature_extractor)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, feature_extractor)
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model_dir = f"wav2vec2_classifier_epoch_{epoch+1}"
            os.makedirs(model_dir, exist_ok=True)
            model.wav2vec2.save_pretrained(model_dir)
            feature_extractor.save_pretrained(model_dir)
            torch.save(model.state_dict(), os.path.join(model_dir, "classifier.pt"))
            print(f"Saved best model to {model_dir}")

if __name__ == "__main__":
    main()