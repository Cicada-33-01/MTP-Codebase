import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from msclap import CLAP
from Tsne_of_wav2vec2_with_direction import ASVDataset, custom_collate, parse_asvspoof2019
import numpy as np

SAMPLE_RATE = 16000
AUDIO_SECONDS = 4
BATCH_SIZE = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROTOCOL_2019_TRAIN = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.train.trn.txt"
FLAC_2019_TRAIN = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_train\flac"

PROTOCOL_2019_EVAL = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.eval.trl.txt"
FLAC_2019_EVAL = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_eval\flac"



BATCH_SIZE = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MSCLAPClassifier(nn.Module):
    def __init__(self, clap_model, hidden_size=512):
        super().__init__()
        self.clap = clap_model

        self.classifier = nn.Sequential(
            nn.Linear(1024, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size//2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size//2, 2)
        )

    def forward(self, file_paths):
        with torch.no_grad():
            audio_embeddings = self.clap.get_audio_embeddings(file_paths)
        logits = self.classifier(audio_embeddings)
        return logits, audio_embeddings

def msclap_collate(batch):
    # Remove None entries
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    file_paths, labels = zip(*batch)
    return list(file_paths), torch.tensor(labels)

class MSCLAPFileDataset(Dataset):
    def __init__(self, entries):
        self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        file_path, label = self.entries[idx]
        if not os.path.isfile(file_path):
            return None
        try:
            import torchaudio
            torchaudio.load(file_path)  # Try to read the file
            return file_path, label
        except Exception as e:
            # print(f"Dropping bad file: {file_path} ({e})")
            return None

def train_classifier(model, train_loader, val_loader, epochs=10, lr=1e-4):
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.train()
    best_val_acc = 0.0

    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        for batch in train_loader:
            if batch is None:
                continue
            file_paths, labels = batch
            labels = labels.to(DEVICE)
            with torch.no_grad():
                audio_embeddings = model.clap.get_audio_embeddings(file_paths)
            audio_embeddings = audio_embeddings.to(DEVICE)
            logits = model.classifier(audio_embeddings)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        avg_loss = running_loss / total if total > 0 else 0
        acc = correct / total if total > 0 else 0
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.4f} | Train Acc: {acc:.4f}")

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch in val_loader:
                if batch is None:
                    continue
                file_paths, labels = batch
                labels = labels.to(DEVICE)
                audio_embeddings = model.clap.get_audio_embeddings(file_paths)
                audio_embeddings = audio_embeddings.to(DEVICE)
                logits = model.classifier(audio_embeddings)
                loss = criterion(logits, labels)
                val_loss += loss.item() * labels.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_avg_loss = val_loss / val_total if val_total > 0 else 0
        val_acc = val_correct / val_total if val_total > 0 else 0
        print(f"Epoch {epoch+1}/{epochs} | Val Loss: {val_avg_loss:.4f} | Val Acc: {val_acc:.4f}")
        model.train()

        # Save the model if validation accuracy improves
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.classifier.state_dict(), "msclap_classifier_head_best.pth")
            print(f"Best classifier head saved at epoch {epoch+1} with val acc {val_acc:.4f}")

    # Optionally, save the last model as well
    torch.save(model.classifier.state_dict(), "msclap_classifier_head_last.pth")
    print("Last classifier head saved to msclap_classifier_head_last.pth")

def main():
    # Load MSCLAP model
    clap_model = CLAP(version='2023', use_cuda=torch.cuda.is_available())
    model = MSCLAPClassifier(clap_model).to(DEVICE)
    model.eval()

    # Prepare train dataset (use all train samples)
    train_entries = parse_asvspoof2019(PROTOCOL_2019_TRAIN, FLAC_2019_TRAIN)
    import random
    random.shuffle(train_entries)
    # train_entries = train_entries[:8000]  # Limit to 10k samples for speed
    train_dataset = MSCLAPFileDataset(train_entries)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=msclap_collate)

    # Prepare eval dataset (limit to 5k samples)
    eval_entries = parse_asvspoof2019(PROTOCOL_2019_EVAL, FLAC_2019_EVAL)
    eval_entries = eval_entries[:12000]
    eval_dataset = MSCLAPFileDataset(eval_entries)
    eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=msclap_collate)

    # Train on train set, no validation
    train_classifier(model, train_loader, eval_loader, epochs=50, lr=8e-5)

    # Test on eval set
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_embs = []
    all_scores = []

    with torch.no_grad():
        for batch in eval_loader:
            if batch is None:
                continue
            file_paths, labels = batch
            labels = labels.to(DEVICE)
            logits, embeddings = model(file_paths)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_embs.append(embeddings.cpu())
            all_scores.extend(probs[:, 1].cpu().numpy())  # Probability of spoof class

    acc = correct / total if total > 0 else 0
    print(f"Eval Accuracy: {acc:.4f}")
    np.save("embeddings_msclap_eval.npy", torch.cat(all_embs, dim=0).numpy())
    np.save("labels_msclap_eval.npy", np.array(all_labels))
    file_names = [entry[0] for entry in eval_entries]
    with open(r"Eval on 2019 eval/score.txt", "w") as f:
        for fname, score in zip(file_names, all_scores):
            f.write(f"{os.path.basename(fname)} {score:.6f}\n")

if __name__ == "__main__":
    main()