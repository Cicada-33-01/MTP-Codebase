import os
import torch
import numpy as np
from msclap import CLAP
from msclap_train import MSCLAPClassifier, MSCLAPFileDataset, msclap_collate
from torch.utils.data import DataLoader

SAMPLE_RATE = 16000
BATCH_SIZE = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROTOCOL_2021_EVAL = r"E:\big data\ASVspoof2021_PA_eval_part00\ASVspoof2021_PA_eval\subset_cm.txt"
FLAC_2021_EVAL = r"E:\big data\ASVspoof2021_PA_eval_part00\ASVspoof2021_PA_eval\flac"

def parse_asvspoof2021(protocol_file, audio_dir):
    entries = []
    with open(protocol_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 10:
                continue
            file_id = parts[1]
            label = 1 if parts[9].lower() == 'bonafide' else 0
            file_path = os.path.join(audio_dir, f"{file_id}.flac")
            entries.append((file_path, label))
    return entries

def main():
    # Load MSCLAP model
    clap_model = CLAP(version='2023', use_cuda=torch.cuda.is_available())
    model = MSCLAPClassifier(clap_model).to(DEVICE)
    model.classifier.load_state_dict(torch.load("msclap_classifier_head_best.pth", map_location=DEVICE))
    model.eval()

    # Prepare eval dataset
    eval_entries = parse_asvspoof2021(PROTOCOL_2021_EVAL, FLAC_2021_EVAL)
    eval_dataset = MSCLAPFileDataset(eval_entries)
    eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=msclap_collate)

    scores = []
    file_names = []

    print("working")
    num = 1
    with torch.no_grad():
        for batch in eval_loader:
            if batch is None:
                continue
            if num%1000 ==0:
                break
            num+=1
            file_paths, labels = batch
            logits, _ = model(file_paths)
            probs = torch.softmax(logits, dim=1)
            scores.extend(probs[:, 1].cpu().numpy())
            file_names.extend([os.path.basename(fp) for fp in file_paths])

    with open("formal_score_2021.txt", "w") as f:
        for fname, score in zip(file_names, scores):
            f.write(f"{fname} {score:.6f}\n")

    print("Formal score file saved as formal_score_2021.txt")

if __name__ == "__main__":
    main()