import os
import torch
import numpy as np
from msclap import CLAP
from msclap_train import MSCLAPClassifier, MSCLAPFileDataset, msclap_collate, parse_asvspoof2019
from torch.utils.data import DataLoader

SAMPLE_RATE = 16000
BATCH_SIZE = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROTOCOL_2019_EVAL = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.eval.trl.txt"
FLAC_2019_EVAL = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_eval\flac"

def main():
    # Load MSCLAP model
    clap_model = CLAP(version='2023', use_cuda=torch.cuda.is_available())
    model = MSCLAPClassifier(clap_model).to(DEVICE)
    # Load best classifier head
    model.classifier.load_state_dict(torch.load("msclap_classifier_head_best.pth", map_location=DEVICE))
    model.eval()

    # Prepare eval dataset
    eval_entries = parse_asvspoof2019(PROTOCOL_2019_EVAL, FLAC_2019_EVAL)
    # eval_entries = eval_entries[:500]
    eval_dataset = MSCLAPFileDataset(eval_entries)
    eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=msclap_collate)

    # Run inference and write scores
    scores = []
    file_names = []

    # num = 1
    with torch.no_grad():
        for batch in eval_loader:
            if batch is None:
                continue

            # if num % 1000 == 0:
            #     break
            file_paths, labels = batch
            logits, _ = model(file_paths)
            probs = torch.softmax(logits, dim=1)
            # Probability of spoof class (class 1)
            scores.extend(probs[:, 1].cpu().numpy())
            file_names.extend([os.path.basename(fp) for fp in file_paths])

    # Write formal score file
    with open("formal_score.txt", "w") as f:
        for fname, score in zip(file_names, scores):
            f.write(f"{fname} {score:.6f}\n")

    print("Formal score file saved as formal_score.txt")

if __name__ == "__main__":
    main()