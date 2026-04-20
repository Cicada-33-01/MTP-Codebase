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
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROTOCOL_2019_EVAL = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.eval.trl.txt"
FLAC_2019 = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_eval\flac"

# Control variable: Use trained model or a new model
USE_TRAINED_MODEL = True  # Set to False to use a new model
TRAINED_MODEL_DIR = "wav2vec2_classifier_epoch_2"
# TRAINED_MODEL_DIR = r"D:\Samsung Research paper HELL YEAH\BEST SO FAR\wav2vec2_classifier_epoch_5"
NEW_MODEL_NAME = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification" 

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

def main():
    # Load feature extractor and wav2vec2 base model
    if USE_TRAINED_MODEL:
        print(f"Using trained model from: {TRAINED_MODEL_DIR}")
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(TRAINED_MODEL_DIR)
        base_model = Wav2Vec2Model.from_pretrained(TRAINED_MODEL_DIR)
    else:
        print(f"Using new model: {NEW_MODEL_NAME}")
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(NEW_MODEL_NAME)
        base_model = Wav2Vec2Model.from_pretrained(NEW_MODEL_NAME)

    model = Wav2Vec2Classifier(base_model).to(DEVICE)
    model.eval()

    # Prepare eval dataset
    entries_eval = parse_asvspoof2019(PROTOCOL_2019_EVAL, FLAC_2019)
    print(f"Loaded {len(entries_eval)} eval samples.")
    max_len = SAMPLE_RATE * AUDIO_SECONDS
    eval_dataset = ASVDataset(entries_eval, max_len)
    eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate)

    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_embs = []
    all_scores = []
    num = 1
    with torch.no_grad():
        for batch in eval_loader:
            num += 1
            
            if num % 1000 == 0:
                break
                print(f"Processed {num * BATCH_SIZE} eval samples...")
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
            logits, pooled = model(input_values)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_embs.append(pooled.cpu())
            probs = torch.softmax(logits, dim=1)[:, 1]  # Score for class 1 (spoof)
            all_scores.extend(preds.cpu().detach().numpy())

    acc = correct / total if total > 0 else 0
    print(f"Eval Accuracy on 2019 eval set: {acc:.4f}")
    np.save("embeddings_2019_eval.npy", torch.cat(all_embs, dim=0).numpy())
    np.save("labels_2019_eval.npy", np.array(all_labels))
    np.save("preds_2019_eval.npy", np.array(all_preds))

    file_names = [entry[0] for entry in entries_eval]
    with open(r"Eval on 2019 eval/score.txt", "w") as f:
        for fname, score in zip(file_names, all_scores):
            f.write(f"{os.path.basename(fname)} {score:.6f}\n")

if __name__ == "__main__":
    main()