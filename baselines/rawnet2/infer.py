import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from model import RawNet
from data_utils import Dataset_ASVspoof2021_eval
from torch.utils.data import DataLoader
import os
import torch
import torchaudio
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
import joblib
import time
import yaml


# === CONFIG ===
MODEL_PATH = r"D:\Samsung Research paper HELL YEAH\code\MODELS\Rawnet_Aug_trained.pth"
INFERENCE_DIR = r"E:\big data\ASVspoof2021_PA_eval_part00\ASVspoof2021_PA_eval\flac"
SUBSET_FILE = r'E:\big data\ASVspoof2021_PA_eval_part00\ASVspoof2021_PA_eval\subset_cm.txt'
OUTPUT_CSV = "rawnet_results.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32

# === Load subset file IDs ===
with open(SUBSET_FILE, "r") as f:
    lines = f.readlines()
valid_ids = set()
for line in lines:
    parts = line.strip().split()
    if len(parts) >= 2:
        valid_ids.add(parts[1])

# === Gather audio files ===
audio_extensions = ['.flac', '.wav', '.FLAC', '.WAV']
id_to_path = {}
for root, dirs, files in os.walk(INFERENCE_DIR):
    for file in files:
        ext = os.path.splitext(file)[1]
        if ext in audio_extensions:
            audio_id = os.path.splitext(file)[0]
            if audio_id in valid_ids and audio_id not in id_to_path:
                full_path = os.path.join(root, file)
                id_to_path[audio_id] = full_path
audio_files = [(audio_id, path) for audio_id, path in id_to_path.items()]
if len(audio_files) == 0:
    print("No matching audio files found in subset.")
    exit(1)

# === Dataset for inference ===
class RawNetEvalDataset(torch.utils.data.Dataset):
    def __init__(self, audio_files, nb_samp):
        self.audio_files = audio_files
        self.nb_samp = nb_samp

    def __len__(self):
        return len(self.audio_files)

    def __getitem__(self, idx):
        audio_id, file_path = self.audio_files[idx]
        waveform, sr = torchaudio.load(file_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        # Resample if needed (RawNet expects 16kHz)
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, sr, 16000)
        waveform = waveform.squeeze()
        # Pad or trim to nb_samp
        if waveform.shape[0] < self.nb_samp:
            waveform = torch.cat([waveform, torch.zeros(self.nb_samp - waveform.shape[0])])
        else:
            waveform = waveform[:self.nb_samp]
        # Final shape: [1, nb_samp]
        return waveform.unsqueeze(0), audio_id

# === Load model config ===
CONFIG_YAML = r"D:\Samsung Research paper HELL YEAH\code\RAWNET testing\model_config_RawNet.yaml"
with open(CONFIG_YAML, "r") as f_yaml:
    d_args = yaml.safe_load(f_yaml)

nb_samp = d_args['model']['nb_samp']

# === Load model ===
model = RawNet(d_args['model'], DEVICE).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# === DataLoader ===
dataset = RawNetEvalDataset(audio_files, nb_samp)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# === Inference ===
results = []
with torch.no_grad():
    for batch_wave, batch_ids in tqdm(loader, desc="RawNet inference"):
        batch_wave = batch_wave.to(DEVICE)
        outputs = model(batch_wave)
        # outputs: (batch, 2) logits
        probs = torch.softmax(outputs, dim=1)
        bonafide_prob = probs[:, 1].cpu().numpy()
        spoof_prob = probs[:, 0].cpu().numpy()
        pred = np.where(bonafide_prob > spoof_prob, "bonafide", "spoof")
        confidence = np.abs(bonafide_prob - spoof_prob)
        for i in range(len(batch_ids)):
            results.append({
                'filename': batch_ids[i],
                'prediction': pred[i],
                'confidence': confidence[i],
                'spoof_prob': float(spoof_prob[i]),
                'bonafide_prob': float(bonafide_prob[i])
            })

# === Save results ===
df = pd.DataFrame(results)
df.to_csv(OUTPUT_CSV, index=False)
print("Results saved to", OUTPUT_CSV)

# === Summary ===
print("\n=== INFERENCE SUMMARY ===")
print(f"Files processed: {len(df)}")
prediction_counts = df['prediction'].value_counts()
print("Predictions:")
for pred, count in prediction_counts.items():
    print(" ", pred + ":", count, "files ({:.1f}%)".format((count / len(df)) * 100))
print("\nAverage confidence: {:.3f}".format(df['confidence'].mean()))
print("\n=== SAMPLE RESULTS ===")
sample_df = df.head(10)[['filename', 'prediction', 'confidence']]
print(sample_df.to_string(index=False))
print("\nFull results saved to:", OUTPUT_CSV)