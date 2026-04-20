import os
import torch
import torchaudio
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoFeatureExtractor, AutoModel
import time
import random

# === CONFIG ===
INFERENCE_ROOT = r"E:\big data"
EVAL_PARTS = [f"ASVspoof2021_PA_eval_part0{i}" for i in range(1,7)]
EVAL_SUBDIR = r"ASVspoof2021_PA_eval\flac"
SUBSET_FILE_NAME = "subset_cm.txt"
OUTPUT_CSV = "dasheng_alignment_results.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_RATE = 16000
AUDIO_SECONDS = 4
MAX_LEN = SAMPLE_RATE * AUDIO_SECONDS
BATCH_SIZE = 32
LIMIT_FILES = True
FILE_LIMIT = 10000
SKIP_FILES = 0
NEW_RUN = True


ALIGN_EMBEDDINGS = False  # Set True for alignment inference
SAMPLE_CAP_2019 = 300
PROTOCOL_2019 = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.eval.trl.txt"
FLAC_2019 = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_eval\flac"

# MODEL_DIR = "dasheng_classifier_epoch_eval_8"  

# CLASSIFIER_PATH = "dasheng_classifier_head_epoch_eval_8.pt"

MODEL_DIR = "dasheng_augmented_epoch_3"  

CLASSIFIER_PATH = "dasheng_augmented_classifier_epoch_3.pt"


# MODEL_DIR = r"D:\Samsung Research paper HELL YEAH\BEST 2021 models\25.5eer 0.69tdcf\dasheng_classifier_epoch_eval_4"
# CLASSIFIER_PATH = r"D:\Samsung Research paper HELL YEAH\BEST 2021 models\25.5eer 0.69tdcf\dasheng_classifier_head_epoch_eval_4.pt"

# --- Alignment function ---
# def align_2021_to_2019(emb_2019, labels_2019, emb_2021, k_neighbors=20):
#     import numpy as np
#     from sklearn.neighbors import NearestNeighbors
#     emb_2019_np = emb_2019.cpu().numpy()
#     emb_2021_np = emb_2021.cpu().numpy()
#     min_2019 = emb_2019_np.min(axis=0)
#     max_2019 = emb_2019_np.max(axis=0)
#     min_2021 = emb_2021_np.min(axis=0)
#     max_2021 = emb_2021_np.max(axis=0)
#     range_2019 = max_2019 - min_2019
#     range_2021 = max_2021 - min_2021
#     range_2021[range_2021 == 0] = 1e-6
#     emb_2021_scaled = np.zeros_like(emb_2021_np)
#     for dim in range(emb_2021_np.shape[1]):
#         normalized = (emb_2021_np[:, dim] - min_2021[dim]) / range_2021[dim]
#         emb_2021_scaled[:, dim] = normalized * range_2019[dim] + min_2019[dim]
#     emb_2021_scaled = torch.tensor(emb_2021_scaled).to(emb_2021.device)
#     nbrs = NearestNeighbors(n_neighbors=k_neighbors).fit(emb_2019_np)
#     distances, indices = nbrs.kneighbors(emb_2021_scaled.cpu().numpy())
#     shifts = []
#     for i in range(len(emb_2021_scaled)):
#         neighbor_vectors = emb_2019[indices[i]]
#         target = emb_2021_scaled[i]
#         weights = 1.0 / (distances[i] + 1e-6)
#         weights = weights / weights.sum()
#         shift = torch.zeros_like(target)
#         for j, nbr in enumerate(neighbor_vectors):
#             shift += weights[j] * (nbr - target)
#         shifts.append(shift)
#     shifts = torch.stack(shifts)
#     emb_2021_aligned = emb_2021_scaled + shifts
#     return emb_2021_aligned





# def align_2021_to_2019(emb_2019, emb_2021,
#                                    alpha_bounds=1.0, eps=1e-6):

#     device = emb_2021.device
#     dtype  = emb_2021.dtype

#     emb19 = emb_2019.cpu().numpy()
#     emb21 = emb_2021.cpu().numpy()

#     # ----- GLOBAL bounds (NOT per-class, NOT label based) -----
#     min19 = emb19.min(axis=0)
#     max19 = emb19.max(axis=0)
#     min21 = emb21.min(axis=0)
#     max21 = emb21.max(axis=0)

#     range21 = max21 - min21
#     range19 = max19 - min19
#     range21[range21 == 0] = eps

#     # ----- Map all 21 → 19 blindly -----
#     normalized = (emb21 - min21) / range21
#     mapped = normalized * range19 + min19

#     # ----- Blend -----
#     emb21_out = (1.0 - alpha_bounds) * emb21 + alpha_bounds * mapped

#     return torch.tensor(emb21_out, dtype=dtype, device=device)



def align_2021_to_2019(emb_2019, labels_2019, emb_2021,
                      alpha_bounds=1.0, eps=1e-6):
    """
    Align emb_2021 to the global bounds of emb_2019.
    Signature accepts labels_2019 to match your call site, though labels are unused.
    """

    device = emb_2021.device if isinstance(emb_2021, torch.Tensor) else torch.device("cpu")
    dtype  = emb_2021.dtype if isinstance(emb_2021, torch.Tensor) else torch.float32

    # Ensure numpy 2D arrays (N x D). This avoids scalar results for min/max when N==1.
    emb19 = np.atleast_2d(emb_2019.cpu().numpy()) if isinstance(emb_2019, torch.Tensor) else np.atleast_2d(np.asarray(emb_2019))
    emb21 = np.atleast_2d(emb_2021.cpu().numpy()) if isinstance(emb_2021, torch.Tensor) else np.atleast_2d(np.asarray(emb_2021))

    # ----- GLOBAL bounds (NOT per-class, NOT label based) -----
    min19 = emb19.min(axis=0)
    max19 = emb19.max(axis=0)
    min21 = emb21.min(axis=0)
    max21 = emb21.max(axis=0)

    range21 = max21 - min21
    range19 = max19 - min19

    # make sure range21 is an array and replace zeros safely
    range21 = np.asarray(range21, dtype=float)
    range21[range21 == 0] = eps

    # ----- Map all 21 → 19 blindly -----
    normalized = (emb21 - min21) / range21
    mapped = normalized * range19 + min19

    # ----- Blend -----
    emb21_out = (1.0 - alpha_bounds) * emb21 + alpha_bounds * mapped

    # convert back to torch with same dtype/device as input emb_2021
    return torch.tensor(emb21_out, dtype=dtype, device=device)


# --- Dasheng classifier ---
import torch.nn as nn
from torch.nn.utils import spectral_norm

class DaShengClassifier(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.dasheng = base_model
        feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_DIR, trust_remote_code=True)
        dummy_waveform = torch.randn(16000)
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
            spectral_norm(torch.nn.Linear(hidden_size, 512), n_power_iterations=12),
            torch.nn.GELU(),
            torch.nn.Dropout(0.4),
            spectral_norm(torch.nn.Linear(512, 256),n_power_iterations=10),
            torch.nn.GELU(),
            torch.nn.Dropout(0.4),
            spectral_norm(torch.nn.Linear(256, 64),n_power_iterations=8),
            torch.nn.GELU(),
            torch.nn.Dropout(0.3),
            spectral_norm(torch.nn.Linear(64, 2), n_power_iterations=6)
        )
    def forward(self, input_values):
        outputs = self.dasheng(input_values=input_values)
        if hasattr(outputs, "hidden_states"):
            pooled = outputs.hidden_states.mean(dim=1)
        else:
            pooled = outputs.last_hidden_state.mean(dim=1)
        logits = self.classifier(pooled)
        return logits

def extract_embeddings_for_files(model, feature_extractor, file_list):
    embs = []
    for file_path in tqdm(file_list, desc="Extracting embeddings"):
        try:
            waveform, sr = torchaudio.load(file_path)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
            waveform = waveform.squeeze()
            if waveform.shape[0] < MAX_LEN:
                waveform = torch.cat([waveform, torch.zeros(MAX_LEN - waveform.shape[0])])
            else:
                waveform = waveform[:MAX_LEN]
            inputs = feature_extractor([waveform.cpu().numpy()], sampling_rate=SAMPLE_RATE, return_tensors="pt")
            input_values = inputs["input_values"].to(DEVICE)
            with torch.no_grad():
                outputs = model.dasheng(input_values=input_values)
                if hasattr(outputs, "hidden_states"):
                    emb = outputs.hidden_states.mean(dim=1)
                else:
                    emb = outputs.last_hidden_state.mean(dim=1)
            embs.append(emb.cpu())
        except Exception as e:
            embs.append(torch.zeros((1, model.classifier[1].in_features)))
    return torch.cat(embs, dim=0)

def gather_all_audio_files():
    audio_files = []
    for part in EVAL_PARTS:
        eval_dir = os.path.join(INFERENCE_ROOT, part, "ASVspoof2021_PA_eval", "flac")
        subset_file = os.path.join(INFERENCE_ROOT, part, "ASVspoof2021_PA_eval", "subset_cm.txt")
        print(f"Looking for audio in: {eval_dir}")
        print(f"Looking for subset file: {subset_file}")
        if not os.path.exists(subset_file):
            print(f"Subset file not found: {subset_file}")
            continue
        with open(subset_file, "r") as f:
            lines = f.readlines()
        valid_ids = set()
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 2:
                valid_ids.add(parts[1])
        for root, dirs, files in os.walk(eval_dir):
            for file in files:
                ext = os.path.splitext(file)[1]
                if ext.lower() in ['.flac', '.wav']:
                    audio_id = os.path.splitext(file)[0]
                    if audio_id in valid_ids:
                        full_path = os.path.join(root, file)
                        audio_files.append(full_path)
    return audio_files

# === Load Dasheng backbone and classifier head ===
feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_DIR, trust_remote_code=True)
base_model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True).to(DEVICE)
base_model.eval()
model = DaShengClassifier(base_model).to(DEVICE)
model.classifier.load_state_dict(torch.load(CLASSIFIER_PATH, map_location=DEVICE))
model.eval()

  # Set to False to resume from previous score.txt

def get_processed_files(score_file_path):
    processed = set()
    if os.path.exists(score_file_path):
        with open(score_file_path, 'r') as f:
            for line in f:
                fname = line.strip().split()[0]
                processed.add(fname)
    return processed

score_file_path = 'score.txt'
results = []
if NEW_RUN:
    score_file = open(score_file_path, 'w')
    processed_files = set()
else:
    processed_files = get_processed_files(score_file_path)
    score_file = open(score_file_path, 'a')

audio_files = gather_all_audio_files()
total_files = len(audio_files)
print(f"Total audio files found: {total_files}")

if not NEW_RUN:
    audio_files = [f for f in audio_files if os.path.splitext(os.path.basename(f))[0] not in processed_files]
    print(f"Resuming: {len(audio_files)} files left to process.")

if SKIP_FILES > 0:
    print(f"Skipping first {SKIP_FILES} files")
    audio_files = audio_files[SKIP_FILES:]

if LIMIT_FILES and len(audio_files) > FILE_LIMIT:
    print(f"Limiting to {FILE_LIMIT} files (from {len(audio_files)} total after skipping)")
    audio_files = audio_files[:FILE_LIMIT]
else:
    print(f"Processing all {len(audio_files)} files from subset after skipping")

batch_size_to_save = 500
processed_count = 0

def process_and_save_batches(audio_files, batch_size_to_save, process_fn, results, score_file, OUTPUT_CSV):
    total_files = len(audio_files)
    for batch_start in range(0, total_files, batch_size_to_save):
        time.sleep(1.5)
        batch_end = min(batch_start + batch_size_to_save, total_files)
        batch_files = audio_files[batch_start:batch_end]
        print(f"\nProcessing batch {batch_start} to {batch_end}...")
        process_fn(batch_files, results, score_file)
        pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
        score_file.flush()
        print(f"Saved {batch_end} results to {OUTPUT_CSV} and score.txt")

def process_files_standard(batch_files, results, score_file):
    for file_path in tqdm(batch_files, desc="Processing audio files"):
        filename = os.path.basename(file_path)
        try:
            waveform, sr = torchaudio.load(file_path)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
            waveform = waveform.squeeze()
            if waveform.shape[0] < MAX_LEN:
                waveform = torch.cat([waveform, torch.zeros(MAX_LEN - waveform.shape[0])])
            else:
                waveform = waveform[:MAX_LEN]
            inputs = feature_extractor([waveform.cpu().numpy()], sampling_rate=SAMPLE_RATE, return_tensors="pt")
            input_values = inputs["input_values"].to(DEVICE)
            with torch.no_grad():
                logits = model(input_values)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            spoof_prob, bonafide_prob = probs
            prediction = "bonafide" if bonafide_prob > 0.5 else "spoof"
            confidence = max(spoof_prob, bonafide_prob)
            results.append({
                'filename': filename,
                'prediction': prediction,
                'confidence': confidence,
                'spoof_prob': spoof_prob,
                'bonafide_prob': bonafide_prob
            })
            score_file.write(f"{filename.split('.')[0]} {bonafide_prob}\n")
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            results.append({
                'filename': filename,
                'prediction': 'ERROR',
                'confidence': 0.0,
                'spoof_prob': 0.0,
                'bonafide_prob': 0.0
            })
            score_file.write(f"{filename.split('.')[0]} 0.0\n")

def process_files_aligned(batch_files, results, score_file, emb_2019, labels_2019):
    emb_2021 = extract_embeddings_for_files(model, feature_extractor, batch_files)
    emb_2021_aligned = align_2021_to_2019(emb_2019, labels_2019, emb_2021)
    with torch.no_grad():
        logits = model.classifier(emb_2021_aligned.to(DEVICE))
        probs_all = torch.softmax(logits, dim=1).cpu().numpy()
    for i, file_path in enumerate(batch_files):
        filename = os.path.basename(file_path)
        spoof_prob, bonafide_prob = probs_all[i]
        prediction = "bonafide" if bonafide_prob > 0.5 else "spoof"
        confidence = max(spoof_prob, bonafide_prob)
        results.append({
            'filename': filename,
            'prediction': prediction,
            'confidence': confidence,
            'spoof_prob': spoof_prob,
            'bonafide_prob': bonafide_prob
        })
        score_file.write(f"{filename.split('.')[0]} {bonafide_prob}\n")

if ALIGN_EMBEDDINGS:
    # --- Load 2019 reference set ---
    entries_2019 = []
    with open(PROTOCOL_2019, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            file_id = parts[1]
            label_str = parts[-1]
            file_path = os.path.join(FLAC_2019, file_id + ".flac")
            if not os.path.exists(file_path):
                continue
            label = 1 if label_str == "bonafide" else 0
            entries_2019.append((file_path, label))
    bona = [e for e in entries_2019 if e[1] == 1]
    spoof = [e for e in entries_2019 if e[1] == 0]
    bona = bona[:SAMPLE_CAP_2019]
    spoof = spoof[:SAMPLE_CAP_2019*6]
    entries_2019 = bona + spoof
    random.shuffle(entries_2019)
    files_2019 = [e[0] for e in entries_2019]
    labels_2019 = torch.tensor([e[1] for e in entries_2019]).to(DEVICE)

    print("Extracting 2019 reference embeddings...")
    emb_2019 = extract_embeddings_for_files(model, feature_extractor, files_2019)
    print("Processing 2021 test files in batches...")
    process_and_save_batches(audio_files, batch_size_to_save, lambda batch, results, score_file: process_files_aligned(batch, results, score_file, emb_2019, labels_2019), results, score_file, OUTPUT_CSV)
else:
    print("standard inference without alignment...")
    process_and_save_batches(audio_files, batch_size_to_save, process_files_standard, results, score_file, OUTPUT_CSV)

score_file.close()

print("\n=== INFERENCE SUMMARY ===")
print(f"Files processed: {len(results)}")
prediction_counts = pd.DataFrame(results)['prediction'].value_counts()
print("\nPredictions:")
for pred, count in prediction_counts.items():
    print(f"  {pred}: {count} files ({(count/len(results))*100:.1f}%)")
print(f"\nAverage confidence: {pd.DataFrame(results)['confidence'].mean():.3f}")
print(f"\nResults saved to: {OUTPUT_CSV}")
print(f"Score file saved to: score.txt")