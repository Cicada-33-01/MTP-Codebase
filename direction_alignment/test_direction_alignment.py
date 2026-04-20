import os
import numpy as np
import random
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
from transformers import AutoFeatureExtractor, AutoModel
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import classification_report
from torch.nn.utils import spectral_norm

random.seed(43)
np.random.seed(43)
torch.manual_seed(43)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(43)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# === CONFIG ===
SAMPLE_RATE = 16000
BATCH_SIZE = 64
AUDIO_SECONDS = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

MODEL_NAME = "mispeech/dasheng-base"
MODEL_DIR = "dasheng_classifier_epoch_eval_8"  

CLASSIFIER_PATH = "dasheng_classifier_head_epoch_eval_8.pt"  
# MODEL_DIR = r"D:\Samsung Research paper HELL YEAH\BEST 2021 models\25.5eer 0.69tdcf\dasheng_classifier_epoch_eval_4"
# CLASSIFIER_PATH = r"D:\Samsung Research paper HELL YEAH\BEST 2021 models\25.5eer 0.69tdcf\dasheng_classifier_head_epoch_eval_4.pt"

PROTOCOL_2019 = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.eval.trl.txt"
FLAC_2019 = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_eval\flac"
PROTOCOL_2021 = r"E:\big data\ASVspoof2021_PA_eval_part01\ASVspoof2021_PA_eval\subset_cm.txt"
FLAC_2021 = r"E:\big data\ASVspoof2021_PA_eval_part01\ASVspoof2021_PA_eval\flac"

SAMPLE_CAP = 200
SAMPLE_CAP_2019 = 100

def compute_direction_vector(embeddings, labels):
    spoof_mask = labels == 0
    bona_mask = labels == 1
    spoof_center = embeddings[spoof_mask].mean(dim=0)
    bona_center = embeddings[bona_mask].mean(dim=0)
    direction = bona_center - spoof_center
    return direction / torch.norm(direction)

def direction_alignment_score(dir_2019, dir_2021):
    cos_sim = torch.nn.functional.cosine_similarity(dir_2019.unsqueeze(0), dir_2021.unsqueeze(0))
    return cos_sim.item()


def extract_embeddings(model, loader, feature_extractor):
    model.eval()
    all_embs = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            waveforms, labels = batch
            waveforms = waveforms.cpu()
            inputs = feature_extractor([w.cpu().numpy() for w in waveforms],
                                       sampling_rate=SAMPLE_RATE,
                                       return_tensors="pt")
            input_values = inputs["input_values"].to(DEVICE)
            outputs = model.dasheng(input_values=input_values)
            hidden = outputs.hidden_states  # (B, T, D)
            mean = hidden.mean(dim=1)
            emb = mean
            all_embs.append(emb)
            all_labels.extend(labels)
    return torch.cat(all_embs, dim=0), torch.tensor(all_labels).to(DEVICE)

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
            torch.nn.Dropout(0.2),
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
    if waveforms.ndim == 3 and waveforms.shape[1] == 1:
        waveforms = waveforms.squeeze(1)
    return waveforms, torch.tensor(labels)

def cap_sample(entries, cap):
    bona = [e for e in entries if e[1] == 1]
    spoof = [e for e in entries if e[1] == 0]
    return random.sample(bona, min(len(bona), cap)) + \
           random.sample(spoof, min(len(spoof), (6*cap)))

def align_2021_to_2019(emb_2019, labels_2019, emb_2021, k_neighbors=2):
    emb_2019_np = emb_2019.cpu().numpy()
    emb_2021_np = emb_2021.cpu().numpy()
    min_2019 = emb_2019_np.min(axis=0)
    max_2019 = emb_2019_np.max(axis=0)
    min_2021 = emb_2021_np.min(axis=0)
    max_2021 = emb_2021_np.max(axis=0)
    range_2019 = max_2019 - min_2019
    range_2021 = max_2021 - min_2021
    range_2021[range_2021 == 0] = 1e-6
    emb_2021_scaled = np.zeros_like(emb_2021_np)
    for dim in range(emb_2021_np.shape[1]):
        normalized = (emb_2021_np[:, dim] - min_2021[dim]) / range_2021[dim]
        emb_2021_scaled[:, dim] = normalized * range_2019[dim] + min_2019[dim]
    emb_2021_scaled = torch.tensor(emb_2021_scaled).to(emb_2021.device)
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=k_neighbors).fit(emb_2019_np)
    distances, indices = nbrs.kneighbors(emb_2021_scaled.cpu().numpy())
    shifts = []
    for i in range(len(emb_2021_scaled)):
        neighbor_vectors = emb_2019[indices[i]]
        target = emb_2021_scaled[i]
        weights = 1.0 / (distances[i] + 1e-6)
        weights = weights / weights.sum()
        shift = torch.zeros_like(target)
        for j, nbr in enumerate(neighbor_vectors):
            shift += weights[j] * (nbr - target)
        shifts.append(shift)
    shifts = torch.stack(shifts)
    emb_2021_aligned = emb_2021_scaled + shifts
    return emb_2021_aligned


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



def visualize_alignment_tsne(emb_2019, labels_2019, emb_2021, emb_2021_aligned, labels_2021):
    emb_2019_np = emb_2019.cpu().numpy()
    emb_2021_np = emb_2021.cpu().numpy()
    emb_2021_aligned_np = emb_2021_aligned.cpu().numpy()
    labels_2019_np = labels_2019.cpu().numpy()
    labels_2021_np = labels_2021.cpu().numpy()
    combined_before = np.vstack([emb_2019_np, emb_2021_np])
    combined_after = np.vstack([emb_2019_np, emb_2021_aligned_np])
    labels_combined = np.concatenate([labels_2019_np, labels_2021_np])
    dataset_labels = np.array(['2019']*len(labels_2019_np) + ['2021']*len(labels_2021_np))
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_before = tsne.fit_transform(combined_before)
    tsne_after = tsne.fit_transform(combined_after)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
    markers = {'2019': 'o', '2021': '^'}
    colors = {(0, '2019'): 'red', (1, '2019'): 'blue',
              (0, '2021'): 'orangered', (1, '2021'): 'cornflowerblue'}
    labels = {(0, '2019'): 'Spoof 2019', (1, '2019'): 'Bonafide 2019',
              (0, '2021'): 'Spoof 2021', (1, '2021'): 'Bonafide 2021'}
    for label in [0, 1]:
        for dataset in ['2019', '2021']:
            mask = (labels_combined == label) & (dataset_labels == dataset)
            ax1.scatter(tsne_before[mask, 0], tsne_before[mask, 1],
                       c=colors[(label, dataset)],
                       marker=markers[dataset],
                       label=labels[(label, dataset)],
                       alpha=0.7)
    ax1.set_title('Before Alignment')
    ax1.legend()
    for label in [0, 1]:
        for dataset in ['2019', '2021']:
            mask = (labels_combined == label) & (dataset_labels == dataset)
            ax2.scatter(tsne_after[mask, 0], tsne_after[mask, 1],
                       c=colors[(label, dataset)],
                       marker=markers[dataset],
                       label=labels[(label, dataset)],
                       alpha=0.7)
    ax2.set_title('After Alignment')
    ax2.legend()
    plt.suptitle('t-SNE Visualization of Dataset Alignment', fontsize=14)
    plt.tight_layout()
    plt.savefig('tsne_alignment_comparison_dasheng.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    max_len = SAMPLE_RATE * AUDIO_SECONDS

    # Load and prepare datasets
    entries_2019 = parse_asvspoof2019(PROTOCOL_2019, FLAC_2019)
    entries_2019 = cap_sample(entries_2019, SAMPLE_CAP_2019)
    random.shuffle(entries_2019)

    entries_2021 = parse_asvspoof2021(PROTOCOL_2021, FLAC_2021)
    entries_2021 = cap_sample(entries_2021, SAMPLE_CAP)

    eval_2019_dataset = ASVDataset(entries_2019, max_len)
    eval_2021_dataset = ASVDataset(entries_2021, max_len)

    eval_2019_loader = DataLoader(eval_2019_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate)
    eval_2021_loader = DataLoader(eval_2021_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate)

    # --- Load trained Dasheng backbone and feature extractor ---
    feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    base_model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = DaShengClassifier(base_model).to(DEVICE)
    model.eval()

    # --- Load classifier head ---
    model.classifier.load_state_dict(torch.load(CLASSIFIER_PATH, map_location=DEVICE))

    # --- Extract embeddings ---
    emb_2019, labels_2019 = extract_embeddings(model, eval_2019_loader, feature_extractor)
    emb_2021, labels_2021 = extract_embeddings(model, eval_2021_loader, feature_extractor)

    # --- Classify 2021 embeddings WITHOUT alignment ---
    logits_noalign = model.classifier(emb_2021)
    preds_noalign = logits_noalign.argmax(dim=1)
    acc_noalign = (preds_noalign == labels_2021).float().mean()
    print(f"\nClassification accuracy on 2021 (NO alignment): {acc_noalign:.4f}")
    print("Classification report (NO alignment):")
    print(classification_report(labels_2021.cpu().numpy(), preds_noalign.cpu().numpy(), digits=4))

    # --- Align 2021 embeddings to 2019 ---
    print("\nAligning 2021 embeddings to 2019 space...")
    emb_2021_aligned = align_2021_to_2019(emb_2019, labels_2019, emb_2021)
#     emb_2021_aligned = align_2021_to_2019(
#     emb_2019=emb_2019,
#     emb_2021=emb_2021,
# )


    # --- Classify aligned 2021 embeddings ---
    logits = model.classifier(emb_2021_aligned)
    preds = logits.argmax(dim=1)
    acc = (preds == labels_2021).float().mean()
    print(f"\nClassification accuracy on aligned 2021: {acc:.4f}")
    print("Classification report (WITH alignment):")
    print(classification_report(labels_2021.cpu().numpy(), preds.cpu().numpy(), digits=4))



    logits_noalign = model.classifier(emb_2021)
    preds_noalign = logits_noalign.argmax(dim=1)
    acc_noalign = (preds_noalign == labels_2021).float().mean()
    print(f"\nClassification accuracy on 2021 (NO alignment): {acc_noalign:.4f}")
    print("Classification report (NO alignment):")
    print(classification_report(labels_2021.cpu().numpy(), preds_noalign.cpu().numpy(), digits=4))

    # === NEW: Re-check only those predicted as BONAFIDE (weeding step) ===
    # indices predicted as bonafide by the no-align classifier
    bona_idx = (preds_noalign == 1).nonzero(as_tuple=True)[0]

    if len(bona_idx) == 0:
        print("No samples were predicted bonafide by the no-alignment classifier; skipping re-check.")
        final_preds = preds_noalign.clone()
    else:
        # extract only the embeddings that were predicted bonafide
        emb_2021_bona = emb_2021[bona_idx]

        # align ONLY that subset to 2019 (use the same align_2021_to_2019 function)
        emb_2021_bona_aligned = align_2021_to_2019(emb_2019, labels_2019, emb_2021_bona)

        # classify the aligned subset
        logits_bona_aligned = model.classifier(emb_2021_bona_aligned)
        preds_bona_aligned = logits_bona_aligned.argmax(dim=1)

        # build the final predictions: keep original spoofs, replace bonafide preds with re-check preds
        final_preds = preds_noalign.clone()
        final_preds[bona_idx] = preds_bona_aligned.to(final_preds.device)
        # print(final_preds)
        # diagnostics: how many of the original bonafide predictions were flipped to spoof
        orig_bona_labels = labels_2021[bona_idx]
        flips_to_spoof = ((preds_noalign[bona_idx] == 1) & (preds_bona_aligned.to(preds_noalign.device) == 0)).sum().item()
        kept_bona = ((preds_noalign[bona_idx] == 1) & (preds_bona_aligned.to(preds_noalign.device) == 1)).sum().item()
        print(f"\nRe-check on {len(bona_idx)} predicted-bonafide samples:")
        print(f"  - Kept as bonafide after re-check : {kept_bona}")
        print(f"  - Re-classified as spoof after re-check: {flips_to_spoof}")

    # final combined accuracy / report
    acc_final = (final_preds == labels_2021).float().mean()
    print(f"\nCombined classification accuracy (weeding + re-check): {acc_final:.4f}")
    print("Combined classification report (weeding -> alignment re-check on bonafide preds):")
    print(classification_report(labels_2021.cpu().numpy(), final_preds.cpu().numpy(), digits=4))

    # --- Visualize alignment with t-SNE ---
    visualize_alignment_tsne(emb_2019, labels_2019, emb_2021, emb_2021_aligned, labels_2021)

if __name__ == "__main__":
    main()