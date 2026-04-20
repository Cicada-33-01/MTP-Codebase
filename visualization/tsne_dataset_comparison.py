import os
import numpy as np
import pandas as pd
import random
from torch.utils.data import Dataset
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import torch
from transformers import AutoModel, AutoFeatureExtractor

# === CONFIG ===
model_name = "mispeech/dasheng-0.6B"
sampling_rate = 16000
BATCH_SIZE = 8

PROTOCOL_FILES = [
    r"E:\big data\ASVspoof2021_PA_eval_part01\ASVspoof2021_PA_eval\subset_cm.txt",
]
FLAC_DIRS = [
    r"E:\big data\ASVspoof2021_PA_eval_part01\ASVspoof2021_PA_eval\flac",
]
REPLAY_WAV_ROOT = r"E:\big data\ReplayDF\wav"
PROTOCOL_2019 = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_cm_protocols\ASVspoof2019.PA.cm.train.trn.txt"
FLAC_2019 = r"E:\big data\archive\PA\PA\ASVspoof2019_PA_train\flac"

SAMPLE_CAP = 2000  # max samples per dataset

import pyroomacoustics as pra

def augment_with_pyroom(waveform, sr, room_dim=(6, 5, 3)):
    # waveform: torch.Tensor, shape [samples]
    # sr: int, sample rate
    # room_dim: tuple, room dimensions in meters
    source_pos = [np.random.uniform(1, room_dim[0]-1),
                  np.random.uniform(1, room_dim[1]-1),
                  np.random.uniform(1, room_dim[2]-1)]
    mic_pos = [np.random.uniform(1, room_dim[0]-1),
               np.random.uniform(1, room_dim[1]-1),
               np.random.uniform(1, room_dim[2]-1)]
    room = pra.ShoeBox(room_dim, fs=sr, max_order=12, absorption=np.random.uniform(0.2, 0.8))
    room.add_source(source_pos, signal=waveform.numpy())
    room.add_microphone_array(pra.MicrophoneArray(np.array([mic_pos]).T, room.fs))
    room.simulate()
    aug = room.mic_array.signals[0]
    return torch.tensor(aug, dtype=waveform.dtype)


# === DATASET ===
class UnifiedDataset(Dataset):
    def __init__(self, entries):
        self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        file_path, label, source = self.entries[idx]
        return file_path, label, source

# === PARSERS ===
def parse_asvspoof(protocol_files, flac_dirs):
    entries = []
    for proto_path in protocol_files:
        if not os.path.exists(proto_path):
            continue
        with open(proto_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 10:
                    continue
                file_id = parts[1]
                label_str = parts[9]
                label_value = 1 if label_str == 'bonafide' else 0
                source = "asv2021_bona" if label_value == 1 else "asv2021_spoof"
                for d in flac_dirs:
                    candidate = os.path.join(d, file_id + '.flac')
                    if os.path.exists(candidate):
                        entries.append((candidate, label_value, source))
                        break
    return entries

def parse_replaydf(replay_root):
    benign_entries = []
    for sub in os.listdir(replay_root):
        meta_path = os.path.join(replay_root, sub, "meta.csv")
        if not os.path.exists(meta_path): 
            continue
        df = pd.read_csv(meta_path, sep="|", header=None)
        df.columns = ["orig", "wav", "label", "arch", "lang", "mic", "spk", "uid"]
        df = df[df["label"] == "bona-fide"]
        for _, row in df.iterrows():
            wav_path = os.path.join("./ReplayDF/", row["wav"])
            if os.path.exists(wav_path):
                benign_entries.append((wav_path, 0, "replay_benign"))
    return benign_entries

def parse_asvspoof2019(protocol_path, flac_dir):
    entries = []
    with open(protocol_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            file_id = parts[1]
            label_str = parts[-1]
            file_path = os.path.join(flac_dir, file_id + ".flac")
            if not os.path.exists(file_path):
                continue

            if label_str == "spoof":
                entries.append((file_path, 0, "asv2019_spoof"))
            elif label_str == "bonafide":
                entries.append((file_path, 1, "asv2019_bona"))
    return entries

def parse_replaydf_true(male_dir, female_dir):
    entries = []
    if os.path.exists(male_dir):
        for f in os.listdir(male_dir):
            if f.endswith(".wav"):
                entries.append((os.path.join(male_dir, f), 1, "replay_true_male"))
    if os.path.exists(female_dir):
        for f in os.listdir(female_dir):
            if f.endswith(".wav"):
                entries.append((os.path.join(female_dir, f), 1, "replay_true_female"))
    return entries

# === MAIN ===
if __name__ == "__main__":
    # --- Parse datasets ---
    asv_entries = parse_asvspoof(PROTOCOL_FILES, FLAC_DIRS)
    replay_entries = parse_replaydf(REPLAY_WAV_ROOT)  # <--- Add ReplayDF parsing
    asv2019_entries = parse_asvspoof2019(PROTOCOL_2019, FLAC_2019)
    replay_true_entries = parse_replaydf_true(
        r"E:\big data\ReplayDF MILABS\en_US\by_book\male\elliot_miller\hunters_space\wavs",
        r"E:\big data\ReplayDF MILABS\en_US\by_book\female\judy_bieber\dorothy_and_wizard_oz\wavs"
    )

    # --- Print dataset sizes ---
    print(f"ASVspoof2021 entries: {len(asv_entries)}")
    print(f"ReplayDF benign entries: {len(replay_entries)}")
    print(f"ASVspoof2019 spoof entries: {len(asv2019_entries)}")
    print(f"ReplayDF true male+female entries: {len(replay_true_entries)}")

    # --- Subsample with caps ---
    def cap_sample(entries, cap=SAMPLE_CAP):
        return random.sample(entries, min(len(entries), cap))

    asv_entries = cap_sample(asv_entries, cap=1000)
    replay_entries = cap_sample(replay_entries, cap=0)  # <--- Set a cap for ReplayDF
    asv2019_entries = cap_sample(asv2019_entries, cap=0)
    replay_true_entries = cap_sample(replay_true_entries, cap=0)

    print(
        f"Subsampled: "
        f"{len(asv_entries)} ASV2021, "
        f"{len(replay_entries)} ReplayDF Benign, "
        f"{len(asv2019_entries)} ASV2019, "
        f"{len(replay_true_entries)} ReplayDF True"
    )

    # --- Control ratio for augmentation ---
    aug_bona = [e for e in asv2019_entries if e[1] == 1]
    aug_spoof = [e for e in asv2019_entries if e[1] == 0]

    # Double the number of bonafide samples
    aug_bona_2x = random.choices(aug_bona, k=3 * len(aug_bona))
    desired_spoof = int(len(aug_bona_2x) * 1.5)  # 60% spoof, 40% bona
    aug_spoof_sample = random.choices(aug_spoof, k=min(len(aug_spoof), desired_spoof))

    augmented_entries_2019 = []
    for file_path, label, source in aug_bona_2x + aug_spoof_sample:
        try:
            import torchaudio
            waveform, sr = torchaudio.load(file_path)
            waveform = waveform.mean(dim=0)
            if sr != sampling_rate:
                waveform = torchaudio.functional.resample(waveform, sr, sampling_rate)
            target_len = sampling_rate  # 1 second
            if waveform.size(0) < target_len:
                pad = target_len - waveform.size(0)
                waveform = torch.nn.functional.pad(waveform, (0, pad))
            else:
                waveform = waveform[:target_len]
            aug_waveform = augment_with_pyroom(waveform, sampling_rate)
            aug_path = file_path + ".aug.wav"
            torchaudio.save(aug_path, aug_waveform.unsqueeze(0), sampling_rate)
            aug_source = "aug2019_bona" if label == 1 else "aug2019_spoof"
            augmented_entries_2019.append((aug_path, label, aug_source))
        except Exception as e:
            print(f"  Skipped augmentation for {file_path}: {e}")
            continue

    # --- Merge all ---
    entries = asv_entries + replay_entries + asv2019_entries + replay_true_entries + augmented_entries_2019
    np.random.shuffle(entries)

    # --- Dataset ---
    dataset = UnifiedDataset(entries)

    # --- Get file paths and sources ---
    file_paths = []
    sources = []
    for i in range(len(dataset)):
        fp, _, src = dataset[i]
        file_paths.append(fp)
        sources.append(src)

    # --- Load Dasheng model ---
    print("Loading Dasheng model...")
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name, outputdim=None, trust_remote_code=True)
    model.eval()
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(DEVICE)

    # --- Embedding extraction ---
    print("Extracting embeddings...")
    all_embs = []
    valid_sources = []
    valid_paths = []
    for i in range(0, len(file_paths), BATCH_SIZE):
        batch_paths = file_paths[i:i+BATCH_SIZE]
        target_len = sampling_rate  # 1 second

        batch_waveforms = []
        for fp in batch_paths:
            try:
                import torchaudio
                waveform, sr = torchaudio.load(fp)
                if sr != sampling_rate:
                    waveform = torchaudio.functional.resample(waveform, sr, sampling_rate)
                waveform = waveform.mean(dim=0)
                # Pad or crop to target_len
                if waveform.size(0) < target_len:
                    pad = target_len - waveform.size(0)
                    waveform = torch.nn.functional.pad(waveform, (0, pad))
                else:
                    waveform = waveform[:target_len]
                batch_waveforms.append(waveform)
            except Exception as e:
                print(f"  Skipped file {fp}: {e}")
                continue
        if not batch_waveforms:
            continue
        batch_waveforms = torch.stack(batch_waveforms)

        try:
            inputs = feature_extractor(batch_waveforms, sampling_rate=sampling_rate, return_tensors="pt")
            for k in inputs:
                inputs[k] = inputs[k].to(DEVICE)
            with torch.no_grad():
                outputs = model(**inputs)
            # Use mean-pooled hidden states as embedding
            emb = outputs.hidden_states.mean(dim=1).cpu().numpy()
            all_embs.append(emb)
            valid_sources.extend(sources[i:i+len(batch_waveforms)])
            valid_paths.extend(batch_paths[:len(batch_waveforms)])
        except Exception as e:
            print(f"Error processing batch {batch_paths}: {e}")

    all_embs = np.vstack(all_embs)
    sources = valid_sources
    file_paths = valid_paths

    # --- Color map extended ---
    # --- Color map extended ---
    color_map = {
        "asv2021_bona": ("green", "ASV2021 Bonafide"),
        "asv2021_spoof": ("red", "ASV2021 Spoof"),
        "replay_benign": ("pink", "ReplayDF Benign"),
        "asv2019_spoof": ("purple", "ASV2019 Spoof"),
        "asv2019_bona": ("blue", "ASV2019 Bonafide"),
        "replay_true_male": ("orange", "ReplayDF True Male"),
        "replay_true_female": ("cyan", "ReplayDF True Female"),
    }

    # --- Run t-SNE ---
    tsne = TSNE(n_components=2, perplexity=30, learning_rate=200, random_state=42)
    reduced = tsne.fit_transform(all_embs)

    # --- Plot ---
    plt.figure(figsize=(9, 7))
    for src, (c, label) in color_map.items():
        mask = [s == src for s in sources]  # <-- use 'sources' here
        if any(mask):
            plt.scatter(reduced[mask, 0], reduced[mask, 1], c=c, label=label, alpha=0.6)
        else:
            plt.scatter([], [], c=c, label=label)

    plt.title("t-SNE: Bonafide vs Spoof Sources")
    plt.legend()
    plt.show()
    plt.savefig("tsne_bona_vs_spoof_extended.png")
    plt.close()