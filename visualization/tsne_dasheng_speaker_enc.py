import os
os.environ["SPEECHBRAIN_LOCAL_DOWNLOAD_STRATEGY"] = "copy"
import shutil
import numpy as np
import pandas as pd
import random
from torch.utils.data import Dataset
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize
import matplotlib.pyplot as plt
import torch
import torchaudio
from transformers import AutoModel, AutoFeatureExtractor
import speechbrain
import speechbrain.utils.fetching as sb_fetching
from pathlib import Path

# --- Monkey-patch SpeechBrain to force copy instead of symlink ---
def copy_instead_of_symlink(src, dst, strategy):
    """Force copy file instead of symlinking to avoid Windows privilege errors."""
    dst = Path(dst)
    src = Path(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    shutil.copy2(src, dst)
    return dst

sb_fetching.link_with_strategy = copy_instead_of_symlink

# --- Set local SpeechBrain model directory (manually downloaded) ---
local_sb_model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'pretrained_models', 'spkrec-ecapa-voxceleb'))
if not os.path.exists(local_sb_model_dir):
    raise FileNotFoundError(f"Local SpeechBrain ECAPA-TDNN model directory not found: {local_sb_model_dir}\nPlease ensure you have downloaded and extracted the model as instructed.")

# SpeechBrain's from_hparams() tries to fetch/load a Python module file (default: custom.py).
# The ECAPA repo doesn't need custom code for inference, but the loader still expects the file.
custom_py_path = os.path.join(local_sb_model_dir, "custom.py")
if not os.path.exists(custom_py_path):
    with open(custom_py_path, "w", encoding="utf-8") as f:
        f.write("# Auto-created to satisfy SpeechBrain from_hparams() on Windows.\n")

from speechbrain.inference.speaker import EncoderClassifier

# === CONFIG ===
dasheng_model_name = "mispeech/dasheng-0.6B"
sampling_rate = 16000
BATCH_SIZE = 8

# === FUSION / BALANCING ===
# If you just concatenate raw embeddings, the 1280-D Dasheng block can dominate distances.
# This section makes the two blocks contribute more equally.
USE_PCA_BEFORE_CONCAT = True
PCA_DIM_EACH = 192 # set same dim for both blocks (e.g., 128, 192, 256)
L2_NORMALIZE_BLOCKS = True
STANDARDIZE_BLOCKS = False
WEIGHT_DASHENG = 1.0
WEIGHT_SPEAKER = 1.0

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


def load_and_preprocess_audio(file_path, target_sr=16000, target_len=16000):
    """Load audio file and preprocess to target sample rate and length."""
    waveform, sr = torchaudio.load(file_path)
    waveform = waveform.mean(dim=0)  # Convert to mono
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    # Pad or crop to target_len
    if waveform.size(0) < target_len:
        pad = target_len - waveform.size(0)
        waveform = torch.nn.functional.pad(waveform, (0, pad))
    else:
        waveform = waveform[:target_len]
    return waveform


# === MAIN ===
if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    # --- Parse datasets ---
    asv_entries = parse_asvspoof(PROTOCOL_FILES, FLAC_DIRS)
    replay_entries = parse_replaydf(REPLAY_WAV_ROOT)
    asv2019_entries = parse_asvspoof2019(PROTOCOL_2019, FLAC_2019)
    replay_true_entries = parse_replaydf_true(
        r"E:\big data\ReplayDF MILABS\en_US\by_book\male\elliot_miller\hunters_space\wavs",
        r"E:\big data\ReplayDF MILABS\en_US\by_book\female\judy_bieber\dorothy_and_wizard_oz\wavs"
    )

    # --- Print dataset sizes ---
    print(f"ASVspoof2021 entries: {len(asv_entries)}")
    print(f"ReplayDF benign entries: {len(replay_entries)}")
    print(f"ASVspoof2019 entries: {len(asv2019_entries)}")
    print(f"ReplayDF true male+female entries: {len(replay_true_entries)}")

    # --- Subsample with caps ---
    def cap_sample(entries, cap=SAMPLE_CAP):
        return random.sample(entries, min(len(entries), cap))

    asv_entries = cap_sample(asv_entries, cap=1000)
    replay_entries = cap_sample(replay_entries, cap=0)
    asv2019_entries = cap_sample(asv2019_entries, cap=1000)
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

    aug_bona_2x = random.choices(aug_bona, k=3 * len(aug_bona)) if aug_bona else []
    desired_spoof = int(len(aug_bona_2x) * 1.5)
    aug_spoof_sample = random.choices(aug_spoof, k=min(len(aug_spoof), desired_spoof)) if aug_spoof else []

    augmented_entries_2019 = []
    for file_path, label, source in aug_bona_2x + aug_spoof_sample:
        try:
            waveform = load_and_preprocess_audio(file_path, sampling_rate, sampling_rate)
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
    dasheng_extractor = AutoFeatureExtractor.from_pretrained(dasheng_model_name, trust_remote_code=True)
    dasheng_model = AutoModel.from_pretrained(dasheng_model_name, outputdim=None, trust_remote_code=True)
    dasheng_model.eval()
    dasheng_model = dasheng_model.to(DEVICE)

    # --- Load Speaker Encoder (ECAPA-TDNN from SpeechBrain) ---
    print("Loading Speaker Encoder (ECAPA-TDNN)...")
    speaker_encoder = EncoderClassifier.from_hparams(
        source=local_sb_model_dir,
        savedir=local_sb_model_dir,
        run_opts={"device": DEVICE},
        overrides={
            # Crucial: prevents any HF fetch by making paths like
            # <pretrained_path>/embedding_model.ckpt resolve locally.
            "pretrained_path": local_sb_model_dir.replace("\\", "/"),
        },
    )

    # --- Embedding extraction ---
    print("Extracting combined embeddings (Dasheng + Speaker Encoder)...")
    all_dasheng_embs = []
    all_speaker_embs = []
    valid_sources = []
    valid_paths = []
    
    target_len = sampling_rate  # 1 second

    for i in range(0, len(file_paths), BATCH_SIZE):
        batch_paths = file_paths[i:i+BATCH_SIZE]
        batch_sources = sources[i:i+BATCH_SIZE]

        batch_waveforms = []
        batch_valid_indices = []
        
        for j, fp in enumerate(batch_paths):
            try:
                waveform = load_and_preprocess_audio(fp, sampling_rate, target_len)
                batch_waveforms.append(waveform)
                batch_valid_indices.append(j)
            except Exception as e:
                print(f"  Skipped file {fp}: {e}")
                continue
        
        if not batch_waveforms:
            continue
        
        batch_waveforms_tensor = torch.stack(batch_waveforms)

        try:
            # === Dasheng Embeddings ===
            dasheng_inputs = dasheng_extractor(
                batch_waveforms_tensor, 
                sampling_rate=sampling_rate, 
                return_tensors="pt"
            )
            for k in dasheng_inputs:
                dasheng_inputs[k] = dasheng_inputs[k].to(DEVICE)
            
            with torch.no_grad():
                dasheng_outputs = dasheng_model(**dasheng_inputs)
            # Mean-pooled hidden states as embedding
            dasheng_emb = dasheng_outputs.hidden_states.mean(dim=1).cpu().numpy()

            # === Speaker Encoder Embeddings (ECAPA-TDNN) ===
            # SpeechBrain expects waveforms on correct device
            batch_waveforms_device = batch_waveforms_tensor.to(DEVICE)
            with torch.no_grad():
                speaker_emb = speaker_encoder.encode_batch(batch_waveforms_device)
            speaker_emb = speaker_emb.squeeze(1).cpu().numpy()

            # Store embeddings
            all_dasheng_embs.append(dasheng_emb)
            all_speaker_embs.append(speaker_emb)
            
            for idx in batch_valid_indices:
                valid_sources.append(batch_sources[idx])
                valid_paths.append(batch_paths[idx])

        except Exception as e:
            print(f"Error processing batch starting at {i}: {e}")
            import traceback
            traceback.print_exc()

    # --- Stack embeddings ---
    all_dasheng_embs = np.vstack(all_dasheng_embs)
    all_speaker_embs = np.vstack(all_speaker_embs)

    print(f"Dasheng embedding shape (raw): {all_dasheng_embs.shape}")
    print(f"Speaker encoder embedding shape (raw): {all_speaker_embs.shape}")

    # --- Balance the two blocks before concatenation ---
    X_d = all_dasheng_embs
    X_s = all_speaker_embs

    if L2_NORMALIZE_BLOCKS:
        X_d = normalize(X_d, norm="l2", axis=1)
        X_s = normalize(X_s, norm="l2", axis=1)

    if USE_PCA_BEFORE_CONCAT:
        d_dim = min(PCA_DIM_EACH, X_d.shape[1])
        s_dim = min(PCA_DIM_EACH, X_s.shape[1])
        X_d = PCA(n_components=d_dim, random_state=42).fit_transform(X_d)
        X_s = PCA(n_components=s_dim, random_state=42).fit_transform(X_s)
        print(f"Dasheng embedding shape (PCA): {X_d.shape}")
        print(f"Speaker encoder embedding shape (PCA): {X_s.shape}")

    if STANDARDIZE_BLOCKS:
        X_d = StandardScaler(with_mean=True, with_std=True).fit_transform(X_d)
        X_s = StandardScaler(with_mean=True, with_std=True).fit_transform(X_s)

    X_d = X_d * WEIGHT_DASHENG
    X_s = X_s * WEIGHT_SPEAKER

    combined_embs = np.concatenate([X_d, X_s], axis=1)
    print(f"Combined embedding shape (balanced): {combined_embs.shape}")
    
    sources = valid_sources
    file_paths = valid_paths

    # --- Color map extended ---
    color_map = {
        "asv2021_bona": ("green", "ASV2021 Bonafide"),
        "asv2021_spoof": ("red", "ASV2021 Spoof"),
        "replay_benign": ("pink", "ReplayDF Benign"),
        "asv2019_spoof": ("purple", "ASV2019 Spoof"),
        "asv2019_bona": ("blue", "ASV2019 Bonafide"),
        "replay_true_male": ("orange", "ReplayDF True Male"),
        "replay_true_female": ("cyan", "ReplayDF True Female"),
        "aug2019_bona": ("lime", "Aug2019 Bonafide"),
        "aug2019_spoof": ("magenta", "Aug2019 Spoof"),
    }

    # --- Run t-SNE ---
    print("Running t-SNE on combined embeddings...")
    tsne = TSNE(n_components=2, perplexity=30, learning_rate=200, random_state=42)
    reduced = tsne.fit_transform(combined_embs)

    # --- Plot ---
    plt.figure(figsize=(12, 9))
    for src, (c, label) in color_map.items():
        mask = [s == src for s in sources]
        if any(mask):
            plt.scatter(reduced[mask, 0], reduced[mask, 1], c=c, label=label, alpha=0.6, s=20)
        else:
            plt.scatter([], [], c=c, label=label)

    plt.title("t-SNE: Dasheng + ECAPA-TDNN Speaker Encoder (Concatenated)")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.legend(loc='upper right', fontsize=8)
    plt.tight_layout()
    plt.savefig("tsne_dasheng_speaker_encoder_combined.png", dpi=150)
    plt.show()
    plt.close()
    
    print("Done! Saved to tsne_dasheng_speaker_encoder_combined.png")
