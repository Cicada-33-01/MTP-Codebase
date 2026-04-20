# Audio Liveness Detection using Speaker Disentanglement

**Major Technical Project (MTP) | IIT Madras | 2024–2025**  
Shiven Patel | Guide: Dr. Padmanabhan

## Overview

This project investigates audio liveness detection (anti-spoofing) on the
ASVspoof 2019 and ASVspoof 2021 Physical Access (PA) benchmarks.

MTP 1 established strong baselines using large pre-trained audio models.
MTP 2 explored speaker disentanglement and introduces a novel
**Direction Alignment** technique for cross-domain generalisation.

## Key Results

| System | ASVspoof 2019 PA EER | ASVspoof 2021 PA EER |
|---|---|---|
| CQCC-GMM (baseline) | 19.94% | 54.88% |
| RawNet2 (baseline) | 30.5% | 47.7% |
| MS-CLAP fine-tuned | **5.3%** | — |
| DaSHeng fine-tuned | **4.38%** | — |
| DaSHeng + ECAPA-TDNN | 4.52% | — |
| **Direction Alignment (ours)** | — | **25.4%** |

## Novel Contribution: Direction Alignment

See [`direction_alignment/README.md`](direction_alignment/README.md) for a full description.

In short: during early training on ASVspoof 2019, the bonafide–spoof direction
vector in DaSHeng's embedding space becomes highly aligned (cosine similarity → 1)
with the same direction computed on ASVspoof 2021. We exploit this by
KNN-shifting 2021 embeddings into the 2019 embedding space at inference time —
no 2021 training data required.

## Repository Structure

```
audio-liveness-detection/
├── baselines/
│   ├── cqcc_gmm/          CQCC-GMM baseline (ASVspoof 2021 official)
│   └── rawnet2/           RawNet2 baseline
├── models/
│   ├── dasheng_classifier.py
│   ├── ecapa_tdnn.py
│   └── dasheng_ecapa_classifier.py
├── training/
│   ├── train_dasheng.py
│   ├── train_dasheng_ecapa.py
│   ├── train_wav2vec2.py
│   └── train_msclap.py
├── evaluation/
│   ├── infer_dasheng.py
│   ├── infer_wav2vec2.py
│   ├── infer_msclap.py
│   ├── infer_msclap_2021.py
│   └── calc_eer.py
├── direction_alignment/   ← novel contribution
│   ├── README.md
│   ├── train_direction_alignment.py
│   ├── test_direction_alignment.py
│   └── test_wav2vec2_direction.py
├── visualization/
│   ├── tsne_dataset_comparison.py
│   ├── tsne_dasheng_speaker_enc.py
│   └── tsne_alignment_plot.py
├── utils/
│   ├── dataset.py
│   ├── data_utils.py
│   └── augmentation.py
├── experiments/           optional ablations
└── data/README.md         dataset download links
```

## Datasets

- [ASVspoof 2019](https://doi.org/10.7488/ds/2555) — ~210k utterances, 107 speakers (PA track)
- [ASVspoof 2021](https://www.asvspoof.org/index2021.html) — ~990k utterances, 48 speakers

Use the official train split for training, dev for validation, eval for testing.
Raw audio files are **not** stored in this repository.

## Requirements

```bash
pip install -r requirements.txt
```

Primary dependencies: PyTorch, torchaudio, Hugging Face Transformers, librosa, soundfile, pyroomacoustics.

## Usage

**Train DaSHeng with direction alignment monitoring:**
```bash
python training/train_dasheng.py \
    --protocol_2019 /path/to/ASVspoof2019_PA_cm_protocols/train.trn.txt \
    --flac_2019     /path/to/ASVspoof2019_PA_train/flac
```

**Evaluate on ASVspoof 2021 using direction alignment:**
```bash
python direction_alignment/test_direction_alignment.py \
    --checkpoint    /path/to/checkpoint.pt \
    --protocol_2021 /path/to/ASVspoof2021_PA_eval.txt \
    --flac_2021     /path/to/ASVspoof2021_PA_eval/flac \
    --protocol_2019 /path/to/ASVspoof2019_PA_eval.txt \
    --flac_2019     /path/to/ASVspoof2019_PA_eval/flac
```

**Calculate EER from a score file:**
```bash
python evaluation/calc_eer.py --scores scores.txt
```

## References

1. Kinnunen et al., "ASVspoof 2019," *Computer Speech & Language*, 2020. [arXiv](https://arxiv.org/pdf/1911.01601)
2. Yi et al., "ASVspoof 2021," arXiv:2210.02437, 2022. [arXiv](https://arxiv.org/abs/2210.02437)
3. Qian et al., "AutoVC," ICML 2019.
4. Yu et al., "MS-CLAP," Microsoft Research, 2022.
5. Baevski et al., "wav2vec 2.0," NeurIPS 2020.
6. Jung et al., "AASIST," ICASSP 2022. [arXiv](https://arxiv.org/pdf/2110.01200)
7. Liu et al., "Dasheng: Scaling up Audio Representations," 2024.
8. Desplanques et al., "ECAPA-TDNN," Interspeech 2020.
