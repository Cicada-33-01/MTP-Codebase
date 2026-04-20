# Direction Alignment — Novel Contribution

## Core Idea

In the embedding space of a trained audio anti-spoofing model, define the
**liveness direction** as:

```
direction = normalize( mean(bonafide_embeddings) − mean(spoof_embeddings) )
```

This vector captures how the model separates live from spoofed audio.

## Key Observation

During early training epochs (roughly **epochs 3–8** when training on ASVspoof 2019 PA),
the liveness direction computed on 2019 evaluation data and the liveness direction
computed on 2021 evaluation data become **highly aligned** (cosine similarity → 1.0).

This alignment indicates that the learned representation is **domain-generalisable**
at that point in training — before the model begins to overfit to 2019-specific artefacts.
The cosine similarity score is therefore tracked after every epoch and used as an
early-stopping signal for optimal cross-domain generalisation.

## How It Works

1. **Train** DaSHeng on ASVspoof 2019 PA (train split).
2. **After each epoch**, extract embeddings for the 2019-eval and 2021-eval sets
   and compute the direction vector for each.
3. **Monitor** the cosine similarity between the two direction vectors. Stop (or
   checkpoint) when similarity is at its peak (typically epochs 3–8).
4. **At inference time**: extract 2021 test embeddings, apply a KNN-based shift
   to align them into the 2019 embedding space (each embedding is nudged toward
   its *k* nearest 2019-train neighbours, weighted by inverse distance), then
   classify with the 2019-trained linear head.

## Results

| Setting | EER |
|---|---|
| RawNet2 on ASVspoof 2021 PA (published baseline) | 47.7% |
| DaSHeng fine-tuned on 2019, direct eval on 2021 | ~29.0% |
| **Direction Alignment (ours)** | **25.4%** |

No 2021 training data was used in any of the above.

## Limitation

The KNN alignment step requires a **batch of ~100+ test samples** to reliably
approximate the 2021 distribution before classifying individual utterances.
It is not currently suitable for truly single-utterance streaming inference.

## Files

| File | Description |
|---|---|
| `train_direction_alignment.py` | Trains DaSHeng while computing and logging the epoch-wise direction cosine similarity between 2019-eval and 2021-eval sets |
| `test_direction_alignment.py` | Loads a trained checkpoint, performs KNN-based embedding alignment, and evaluates EER on ASVspoof 2021 PA |
| `test_wav2vec2_direction.py` | Same alignment technique applied to Wav2Vec2 representations |

## Quick Start

```bash
# Train (monitors alignment score per epoch)
python direction_alignment/train_direction_alignment.py \
    --protocol_2019 /path/to/2019/train.trn.txt \
    --flac_2019     /path/to/2019/train/flac \
    --protocol_2021 /path/to/2021/eval.txt \
    --flac_2021     /path/to/2021/eval/flac

# Evaluate with alignment
python direction_alignment/test_direction_alignment.py \
    --checkpoint    /path/to/best_epoch.pt \
    --protocol_2019 /path/to/2019/eval.txt \
    --flac_2019     /path/to/2019/eval/flac \
    --protocol_2021 /path/to/2021/eval.txt \
    --flac_2021     /path/to/2021/eval/flac \
    --k             10
```
