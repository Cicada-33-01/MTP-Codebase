import numpy as np
from sklearn.metrics import roc_curve
import os

# Paths
score_file = r"formal_score_2021.txt"
meta_file = r"D:\Samsung Research paper HELL YEAH\code\2021-main\2021-main\eval-package\keys\PA\CM\ORIG_trial_metadata.txt"

# Step 1: Load scores into a dict
scores = {}
with open(score_file, "r") as f:
    for line in f:
        utt_id, score = line.strip().split()
        utt_id = utt_id.replace('.flac', '')  # Remove .flac extension
        scores[utt_id] = float(score)

# Step 2: Load metadata and match with scores
y_true = []
y_score = []
with open(meta_file, "r") as f:
    for line in f:
        parts = line.strip().split()
        utt_id = parts[1]   # 2nd column = utterance ID (like PA_E_1000235)
        label = parts[-3]   # "spoof" or "bonafide" (3rd last column)

        if utt_id in scores:
            y_score.append(scores[utt_id])
            y_true.append(1 if label == "bonafide" else 0)  # 1=bonafide, 0=spoof

y_true = np.array(y_true)
y_score = np.array(y_score)

if len(y_true) == 0 or len(y_score) == 0:
    print("No matching utterance IDs found between score file and metadata. Check your input files!")
    exit(1)

# Step 3: Compute EER
fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
fnr = 1 - tpr
eer_threshold = thresholds[np.nanargmin(np.absolute((fnr - fpr)))]
eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]

print("EER: {:.4f}".format(eer))
print("EER Threshold: {:.4f}".format(eer_threshold))

# Step 4: Dumb classifier (threshold at 0.5)
dumb_pred = np.where(y_score < 0.4, 0, 1)  # 0=spoof, 1=bonafide
accuracy = np.mean(dumb_pred == y_true)
print("Dumb classifier accuracy (threshold 0.5): {:.4f}".format(accuracy))

# Step 5: Compute min tDCF (simple version, not official ASVspoof)
Ptar = 0.5
Pnon = 0.0
Pspoof = 0.5
Cmiss = 1
Cfa = 1
Cfa_spoof = 1

min_tdcf = None
tdcf_list = []
for miss, fa in zip(fnr, fpr):
    tdcf = (Cmiss * Ptar * miss + Cfa * Pspoof * fa) / min(Cmiss * Ptar, Cfa * Pspoof)
    tdcf_list.append(tdcf)
min_tdcf = np.min(tdcf_list)
print("min tDCF (simple): {:.4f}".format(min_tdcf))

num_bonafide = np.sum(y_true == 1)
num_spoof = np.sum(y_true == 0)
total = len(y_true)
print("Bonafide: {:.2f}% ({} samples)".format(100 * num_bonafide / total, num_bonafide))
print("Spoof: {:.2f}% ({} samples)".format(100 * num_spoof / total, num_spoof))