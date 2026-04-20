import os
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
import librosa
from torch.utils.data import Dataset
import torchaudio   # <-- added


___author__ = "Hemlata Tak"
__email__ = "tak@eurecom.fr"


def genSpoof_list(dir_meta, is_train=False, is_eval=False):
    d_meta = {}
    file_list = []
    with open(dir_meta, 'r') as f:
        l_meta = f.readlines()

    if is_train:
        count = 1
        for line in l_meta:
            count += 1
            if count % 100 == 0:
                print("t", count)

            parts = line.strip().split()
            # New format: [0]=speaker, [1]=key, [2]='-', [3]=label, [4:]=extra info
            key, label = parts[1], parts[3]

            file_list.append(key)
            d_meta[key] = 1 if label == 'bonafide' else 0
        return d_meta, file_list

    elif is_eval:
        for line in l_meta:
            parts = line.strip().split()
            if len(parts) > 1:
                key = parts[1]   # utterance ID is always 2nd column
                file_list.append(key)
        return file_list

    else:  # dev/test
        for line in l_meta:
            parts = line.strip().split()
            key, label = parts[1], parts[3]

            file_list.append(key)
            d_meta[key] = 1 if label == 'bonafide' else 0
        return d_meta, file_list


# def genSpoof_list(dir_meta, is_train=False, is_eval=False):
#     d_meta = {}
#     file_list = []
#     with open(dir_meta, 'r') as f:
#         l_meta = f.readlines()

#     if is_train:
#         count = 1
#         for line in l_meta:
#             count += 1
#             if count % 100 == 0:
#                 print("t", count)
#             parts = line.strip().split()
#             _, key, _, _, label = parts[0], parts[1], parts[2], parts[3], parts[4]
#             file_list.append(key)
#             d_meta[key] = 1 if label == 'bonafide' else 0
#         return d_meta, file_list

#     elif is_eval:
#         for line in l_meta:
#             parts = line.strip().split()
#             if len(parts) > 1:
#                 key = parts[1]   # only the utterance ID
#                 file_list.append(key)
#         return file_list

#     else:  # dev/test
#         for line in l_meta:
#             parts = line.strip().split()
#             _, key, _, _, label = parts[0], parts[1], parts[2], parts[3], parts[4]
#             file_list.append(key)
#             d_meta[key] = 1 if label == 'bonafide' else 0
#         return d_meta, file_list


def pad(x, max_len=64600):
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    # need to pad
    num_repeats = int(max_len / x_len)+1
    padded_x = np.tile(x, (1, num_repeats))[:, :max_len][0]
    return padded_x	
			

class Dataset_ASVspoof2019_train(Dataset):
    def __init__(self, list_IDs, labels, base_dir):
        """
        self.list_IDs : list of strings (each string: utt key),
        self.labels   : dictionary (key: utt key, value: label integer)
        """
        self.list_IDs = list_IDs
        self.labels = labels
        self.base_dir = base_dir

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        self.cut = 64600  # take ~4 sec audio (64600 samples)
        max_attempts = 10000000# avoid infinite loop
        attempts = 0
        while attempts < max_attempts:
            key = self.list_IDs[index]
            file_path = self.base_dir +"/"+ key + '.flac'
            try:
                X, fs = torchaudio.load(file_path)  # shape: [channels, num_samples]
                break  # success
            except Exception:
                # Skip this file and try the next one
                index = (index + 1) % len(self.list_IDs)
                attempts += 1
        else:
            raise RuntimeError("Too many missing files in dataset.")

        # Convert to mono if needed
        if X.shape[0] > 1:
            X = X.mean(dim=0, keepdim=True)  

        X = X.squeeze().numpy()

        # Force length to exactly self.cut
        if len(X) > self.cut:
            X = X[:self.cut]
        elif len(X) < self.cut:
            X = np.pad(X, (0, self.cut - len(X)))

        x_inp = Tensor(X)
        y = self.labels[key]

        return x_inp, y
            
            
class Dataset_ASVspoof2021_eval(Dataset):
	def __init__(self, list_IDs, base_dir):
            '''self.list_IDs	: list of strings (each string: utt key),
               '''
               
            self.list_IDs = list_IDs
            self.base_dir = base_dir
            

	def __len__(self):
            return len(self.list_IDs)


	def __getitem__(self, index):
            self.cut=64600 # take ~4 sec audio (64600 samples)
            key = self.list_IDs[index]
            X, fs = librosa.load(self.base_dir+"/"+key+'.flac', sr=16000)
            X_pad = pad(X,self.cut)
            x_inp = Tensor(X_pad)
            return x_inp,key










