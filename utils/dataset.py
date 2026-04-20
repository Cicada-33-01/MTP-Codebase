import torch
from torch.utils.data import Dataset

class ASVDataset(Dataset):
    def __init__(self, entries, max_len):
        self.entries = entries
        self.max_len = max_len
    def __len__(self):
        return len(self.entries)
    def __getitem__(self, idx):
        # return waveform_tensor, label_int
        raise NotImplementedError

def custom_collate(batch):
    # batch: list of (waveform, label)
    raise NotImplementedError