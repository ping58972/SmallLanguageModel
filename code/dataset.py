
import torch
from torch.utils.data import Dataset

class CharDataset(Dataset):
    def __init__(self, data, block_size):
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        chunk = self.data[idx:idx+self.block_size+1]
        return chunk[:-1], chunk[1:]


def load_data(path):
    with open(f"{path}train.txt") as f: train = f.read()
    with open(f"{path}valid.txt") as f: valid = f.read()
    with open(f"{path}test.txt") as f:  test  = f.read()

    chars = sorted(list(set(train)))
    stoi = {c:i for i,c in enumerate(chars)}
    itos = {i:c for c,i in stoi.items()}
    encode = lambda s: torch.tensor([stoi[c] for c in s], dtype=torch.long)
    decode = lambda t: ''.join([itos[int(i)] for i in t])

    return (encode(train), encode(valid), encode(test), stoi, itos, len(chars))
