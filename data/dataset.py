import os
import torch
from torch.utils.data import Dataset
from config import NUM_CLASSES
from PIL import Image

class SpectrogramDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        fpath, label = self.samples[index]
        img = Image.open(fpath).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.long) 
    
def get_samples(spec_dir):
    samples = []
    for digit in range(NUM_CLASSES):
        digit_dir = os.path.join(spec_dir, str(digit))
        if not os.path.isdir(digit_dir):
            raise FileNotFoundError(f"Missing digit {digit} folder in {digit_dir}!")
        for fname in sorted(os.listdir(digit_dir)):
            if fname.endswith('.png'):
                samples.append((os.path.join(digit_dir, fname), digit))
    return samples