import os
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, '..', '..', '04', 'numbers', 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
SPEC_DIR = os.path.join(OUTPUT_DIR, 'spectrograms')
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SPEC_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

SAMPLE_RATE = 22050
N_FFT = 1024
HOP_LEN = 512
N_MELS = 128
IMG_SIZE = 224

DIGIT_NAMES = [str(i) for i in range(10)]
NUM_CLASSES = 10
NUM_SPEAKERS = 60
TEST_SIZE = 0.20
RANDOM_STATE = 42

BATCH_SIZE = 64
NUM_EPOCHS = 15
LR_HEAD = 1e-3
LR_FINETUNE = 1e-4
WEIGHT_DECAY = 1e-4
