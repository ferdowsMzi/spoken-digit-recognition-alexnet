import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from features.spectrogram import generate_spectrograms
from data.dataset import SpectrogramDataset, get_samples
from model.alexnet import build_alexnet
from pipeline.train import train_model
from pipeline.evaluate import evaluate_model, plot_history
from config import DEVICE,IMG_SIZE, BATCH_SIZE, NUM_EPOCHS, NUM_CLASSES, SPEC_DIR, TEST_SIZE, RANDOM_STATE, LR_FINETUNE, LR_HEAD

TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std =[0.229, 0.224, 0.225])
])


def make_loaders(samples_train, samples_test):
    train_ds = SpectrogramDataset(samples_train, transform=TRANSFORM)
    test_ds = SpectrogramDataset(samples_test, transform=TRANSFORM)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, test_loader


def print_banner():
    print("-" * 55)
    print("   AudioMNIST — AlexNet Fine-Tuning")
    print("-" * 55)
    print(f"  Device : {DEVICE}")
    print(f"  Epochs : {NUM_EPOCHS}")
    print(f"  Batch : {BATCH_SIZE}")
    print(f"  Classe : {NUM_CLASSES} digits (0–9)")
    print("-" * 55)


def main():
    print_banner()

    print("\n[STEP 1] Converting audio -> MelSpectrogram images...")
    generate_spectrograms()

    print("\n[STEP 2] Loading samples and splitting to train/test...")
    all_samples = get_samples(SPEC_DIR)
    labels = [s[1] for s in all_samples]

    train_samples, test_samples = train_test_split(
        all_samples,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels
        )
    print(f"  Train : {len(train_samples)} | Test : {len(test_samples)}")
    train_loader, test_loader = make_loaders(train_samples, test_samples)

    print("\n" + "─" * 55)
    print("  PART A — Frozen Backbone (head only)")
    print("─" * 55)

    model_a = build_alexnet(freeze_backbone=True)
    history_a = train_model(model_a, train_loader, test_loader, mode_name='Part A', lr=LR_HEAD)
    acc_a = evaluate_model(model_a, test_loader, mode_name='Part A — Frozen')

    print("\n" + "─" * 55)
    print("  PART B — Full Fine-Tuning (all layers)")
    print("─" * 55)

    model_b = build_alexnet(freeze_backbone=False)
    history_b = train_model(model_b, train_loader, test_loader, mode_name='Part B', lr=LR_FINETUNE)
    acc_b = evaluate_model(model_b, test_loader, mode_name='Part B - FullFT')


    plot_history(history_a, history_b)

    print("\n" + "-" * 55)
    print("  PART C — FINAL COMPARISON")
    print("-" * 55)
    print(f"  {'Method':<35} {'Accuracy':>10}")
    print(f"  {'─'*47}")
    print(f"  {'Prev. Exercise — MFCC + MLP':<35} {'99.20%':>10}")
    print(f"  {'Part A — AlexNet (frozen backbone)':<35} {acc_a*100:>9.2f}%")
    print(f"  {'Part B — AlexNet (full fine-tune)':<35} {acc_b*100:>9.2f}%")
    print("-" * 55)

if __name__ == '__main__':
    main()