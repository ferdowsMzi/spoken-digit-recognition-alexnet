import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay)
from config import DEVICE, DIGIT_NAMES, OUTPUT_DIR

def evaluate_model(model, test_loader, mode_name):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            preds = model(imgs).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy = (all_preds == all_labels).mean()

    print(f"\n{'-'*55}")
    print(f"  RESULTS — {mode_name}")
    print(f"{'-'*55}")
    print(f"  Overall Accuracy : {accuracy * 100:.2f}%")
    print(f"  Per-Class Metrics:")
    print(classification_report(all_labels, all_preds, target_names=DIGIT_NAMES, digits=3))


    cm = confusion_matrix(all_labels, all_preds)
    display = ConfusionMatrixDisplay(cm, display_labels=DIGIT_NAMES)

    fig, ax = plt.subplots(figsize=(7, 8))
    display.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f"Confusion Matrix — {mode_name}", fontsize=13)
    plt.tight_layout()

    fname = f"cm_{mode_name.replace(' ', '_')}.png"
    fpath = os.path.join(OUTPUT_DIR, fname)
    plt.savefig(fpath, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved to {fpath}")

    return accuracy
    

def plot_history(history_a, history_b):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, history, title in zip(
        axes,
        [history_a, history_b],
        ['Part A — Frozen Backbone', 'Part B — Full Fine-Tune']):
        epochs = range(1, len(history['train_acc']) + 1)
        ax.plot(epochs, [a * 100 for a in history['train_acc']], label='Train Acc')
        ax.plot(epochs, [a * 100 for a in history['val_acc']], label='Val Acc')
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy (%)')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_curves.png'), dpi=150)
    plt.close()
    print(f"\n  Training curves saved to outputs/training_curves.png")