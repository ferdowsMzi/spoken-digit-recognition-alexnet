import os
import threading
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from concurrent.futures import ThreadPoolExecutor
from config import SPEC_DIR, SAMPLE_RATE, N_FFT, HOP_LEN, N_MELS, DATASET_DIR

_librosa_lock = threading.Lock()

def _process_one(args):
    wav_path, out_path = args
    if os.path.exists(out_path): return 
    try: 
        with _librosa_lock:
            signal, sr = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
        mel = librosa.feature.melspectrogram(
            y = signal,
            sr = sr,
            n_fft = N_FFT,
            hop_length=HOP_LEN,
            n_mels = N_MELS)
        
        mel_db = librosa.power_to_db(mel, ref=np.max)

        fig = Figure(figsize=(2.24, 2.24), dpi=100)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.axis('off')
        librosa.display.specshow(mel_db, ax=ax, cmap='magma')
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        canvas.draw()
        fig.savefig(out_path, dpi=100, bbox_inches='tight', pad_inches=0)


    except Exception as e:
        print(f"[ERROR] {wav_path}: {e}")


def generate_spectrograms():
    print("Scanning Dataset...")
    tasks = []

    for speaker in sorted(os.listdir(DATASET_DIR)):
        speaker_dir = os.path.join(DATASET_DIR, speaker)
        if not os.path.isdir(speaker_dir):
            continue

        for fname in os.listdir(speaker_dir):
            if not fname.endswith('.wav'):
                continue

            digit = fname.split('_')[0]
            out_dir = os.path.join(SPEC_DIR, digit)
            os.makedirs(out_dir, exist_ok=True)

            wav_path = os.path.join(speaker_dir, fname)
            out_path = os.path.join(
                out_dir, f"{speaker}_{fname.replace('.wav', '.png')}"
                )
            tasks.append((wav_path, out_path))

    total = len(tasks)
    print(f"Found {total} audio files. Generating spectrograms...")

    with ThreadPoolExecutor() as executor:
        list(executor.map(_process_one, tasks))

    print(f"  Done. Spectrograms saved to {SPEC_DIR}")