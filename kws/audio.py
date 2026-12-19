"""WAV loading and fixed-length log-mel features."""
from math import gcd
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

RATE = 16000
FRAMES = 16000

def read_wav(path: Path) -> np.ndarray:
    rate, x = wavfile.read(path)
    if rate <= 0 or x.size == 0:
        raise ValueError(f"Empty or invalid WAV: {path}")
    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        if info.min == 0:
            x = (x.astype(float) - (info.max + 1) / 2) / ((info.max + 1) / 2)
        else:
            x = x.astype(float) / max(abs(info.min), info.max)
    else:
        x = x.astype(float)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError(f"Invalid waveform: {path}")
    if rate != RATE:
        d = gcd(rate, RATE)
        x = resample_poly(x, RATE // d, rate // d)
    return np.clip(x, -1.0, 1.0)

def mel_bank(n_fft=512, count=32):
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    hz = lambda m: 700 * (10**(m/2595) - 1)
    edges = hz(np.linspace(mel(80), mel(7600), count+2))
    freq = np.fft.rfftfreq(n_fft, 1/RATE)
    return np.array([np.maximum(0, np.minimum((freq-a)/(b-a), (c-freq)/(c-b)))
                     for a,b,c in zip(edges, edges[1:], edges[2:])])

BANK = mel_bank()

def features(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float).reshape(-1)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Invalid audio")
    # Center crop/pad; preserve amplitude variation across samples.
    if len(x) > FRAMES:
        start = (len(x)-FRAMES)//2
        x = x[start:start+FRAMES]
    else:
        left = (FRAMES-len(x))//2
        x = np.pad(x, (left, FRAMES-len(x)-left))
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    power = np.abs(np.fft.rfft(frames*np.hanning(400), n=512))**2
    logmel = np.log(np.maximum(power @ BANK.T, 1e-8))
    # Pool into four temporal sections, preserving coarse word structure.
    chunks = np.array_split(logmel, 4)
    return np.concatenate([stat for c in chunks for stat in (c.mean(0), c.std(0))])
