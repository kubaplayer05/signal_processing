# Attenuating undesired frequency component - 50 Hz interference in ECG
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.datasets import electrocardiogram

Fs = 360                     # sampling frequency (Hz)
N = 1000                     # number of samples
ecg = electrocardiogram()[:N]    # MIT-BIH record 208, Fs = 360 Hz
t = np.arange(N) / Fs

F0 = 50                      # interference frequency (Hz)
A0 = 0.2                     # interference amplitude
x = ecg + A0 * np.sin(2 * np.pi * F0 * t)

# 2nd order IIR notch (= Matlab iirnotch), zeros on the unit circle at ±2π F0/Fs, -3 dB bandwidth F0/Q,
# applied forward-backward (filtfilt = Matlab filtfilt): zero phase, effective magnitude response |H|^2
Q = 10
b, a = signal.iirnotch(F0, Q, fs=Fs)
y = signal.filtfilt(b, a, x)

def amplitude_at(x, F):
    # amplitude of the component at frequency F (least squares fit of a cosine and a sine)
    E = np.column_stack([np.cos(2 * np.pi * F * t), np.sin(2 * np.pi * F * t)])
    return np.hypot(*np.linalg.lstsq(E, x, rcond=None)[0])

print(f'notch at {F0} Hz, Q = {Q}, -3 dB bandwidth {F0 / Q:.1f} Hz')
print(f'{F0} Hz amplitude: ECG {amplitude_at(ecg, F0):.4f}, distorted {amplitude_at(x, F0):.4f}, '
      f'after filtration {amplitude_at(y, F0):.4f}')
print(f'RMS error vs ECG: distorted {np.sqrt(np.mean((x - ecg) ** 2)):.4f}, '
      f'after filtration {np.sqrt(np.mean((y - ecg) ** 2)):.4f}')

def amplitude_spectrum(x, Nfft=2 ** 14):
    # one-sided amplitude spectrum: a cosine of amplitude A reads A at its frequency (zero padded for a smooth curve)
    X = np.fft.rfft(x, Nfft)
    return np.fft.rfftfreq(Nfft, 1 / Fs), 2 * np.abs(X) / len(x)

f, A_ecg = amplitude_spectrum(ecg)
_, A_x = amplitude_spectrum(x)
_, A_y = amplitude_spectrum(y)
_, H = signal.freqz(b, a, worN=f, fs=Fs)

fig = plt.figure(figsize=(14, 8))
gs = fig.add_gridspec(6, 2)     # left: 3 plots of 2 rows, right: 2 plots of 3 rows
for i, (sig, style, label) in enumerate([(ecg, 'r.-', 'ECG'),
                                         (x, 'k.-', 'distorted ECG'),
                                         (y, 'b.-', 'distorted ECG after filtration')]):
    ax = fig.add_subplot(gs[2 * i:2 * i + 2, 0])
    ax.plot(t, sig, style, ms=3, lw=0.8, label=label)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(-1.5, 2.1)
    ax.legend(loc='upper right')
    ax.grid(True)
ax.set_xlabel('t (s)')

for i, (flim, ylim) in enumerate([((0, Fs / 2), (0, 1.2)), ((0, 60), (0, 0.25))]):
    ax = fig.add_subplot(gs[3 * i:3 * i + 3, 1])
    ax.plot(f, A_ecg, 'r', lw=0.8, label='ECG')
    ax.plot(f, np.abs(H) ** 2, 'b', lw=0.8, label='filter |H|² (filtfilt)')
    ax.plot(f, A_x, 'k--', lw=0.8, label='distorted ECG')
    ax.plot(f, A_y, 'c:', label='distorted ECG after filtration')
    ax.set_xlim(flim)
    ax.set_ylim(ylim)
    ax.set_xlabel('F (Hz)')
    ax.set_ylabel('Magnitude')
    ax.legend(loc='center right')
    ax.grid(True)
fig.tight_layout()
fig.savefig("notch.png")
