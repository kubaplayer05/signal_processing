# Filtering desired frequency component - 3rd harmonic of a square wave
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

Fs = 100                     # sampling frequency (Hz)
N = 1000                     # number of samples
T = 1                        # period (s)
n = np.arange(N)
t = n / Fs
P = Fs * T                   # period in samples
# Matlab square: +1 for the first half of each period, -1 for the second. The phase is taken from n mod P:
# square(2π t / T) rounds differently at the half-period samples (t = 5.5 s gives +1, t = 4.5 s gives -1),
# which makes the sampled wave not exactly periodic
x = signal.square(2 * np.pi * (n % P) / P)
k = 3                        # harmonic to extract, k/T = 3 Hz

# bandpass Butterworth around 3 Hz, applied forward-backward (sosfiltfilt = Matlab filtfilt):
# zero phase, so the output is aligned with the harmonic, the effective magnitude response is |H|^2
order = 4                    # bandpass order 2*order
band = [2.5, 3.5]            # passband edges (Hz), between the 1st (1 Hz) and 5th (5 Hz) harmonic
sos = signal.butter(order, band, btype='bandpass', fs=Fs, output='sos')
y = signal.sosfiltfilt(sos, x)

# reference: 3rd harmonic of the sampled signal, N covers 10 whole periods so it sits exactly in DFT bin m = k N / (Fs T) = 30
X = np.fft.fft(x)
m = round(k * N / (Fs * T))
X3 = np.zeros_like(X)
X3[[m, -m]] = X[[m, -m]]
x3 = np.fft.ifft(X3).real

# narrow band = slowly decaying transient: the output matches the harmonic only away from the signal edges
mid = (t >= 3) & (t <= t[-1] - 3)
print(f'3rd harmonic amplitude: Fourier series 4/(3π) = {4 / (3 * np.pi):.4f}, '
      f'sampled signal = {2 * np.abs(X[m]) / N:.4f}, after filtration = {np.abs(y[mid]).max():.4f}')
print(f'max |y - 3rd harmonic| for 3 s <= t <= {t[-1] - 3:.2f} s: {np.max(np.abs(y[mid] - x3[mid])):.2e}')
print(f'max |y - 3rd harmonic| over the whole signal: {np.max(np.abs(y - x3)):.2e}')

def amplitude_spectrum(x, Nfft=2 ** 14):
    # one-sided amplitude spectrum: a cosine of amplitude A reads A at its frequency (zero padded for a smooth curve)
    X = np.fft.rfft(x, Nfft)
    return np.fft.rfftfreq(Nfft, 1 / Fs), 2 * np.abs(X) / len(x)

f, Ax = amplitude_spectrum(x)
_, Ay = amplitude_spectrum(y)
_, H = signal.sosfreqz(sos, worN=f, fs=Fs)

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
for ax, tlim in zip(axes[:, 0], [(0, t[-1]), (0, 2)]):
    ax.plot(t, x, 'r.-', ms=3, lw=0.8, label='signal')
    ax.plot(t, y, 'k.-', ms=3, lw=0.8, label=f'{k}rd harmonic (filtered)')
    ax.set_xlim(tlim)
    ax.set_xlabel('t (s)')
    ax.legend(loc='upper right')
    ax.grid(True)
for ax, flim in zip(axes[:, 1], [(0, Fs / 2), (1, 5)]):
    ax.plot(f, Ax, 'r', lw=0.8, label='signal')
    ax.plot(f, np.abs(H) ** 2, 'b', lw=0.8, label='filter |H|² (filtfilt)')
    ax.plot(f, Ay, 'k--', label=f'{k}rd harmonic (filtered)')
    ax.set_xlim(flim)
    ax.set_ylim(0, 1.3)
    ax.set_xlabel('F (Hz)')
    ax.set_ylabel('Magnitude')
    ax.legend(loc='upper right')
    ax.grid(True)
fig.tight_layout()
fig.savefig("harmonic.png")
