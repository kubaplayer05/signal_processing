# DFT analysis - test signal (7.6), two sinusoids
import numpy as np
import matplotlib.pyplot as plt

F1 = 20             # Hz
Fs = 100            # sampling frequency (Hz)
phi1 = 0
phi2 = 0

def x_test(N, A1, A2, F2):
    # (7.6) x[n] = A1 cos(2π F1 t + φ1) + A2 cos(2π F2 t + φ2), t = n/Fs
    t = np.arange(N) / Fs
    return A1 * np.cos(2 * np.pi * F1 * t + phi1) + A2 * np.cos(2 * np.pi * F2 * t + phi2)

def spectrum(x, Nfft):
    # one-sided magnitude spectrum, rectangular window, scaled so that a cosine of amplitude A gives A
    N = len(x)
    X = np.fft.fft(x, Nfft)[:Nfft // 2 + 1]
    f = np.arange(Nfft // 2 + 1) * Fs / Nfft
    return f, 2 * np.abs(X) / N

# --- A1 = A2 = 1, F2 in (20, 40) Hz, N = 256 padded to 1024 ---
N, Nfft = 256, 1024
F2s = [20.2, 20.5, 21, 30]
print(f'N={N}: resolution Fs/N = {Fs / N:.3f} Hz, main lobe width 2Fs/N = {2 * Fs / N:.3f} Hz')
fig, axes = plt.subplots(len(F2s), 1, figsize=(10, 10))
for ax, F2 in zip(axes, F2s):
    f, mag = spectrum(x_test(N, 1, 1, F2), Nfft)
    ax.plot(f, mag)
    for Fi in [F1, F2]:
        ax.axvline(Fi, color='r', ls='--', lw=0.8)
    ax.set_xlim(15, 35)
    ax.set_ylabel('|X(F)|')
    ax.set_title(f'A1=A2=1, F2={F2} Hz (ΔF = {F2 - F1:.1f} Hz)')
    ax.grid(True)
axes[-1].set_xlabel('F (Hz)')
fig.tight_layout()
fig.savefig("two_sines_F2.png")

# --- A1 = 1, F2 = 24 Hz, A2 in (0, A1), dB scale to see small components ---
F2 = 24
A2s = [0.5, 0.1, 0.03, 0.01]
fig, axes = plt.subplots(len(A2s), 1, figsize=(10, 10))
for ax, A2 in zip(axes, A2s):
    f, mag = spectrum(x_test(N, 1, A2, F2), Nfft)
    ax.plot(f, 20 * np.log10(mag))
    ax.axhline(20 * np.log10(A2), color='r', ls='--', lw=0.8, label=f'A2 = {20 * np.log10(A2):.0f} dB')
    ax.set_xlim(10, 35)
    ax.set_ylim(-80, 5)
    ax.set_ylabel('|X(F)| (dB)')
    ax.set_title(f'A1=1, F2={F2} Hz, A2={A2}')
    ax.legend(loc='upper right')
    ax.grid(True)
axes[-1].set_xlabel('F (Hz)')
fig.tight_layout()
fig.savefig("two_sines_A2.png")

# --- A1 = A2 = 1, F2 = 22 Hz, N from 256 to 2048, padded to 2048 ---
F2 = 22
Nfft = 2048
Ns = [256, 512, 1024, 2048]
fig, ax = plt.subplots(figsize=(10, 5))
for N in Ns:
    f, mag = spectrum(x_test(N, 1, 1, F2), Nfft)
    ax.plot(f, mag, label=f'N={N}, Fs/N={Fs / N:.3f} Hz')
ax.set_xlim(18, 24)
ax.set_xlabel('F (Hz)')
ax.set_ylabel('|X(F)|')
ax.set_title(f'A1=A2=1, F2={F2} Hz, zero padded to {Nfft}')
ax.legend()
ax.grid(True)
fig.tight_layout()
fig.savefig("two_sines_N.png")
