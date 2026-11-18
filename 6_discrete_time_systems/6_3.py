# Notch filter
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter, freqz

Fs = 200        # sampling frequency (Hz)
F0 = 50         # frequency to eliminate (Hz)
w = 2 * np.pi * F0 / Fs     # notch frequency (rad)

# zeros r1 e^(±jw): r1 = 1
# poles r2 e^(±jw): r2 < 1
r1 = 1
r2s = [0.8, 0.95, 0.99]

def notch(r1, r2, w):
    b = [1, -2 * r1 * np.cos(w), r1 ** 2]
    a = [1, -2 * r2 * np.cos(w), r2 ** 2]
    return b, a

n = np.arange(60)
delta = (n == 0).astype(float)

fig, axes = plt.subplots(len(r2s), 2, figsize=(12, 9))
for (ax_mag, ax_h), r2 in zip(axes, r2s):
    b, a = notch(r1, r2, w)
    F, H = freqz(b, a, worN=2048, fs=Fs)
    h = lfilter(b, a, delta)
    print(f'r1 = {r1}, r2 = {r2}: |H| at {F0} Hz = {np.abs(freqz(b, a, worN=[F0], fs=Fs)[1][0]):.1e}')

    ax_mag.plot(F, np.abs(H))
    ax_mag.set_title(f'|H(F)|, r1={r1}, r2={r2}')
    ax_mag.set_xlabel('F (Hz)')
    ax_mag.grid(True)

    ax_h.stem(n, h)
    ax_h.set_title(f'h[n], r1={r1}, r2={r2}')
    ax_h.set_xlabel('n')
    ax_h.grid(True)
fig.tight_layout()
fig.savefig("notch.png")
