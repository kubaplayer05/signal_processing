# FIR filters
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# --- Part 1: window method, Fs = 4 kHz, fc = 1 kHz ---
Fs = 4000
fc = 1000
wc = 2 * np.pi * fc / Fs   # cutoff in rad

def h_lp(M):
    # ideal lowpass (6.4) truncated to M samples, centred at n = 0
    n = np.arange(M) - (M - 1) / 2
    return wc / np.pi * np.sinc(wc * n / np.pi)

F = np.linspace(0, Fs / 2, 2001)

# rectangular window, different lengths
fig, ax = plt.subplots(figsize=(10, 6))
for M in [11, 51, 101]:
    _, H = signal.freqz(h_lp(M), worN=F, fs=Fs)
    ax.plot(F, 20 * np.log10(np.abs(H)), label=f'M={M}')
ax.set_xlim(0, Fs / 2)
ax.set_ylim(-80, 5)
ax.set_xlabel('F (Hz)')
ax.set_ylabel('|H(F)| (dB)')
ax.set_title('Rectangular window, different M')
ax.legend()
ax.grid(True)
fig.tight_layout()
fig.savefig("fir_lengths.png")

# different windows, same length
M = 51
fig, ax = plt.subplots(figsize=(10, 6))
for name, win in [('rectangular', np.ones(M)), ('Hamming', np.hamming(M))]:
    _, H = signal.freqz(h_lp(M) * win, worN=F, fs=Fs)
    ax.plot(F, 20 * np.log10(np.abs(H)), label=name)
ax.set_xlim(0, Fs / 2)
ax.set_ylim(-100, 5)
ax.set_xlabel('F (Hz)')
ax.set_ylabel('|H(F)| (dB)')
ax.set_title(f'Different windows, M={M}')
ax.legend()
ax.grid(True)
fig.tight_layout()
fig.savefig("fir_windows.png")

# --- Part 2: Kaiser window vs Parks-McClellan, Fs = 5 kHz ---
Fs = 5000
Fpass = 1000
Fstop = 1500
Rp = 1     # passband ripple (dB)
Rs = 30    # stopband attenuation (dB)

# allowed deviations
dp = (10 ** (Rp / 20) - 1) / (10 ** (Rp / 20) + 1)
ds = 10 ** (-Rs / 20)

F = np.linspace(0, Fs / 2, 5001)

def check(b):
    _, H = signal.freqz(b, worN=F, fs=Fs)
    G = 20 * np.log10(np.abs(H))
    ripple = G[F <= Fpass].max() - G[F <= Fpass].min()
    stop = -G[F >= Fstop].max()
    return ripple, stop, ripple <= Rp and stop >= Rs

filters = {}

# Kaiser window (kaiserord + firwin = Matlab kaiserord + fir1)
A = -20 * np.log10(min(dp, ds))
numtaps, beta = signal.kaiserord(A, (Fstop - Fpass) / (Fs / 2))
filters['Kaiser window'] = signal.firwin(numtaps, (Fpass + Fstop) / 2, window=('kaiser', beta), fs=Fs)

# Parks-McClellan (remez = Matlab firpm), smallest length that meets the specs
for numtaps in range(3, 200):
    b = signal.remez(numtaps, [0, Fpass, Fstop, Fs / 2], [1, 0], weight=[1, dp / ds], fs=Fs)
    if check(b)[2]:
        break
filters['Parks-McClellan'] = b

for name, b in filters.items():
    ripple, stop, ok = check(b)
    print(f'{name}: length = {len(b)}, order = {len(b) - 1}')
    print(f'  passband ripple = {ripple:.3f} dB (<= {Rp})')
    print(f'  stopband attenuation = {stop:.3f} dB (>= {Rs})')
    print(f'  requirements fulfilled: {ok}')

# magnitude responses with the requirement template (shaded = forbidden)
fig, ax = plt.subplots(figsize=(10, 6))
for name, b in filters.items():
    _, H = signal.freqz(b, worN=F, fs=Fs)
    ax.plot(F, 20 * np.log10(np.abs(H)), label=f'{name}, N={len(b) - 1}')
ax.fill_between([0, Fpass], -80, -Rp, color='gray', alpha=0.25, lw=0)
ax.fill_between([Fstop, Fs / 2], -Rs, 5, color='gray', alpha=0.25, lw=0)
ax.set_xlim(0, Fs / 2)
ax.set_ylim(-80, 5)
ax.set_xlabel('F (Hz)')
ax.set_ylabel('|H(F)| (dB)')
ax.legend()
ax.grid(True)
fig.tight_layout()
fig.savefig("fir_kaiser_pm.png")
