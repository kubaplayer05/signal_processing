# DFT analysis - test signal (7.5)
import numpy as np
import matplotlib.pyplot as plt

F = 20              # signal frequency (Hz)
DC = 1
A = 1
phi = np.pi / 5
Fs = 100            # sampling frequency (Hz)

def x_test(N):
    # (7.5) x[n] = DC + A cos(2π F t + φ), t = n/Fs
    t = np.arange(N) / Fs
    return DC + A * np.cos(2 * np.pi * F * t + phi)

def spectrum(x, Nfft=None, win=None):
    # two-sided magnitude spectrum on -Fs/2..Fs/2, scaled by 1/sum(w) (sum(w) = N for rectangular window,
    # zero padding does not change the scaling): DC reads DC, a cosine reads A/2 at +F and -F
    N = len(x)
    w = np.ones(N) if win is None else win
    Nfft = N if Nfft is None else Nfft
    X = np.fft.fftshift(np.fft.fft(x * w, Nfft))
    f = (np.arange(Nfft) - Nfft // 2) * Fs / Nfft    # frequency axis in Hz
    return f, np.abs(X) / np.sum(w)

def readout(label, f, mag):
    i0 = np.argmin(np.abs(f))
    i = np.argmin(np.abs(f - F))
    i = i - 3 + np.argmax(mag[i - 3:i + 4])      # largest bin near F
    print(f'  {label}: DC = {mag[i0]:.3f}, A = 2*{mag[i]:.3f} = {2 * mag[i]:.3f} at {f[i]:.2f} Hz')

def setup(ax, title):
    ax.set_xlim(-Fs / 2, Fs / 2)
    ax.set_xlabel('F (Hz)')
    ax.set_ylabel('|X(F)| / N')
    ax.set_title(title)
    ax.legend()
    ax.grid(True)

# --- N = 32 vs N = 64 ---
print('DFT from N samples (true values: DC = 1, A = 1)')
fig, ax = plt.subplots(figsize=(10, 5))
for N, style in [(32, 'o-'), (64, 's-')]:
    f, mag = spectrum(x_test(N))
    readout(f'N={N}, resolution {Fs / N:.3f} Hz', f, mag)
    ax.plot(f, mag, style, ms=4, label=f'N={N}')
setup(ax, 'DFT of (7.5), N=32 and N=64')
fig.tight_layout()
fig.savefig("dft_N.png")

# --- N = 64 vs N = 64 zero padded to 1024 ---
print('Zero padding')
N = 64
fig, ax = plt.subplots(figsize=(10, 5))
f, mag = spectrum(x_test(N), 1024)
readout(f'N={N} padded to 1024', f, mag)
ax.plot(f, mag, label=f'N={N} zero padded to 1024')
f, mag = spectrum(x_test(N))
ax.plot(f, mag, 'o', label=f'N={N}')
setup(ax, 'DFT of (7.5), zero padding')
fig.tight_layout()
fig.savefig("dft_zero_padding.png")

# --- rectangular vs Hamming window, N = 64 zero padded to 1024 ---
print('Windows, N=64 padded to 1024')
fig, ax = plt.subplots(figsize=(10, 5))
for name, win in [('rectangular', np.ones(N)), ('Hamming', np.hamming(N))]:
    f, mag = spectrum(x_test(N), 1024, win)
    readout(name, f, mag)
    ax.plot(f, mag, label=name)
setup(ax, f'DFT of (7.5), N={N} zero padded to 1024, different windows')
fig.tight_layout()
fig.savefig("dft_windows.png")
