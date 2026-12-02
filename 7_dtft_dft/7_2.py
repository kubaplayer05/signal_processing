# DFT definition
import numpy as np
import matplotlib.pyplot as plt

N = 64                    # number of samples
Fs = 1000                 # sampling frequency (Hz)
F0 = 125                  # signal frequency (Hz)

def dft(x):
    # (7.2) X[k] = sum_{n=0}^{N-1} x[n] e^(-j(2π/N)kn)
    N = len(x)
    n = np.arange(N)
    return np.exp(-2j * np.pi / N * np.outer(n, n)) @ x

def idft(X):
    # (7.3) x[n] = 1/N sum_{k=0}^{N-1} X[k] e^(j(2π/N)kn)
    N = len(X)
    k = np.arange(N)
    return np.exp(2j * np.pi / N * np.outer(k, k)) @ X / N

n = np.arange(N)
x = np.cos(2 * np.pi * F0 / Fs * n)       # test signal: sinusoid

X = dft(x)
X_fft = np.fft.fft(x)                     # Matlab fft
x_rec = idft(X)
eps = x - x_rec                           # (7.4) reconstruction error

print(f'max |DFT - fft| = {np.max(np.abs(X - X_fft)):.2e}')
print(f'max |IDFT - ifft| = {np.max(np.abs(x_rec - np.fft.ifft(X_fft))):.2e}')
print(f'max |eps[n]| = {np.max(np.abs(eps)):.2e}')

k = np.arange(N)
fig, axes = plt.subplots(3, 1, figsize=(10, 10))

axes[0].stem(k, np.abs(X), label='dft (7.2)')
axes[0].plot(k, np.abs(X_fft), 'rx', label='fft')
axes[0].set_xlabel('k')
axes[0].set_ylabel('|X[k]|')
axes[0].set_title(f'DFT of cos(2π·{F0}/{Fs}·n), N={N}')
axes[0].legend()

axes[1].stem(k, np.abs(X - X_fft))
axes[1].set_xlabel('k')
axes[1].set_ylabel('|X_dft[k] - X_fft[k]|')
axes[1].set_title('Difference between dft and fft')

axes[2].stem(n, np.abs(eps))
axes[2].set_xlabel('n')
axes[2].set_ylabel('|ε[n]|')
axes[2].set_title('Reconstruction error ε = x[n] - IDFT{DFT{x[n]}} (7.4)')

for ax in axes:
    ax.grid(True)
fig.tight_layout()
fig.savefig("dft.png")
