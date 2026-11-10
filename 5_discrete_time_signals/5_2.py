# Damped sinusoidal signal
import numpy as np

A = 1
phi = 0
d = 0.05                  # damping factor
Fs = 100                  # sampling frequency (Hz)
F0s = [5, 10, 40, 45]     # signal frequencies (Hz), F0 < Fs/2
N = 40                    # number of samples

n = np.arange(N)

def x_def(w0):
    # x[n] = A cos(w0 n + phi) e^(-d n)
    return A * np.cos(w0 * n + phi) * np.exp(-d * n)

def x_diff(w0):
    # x[n] = 2 cos(w0) e^(-d) x[n-1] - e^(-2d) x[n-2], initial conditions x[-1], x[-2] from definition
    x = np.zeros(N + 2)
    x[0] = A * np.cos(-2 * w0 + phi) * np.exp(2 * d)
    x[1] = A * np.cos(-w0 + phi) * np.exp(d)
    for k in range(2, N + 2):
        x[k] = 2 * np.cos(w0) * np.exp(-d) * x[k - 1] - np.exp(-2 * d) * x[k - 2]
    return x[2:]

print(f'd = {d}, envelope e^(-dn) at n = {N - 1}: {np.exp(-d * (N - 1)):.4f}')

for F0 in F0s:
    w0 = 2 * np.pi * F0 / Fs

    x = x_def(w0)
    x_rec = x_diff(w0)

    print(f'F0 = {F0} Hz, Fs = {Fs} Hz')
    print(f'  w0 = 2π·{F0}/{Fs} = {w0:.4f} rad')
    print(f'  max |x_def[n] - x_diff[n]| = {np.max(np.abs(x - x_rec)):.3e}')
