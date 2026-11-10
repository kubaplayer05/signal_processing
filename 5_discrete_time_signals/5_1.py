# Sinusoidal signal
import numpy as np

A = 1
phi = 0
Fs = 100                  # sampling frequency (Hz)
F0s = [5, 10, 40, 45]     # signal frequencies (Hz), F0 < Fs/2
N = 40                    # number of samples

n = np.arange(N)

def x_cos(w0):
    # (5.1) x[n] = A cos(w0 n + phi)
    return A * np.cos(w0 * n + phi)

def x_diff(w0):
    # (5.3) x[n] = 2 cos(w0) x[n-1] - x[n-2], initial conditions x[-1], x[-2] from (5.1)
    x = np.zeros(N + 2)
    x[0] = A * np.cos(-2 * w0 + phi)
    x[1] = A * np.cos(-w0 + phi)
    for k in range(2, N + 2):
        x[k] = 2 * np.cos(w0) * x[k - 1] - x[k - 2]
    return x[2:]

for F0 in F0s:
    w0 = 2 * np.pi * F0 / Fs                     # (5.2) w0 = 2π F0/Fs (rad)
    period = Fs // np.gcd(F0, Fs)                # smallest N with w0 N = 2π k

    x = x_cos(w0)
    x_2pi = x_cos(w0 + 2 * np.pi)
    x_rec = x_diff(w0)

    print(f'F0 = {F0} Hz, Fs = {Fs} Hz')
    print(f'  w0 = 2π·{F0}/{Fs} = {w0:.4f} rad')
    print(f'  samples per cycle Fs/F0 = {Fs / F0:.2f}, period of x[n] = {period} samples')
    print(f'  max |x_w0[n] - x_(w0+2π)[n]| = {np.max(np.abs(x - x_2pi)):.3e}')
    print(f'  max |x_(5.2)[n] - x_(5.3)[n]| = {np.max(np.abs(x - x_rec)):.3e}')
