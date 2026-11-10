# Linear constant-coefficient difference equation
import numpy as np
from scipy.signal import lfilter

def filter_lab(b, a, x):
    # y[n] = sum_{m=0}^{M} b[m]/a[0] x[n-m] - sum_{k=1}^{N} a[k]/a[0] y[n-k], zero initial conditions
    b = np.asarray(b, dtype=float) / a[0]
    a = np.asarray(a, dtype=float) / a[0]
    y = np.zeros(len(x))
    for n in range(len(x)):
        for m in range(min(len(b), n + 1)):
            y[n] += b[m] * x[n - m]
        for k in range(1, min(len(a), n + 1)):
            y[n] -= a[k] * y[n - k]
    return y

N = 40
n = np.arange(N)
delta = (n == 0).astype(float)

# impulse response of the damped sinusoid generator from 5.2:
# H(z) = 1 / (1 - 2 cos(w0) e^(-d) z^-1 + e^(-2d) z^-2), h[n] = e^(-dn) sin(w0 (n+1)) / sin(w0)
Fs, F0, d = 100, 5, 0.05
w0 = 2 * np.pi * F0 / Fs
b = [1]
a = [1, -2 * np.cos(w0) * np.exp(-d), np.exp(-2 * d)]
h_lab = filter_lab(b, a, delta)
h_ref = lfilter(b, a, delta)
h_def = np.exp(-d * n) * np.sin(w0 * (n + 1)) / np.sin(w0)
print(f'Damped sinusoid (F0 = {F0} Hz, Fs = {Fs} Hz, d = {d}), x[n] = δ[n]:')
print(f'  max |y_lab - y_lfilter| = {np.max(np.abs(h_lab - h_ref)):.3e}')
print(f'  max |y_lab - h_def|     = {np.max(np.abs(h_lab - h_def)):.3e}')

# test systems driven by a random input
rng = np.random.default_rng(0)
x = rng.standard_normal(N)
systems = {
    'FIR moving average (M=4)':     ([0.2] * 5, [1]),
    'IIR 1st order':                ([1], [1, -0.9]),
    'IIR 2nd order, a[0] != 1':     ([2, 1, 0.5], [4, -1, 0.5]),
    'IIR, M > N':                   ([1, -1, 0.5, 0.25], [1, 0.3]),
}
for name, (b, a) in systems.items():
    print(f'{name}: b = {b}, a = {a}')
    print(f'  max |y_lab - y_lfilter| = {np.max(np.abs(filter_lab(b, a, x) - lfilter(b, a, x))):.3e}')
