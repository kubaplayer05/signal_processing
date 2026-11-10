# Convolution sum
import numpy as np

def conv_lab(x, h):
    # y[n] = sum_k x[k] h[n-k], x[n] and h[n] nonzero only for 0 <= n < len
    Nx, Nh = len(x), len(h)
    y = np.zeros(Nx + Nh - 1)
    for n in range(len(y)):
        for k in range(max(0, n - Nh + 1), min(n, Nx - 1) + 1):  # 0 <= k < Nx, 0 <= n-k < Nh
            y[n] += x[k] * h[n - k]
    return y

# rectangular pulse * exponential impulse response
x = np.ones(5)
h = 0.8 ** np.arange(10)

y_lab = conv_lab(x, h)
y_ref = np.convolve(x, h)

print(f'x[n] = {np.array2string(x, precision=4)}')
print(f'h[n] = {np.array2string(h, precision=4, max_line_width=100)}')
print(f'y[n] = {np.array2string(y_lab, precision=4, max_line_width=100)}')
print(f'len(y) = {len(y_lab)} = len(x) + len(h) - 1')
print(f'max |y_lab - y_convolve| = {np.max(np.abs(y_lab - y_ref)):.3e}')

# random signals of different lengths
rng = np.random.default_rng(0)
for Nx, Nh in [(1, 1), (8, 3), (3, 8), (100, 50)]:
    x = rng.standard_normal(Nx)
    h = rng.standard_normal(Nh)
    print(f'Nx = {Nx}, Nh = {Nh}: max |y_lab - y_convolve| = {np.max(np.abs(conv_lab(x, h) - np.convolve(x, h))):.3e}')
