# Custom implementations of firwin and remez
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

def window_lab(window, M):
    n = np.arange(M)
    if window == 'boxcar':
        return np.ones(M)
    if window == 'hamming':
        return 0.54 - 0.46 * np.cos(2 * np.pi * n / (M - 1))
    if window[0] == 'kaiser':
        beta = window[1]
        return np.i0(beta * np.sqrt(1 - (2 * n / (M - 1) - 1) ** 2)) / np.i0(beta)
    raise ValueError(window)

def firwin_lab(numtaps, cutoff, window, fs):
    # window method: ideal lowpass sin(wc n)/(pi n) shifted to the middle, times window
    fc = 2 * cutoff / fs                        # cutoff as a fraction of Nyquist (wc/pi)
    n = np.arange(numtaps) - (numtaps - 1) / 2
    h = fc * np.sinc(fc * n) * window_lab(window, numtaps)
    return h / h.sum()                          # gain 1 at F = 0 (like firwin scale=True)

def remez_lab(numtaps, bands, desired, weight, fs, density=16, maxiter=25):
    # Parks-McClellan (Remez exchange) for symmetric FIR filters
    # amplitude response A(w) = sum_k g_k cos(w t_k), t_k = k (odd numtaps) or k + 1/2 (even)
    r = (numtaps + 1) // 2                      # number of unknown coefficients
    t = np.arange(r) + (0.5 if numtaps % 2 == 0 else 0)

    # dense frequency grid over the bands (in rad), with desired value and weight
    edges = 2 * np.pi * np.asarray(bands, dtype=float) / fs
    grid, D, W, band = [], [], [], []
    for i in range(len(desired)):
        lo, hi = edges[2 * i], edges[2 * i + 1]
        w = np.linspace(lo, hi, int(density * r * (hi - lo) / np.pi) + 2)
        if numtaps % 2 == 0:
            w = w[w < np.pi - 1e-9]             # even length: A(pi) = 0 always, skip it
        grid.append(w)
        D.append(np.full(len(w), desired[i]))
        W.append(np.full(len(w), weight[i]))
        band.append(np.full(len(w), i))
    grid, D, W, band = map(np.concatenate, (grid, D, W, band))
    C = np.cos(np.outer(grid, t))

    ext = np.linspace(0, len(grid) - 1, r + 1).astype(int)   # initial extremal points
    for _ in range(maxiter):
        # solve  A(w_i) + (-1)^i delta / W(w_i) = D(w_i)  at the r+1 extremal points
        M = np.column_stack([C[ext], (-1) ** np.arange(r + 1) / W[ext]])
        sol = np.linalg.solve(M, D[ext])
        g, delta = sol[:-1], sol[-1]
        E = W * (D - C @ g)                     # weighted error on the whole grid

        # local maxima of |E| in each segment of the same sign and band, with |E| >= |delta|
        a = np.abs(E)
        split = (band[1:] != band[:-1]) | (np.sign(E[1:]) != np.sign(E[:-1]))
        left = np.r_[-1, np.where(split, -1, a[:-1])]
        right = np.r_[np.where(split, -1, a[1:]), -1]
        big = a >= abs(delta)
        big[ext] = True                         # |E| = |delta| there (up to rounding)
        cand = np.where((a >= left) & (a >= right) & big)[0]

        # keep alternating signs: of neighbours with the same sign keep the larger
        new = [cand[0]]
        for i in cand[1:]:
            if np.sign(E[i]) != np.sign(E[new[-1]]):
                new.append(i)
            elif a[i] > a[new[-1]]:
                new[-1] = i
        # too many extremals: drop the smaller one from the ends
        while len(new) > r + 1:
            new.pop(0 if a[new[0]] < a[new[-1]] else -1)
        new = np.array(new)

        if len(new) < r + 1 or np.array_equal(new, ext):
            break
        ext = new

    # coefficients g_k -> symmetric impulse response h[n]
    half = g / 2
    if numtaps % 2:
        half[0] = g[0]
        return np.concatenate([half[::-1], half[1:]])
    return np.concatenate([half[::-1], half])

# --- comparison with scipy, filters from 6.6 ---
Fs = 5000
Fpass, Fstop = 1000, 1500
dp = (10 ** (1 / 20) - 1) / (10 ** (1 / 20) + 1)   # Rp = 1 dB
ds = 10 ** (-30 / 20)                               # Rs = 30 dB

numtaps, beta = signal.kaiserord(-20 * np.log10(min(dp, ds)), (Fstop - Fpass) / (Fs / 2))
filters = {
    'firwin, Kaiser': (
        firwin_lab(numtaps, 1250, ('kaiser', beta), Fs),
        signal.firwin(numtaps, 1250, window=('kaiser', beta), fs=Fs)),
    'firwin, Hamming (M=51)': (
        firwin_lab(51, 1250, 'hamming', Fs),
        signal.firwin(51, 1250, window='hamming', fs=Fs)),
    'remez (N=14)': (
        remez_lab(14, [0, Fpass, Fstop, Fs / 2], [1, 0], [1, dp / ds], Fs),
        signal.remez(14, [0, Fpass, Fstop, Fs / 2], [1, 0], weight=[1, dp / ds], fs=Fs)),
    'remez (N=31)': (
        remez_lab(31, [0, Fpass, Fstop, Fs / 2], [1, 0], [1, dp / ds], Fs),
        signal.remez(31, [0, Fpass, Fstop, Fs / 2], [1, 0], weight=[1, dp / ds], fs=Fs)),
}

for name, (h_lab, h_ref) in filters.items():
    print(f'{name}: max |h_lab - h_scipy| = {np.max(np.abs(h_lab - h_ref)):.3e}')

F = np.linspace(0, Fs / 2, 2001)
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, (name, (h_lab, h_ref)) in zip(axes.flat, filters.items()):
    ax.plot(F, 20 * np.log10(np.abs(signal.freqz(h_ref, worN=F, fs=Fs)[1])), lw=3, label='scipy')
    ax.plot(F, 20 * np.log10(np.abs(signal.freqz(h_lab, worN=F, fs=Fs)[1])), 'k--', label='lab')
    ax.set_title(name)
    ax.set_xlim(0, Fs / 2)
    ax.set_ylim(-100, 5)
    ax.set_xlabel('F (Hz)')
    ax.set_ylabel('|H(F)| (dB)')
    ax.legend()
    ax.grid(True)
fig.tight_layout()
fig.savefig("fir_custom.png")
