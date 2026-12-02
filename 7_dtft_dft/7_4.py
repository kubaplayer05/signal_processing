# Spectrogram
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

def specgram_lab(x, w, Nfft, R):
    # x    - signal
    # w    - time window with the length L
    # Nfft - DFT length >= L
    # R    - window shift in samples 1 <= R <= L
    # X    - spectrogram time-frequency plane (rows: frequency, columns: time)
    # n_spe - time index (centre of each window)
    # w_spe - frequency in radians
    L = len(w)
    assert Nfft >= L and 1 <= R <= L
    starts = np.arange(0, len(x) - L + 1, R)
    frames = np.stack([x[s:s + L] * w for s in starts], axis=1)   # L x K, windowed segments
    X = np.fft.fft(frames, Nfft, axis=0)[:Nfft // 2 + 1]           # DFT of every segment, 0 <= w <= π
    n_spe = starts + L // 2
    w_spe = 2 * np.pi * np.arange(Nfft // 2 + 1) / Nfft
    return X, n_spe, w_spe

Fs = 1000                    # sampling frequency (Hz)
T = 2                        # duration (s)
t = np.arange(0, T, 1 / Fs)
F0 = 250                     # carrier frequency (Hz)
Fm = 2                       # modulating frequency (Hz)
k_am = 0.8                   # AM modulation index
k_fm = 50                    # FM modulation index, deviation k_fm * Fm = 100 Hz

signals = {
    # (1.6) x(t) = (1 + k_AM cos(Ωm t)) cos(Ω0 t)
    f'AM, F0={F0} Hz, Fm={Fm} Hz, kAM={k_am}':
        (1 + k_am * np.cos(2 * np.pi * Fm * t)) * np.cos(2 * np.pi * F0 * t),
    # (1.7) x(t) = cos(Ω0 t + k_FM cos(Ωm t)), Finst = F0 - k_FM Fm sin(Ωm t)
    f'FM, F0={F0} Hz, Fm={Fm} Hz, kFM={k_fm}':
        np.cos(2 * np.pi * F0 * t + k_fm * np.cos(2 * np.pi * Fm * t)),
}

L = 128
w = np.hamming(L)
Nfft = 256
R = 16

fig, axes = plt.subplots(len(signals), 2, figsize=(12, 8))
for (ax_lab, ax_sp), (name, x) in zip(axes, signals.items()):
    X, n_spe, w_spe = specgram_lab(x, w, Nfft, R)

    # scipy counterpart of Matlab spectrogram(x, w, L-R, Nfft, Fs); scaling='spectrum' divides by sum(w)
    F_sp, t_sp, S = signal.spectrogram(x, fs=Fs, window=w, noverlap=L - R, nfft=Nfft,
                                       detrend=False, scaling='spectrum', mode='complex')
    S = S * np.sum(w)
    print(name)
    print(f'  max |X - S| = {np.max(np.abs(X - S)):.2e}')
    print(f'  max |n_spe/Fs - t| = {np.max(np.abs(n_spe / Fs - t_sp)):.2e} s, '
          f'max |w_spe Fs/2π - F| = {np.max(np.abs(w_spe * Fs / (2 * np.pi) - F_sp)):.2e} Hz')

    vmax = 20 * np.log10(np.abs(X).max())
    for ax, tt, ff, Z, title in [(ax_lab, n_spe, w_spe / np.pi, X, 'specgram_lab'),
                                 (ax_sp, t_sp * Fs, F_sp / (Fs / 2), S, 'scipy spectrogram')]:
        im = ax.pcolormesh(tt, ff, 20 * np.log10(np.abs(Z) + 1e-12), vmin=vmax - 60, vmax=vmax, shading='nearest')
        ax.set_xlabel('n')
        ax.set_ylabel('ω/π')
        ax.set_title(f'{title}: {name}', fontsize=9)
        fig.colorbar(im, ax=ax, label='dB')
fig.tight_layout()
fig.savefig("spectrogram.png")
