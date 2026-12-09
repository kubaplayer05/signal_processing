# Lowpass filtering of noisy signal - ECG with additive white Gaussian noise
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.datasets import electrocardiogram

Fs = 360                     # sampling frequency (Hz)
N = 1000                     # number of samples
ecg = electrocardiogram()[:N]    # MIT-BIH record 208, Fs = 360 Hz
t = np.arange(N) / Fs

sigma = 0.1                  # noise standard deviation
rng = np.random.default_rng(0)
x = ecg + sigma * rng.standard_normal(N)     # randn

# lowpass Butterworth applied forward-backward (sosfiltfilt = Matlab filtfilt): zero phase, so the QRS
# complexes are not shifted, effective magnitude response |H|^2
order = 6
Fc = 40                      # cutoff (Hz): ECG energy is mostly below it, white noise spreads up to Fs/2 = 180 Hz

def lowpass(x, Fc):
    sos = signal.butter(order, Fc, fs=Fs, output='sos')
    return signal.sosfiltfilt(sos, x), sos

def rms(e):
    return np.sqrt(np.mean(e ** 2))

y, sos = lowpass(x, Fc)

# choice of the cutoff: too low smooths the QRS peaks, too high lets the noise through
print(f'RMS error vs ECG: distorted {rms(x - ecg):.4f}')
for F in [10, 20, 30, 40, 60, 80, 120]:
    print(f'  after lowpass Fc = {F:3d} Hz: {rms(lowpass(x, F)[0] - ecg):.4f}' + ('  <- used' if F == Fc else ''))

def amplitude_spectrum_db(x, Nfft=2 ** 14):
    # one-sided amplitude spectrum in dB: a cosine of amplitude A reads 20 log10(A) at its frequency
    X = np.fft.rfft(x, Nfft)
    return np.fft.rfftfreq(Nfft, 1 / Fs), 20 * np.log10(2 * np.abs(X) / len(x) + 1e-12)

f, A_ecg = amplitude_spectrum_db(ecg)
_, A_x = amplitude_spectrum_db(x)
_, H = signal.sosfreqz(sos, worN=f, fs=Fs)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
ax1.plot(t, x, 'g.-', ms=3, lw=0.8, label='distorted ECG')
ax1.plot(t, y, 'b.-', ms=3, lw=0.8, label='distorted ECG after filtration')
ax1.plot(t, ecg, 'r', lw=1, label='ECG')
ax1.set_xlim(0, t[-1])
ax1.set_xlabel('t (s)')
ax1.legend(loc='upper right')
ax1.grid(True)

ax2.plot(f, A_ecg, 'r', lw=0.8, label='ECG')
ax2.plot(f, 20 * np.log10(np.abs(H) ** 2 + 1e-12), 'b', lw=0.8, label=f'filter |H|² (filtfilt), Fc={Fc} Hz')
ax2.plot(f, A_x, 'k--', lw=0.8, label='distorted ECG')
ax2.set_xlim(0, Fs / 2)
ax2.set_ylim(-100, 10)
ax2.set_xlabel('F (Hz)')
ax2.set_ylabel('Magnitude (dB)')
ax2.legend(loc='upper right')
ax2.grid(True)
fig.tight_layout()
fig.savefig("lowpass.png")
