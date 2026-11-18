# IIR filters
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

Fs = 5000      # sampling frequency (Hz)
Fpass = 1000   # passband corner frequency (Hz)
Fstop = 1500   # stopband corner frequency (Hz)
Rp = 1         # passband ripple (dB)
Rs = 30        # stopband attenuation (dB)

# designed as zeros/poles/gain: exact multiple zeros at z = -1, b, a computed from them
filters = {}

N, Wn = signal.buttord(Fpass, Fstop, Rp, Rs, fs=Fs)
filters['Butterworth'] = signal.butter(N, Wn, fs=Fs, output='zpk')

N, Wn = signal.cheb1ord(Fpass, Fstop, Rp, Rs, fs=Fs)
filters['Chebyshev I'] = signal.cheby1(N, Rp, Wn, fs=Fs, output='zpk')

N, Wn = signal.cheb2ord(Fpass, Fstop, Rp, Rs, fs=Fs)
filters['Chebyshev II'] = signal.cheby2(N, Rs, Wn, fs=Fs, output='zpk')

N, Wn = signal.ellipord(Fpass, Fstop, Rp, Rs, fs=Fs)
filters['Elliptic'] = signal.ellip(N, Rp, Rs, Wn, fs=Fs, output='zpk')

# transmittances, orders and requirement check
F = np.linspace(0, Fs / 2, 5001)
for name, zpk in filters.items():
    b, a = signal.zpk2tf(*zpk)
    _, H = signal.freqz_zpk(*zpk, worN=F, fs=Fs)
    att = -20 * np.log10(np.abs(H))
    att_pass = att[F <= Fpass].max()
    att_stop = att[F >= Fstop].min()
    print(f'{name}: order N = {len(zpk[1])}')
    print(f'  B(z) = {np.array2string(b, precision=4)}')
    print(f'  A(z) = {np.array2string(a, precision=4)}')
    print(f'  max passband attenuation = {att_pass:.3f} dB (<= {Rp})')
    print(f'  min stopband attenuation = {att_stop:.3f} dB (>= {Rs})')
    print(f'  requirements fulfilled: {att_pass <= Rp + 1e-6 and att_stop >= Rs - 1e-6}')

# zeros and poles
theta = np.linspace(0, 2 * np.pi, 400)
fig, axes = plt.subplots(2, 2, figsize=(10, 10))
for ax, (name, (z, p, _)) in zip(axes.flat, filters.items()):
    ax.plot(np.cos(theta), np.sin(theta), 'k', lw=0.5)
    ax.plot(z.real, z.imag, 'o', fillstyle='none', label='zeros')
    ax.plot(p.real, p.imag, 'x', label='poles')
    ax.set_aspect('equal')
    ax.set_title(f'{name}, N={len(p)}')
    ax.set_xlabel('Re(z)')
    ax.set_ylabel('Im(z)')
    ax.legend()
    ax.grid(True)
fig.tight_layout()
fig.savefig("zeros_poles.png")

# magnitude responses with the requirement template (shaded = forbidden)
fig, ax = plt.subplots(figsize=(10, 6))
for name, zpk in filters.items():
    _, H = signal.freqz_zpk(*zpk, worN=F, fs=Fs)
    ax.plot(F, 20 * np.log10(np.abs(H)), label=name)
ax.fill_between([0, Fpass], -80, -Rp, color='gray', alpha=0.25, lw=0)
ax.fill_between([Fstop, Fs / 2], -Rs, 5, color='gray', alpha=0.25, lw=0)
ax.set_xlim(0, Fs / 2)
ax.set_ylim(-80, 5)
ax.set_xlabel('F (Hz)')
ax.set_ylabel('|H(F)| (dB)')
ax.legend()
ax.grid(True)
fig.tight_layout()
fig.savefig("magnitude.png")

# phase responses
fig, ax = plt.subplots(figsize=(10, 6))
for name, zpk in filters.items():
    _, H = signal.freqz_zpk(*zpk, worN=F, fs=Fs)
    ax.plot(F, np.unwrap(np.angle(H)), label=name)
ax.set_xlim(0, Fs / 2)
ax.set_xlabel('F (Hz)')
ax.set_ylabel('∠H(F) (rad)')
ax.legend()
ax.grid(True)
fig.tight_layout()
fig.savefig("phase.png")

# impulse responses (lfilter = Matlab filter)
n = np.arange(50)
delta = (n == 0).astype(float)
fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
for ax, (name, zpk) in zip(axes, filters.items()):
    b, a = signal.zpk2tf(*zpk)
    ax.stem(n, signal.lfilter(b, a, delta))
    ax.set_title(name)
    ax.set_ylabel('h[n]')
    ax.grid(True)
axes[-1].set_xlabel('n')
fig.tight_layout()
fig.savefig("impulse.png")
