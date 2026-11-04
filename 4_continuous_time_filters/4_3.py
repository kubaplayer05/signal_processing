# Butterworth, Chebyshev Type I, Chebyshev Type II, Elliptic and Bessel filters
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.optimize import brentq

Fpass = 1000   # passband corner frequency (Hz)
Fstop = 1500   # stopband corner frequency (Hz)
Rp = 1         # passband ripple (dB)
Rs = 30        # stopband attenuation (dB)

Wp = 2 * np.pi * Fpass
Ws = 2 * np.pi * Fstop

filters = {}

N, Wn = signal.buttord(Wp, Ws, Rp, Rs, analog=True)
filters['Butterworth'] = signal.butter(N, Wn, analog=True, output='zpk')

N, Wn = signal.cheb1ord(Wp, Ws, Rp, Rs, analog=True)
filters['Chebyshev I'] = signal.cheby1(N, Rp, Wn, analog=True, output='zpk')

N, Wn = signal.cheb2ord(Wp, Ws, Rp, Rs, analog=True)
filters['Chebyshev II'] = signal.cheby2(N, Rs, Wn, analog=True, output='zpk')

N, Wn = signal.ellipord(Wp, Ws, Rp, Rs, analog=True)
filters['Elliptic'] = signal.ellip(N, Rp, Rs, Wn, analog=True, output='zpk')

# Bessel has no order-selection formula and its attenuation at 1.5*Fpass never
# exceeds ~2.3 dB for any order, so the spec is unreachable. Use the Butterworth
# order and scale the cutoff so that the attenuation at Fpass is exactly Rp.
N = len(filters['Butterworth'][1])
z, p, k = signal.bessel(N, 1, analog=True, norm='mag', output='zpk')
att = lambda w: -20 * np.log10(np.abs(signal.freqs_zpk(z, p, k, [w])[1][0])) - Rp
filters['Bessel'] = signal.bessel(N, Wp / brentq(att, 1e-3, 1), analog=True, norm='mag', output='zpk')

colors = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']

def freq_resp(zpk, F):
    return signal.freqs_zpk(*zpk, 2 * np.pi * F)[1]

def impulse_resp(zpk, t):
    # h(t) = sum of r_k exp(p_k t), residues from the zero/pole form (well conditioned
    # even for high orders, unlike polynomial coefficients); Dirac delta of
    # Chebyshev II / Elliptic with deg B = deg A not included
    z, p, k = zpk
    r = [k * np.prod(pk - z) / np.prod(pk - np.delete(p, i)) for i, pk in enumerate(p)]
    return np.real(np.sum(np.array(r)[:, None] * np.exp(p[:, None] * t), axis=0))

# transmittances, orders and requirement check
F_pass = np.linspace(0, Fpass, 2001)
F_stop = np.linspace(Fstop, 20 * Fstop, 20001)
for name, zpk in filters.items():
    b, a = signal.zpk2tf(*zpk)
    att_pass = -20 * np.log10(np.abs(freq_resp(zpk, F_pass)))
    att_stop = -20 * np.log10(np.abs(freq_resp(zpk, F_stop)))
    ok = att_pass.max() <= Rp + 1e-6 and att_stop.min() >= Rs - 1e-6
    print(f'{name}: order N = {len(zpk[1])}')
    print(f'  B(s) = {np.array2string(b, precision=4)}')
    print(f'  A(s) = {np.array2string(a, precision=4)}')
    print(f'  max passband attenuation = {att_pass.max():.3f} dB (<= {Rp})')
    print(f'  min stopband attenuation = {att_stop.min():.3f} dB (>= {Rs})')
    print(f'  requirements fulfilled: {ok}')

# zeros and poles
lim = 1.1 * max(np.max(np.abs(np.concatenate(zpk[:2]))) for zpk in filters.values())
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, color, (name, (z, p, _)) in zip(axes.flat, colors, filters.items()):
    ax.plot(z.real, z.imag, 'o', color=color, fillstyle='none', ms=8, label='zeros')
    ax.plot(p.real, p.imag, 'x', color=color, ms=8, label='poles')
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='k', lw=0.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.set_title(f'{name}, N={len(p)}')
    ax.set_xlabel('Re(s)')
    ax.set_ylabel('Im(s)')
    ax.legend()
    ax.grid(True)
axes.flat[-1].remove()
fig.tight_layout()
fig.savefig("zeros_poles.png")

F = np.linspace(0, 3 * Fpass, 3001)

# magnitude responses with the requirement template (shaded = forbidden)
fig, ax = plt.subplots(figsize=(10, 6))
for color, (name, zpk) in zip(colors, filters.items()):
    H = freq_resp(zpk, F)
    ax.plot(F, 20 * np.log10(np.abs(H)), color=color, lw=1.5, label=name)
ax.fill_between([0, Fpass], -80, -Rp, color='gray', alpha=0.25, lw=0)
ax.fill_between([Fstop, F[-1]], -Rs, 5, color='gray', alpha=0.25, lw=0)
ax.set_xlim(0, F[-1])
ax.set_ylim(-80, 5)
ax.set_xlabel('F (Hz)')
ax.set_ylabel('|H(F)| (dB)')
ax.set_title(f'Fpass={Fpass} Hz, Fstop={Fstop} Hz, Rp={Rp} dB, Rs={Rs} dB')
ax.legend()
ax.grid(True)
fig.tight_layout()
fig.savefig("magnitude.png")

# phase responses
fig, ax = plt.subplots(figsize=(10, 6))
for color, (name, zpk) in zip(colors, filters.items()):
    H = freq_resp(zpk, F)
    ax.plot(F, np.unwrap(np.angle(H)), color=color, lw=1.5, label=name)
ax.axvline(Fpass, color='k', ls='--', lw=0.8)
ax.set_xlim(0, F[-1])
ax.set_xlabel('F (Hz)')
ax.set_ylabel('∠H(F) (rad)')
ax.legend()
ax.grid(True)
fig.tight_layout()
fig.savefig("phase.png")

# impulse responses
t = np.linspace(0, 0.01, 5001)
fig, ax = plt.subplots(figsize=(10, 6))
for color, (name, zpk) in zip(colors, filters.items()):
    ax.plot(t * 1000, impulse_resp(zpk, t), color=color, lw=1.5, label=name)
ax.set_xlim(0, t[-1] * 1000)
ax.set_xlabel('t (ms)')
ax.set_ylabel('h(t)')
ax.legend()
ax.grid(True)
fig.tight_layout()
fig.savefig("impulse.png")
