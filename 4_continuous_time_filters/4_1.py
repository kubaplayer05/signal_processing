# Notch filter
import numpy as np
import matplotlib.pyplot as plt

F0 = 50              # frequency to eliminate (Hz)
a = 0                # zeros on the imaginary axis -> |H(j2πF0)| = 0
b = 2 * np.pi * F0   # zeros/poles at Ω = ±2πF0
c = 10               # pole distance from the imaginary axis (notch width, decay rate)

zeros = np.array([-a + 1j * b, -a - 1j * b])
poles = np.array([-c + 1j * b, -c - 1j * b])
num = np.poly(zeros).real
den = np.poly(poles).real

# h(t) = δ(t) + Σ r_k exp(p_k t), r_k = residue of H(s) - 1 at pole p_k (δ(t) not plotted)
t = np.linspace(0, 0.5, 5001)
r = np.polyval(np.polysub(num, den), poles) / np.polyval(np.polyder(den), poles)
h = np.real(np.sum(r[:, None] * np.exp(poles[:, None] * t), axis=0))

F = np.linspace(45, 55, 10000)
H = np.polyval(num, 2j * np.pi * F) / np.polyval(den, 2j * np.pi * F)

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5))

ax1.plot(zeros.real, zeros.imag, 'bo', fillstyle='none', label='zeros')
ax1.plot(poles.real, poles.imag, 'rx', label='poles')
ax1.axhline(0, color='k', lw=0.5)
ax1.axvline(0, color='k', lw=0.5)
ax1.set_xlim(-2 * b, 2 * b)
ax1.set_title(f'a={a}, b=2π·{F0}, c={c}')
ax1.set_xlabel('Re(s)')
ax1.set_ylabel('Im(s)')
ax1.legend()
ax1.grid(True)

ax2.plot(t, h, 'b')
ax2.set_xlim(0, 0.5)
ax2.set_xlabel('t (s)')
ax2.set_ylabel('h(t)')
ax2.grid(True)

ax3.plot(F, 20 * np.log10(np.abs(H)), 'b')
ax3.set_xlim(45, 55)
ax3.set_ylim(-40, 0)
ax3.set_xlabel('F (Hz)')
ax3.set_ylabel('|H(F)| (dB)')
ax3.grid(True)

fig.tight_layout()
fig.savefig("plot.png")
