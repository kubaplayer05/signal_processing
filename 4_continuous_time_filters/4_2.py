# Frequency response
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import freqs

def freqs_lab(B, A, Om):
    # Frequency response of transmittance H(s)=B(s)/A(s)
    # Om - frequency in rad/s, s=j*Om
    s = 1j * Om

    def poly(p):
        # Horner's scheme: p[0]*s^N + p[1]*s^(N-1) + ... + p[N]
        y = np.zeros_like(s)
        for coef in p:
            y = y * s + coef
        return y

    return poly(B) / poly(A)

# notch filter from 4.1
F0 = 50
a, b, c = 0, 2 * np.pi * F0, 10
B = np.poly([-a + 1j * b, -a - 1j * b]).real
A = np.poly([-c + 1j * b, -c - 1j * b]).real

Om = 2 * np.pi * np.linspace(0, 100, 10000)

H_lab = freqs_lab(B, A, Om)
_, H_ref = freqs(B, A, worN=Om)

print(f'max |H_lab - H_freqs| = {np.max(np.abs(H_lab - H_ref)):.3e}')

F = Om / (2 * np.pi)
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 9))

ax1.plot(F, 20 * np.log10(np.abs(H_ref)), 'r', lw=3, label='freqs')
ax1.plot(F, 20 * np.log10(np.abs(H_lab)), 'b--', label='freqs_lab')
ax1.set_ylim(-40, 5)
ax1.set_xlabel('F (Hz)')
ax1.set_ylabel('|H(F)| (dB)')
ax1.legend()
ax1.grid(True)

ax2.plot(F, np.angle(H_ref), 'r', lw=3, label='freqs')
ax2.plot(F, np.angle(H_lab), 'b--', label='freqs_lab')
ax2.set_xlabel('F (Hz)')
ax2.set_ylabel('∠H(F) (rad)')
ax2.legend()
ax2.grid(True)

ax3.plot(F, np.abs(H_lab - H_ref), 'b')
ax3.set_xlabel('F (Hz)')
ax3.set_ylabel('|H_lab - H_freqs|')
ax3.grid(True)

fig.tight_layout()
fig.savefig("plot.png")
