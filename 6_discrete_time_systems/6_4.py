# Frequency response
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import freqz

def freqz_lab(b, a, w):
    w = np.asarray(w, dtype=float)
    B = np.exp(-1j * np.outer(w, np.arange(len(b)))) @ np.asarray(b, dtype=float)
    A = np.exp(-1j * np.outer(w, np.arange(len(a)))) @ np.asarray(a, dtype=float)
    return B / A

w = np.linspace(0, np.pi, 1001)

systems = {
    'Notch from 6.3 (r1=1, r2=0.95)':   ([1, 0, 1], [1, 0, 0.95 ** 2]),
    'FIR moving average (M=4)':         ([0.2] * 5, [1]),
    'IIR 1st order':                    ([1], [1, -0.9]),
    'IIR 2nd order, a[0] != 1':         ([2, 1, 0.5], [4, -1, 0.5]),
}

for name, (b, a) in systems.items():
    _, H_ref = freqz(b, a, worN=w)
    print(f'{name}: max |H_lab - H_freqz| = {np.max(np.abs(freqz_lab(b, a, w) - H_ref)):.3e}')

# magnitude of the notch filter: freqz_lab vs freqz
b, a = systems['Notch from 6.3 (r1=1, r2=0.95)']
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(w, np.abs(freqz_lab(b, a, w)), lw=3, label='freqz_lab')
ax.plot(w, np.abs(freqz(b, a, worN=w)[1]), 'k--', label='freqz')
ax.set_xlabel('ω (rad)')
ax.set_ylabel('|H(e^jω)|')
ax.legend()
ax.grid(True)
fig.tight_layout()
fig.savefig("freqz.png")
