# DTFT
import numpy as np
import matplotlib.pyplot as plt

w0 = np.pi / 4                      # frequency of complex exponential and cosine (rad)
Ms = [5, 10, 20]                    # signal lengths 2M+1
w = np.linspace(-np.pi, np.pi, 4001)

def dtft(x, n, w):
    # (7.1) X(e^jw) = sum_n x[n] e^(-jwn), sum only over n where x[n] is defined
    return np.exp(-1j * np.outer(w, n)) @ x

signals = {
    'constant x[n] = 1': lambda n: np.ones(len(n)),
    'complex exponential x[n] = e^(jw0n)': lambda n: np.exp(1j * w0 * n),
    'sinusoidal x[n] = cos(w0n)': lambda n: np.cos(w0 * n),
}

fig, axes = plt.subplots(len(signals), 1, figsize=(10, 10))
for ax, (name, x_fun) in zip(axes, signals.items()):
    for M in Ms:
        n = np.arange(-M, M + 1)
        X = dtft(x_fun(n), n, w)
        ax.plot(w, np.abs(X), label=f'M={M}')
        if name.startswith('constant'):
            # analytic check: Dirichlet kernel sin(w(2M+1)/2) / sin(w/2), equal to 2M+1 at w = 0
            s = np.sin(w / 2)
            D = np.divide(np.sin(w * (2 * M + 1) / 2), s, out=np.full_like(w, 2 * M + 1), where=s != 0)
            print(f'M = {M}: max |X - Dirichlet kernel| = {np.max(np.abs(X - D)):.2e}')
    ax.set_xlim(-np.pi, np.pi)
    ax.set_xticks(np.arange(-1, 1.25, 0.25) * np.pi,
                  ['-π', '-3π/4', '-π/2', '-π/4', '0', 'π/4', 'π/2', '3π/4', 'π'])
    ax.set_xlabel('ω (rad)')
    ax.set_ylabel('|X(e^jω)|')
    ax.set_title(name + ', -M ≤ n ≤ M')
    ax.legend()
    ax.grid(True)
fig.tight_layout()
fig.savefig("dtft.png")
