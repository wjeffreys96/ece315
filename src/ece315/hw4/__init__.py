from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from numpy import exp, pi
from numpy.fft import fft, fftfreq, fftshift

from ece315 import paths
from ece315.paths import ece315_dir, set_plots_dir
from ece315.plottable import Plottable
from ece315.utils import u

hw_dir = Path(ece315_dir / "hw4")
plots_dir = Path(hw_dir / "plots")

set_plots_dir(plots_dir)

NUM_SAMPLES = 1000


def main() -> None:
    Wp2c, Xp2c = xp2c()

    plots = [
        Plottable(
            title="CTFS Coefficents of $x(t)$ - Problem 1",
            fn=xp1b,
            domain=np.arange(-20, 21),
            kind="dtx",
            xlab="k",
            ylab="X(k)",
        ),
        Plottable(
            title="$X(j\\omega)$ - CTFT of $x(t)$ - Problem 2b",
            fn=xp2b,
            domain=np.linspace(-8, 8, NUM_SAMPLES, True),
            kind="ctx",
            xlab="$\\omega$",
            ylab="$X(j\\omega)$",
        ),
        Plottable(
            title="$X(j\\omega)$ - CTFT Approximation of $x(t)$ - Problem 2c",
            fn=lambda _w: Xp2c,
            domain=Wp2c,
            kind="ctx",
            xlab="$\\omega$",
            ylab="$X(j\\omega)$",
        ),
        Plottable(
            title="$X[k]$ - DTFS Coefficients of $x[n]$ - Problem 3a",
            fn=lambda _n: xp3a(),
            domain=np.arange(len(xp3a())),
            kind="dtx",
            xlab="k",
            ylab="amplitude",
        ),
        Plottable(
            title="$x[n]$ - Synthesis from DTFS - Problem 3b",
            fn=lambda _n: xp3b(),
            domain=np.arange(4),
            kind="dt",
            xlab="n",
            ylab="amplitude",
        ),
        Plottable(
            title="$X[e^{j\\omega}]$ - DTFT of $x[n]$ - Problem 4b-i",
            fn=xp4b1,
            domain=np.linspace(-1 * np.pi, np.pi, endpoint=True),
            kind="ctx",
            xlab="$\\omega$",
            ylab="amplitude",
        ),
        Plottable(
            title="$X[e^{j\\omega}]$ - DFT of $x[n]$ - Problem 4b-ii",
            fn=xp4b1,
            domain=np.linspace(-1 * np.pi, np.pi, endpoint=True),
            kind="dtx",
            xlab="$\\omega$",
            ylab="amplitude",
        ),
    ]

    xp1c()

    for p in plots:
        p.plot()

    try:
        plt.show()
    except KeyboardInterrupt:
        pass


def g(t: np.ndarray) -> np.ndarray:
    return np.piecewise(
        t,
        [(t >= -2) & (t < 1)],
        [lambda t: (2 / 3) * t + (1 / 3), 0],
    )


def xp1(t: np.ndarray) -> np.ndarray:
    # Map t into the base period [-2, 4), then evaluate g there.
    # This is x(t) = sum_k g(t - 6k) = g(t) * delta_6(t)
    t_mod = np.mod(t + 2, 6) - 2
    return g(t_mod)


def xp1b(k: np.ndarray) -> np.ndarray:
    k = np.asarray(k, dtype=complex)  # make sure k is complex so return type is complex
    kdne0 = lambda k: (
        (1 / 6)
        * (
            exp(1j * k * (2 * pi / 3)) * ((2 / 3) - 1j * k * (pi / 3))
            - exp(-1j * k * (pi / 3)) * ((2 / 3) + 1j * k * (pi / 3))
        )
        / (-(k**2) * (pi**2) / 9)
    )
    return np.piecewise(k, [(k != 0)], [kdne0, 0])


def xp1c() -> None:
    w0 = pi / 3
    t = np.linspace(-3, 3, NUM_SAMPLES, True)

    plt.figure()
    plt.plot(t, xp1(t), "k--", label="$x(t)$")

    for N in (1, 2, 5, 10, 50):
        k = np.arange(-N, N + 1)
        k_pivot = k[:, np.newaxis]
        X_k = xp1b(k)[:, np.newaxis]  # one axis for each coeff
        e_jkwt = exp(1j * k_pivot * w0 * t)
        x_N = np.sum(X_k * e_jkwt, axis=0)
        plt.plot(t, x_N.real, label=f"$N={N}$")

    title = "Synthesis of $x(t)$ from CTFS Partial Sums"
    fname = title.replace(" ", "-").replace("$", "").lower()
    plt.title(title)
    plt.xlabel("Time (t)")
    plt.ylabel("amplitude")
    plt.grid()
    plt.legend()
    plt.savefig(paths.plots_dir / fname, dpi=200, bbox_inches="tight")


def xp2(t: np.ndarray) -> np.ndarray:
    return t * exp((-2 + 1j) * t) * u(t)


def xp2b(w: np.ndarray) -> np.ndarray:
    a = 2 - 1j
    return 1 / (a + 1j * w) ** 2


def xp2c() -> tuple[np.ndarray, np.ndarray]:
    N = 2097152
    T = 75
    Ts = T / N
    t = np.arange(N) * Ts
    x_n = xp2(t)
    X = Ts * fft(x_n)
    w = 2 * pi * fftfreq(N, d=Ts)
    w_shift = fftshift(w)
    X_shift = fftshift(X)
    keep = (w_shift >= -8) & (w_shift <= 8)
    return (w_shift[keep], X_shift[keep])


def xp3a() -> np.ndarray:
    return np.array([0.25, (0.25 - 0.5j), (-7 / 4), (0.25 + 0.5j)])


def xp3b() -> np.ndarray:
    N = 4
    X_k = xp3a()[:, np.newaxis]
    k = np.arange(N)[:, np.newaxis]
    n = np.arange(N)
    W = 2 * pi / N
    e_jkWn = exp(1j * k * W * n)
    sum = np.sum(X_k * e_jkWn, axis=0).real
    print("Fourier series matches x[n]:", np.allclose(sum, [-1, 3, -2, 1]))
    return sum


def xp4b1(w: np.ndarray) -> np.ndarray:
    return -2 * exp(1j * w) + 1 + 3 * exp(-1j * w) - exp(-2j * w)


def xp4b2(w: np.ndarray) -> np.ndarray:
    vec = np.zeros((2048,))
    vec[0] = -2
    vec[1] = 1
    vec[2] = 3
    vec[3] = -1

    return fft(vec)


if __name__ == "__main__":
    main()
