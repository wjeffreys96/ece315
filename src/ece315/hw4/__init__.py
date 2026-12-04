from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from numpy import exp, pi
from numpy.fft import fft, fftfreq, fftshift

from ece315 import paths
from ece315.paths import ece315_dir, set_plots_dir
from ece315.plottable import Plottable
from ece315.utils import u

# Set up path to save plots to
hw_dir = Path(ece315_dir / "hw4")
plots_dir = Path(hw_dir / "plots")
set_plots_dir(plots_dir)


@dataclass()
class LinearChirp:
    amplitude: float
    initial_time: float
    final_time: float
    initial_freq: float
    final_freq: float
    initial_phase: float

    @property
    def freq_roc(self) -> float:
        df = self.final_freq - self.initial_freq
        dt = self.final_time - self.initial_time
        return df / dt

    def phase_from_time(self, t: np.ndarray) -> np.ndarray:
        return (
            0.5 * self.freq_roc * (t - self.initial_time) ** 2
            + self.initial_freq * (t - self.initial_time)
            + self.initial_phase
        )

    def get_values_at(self, t: np.ndarray) -> np.ndarray:
        phase = self.phase_from_time(t)
        return self.amplitude * np.sin(2 * pi * phase)


def main() -> None:
    Wp2c, Xp2c = xp2c()

    chirp = LinearChirp(
        amplitude=4,
        initial_time=0,
        final_time=2,
        initial_freq=4,
        final_freq=16,
        initial_phase=0,
    )

    # Problem 5
    chirp_x2 = LinearChirp(
        amplitude=4,
        initial_time=0,
        final_time=2,
        initial_freq=400,
        final_freq=2400,
        initial_phase=0,
    )
    fs_x2 = 8192
    n_x2 = int((chirp_x2.final_time - chirp_x2.initial_time) * fs_x2)
    x2_dft = fft(chirp_x2.get_values_at(np.arange(n_x2) / fs_x2))
    f_dft = fftshift(fftfreq(n_x2, d=1 / fs_x2))
    x2_ctft = fftshift(x2_dft) / fs_x2
    band = (f_dft >= -fs_x2 / 4) & (f_dft <= fs_x2 / 4)
    H = h5j(f_dft)
    Y = x2_ctft * H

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
            domain=np.linspace(-8, 8, 1000, True),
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
            title="$X[e^{j\\Omega}]$ - DTFT of $x[n]$ - Problem 4b-i",
            fn=xp4b1,
            domain=np.linspace(-1 * np.pi, np.pi, num=2048, endpoint=False),
            kind="ctx",
            xlab="$\\Omega$",
            ylab="amplitude",
        ),
        Plottable(
            title="$X[e^{j\\Omega}]$ - DFT of $x[n]$ - Problem 4b-ii",
            fn=xp4b2,
            domain=np.linspace(-1 * np.pi, np.pi, num=2048, endpoint=False),
            kind="ctx",
            xlab="$\\Omega$",
            ylab="amplitude",
        ),
        Plottable(
            title="Linear Chirp $A = 4$, $t_0 = 0$s, $t_1 = 2$s, $f_0 = 4$Hz, $f_1 = 16$Hz, $\\phi_0 = 0$ rads",
            fn=lambda t: chirp.get_values_at(t),
            domain=np.linspace(chirp.initial_time, chirp.final_time, num=1024),
            kind="ct",
            xlab="t (seconds)",
            ylab="amplitude",
        ),
        Plottable(
            title="Approximate Magnitude of $X_s(e^{j\\Omega})$ - Problem 5e",
            fn=lambda _t: abs(x2_dft),
            domain=2 * pi * np.arange(n_x2) / n_x2,
            kind="ct",
            xlab="$\\Omega$",
            ylab="amplitude",
        ),
        Plottable(
            title="Magnitude of $X_{\\delta}(f)$ - Problem 5g",
            fn=lambda _f: np.tile(np.abs(fftshift(x2_dft)), 3),
            domain=np.linspace(-3 * fs_x2 / 2, 3 * fs_x2 / 2, 3 * n_x2, endpoint=False),
            kind="ct",
            xlab="$f$ (Hz)",
            ylab="amplitude",
        ),
        Plottable(
            title="Magnitude of $X_{2}(f)$ - Problem 5h",
            fn=lambda _f: np.abs(x2_ctft[band]),
            domain=f_dft[band],
            kind="ct",
            xlab="$f$ (Hz)",
            ylab="amplitude",
        ),
        Plottable(
            title="Approximation $Y_2(f)$ - Problem 5j",
            fn=lambda _f: Y[band],
            domain=f_dft[band],
            kind="ctx",
            xlab="$f$ (Hz)",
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
    t = np.linspace(-3, 3, 1000, True)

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

    dft = fft(vec)
    return fftshift(dft)


def h5j(f: np.ndarray) -> np.ndarray:
    return (1j * pi * f - 0.5) / (-2 * pi**2 * f**2 + 2j * pi * f + 1)


if __name__ == "__main__":
    main()
