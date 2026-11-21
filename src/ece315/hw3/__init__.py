from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import freqs, freqz

from ece315.paths import ece315_dir, set_plots_dir
from ece315.plottable import Plottable

hw_dir = Path(ece315_dir / "hw3")
plots_dir = Path(hw_dir / "plots")

set_plots_dir(plots_dir)


def main() -> None:
    # Create a list of plottable functions
    plots = [
        Plottable(
            title="$y_{p1}[n]$",
            fn=y_p1,
        ),
        Plottable(
            title="$h_{p2e}[n]$",
            fn=h_p2,
            domain=np.arange(-25, 26),
            xlim=(-5, 25),
            kind="dtx",
        ),
        Plottable(
            title="$y_{p3a}[\\Omega]$",
            fn=y_p3a,
            domain=np.linspace(0, np.pi, num=512, endpoint=True),
            xlim=(0, np.pi),
            xlab="rad/sample",
            kind="ctx",
        ),
        Plottable(
            title="$y_{p3b}[\\Omega]$ - scipy freqz",
            fn=y_p3b,
            domain=np.linspace(0, np.pi, num=512, endpoint=True),
            xlim=(0, np.pi),
            xlab="rad/sample",
            kind="ctx",
        ),
        Plottable(
            title="$y_{p4}[t]$",
            fn=y_p4,
            kind="ct",
            domain=np.linspace(0, 8, endpoint=True, num=2001),
        ),
        Plottable(
            title="$y_{p5a}[\\omega]$",
            fn=y_p5a,
            domain=np.linspace(-15, 15, num=1024, endpoint=True),
            xlim=(-15, 15),
            xlab="rad/min",
            kind="ctx",
        ),
        Plottable(
            title="$y_{p5b}[\\omega]$ - scipy freqs",
            fn=y_p5b,
            domain=np.linspace(-15, 15, num=1024, endpoint=True),
            xlim=(-15, 15),
            xlab="rad/min",
            kind="ctx",
        ),
    ]

    hand_calcs_1e = [2, 3, -6, -7, -5, -1]

    n = np.arange(-10, 11)
    y = y_p1(n)

    print(n[y != 0], y[y != 0])  # [-1  0  1  2  3  4] [ 2  3 -6 -7 -5 -1]
    print(np.allclose(hand_calcs_1e, y[y != 0]))  # True

    # For each function in plots, create a figure, and plot the function of n on it
    for p in plots:
        p.plot()

    try:
        plt.show()
    except KeyboardInterrupt:
        pass


def h_p1(n: np.ndarray) -> np.ndarray:
    ret = np.zeros_like(n)
    ret[n == 1] = 2
    ret[n == 2] = -3
    ret[n == 3] = -1
    return ret


def x_p1(n: np.ndarray) -> np.ndarray:
    ret = np.zeros_like(n)
    ret[n == -2] = 1
    ret[n == -1] = 3
    ret[n == 0] = 2
    ret[n == 1] = 1
    return ret


def y_p1(n: np.ndarray) -> np.ndarray:
    return np.convolve(x_p1(n), h_p1(n), "same")


def h_p2(n: np.ndarray) -> np.ndarray:
    u = np.heaviside(n, 1)
    u_2 = np.heaviside(n - 2, 1)
    a = (1 - 1j) / 2
    b = (1 + 1j) / 2
    h_hat = lambda n: a * (b**n) + b * (a**n)
    return -2 * h_hat(n) * u + 3 * h_hat(n - 2) * u_2


def y_p3a(W: np.ndarray) -> np.ndarray:
    z = np.exp(1j * W)
    return (-2 * z**2 + 3 * z) / (z**2 - z + 0.5)


def y_p3b(w: np.ndarray) -> np.ndarray:
    num = [-2, 3]
    denom = [1, -1, 1 / 2]
    (_w, h) = freqz(num, denom, worN=w)
    return h


def y_p4(t: np.ndarray) -> np.ndarray:
    return np.piecewise(
        t,
        [
            (3 <= t) & (t < 4),
            (4 <= t) & (t < 5),
            (5 <= t) & (t < 6),
            (6 <= t) & (t < 7),
        ],
        [
            lambda t: (-1 / 3) * t**3 + (11 / 2) * t**2 - 26 * t + (75 / 2),
            lambda t: t**3 - 16.5 * t**2 + 87 * t - (887 / 6),
            lambda t: -1 / 3,
            lambda t: (-2 / 3) * t**3 + 11 * t**2 - 58 * t + (287 / 3),
        ],
    )


def y_p5a(w: np.ndarray) -> np.ndarray:
    num = 2 * w**2 + 1j * w + 5
    denom = -1 * w**2 + 2j * w + 5
    return num / denom


def y_p5b(w: np.ndarray) -> np.ndarray:
    num = [-2, 1, 5]
    denom = [1, 2, 5]
    (_w, h) = freqs(num, denom, worN=w)
    return h


if __name__ == "__main__":
    main()
