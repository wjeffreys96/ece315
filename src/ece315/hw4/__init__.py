from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from numpy import exp, pi

from ece315 import paths
from ece315.paths import ece315_dir, set_plots_dir
from ece315.plottable import Plottable

hw_dir = Path(ece315_dir / "hw4")
plots_dir = Path(hw_dir / "plots")

set_plots_dir(plots_dir)

NUM_SAMPLES = 1000


def main() -> None:
    plots = [
        Plottable(
            title="$xp1(t)$",
            fn=xp1,
            domain=np.linspace(-9, 9, NUM_SAMPLES, endpoint=True),
            kind="ct",
            xlab="Time (t)",
            ylab="x(t)",
        ),
        Plottable(
            title="$Xp1b(k)$",
            fn=xp1b,
            domain=np.arange(-20, 21),
            kind="dtx",
            xlab="k",
            ylab="X(k)",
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
        print(e_jkwt.shape, X_k.shape, k.shape, k_pivot.shape)
        x_N = np.sum(X_k * e_jkwt, axis=0)
        plt.plot(t, x_N.real, label=f"$N={N}$")

    plt.xlabel("Time (t)")
    plt.ylabel("amplitude")
    plt.grid()
    plt.legend()
    plt.savefig(paths.plots_dir / "xp1c", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
