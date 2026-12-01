from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from ece315.paths import ece315_dir, set_plots_dir
from ece315.plottable import Plottable

hw_dir = Path(ece315_dir / "hw4")
plots_dir = Path(hw_dir / "plots")

set_plots_dir(plots_dir)


def main() -> None:
    # Create a list of plottable functions
    plots = []

    # For each function in plots, create a figure, and plot the function of n on it
    for p in plots:
        p.plot()

    try:
        plt.show()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
