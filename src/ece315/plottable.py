from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from matplotlib import pyplot as plt

from ece315 import paths

plt.style.use("seaborn-v0_8-muted")

img_title_trans_table = str.maketrans(
    "", "", "${\\} "
)  # table of chars to remove for image title


# Dataclass to hold information about a function and its plot attributes
@dataclass()
class Plottable:
    fn: Callable
    title: str
    kind: Literal["ct", "dt", "ctx", "dtx"] = "dt"
    xlim: tuple[float, float] | None = None
    xlab: str = ""
    ylim: tuple[float, float] | None = None
    ylab: str = ""
    xstep: int | None = None
    ystep: int | None = None
    domain: np.ndarray | None = None
    unit: str = ""
    unit_imag: str = ""

    def plot(self) -> None:
        match self.kind:
            case "ct":
                self.plot_ct()
            case "dt":
                self.plot_dt()
            case "ctx":
                self.implot_ct()
            case "dtx":
                self.implot_dt()

    def plot_ct(self) -> None:
        t = (
            self.domain
            if self.domain is not None
            else np.linspace(-10, 10, endpoint=True)
        )
        plt.figure()
        self._set_styles()
        plt.plot(t, self.fn(t))
        self._savefig()

    def implot_ct(self) -> None:
        t = (
            self.domain
            if self.domain is not None
            else np.linspace(-10, 10, num=1000, endpoint=True)
        )
        xt = self.fn(t)
        self._two_panel(
            t,
            np.abs(xt),
            np.angle(xt),
            f"Magnitude ({self.unit})" if self.unit else "Magnitude (unitless)",
            "Phase (rad)",
            "-magnitude-phase",
            stem=False,
        )
        self._two_panel(
            t,
            np.real(xt),
            np.imag(xt),
            f"Real Part ({self.unit})" if self.unit else "Real Part",
            f"Imaginary Part ({self.unit_imag})"
            if self.unit_imag
            else "Imaginary Part",
            "-real-imag",
            stem=False,
        )

    def _two_panel(self, x, f1, f2, y1: str, y2: str, suffix: str, stem: bool) -> None:
        fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(7, 6))
        draw = (lambda ax, y: ax.stem(x, y)) if stem else (lambda ax, y: ax.plot(x, y))
        draw(a1, f1)
        draw(a2, f2)
        for ax in (a1, a2):
            ax.grid()
        a1.set_ylabel(y1)
        a2.set_ylabel(y2)
        a2.set_xlabel(self.xlab)
        if self.xlim is not None:
            a2.set_xlim(self.xlim)
        if self.ylim is not None:
            a1.set_ylim(self.ylim)
        fig.suptitle(self.title)
        self._savefig(suffix)

    def plot_dt(self) -> None:
        n = self.domain if self.domain is not None else np.arange(-10, 11)
        plt.figure()
        self._set_styles()
        plt.stem(n, self.fn(n))
        self._savefig()

    def implot_dt(self) -> None:
        n = self.domain if self.domain is not None else np.arange(-10, 11)
        xn = self.fn(n)
        self._two_panel(
            n,
            np.abs(xn),
            np.angle(xn),
            f"Magnitude ({self.unit})" if self.unit else "Magnitude (unitless)",
            "Phase (rad)",
            "-magnitude-phase",
            stem=True,
        )
        self._two_panel(
            n,
            np.real(xn),
            np.imag(xn),
            f"Real Part ({self.unit})" if self.unit else "Real Part",
            f"Imaginary Part ({self.unit_imag})"
            if self.unit_imag
            else "Imaginary Part",
            "-real-imag",
            stem=True,
        )

    def _set_styles(self) -> None:
        plt.title(self.title)
        plt.xlabel(self.xlab)
        plt.ylabel(self.unit if self.ylab == "" else self.ylab)
        if self.xlim is not None:
            plt.xlim(self.xlim)
        if self.ylim is not None:
            plt.ylim(self.ylim)
        plt.grid()

    def _set_imstyles(self) -> None:
        self._set_styles()
        plt.legend()

    def _savefig(self, fname_append: str = "") -> None:
        cleaned_img_title = (
            self.title.translate(img_title_trans_table).lower()
            + fname_append.translate(img_title_trans_table).lower()
        )
        plt.savefig(paths.plots_dir / cleaned_img_title, dpi=200, bbox_inches="tight")
