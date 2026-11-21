from pathlib import Path

cwd = Path.cwd()
src_dir = cwd / "src"
ece315_dir = src_dir / "ece315"
plots_dir: Path = cwd


def set_plots_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    global plots_dir
    plots_dir = path
