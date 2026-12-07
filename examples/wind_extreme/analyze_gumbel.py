"""Gumbel-Anpassung der jährlichen Windböen-Maxima je Standort über die distfit-CLI.

Die Eingabedateien (*_maxima.json) werden von download.py erzeugt.
Die Binary kommt aus der Umgebungsvariable DISTFIT_BIN, andernfalls wird sie aus dem Repo gebaut.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "consumers" / "python"))

from distfit_client import run_distfit  # noqa: E402

MODEL = "gumbel"
COLUMN = "max_wind_gust"
SUFFIX = "_maxima.json"


def build_distfit(tmpdir: str) -> str:
    binary = os.path.join(tmpdir, "distfit")
    subprocess.run(["go", "build", "-o", binary, "./cmd/distfit"], cwd=REPO, check=True)
    return binary


def location_name(path: Path) -> str:
    return path.name.removesuffix(SUFFIX).replace("_", " ")


def pearson(x: list, y: list) -> float:
    n = len(x)
    mean_x, mean_y = sum(x) / n, sum(y) / n
    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    var_x = sum((a - mean_x) ** 2 for a in x)
    var_y = sum((b - mean_y) ** 2 for b in y)
    return cov / (var_x * var_y) ** 0.5 if var_x and var_y else float("nan")


def scale(value: float, lo: float, hi: float, steps: int) -> int:
    if hi == lo:
        return 0
    return round((value - lo) / (hi - lo) * steps)


def plot_scatter(x: list, y: list, width: int = 60, height: int = 20) -> None:
    grid = [[" "] * width for _ in range(height)]
    for xi, yi in zip(x, y):
        col = scale(xi, min(x), max(x), width - 1)
        row = height - 1 - scale(yi, min(y), max(y), height - 1)
        grid[row][col] = "●"

    print("\nStreudiagramm Skala (β, y) gegen Lage (μ, x):")
    print(f"{max(y):8.2f} ┤")
    for line in grid:
        print("         │" + "".join(line))
    print(f"{min(y):8.2f} └" + "─" * width)
    print(f"          {min(x):<10.2f}{'':>{width - 20}}{max(x):>10.2f}")


def main() -> None:
    files = sorted(HERE.glob(f"*{SUFFIX}"))
    if not files:
        print("Keine *_maxima.json-Dateien gefunden. Bitte zuerst download.py ausführen.")
        return

    with tempfile.TemporaryDirectory() as tmp:
        binary = os.environ.get("DISTFIT_BIN") or build_distfit(tmp)

        print("\nGumbel-Parameter der Jahresmaxima pro Standort (Windböen, km/h):")
        print("┌────────────────────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────┐")
        print("│ Standort               │ Lage (μ) │ Skala (β)│ AIC      │ KS       │ RMSE     │ n    │")
        print("├────────────────────────┼──────────┼──────────┼──────────┼──────────┼──────────┼──────┤")

        mus, betas = [], []
        for path in files:
            name = location_name(path)
            try:
                report = run_distfit(binary, [f"-file={path}", f"-column={COLUMN}", f"-include={MODEL}", "-format=json"])
                fit = next((m for m in report.models if m.name.lower() == MODEL), None)
                if fit is None:
                    raise RuntimeError("kein Gumbel-Ergebnis")
            except (RuntimeError, ValueError) as err:
                print(f"│ {name:<22} │ Fehler: {err}")
                continue

            mu, beta = fit.params["mu"], fit.params["beta"]
            print(f"│ {name:<22} │ {mu:8.4f} │ {beta:8.4f} │ {fit.aic:8.2f} │ {fit.ks_statistic:8.4f} │ "
                  f"{fit.rmse:8.4f} │ {report.sample_size:4d} │")
            mus.append(mu)
            betas.append(beta)

        print("└────────────────────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────┘")

    if len(mus) >= 2:
        r = pearson(mus, betas)
        print(f"\nPearson-Korrelation Lage/Skala (n={len(mus)}): {r:.4f}")
        plot_scatter(mus, betas)
    print()


if __name__ == "__main__":
    main()
