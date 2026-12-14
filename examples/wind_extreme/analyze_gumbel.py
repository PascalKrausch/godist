"""Gumbel-Anpassung der jährlichen Windböen-Maxima je Standort über die distfit-CLI.

Pro Standort werden Lage/Skala geschätzt und die Return Levels für T = 10, 50 und 100 Jahre
über `-return-periods` berechnet. Die Eingabedateien (*_maxima.json) werden von download.py erzeugt.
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
RETURN_PERIODS = [10, 50, 100]


def build_distfit(tmpdir: str) -> str:
    binary = os.path.join(tmpdir, "distfit")
    subprocess.run(["go", "build", "-o", binary, "./cmd/distfit"], cwd=REPO, check=True)
    return binary


def location_name(path: Path) -> str:
    return path.name.removesuffix(SUFFIX).replace("_", " ")


WIDTHS = [22, 8, 8] + [8] * len(RETURN_PERIODS) + [4]


def row(cells: list) -> str:
    return "│ " + " │ ".join(cells) + " │"


def border(left: str, mid: str, right: str) -> str:
    return left + mid.join("─" * (w + 2) for w in WIDTHS) + right


def main() -> None:
    files = sorted(HERE.glob(f"*{SUFFIX}"))
    if not files:
        print("Keine *_maxima.json-Dateien gefunden. Bitte zuerst download.py ausführen.")
        return

    with tempfile.TemporaryDirectory() as tmp:
        binary = os.environ.get("DISTFIT_BIN") or build_distfit(tmp)

        periods_arg = ",".join(str(t) for t in RETURN_PERIODS)
        headers = ["Standort", "Lage (μ)", "Skala β"] + [f"RL T={t}" for t in RETURN_PERIODS] + ["n"]

        print("\nGumbel-Parameter und Return Levels der Jahresmaxima pro Standort (Windböen, km/h):")
        print(border("┌", "┬", "┐"))
        print(row([f"{h:<{w}}" for h, w in zip(headers, WIDTHS)]))
        print(border("├", "┼", "┤"))

        for path in files:
            name = location_name(path)
            try:
                report = run_distfit(binary, [
                    f"-file={path}", f"-column={COLUMN}", f"-include={MODEL}",
                    f"-return-periods={periods_arg}", "-format=json",
                ])
                fit = next((m for m in report.models if m.name.lower() == MODEL), None)
                if fit is None:
                    raise RuntimeError("kein Gumbel-Ergebnis")
            except (RuntimeError, ValueError) as err:
                print(f"│ {name:<22} │ Fehler: {err}")
                continue

            levels = {int(rl["period"]): rl["level"] for rl in fit.return_levels or []}
            level_cells = [
                f"{levels[t]:>8.2f}" if levels.get(t) is not None else f"{'–':>8}" for t in RETURN_PERIODS
            ]
            cells = [
                f"{name:<22}",
                f"{fit.params['mu']:>8.4f}",
                f"{fit.params['beta']:>8.4f}",
                *level_cells,
                f"{report.sample_size:>4d}",
            ]
            print(row(cells))

        print(border("└", "┴", "┘"))
    print()


if __name__ == "__main__":
    main()
