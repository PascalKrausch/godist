"""Erzeugt Referenzwerte für die Zeitreihendiagnostik (ACF, PACF, Ljung-Box).

Verwendet statsmodels.tsa.stattools:
- acf(x, nlags, adjusted=False): biased Sample-ACF, Nenner n wie in Go.
- pacf(x, nlags, method='ywm'): Yule-Walker auf der biased ACF
  (Method of Moments), äquivalent zur Durbin-Levinson-Rekursion in Go.
- acorr_ljungbox(x, lags=h): Ljung-Box-Statistik und p-Wert.

Ausgabe: evaluation/timeseries_fixtures.json, das vom Go-Test
pkg/distribution/autocorrelation_reference_test.go ausgewertet wird.

Aufruf aus dem Repository-Wurzelverzeichnis:

    evaluation/.venv/bin/python evaluation/timeseries_reference.py
"""

import json
import os

import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, pacf

OUT_PATH = os.path.join(os.path.dirname(__file__), "timeseries_fixtures.json")
SEED = 2024


def ar1(rng, rho, n, sigma=1.0):
    x = np.empty(n)
    x[0] = rng.standard_normal()
    innov = sigma * np.sqrt(1 - rho * rho)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + innov * rng.standard_normal()
    return x


def ar2(rng, phi1, phi2, n):
    x = np.empty(n)
    x[0] = rng.standard_normal()
    x[1] = rng.standard_normal()
    for t in range(2, n):
        x[t] = phi1 * x[t - 1] + phi2 * x[t - 2] + rng.standard_normal()
    return x


def seasonal(rng, period, amp, n):
    t = np.arange(n)
    return amp * np.sin(2 * np.pi * t / period) + 0.3 * rng.standard_normal(n)


def main():
    rng = np.random.default_rng(SEED)
    cases = {}

    def add(name, x, nlag=None):
        x = np.asarray(x, dtype=float)
        n = len(x)
        if nlag is None:
            # statsmodels verlangt nlags < n/2 für pacf.
            nlag = min(10, n // 2 - 1)
        acf_vals = acf(x, nlags=nlag, adjusted=False, fft=False)
        pacf_vals = pacf(x, nlags=nlag, method="ywm")
        lb = acorr_ljungbox(x, lags=[nlag], return_df=True)
        cases[name] = {
            "data": x.tolist(),
            "nlag": nlag,
            "acf": acf_vals.tolist(),
            "pacf": pacf_vals.tolist(),
            "lb_lags": int(lb.index[0]),
            "lb_q": float(lb.lb_stat.iloc[0]),
            "lb_p": float(lb.lb_pvalue.iloc[0]),
        }
        print(
            f"{name}: n={n} nlag={nlag} "
            f"acf1={acf_vals[1]:.4f} pacf1={pacf_vals[1]:.4f} "
            f"lb_q={lb.lb_stat.iloc[0]:.3f} lb_p={lb.lb_pvalue.iloc[0]:.4f}"
        )

    add("white_noise_n300", rng.standard_normal(300))
    add("ar1_rho07_n400", ar1(rng, 0.7, 400))
    add("ar1_rho_neg03_n250", ar1(rng, -0.3, 250))
    add("ar2_n350", ar2(rng, 0.5, -0.3, 350))
    add("trend_n200", np.linspace(0, 10, 200) + 0.1 * rng.standard_normal(200))
    add("alternating_n120", np.where(np.arange(120) % 2 == 0, 1.0, -1.0))
    add("seasonal_period12_n240", seasonal(rng, 12, 2.0, 240))
    add("lognormal_ar1ish_n180", np.exp(ar1(rng, 0.4, 180, sigma=0.5)))
    add("small_n30", rng.standard_normal(30))
    add("tiny_n8", rng.standard_normal(8))
    # Fast konstante Anteile plus Rauschen (Ties)
    add("ties_n100", np.round(rng.standard_normal(100), 1))

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=1)
    print(f"\nFixtures geschrieben nach {OUT_PATH}")


if __name__ == "__main__":
    main()
