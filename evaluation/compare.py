
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import silverman_reference
from scipy.stats import (
    beta as beta_dist,
    burr12,
    expon,
    fisk,
    gamma,
    gengamma,
    genextreme,
    gumbel_r,
    invgauss,
    kurtosis,
    laplace,
    logistic,
    lognorm,
    norm,
    pareto,
    chi2,
    t as student_t,
    cauchy,
    rayleigh,
    skew,
    skewnorm,
    weibull_min,
)


STUDENT_T_NU_FLAT = 1000.0


def load_data(path, column):
    if path.lower().endswith(".json"):
        df = pd.read_json(path)
    else:
        # Delimiter per Sniffer: winequality nutzt ";", abalone ",".
        df = pd.read_csv(
            path,
            sep=None,
            engine="python",
            quotechar='"',
            skipinitialspace=True,
        )

    if column.isdigit():
        col = df.columns[int(column)]
    else:
        col = column

    data = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    data = data[np.isfinite(data)]

    if len(data) == 0:
        raise ValueError(f"Keine gültigen Daten in Spalte {col!r}")

    return data, str(col)


def build_go_binary(target_dir):
    """Kompiliert die CLI einmalig, damit Laufzeitmessungen keine Build-Zeit enthalten."""
    binary = os.path.join(target_dir, "distfit")
    proc = subprocess.run(
        ["go", "build", "-o", binary, "./cmd/distfit"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"go build fehlgeschlagen:\n{proc.stderr}")
    return binary


def run_go(binary, path, column, extra_args=()):
    cmd = [
        binary,
        "-file", path,
        "-column", column,
        "-all",
        "-format=json",
        *extra_args,
    ]

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    if proc.returncode != 0:
        raise RuntimeError(
            f"Go-CLI fehlgeschlagen:\n{proc.stderr or proc.stdout}"
        )

    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "Die Go-CLI hat keine gültige JSON-Ausgabe geliefert.\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        ) from exc


def cdf_rmse(data, cdf, cdf_left=None):
    """RMSE zwischen empirischer und angepasster CDF, Sprungmitten pro Tie-Gruppe.

    Gleiche Werte bilden eine Gruppe [i, j) mit ECDF-Mitte (i+j)/(2n) und
    Modell-Mitte (F(x-)+F(x))/2; für stetige Werte ist das (i+0.5)/n.
    """
    x = np.sort(data)
    n = len(x)
    if cdf_left is None:
        cdf_left = cdf

    vals, starts, counts = np.unique(x, return_index=True, return_counts=True)
    right = np.asarray(cdf(vals), dtype=float)
    left = np.asarray(cdf_left(vals), dtype=float)
    if not (np.all(np.isfinite(right)) and np.all(np.isfinite(left))):
        return float("nan")

    ecdf_mid = (starts + starts + counts) / (2 * n)
    model_mid = (left + right) / 2
    return float(np.sqrt(np.sum(counts * (model_mid - ecdf_mid) ** 2) / n))


DESCRIPTIVE_KEYS = [
    "mean", "median", "variance", "std_dev", "min", "q1", "q3", "max", "skewness", "kurtosis",
]


def describe_scipy(data):
    """Referenz für internal/stats: ddof=1, Quantile linear (Typ 7), Schiefe und Excess-Kurtosis bias-korrigiert (G1/G2)."""
    x = np.sort(data)
    n = len(x)
    std = float(np.std(x, ddof=1)) if n >= 2 else float("nan")
    q1, q3 = np.percentile(x, [25, 75])
    defined = std > 0
    return {
        "n": n,
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "variance": float(np.var(x, ddof=1)) if n >= 2 else float("nan"),
        "std_dev": std,
        "min": float(x[0]),
        "q1": float(q1),
        "q3": float(q3),
        "max": float(x[-1]),
        "skewness": float(skew(x, bias=False)) if n >= 3 and defined else float("nan"),
        "kurtosis": float(kurtosis(x, fisher=True, bias=False)) if n >= 4 and defined else float("nan"),
    }


def compare_descriptive(go_desc, sci_desc, tol):
    """Vergleicht die Kennzahlen; null im JSON gilt als NaN. Liefert Zeilen und Abweichungen."""
    rows, mismatches = [], []
    for key in DESCRIPTIVE_KEYS:
        go_val = go_desc.get(key)
        go_val = float("nan") if go_val is None else float(go_val)
        sci_val = sci_desc[key]
        if np.isnan(go_val) and np.isnan(sci_val):
            diff = 0.0
        elif np.isnan(go_val) or np.isnan(sci_val):
            diff = float("nan")
            mismatches.append(f"{key}: Go={go_val} SciPy={sci_val}")
        else:
            diff = go_val - sci_val
            if abs(diff) > tol:
                mismatches.append(f"{key}: Abweichung {diff:.3g}")
        rows.append((key, go_val, sci_val, diff))
    if go_desc.get("n") != sci_desc["n"]:
        mismatches.append(f"n: Go={go_desc.get('n')} SciPy={sci_desc['n']}")
    return rows, mismatches


def fit_gengamma_mle(data):
    """Robustere SciPy-Referenz für die Generalized-Gamma-MLE.

    gengamma.fit landet auf manchen Datensätzen in lokalen Optima. Daher werden
    zusätzlich Nelder-Mead-Starts auf (log a, c, log scale) gerechnet und das
    beste Ergebnis behalten. Liefert (loglik, a, c, scale).
    """
    a0, c0, _, s0 = gengamma.fit(data, floc=0)
    starts = [
        (a0, c0, s0),
        (1.0, 1.0, 1.0),
        (2.0, -5.0, 5.0),
        (0.5, -20.0, 10.0),
    ]

    def nll(theta):
        la, c, ls = theta
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            try:
                ll = np.sum(gengamma.logpdf(data, np.exp(la), c, loc=0, scale=np.exp(ls)))
            except (ValueError, FloatingPointError):
                return np.inf
        return -ll if np.isfinite(ll) else np.inf

    best = None
    for a_s, c_s, s_s in starts:
        res = minimize(
            nll,
            [np.log(a_s), c_s, np.log(s_s)],
            method="Nelder-Mead",
            options={"maxiter": 10000, "xatol": 1e-7, "fatol": 1e-7},
        )
        if best is None or res.fun < best.fun:
            best = res

    a = float(np.exp(best.x[0]))
    c = float(best.x[1])
    scale = float(np.exp(best.x[2]))
    return -float(best.fun), a, c, scale


# ZeroInflatable-Basen aus pkg/distribution/catalog.go; der CLI FIT-Modus
# firmiert daraus ZI-<Basis>-Kandidaten.
ZI_BASES = [
    "Weibull", "LogNormal", "Gamma", "Exponential", "Rayleigh",
    "LogLogistic", "BurrXII", "Pareto", "ChiSquare", "InverseGaussian",
    "GeneralizedGamma",
]
ZI_NAMES = ["ZI-" + base for base in ZI_BASES]

# Modellnamen des Standardlaufs (PolicyFastFail).
BASE_NAMES = [
    "Gumbel", "GEV", "Beta", "LogNormal", "Gamma",
    "Normal", "SkewNormal", "Weibull", "Exponential",
    "Laplace", "Logistic", "LogLogistic", "Rayleigh", "Pareto", "ChiSquare", "Cauchy", "StudentT",
    "BurrXII", "InverseGaussian", "GeneralizedGamma",
]


def ks_grouped(data, cdf, cdf_left=None):
    """KS-Statistik nach Go-Konvention (evaluateFitSorted): Bindungsgruppen
    und Sprungstellen werden gemeinsam betrachtet. cdf_left(x) = F(x-), für
    stetige Verteilungen identisch zu cdf(x)."""
    x = np.sort(np.asarray(data, dtype=float))
    n = len(x)
    if cdf_left is None:
        cdf_left = cdf
    ks = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and x[j] == x[i]:
            j += 1
        model_right = float(np.asarray(cdf(x[i]), dtype=float))
        model_left = float(np.asarray(cdf_left(x[i]), dtype=float))
        ks = max(ks, abs(model_left - i / n), abs(model_right - j / n))
        i = j
    return ks


def fit_scipy_zi(name, data):
    """SciPy-Referenz für ZeroInflated: geschlossene MLE p0 = Anteil der Nullen,
    Basisverteilung per MLE auf den positiven Werten.

    LogLik = n0·ln(p0) + npos·ln(1−p0) + LL_Basis(positiv), k = k_Basis + 1.
    Die CDF ist p0 + (1−p0)·F_Basis(x) für x > 0 und besitz eine Sprungstelle
    bei 0; KS und RMSE werden daher mit der Go-Grouped-Variante berechnet.
    """
    base_name = name[3:]
    if base_name not in ZI_BASES:
        raise ValueError(f"Unbekannte Zero-Inflated-Verteilung: {name}")
    data = np.asarray(data, dtype=float)
    if np.any(data < 0):
        raise ValueError(f"{name}: Negative Werte werden von Go abgelehnt")
    zeros = int(np.count_nonzero(data == 0))
    positives = data[data > 0]
    n = len(data)
    if zeros == 0:
        raise ValueError(f"{name}: keine Nullwerte, Zero-Inflation nicht sinnvoll")
    if len(positives) == 0:
        raise ValueError(f"{name}: keine positiven Werte für die Basisverteilung")

    base = fit_scipy(base_name, positives)
    p0 = zeros / n
    npos = len(positives)
    loglik = base["loglik"] + zeros * math.log(p0) + npos * math.log1p(-p0)
    k = base["k"] + 1

    base_cdf = base["cdf"]

    def cdf(x):
        xa = np.asarray(x, dtype=float)
        vals = p0 + (1 - p0) * base_cdf(np.where(xa > 0, xa, 1e-300))
        return np.where(xa >= 0, vals, 0.0)

    def cdf_left(x):
        xa = np.asarray(x, dtype=float)
        return np.where(xa > 0, cdf(xa), 0.0)

    params = dict(base["params"])
    params["p_zero"] = p0

    return {
        "params": params,
        "loglik": float(loglik),
        "aic": float(2 * k - 2 * loglik),
        "bic": float(k * math.log(n) - 2 * loglik),
        "ks": ks_grouped(data, cdf, cdf_left),
        "rmse": cdf_rmse(data, cdf, cdf_left),
        "n": n,
        "k": k,
        "degenerate": bool(base.get("degenerate")),
        "cdf": cdf,
    }


def fit_scipy(name, data):
    if name.startswith("ZI-"):
        return fit_scipy_zi(name, data)
    n = len(data)
    degenerate = False

    if name == "Weibull":
        if np.any(data <= 0):
            raise ValueError("Weibull mit loc=0 benötigt positive Daten")
        shape, _, scale = weibull_min.fit(data, floc=0)
        loglik = np.sum(weibull_min.logpdf(data, shape, loc=0, scale=scale))
        cdf = lambda x: weibull_min.cdf(x, shape, loc=0, scale=scale)
        params = {"shape": shape, "scale": scale}
        k = 2

    elif name == "Gamma":
        if np.any(data <= 0):
            raise ValueError("Gamma mit loc=0 benötigt positive Daten")
        alpha, _, scale = gamma.fit(data, floc=0)
        loglik = np.sum(gamma.logpdf(data, alpha, loc=0, scale=scale))
        cdf = lambda x: gamma.cdf(x, alpha, loc=0, scale=scale)
        params = {"alpha": alpha, "scale": scale}
        k = 2

    elif name == "LogNormal":
        if np.any(data <= 0):
            raise ValueError("LogNormal benötigt positive Daten")
        sigma, _, scale = lognorm.fit(data, floc=0)
        mu = np.log(scale)
        loglik = np.sum(lognorm.logpdf(data, sigma, loc=0, scale=scale))
        cdf = lambda x: lognorm.cdf(x, sigma, loc=0, scale=scale)
        params = {"mu": mu, "sigma": sigma}
        k = 2

    elif name == "Normal":
        mu, sigma = norm.fit(data)
        loglik = np.sum(norm.logpdf(data, loc=mu, scale=sigma))
        cdf = lambda x: norm.cdf(x, loc=mu, scale=sigma)
        params = {"mu": mu, "sigma": sigma}
        k = 2

    elif name == "Gumbel":
        mu, scale = gumbel_r.fit(data)
        loglik = np.sum(gumbel_r.logpdf(data, loc=mu, scale=scale))
        cdf = lambda x: gumbel_r.cdf(x, loc=mu, scale=scale)
        params = {"mu": mu, "beta": scale}
        k = 2

    elif name == "GEV":
        # Go-Fitter: 3-Parameter-MLE per L-BFGS; SciPy-Referenz über genextreme.fit.
        # genextreme(c, loc, scale) entspricht Go GEV{Xi: -c, Mu: loc, Sigma: scale}.
        c, loc, scale = genextreme.fit(data)
        loglik = np.sum(genextreme.logpdf(data, c, loc=loc, scale=scale))
        cdf = lambda x: genextreme.cdf(x, c, loc=loc, scale=scale)
        params = {"mu": loc, "sigma": scale, "xi": -c}
        k = 3

    elif name == "Exponential":
        if np.any(data < 0):
            raise ValueError("Exponential mit loc=0 benötigt x >= 0")
        _, scale = expon.fit(data, floc=0)
        loglik = np.sum(expon.logpdf(data, loc=0, scale=scale))
        cdf = lambda x: expon.cdf(x, loc=0, scale=scale)
        params = {"rate": 1.0 / scale}
        k = 1

    elif name == "Laplace":
        # Go-Fitter: mu = Median, scale = mittlere absolute Abweichung vom Median.
        # Das ist genau die MLE, die scipy.stats.laplace.fit ebenfalls liefert.
        mu, scale = laplace.fit(data)
        loglik = np.sum(laplace.logpdf(data, loc=mu, scale=scale))
        cdf = lambda x: laplace.cdf(x, loc=mu, scale=scale)
        params = {"mu": mu, "scale": scale}
        k = 2

    elif name == "Logistic":
        # Go-Fitter: MLE über die Score-Gleichungen, identisch zu scipy.stats.logistic.fit.
        mu, scale = logistic.fit(data)
        loglik = np.sum(logistic.logpdf(data, loc=mu, scale=scale))
        cdf = lambda x: logistic.cdf(x, loc=mu, scale=scale)
        params = {"mu": mu, "scale": scale}
        k = 2

    elif name == "LogLogistic":
        # Go-Fitter: exakte MLE als Logistic-MLE auf ln(x); scale = exp(mu), shape = 1/s.
        # fisk.fit wäre nur numerisch approximiert und würde vom Go-Ergebnis abweichen.
        if np.any(data <= 0):
            raise ValueError("LogLogistic benötigt positive Daten")
        mu, s = logistic.fit(np.log(data))
        scale, shape = np.exp(mu), 1.0 / s
        loglik = np.sum(fisk.logpdf(data, shape, loc=0, scale=scale))
        cdf = lambda x: fisk.cdf(x, shape, loc=0, scale=scale)
        params = {"scale": scale, "shape": shape}
        k = 2

    elif name == "Cauchy":
        # Go-Fitter: MLE über die Fixpunkt-Score-Gleichungen; SciPy-Referenz über cauchy.fit.
        mu, scale = cauchy.fit(data)
        loglik = np.sum(cauchy.logpdf(data, loc=mu, scale=scale))
        cdf = lambda x: cauchy.cdf(x, loc=mu, scale=scale)
        params = {"mu": mu, "scale": scale}
        k = 2

    elif name == "SkewNormal":
        # Go-Fitter: 3-Parameter-MLE per L-BFGS; SciPy-Referenz über skewnorm.fit.
        # skewnorm(a, loc, scale) entspricht Go SkewNormal{Alpha: a, Xi: loc, Omega: scale}.
        a, loc, scale = skewnorm.fit(data)
        loglik = np.sum(skewnorm.logpdf(data, a, loc=loc, scale=scale))
        cdf = lambda x: skewnorm.cdf(x, a, loc=loc, scale=scale)
        params = {"xi": loc, "omega": scale, "alpha": a}
        k = 3

    elif name == "StudentT":
        # Go-Fitter: ν per Profil-Likelihood, μ und s per EM; SciPy-Referenz über t.fit.
        df, mu, scale = student_t.fit(data)
        loglik = np.sum(student_t.logpdf(data, df, loc=mu, scale=scale))
        cdf = lambda x: student_t.cdf(x, df, loc=mu, scale=scale)
        params = {"mu": mu, "scale": scale, "nu": df}
        k = 3

    elif name == "Rayleigh":
        if np.any(data <= 0):
            raise ValueError("Rayleigh mit loc=0 benötigt positive Daten")
        _, scale = rayleigh.fit(data, floc=0)
        loglik = np.sum(rayleigh.logpdf(data, loc=0, scale=scale))
        cdf = lambda x: rayleigh.cdf(x, loc=0, scale=scale)
        params = {"scale": scale}
        k = 1

    elif name == "Pareto":
        if np.any(data <= 0):
            raise ValueError("Pareto mit loc=0 benötigt positive Daten")
        shape, _, scale = pareto.fit(data, floc=0)
        loglik = np.sum(pareto.logpdf(data, shape, loc=0, scale=scale))
        cdf = lambda x: pareto.cdf(x, shape, loc=0, scale=scale)
        params = {"shape": shape, "scale": scale}
        k = 2

    elif name == "ChiSquare":
        if np.any(data <= 0):
            raise ValueError("ChiSquare mit loc=0 benötigt positive Daten")
        df, _, _ = chi2.fit(data, floc=0, fscale=1)
        loglik = np.sum(chi2.logpdf(data, df, loc=0, scale=1))
        cdf = lambda x: chi2.cdf(x, df, loc=0, scale=1)
        params = {"df": df}
        k = 1

    elif name == "Beta":
        # Go-Fitter: 4-Parameter-MLE mit per ML geschätzten Grenzen
        # (Alpha, Beta > 1, min < dataMin, max > dataMax). Entspricht dem
        # freien loc/scale-Fit hier; k = 4 wie boundsEstimated in Go.
        # Läuft die Anpassung in den entarteten Grenzfall (Groß alpha/beta
        # oder vastly übermäßige Trägerbreite), lehnt Go den Kandidaten ab
        # (errBetaDegenerate); das wird hier analog markiert und der
        # Vergleich übersprungen, statt einen nicht existierenden Go-Fit
        # als Abweichung zu melden.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a, b, loc, scale = beta_dist.fit(data)
        width = float(scale)
        data_range = float(np.max(data) - np.min(data))
        loglik = float(np.sum(
            beta_dist.logpdf(data, a, b, loc=loc, scale=scale)
        ))
        if not np.isfinite(loglik):
            raise ValueError("Beta-Fit lieferte nicht-endliche Likelihood")
        cdf = lambda x: beta_dist.cdf(x, a, b, loc=loc, scale=scale)
        params = {
            "alpha": a,
            "beta": b,
            "min": loc,
            "max": loc + scale,
        }
        k = 4
        degenerate = (
            a > 1e4 or b > 1e4 or
            (data_range > 0 and width > 1e3 * data_range)
        )

    elif name == "BurrXII":
        # Go-Fitter: eigene profilierte MLE; SciPy-Referenz über burr12.fit.
        # burr12(c, d, scale) entspricht Go BurrXII{ShapeC: c, ShapeK: d, Scale: scale}.
        # Achtung: scipy.stats.burr ist eine andere (reziproke) Burr-Familie!
        if np.any(data <= 0):
            raise ValueError("BurrXII benötigt positive Daten")
        c, d, _, scale = burr12.fit(data, floc=0)

        # burr12.fit kann auf flachen Gratstopps (großes c) vorzeitig
        # enden; mit Nelder-Mead auf (ln c, ln d, ln scale) nachpolieren
        # und das Ergebnis nur übernehmen, wenn es die Likelihood verbessert.
        def burr_nll(theta):
            lc, ld, ls = theta
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                try:
                    ll = np.sum(burr12.logpdf(
                        data, np.exp(lc), np.exp(ld), loc=0, scale=np.exp(ls)
                    ))
                except (ValueError, FloatingPointError):
                    return np.inf
            return -ll if np.isfinite(ll) else np.inf

        start = np.array([np.log(c), np.log(d), np.log(scale)])
        ll_start = -burr_nll(start)
        res = minimize(
            burr_nll, start, method="Nelder-Mead",
            options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-10},
        )
        if -res.fun > ll_start:
            c, d, scale = np.exp(res.x[0]), np.exp(res.x[1]), np.exp(res.x[2])
        loglik = float(np.sum(burr12.logpdf(data, c, d, loc=0, scale=scale)))
        cdf = lambda x: burr12.cdf(x, c, d, loc=0, scale=scale)
        params = {"scale": scale, "shape_c": c, "shape_k": d}
        k = 3
        # Go lehnt Fits mit c oder k über 1e6 ab (Grenzfall, MLE nicht eindeutig).
        degenerate = c > 1e6 or d > 1e6

    elif name == "InverseGaussian":
        # Go-Fitter: geschlossene MLE (mu = mean, lambda = 1/(mean(1/x) − 1/mean(x))).
        # invgauss(mu_s, scale=s) entspricht Go InverseGaussian{Mu: s·mu_s, Lambda: s}.
        if np.any(data <= 0):
            raise ValueError("InverseGaussian benötigt positive Daten")
        mu_s, _, scale = invgauss.fit(data, floc=0)
        loglik = np.sum(invgauss.logpdf(data, mu_s, loc=0, scale=scale))
        cdf = lambda x: invgauss.cdf(x, mu_s, loc=0, scale=scale)
        params = {"mu": scale * mu_s, "lambda": scale}
        k = 2

    elif name == "GeneralizedGamma":
        # Go-Fitter: 3-Parameter-MLE per L-BFGS auf der in der Skala
        # profilierten Likelihood (power > 0 und power < 0); SciPy-Referenz
        # über fit_gengamma_mle (gengamma.fit + Multi-Start, da die
        # Standardanpassung lokale Optima finden kann).
        # gengamma(a, c, scale) entspricht
        # Go GeneralizedGamma{Shape: a, Power: c, Scale: scale}.
        if np.any(data <= 0):
            raise ValueError("GeneralizedGamma benötigt positive Daten")
        loglik, a, c, scale = fit_gengamma_mle(data)
        cdf = lambda x: gengamma.cdf(x, a, c, loc=0, scale=scale)
        params = {"shape": a, "scale": scale, "power": c}
        k = 3

    else:
        raise ValueError(f"Unbekannte Verteilung: {name}")

    aic = 2 * k - 2 * loglik
    bic = k * np.log(n) - 2 * loglik

    # KS-Statistik: beide empirische CDF-Sprungseiten berücksichtigen.
    x = np.sort(data)
    fx = cdf(x)
    i = np.arange(1, n + 1)
    d_plus = np.max(i / n - fx)
    d_minus = np.max(fx - (i - 1) / n)
    ks = float(max(d_plus, d_minus))

    return {
        "params": params,
        "loglik": float(loglik),
        "aic": float(aic),
        "bic": float(bic),
        "ks": ks,
        "rmse": cdf_rmse(data, cdf),
        "n": n,
        "k": k,
        "degenerate": degenerate,
        "cdf": cdf,
    }


class _ZIDist:
    """SciPy-Pendant für ZeroInflated.Quantile: 0 für p <= p0, sonst
    das (p − p0)/(1 − p0)-Quantil der Basisverteilung."""

    def __init__(self, base, p0):
        self._base = base
        self._p0 = p0

    def ppf(self, p):
        p = np.asarray(p, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            cond = p <= self._p0
            out = np.where(cond, 0.0, self._base.ppf((p - self._p0) / (1 - self._p0)))
        return out


def scipy_dist_from_params(name, params):
    """Baut die SciPy-Verteilung aus den Go-Parametern (Dict name -> Wert).

    Dient dem parametrischen Bootstrap: Go zieht aus dist.Quantile, die
    Referenz aus der SciPy-Umkehrfunktion mit denselben Parametern.
    """
    if name.startswith("ZI-"):
        return _ZIDist(scipy_dist_from_params(name[3:], params), float(params["p_zero"]))
    p = params
    if name == "Weibull":
        return weibull_min(p["shape"], loc=0, scale=p["scale"])
    if name == "Gamma":
        return gamma(p["alpha"], loc=0, scale=p["scale"])
    if name == "LogNormal":
        return lognorm(p["sigma"], loc=0, scale=math.exp(p["mu"]))
    if name == "Normal":
        return norm(loc=p["mu"], scale=p["sigma"])
    if name == "SkewNormal":
        return skewnorm(p["alpha"], loc=p["xi"], scale=p["omega"])
    if name == "Gumbel":
        return gumbel_r(loc=p["mu"], scale=p["beta"])
    if name == "GEV":
        # Go GEV{Xi} entspricht genextreme(c = -xi, loc, scale).
        return genextreme(-p["xi"], loc=p["mu"], scale=p["sigma"])
    if name == "Exponential":
        return expon(loc=0, scale=1.0 / p["rate"])
    if name == "Laplace":
        return laplace(loc=p["mu"], scale=p["scale"])
    if name == "Logistic":
        return logistic(loc=p["mu"], scale=p["scale"])
    if name == "LogLogistic":
        return fisk(p["shape"], loc=0, scale=p["scale"])
    if name == "Rayleigh":
        return rayleigh(loc=0, scale=p["scale"])
    if name == "Pareto":
        return pareto(p["shape"], loc=0, scale=p["scale"])
    if name == "ChiSquare":
        return chi2(p["df"], loc=0, scale=1)
    if name == "Cauchy":
        return cauchy(loc=p["mu"], scale=p["scale"])
    if name == "StudentT":
        return student_t(p["nu"], loc=p["mu"], scale=p["scale"])
    if name == "BurrXII":
        return burr12(p["shape_c"], p["shape_k"], loc=0, scale=p["scale"])
    if name == "InverseGaussian":
        return invgauss(p["mu"] / p["lambda"], loc=0, scale=p["lambda"])
    if name == "GeneralizedGamma":
        return gengamma(p["shape"], p["power"], loc=0, scale=p["scale"])
    if name == "Beta":
        return beta_dist(p["alpha"], p["beta"], loc=p["min"], scale=p["max"] - p["min"])
    raise ValueError(f"Unbekanntes Modell für Parametermapping: {name}")


def _percentile_ci(values, level):
    """Mittelwert und Perzentil-Intervall (Typ 7) wie bootstrapCI in Go."""
    vals = np.sort(np.asarray(values, dtype=float))
    mean = float(np.mean(vals))
    alpha = 1 - level
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return mean, float(lo), float(hi)


def python_bootstrap(name, data, go_params, method, level, replicates, seed):
    """Bootstrap-Referenz: fit_scipy auf selbst gezogenen Stichproben.

    nonparametric: Ziehen mit Zurücklegen aus den Daten.
    parametric: Ziehen aus der SciPy-Verteilung mit den Go-Parametern.
    Liefert (params, metrics, failed); params/metrics sind
    {name: (mean, lo, hi)}.
    """
    rng = np.random.default_rng(seed if seed else 12345)
    n = len(data)
    dist = None
    if method == "parametric":
        dist = scipy_dist_from_params(name, go_params)

    param_vals = {key: [] for key in go_params}
    metric_vals = {"aic": [], "bic": [], "ks": [], "rmse": []}
    failed = 0

    for _ in range(replicates):
        if method == "parametric":
            u = rng.random(n)
            u = np.clip(u, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
            sample = np.asarray(dist.ppf(u), dtype=float)
            if not np.all(np.isfinite(sample)):
                failed += 1
                continue
        else:
            sample = data[rng.integers(0, n, n)]
        try:
            sr = fit_scipy(name, sample)
        except Exception:
            failed += 1
            continue
        for key, value in sr["params"].items():
            if key in param_vals and math.isfinite(value):
                param_vals[key].append(value)
        for key in metric_vals:
            value = sr[key]
            if math.isfinite(value):
                metric_vals[key].append(value)

    params = {
        key: _percentile_ci(vals, level)
        for key, vals in param_vals.items()
        if len(vals) >= 2
    }
    metrics = {
        key: _percentile_ci(vals, level)
        for key, vals in metric_vals.items()
        if len(vals) >= 2
    }
    return params, metrics, failed


def _check_ci(entry, py_ci, label, width_tol, mismatches):
    """Vergleicht ein (mean, lo, hi)-Tripel; width_tol ist relativ zur KI-Breite."""
    if py_ci is None:
        mismatches.append(f"{label}: kein Python-Pendant")
        return
    mean, lo, hi = py_ci
    width = entry["hi"] - entry["lo"]
    scale = max(abs(width), 1e-12)
    for tag, go_val, py_val in (
        ("mean", entry["mean"], mean),
        ("lo", entry["lo"], lo),
        ("hi", entry["hi"], hi),
    ):
        if abs(go_val - py_val) > width_tol * scale:
            mismatches.append(
                f"{label}.{tag}: Go={go_val:.6g} Py={py_val:.6g} "
                f"(KI-Breite {width:.4g})"
            )


def compare_bootstrap(model, data, args, mismatches):
    """Vergleicht den Bootstrap-Block eines Go-Modells mit der Python-Referenz."""
    name = model["name"]
    boot = model.get("bootstrap") or {}
    label = f"Bootstrap {name}"

    if boot.get("requested") != args.bootstrap:
        mismatches.append(
            f"{label}: requested={boot.get('requested')} erwartet {args.bootstrap}"
        )
    if boot.get("replicates", 0) + boot.get("failed", 0) != boot.get("requested"):
        mismatches.append(f"{label}: replicates+failed != requested")
    if abs(boot.get("level", 0) - args.bootstrap_level) > 1e-12:
        mismatches.append(
            f"{label}: level={boot.get('level')} erwartet {args.bootstrap_level}"
        )
    if boot.get("method") != args.bootstrap_method:
        mismatches.append(
            f"{label}: method={boot.get('method')} erwartet {args.bootstrap_method}"
        )
    if args.bootstrap_seed and boot.get("seed") != args.bootstrap_seed:
        mismatches.append(
            f"{label}: seed={boot.get('seed')} erwartet {args.bootstrap_seed}"
        )

    go_params = model.get("params") or {}
    py_params, py_metrics, py_failed = python_bootstrap(
        name,
        data,
        go_params,
        args.bootstrap_method,
        args.bootstrap_level,
        args.bootstrap,
        args.bootstrap_seed,
    )
    if py_failed:
        print(f"  ({label}: {py_failed} Python-Replikate fehlgeschlagen)")

    for entry in boot.get("params", []):
        _check_ci(entry, py_params.get(entry["name"]), f"{label} Param {entry['name']}", args.boot_tol, mismatches)
    for key, entry in (boot.get("metrics") or {}).items():
        _check_ci(entry, py_metrics.get(key), f"{label} Metrik {key}", args.boot_tol, mismatches)

    print(
        f"{label:<20} replicates={boot.get('replicates')} "
        f"failed={boot.get('failed')} (Python failed={py_failed})"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Vergleicht godist mit SciPy"
    )
    parser.add_argument("--path", required=True)
    parser.add_argument("--column", required=True)
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-3,
        help="maximale Abweichung für AIC und KS, sonst Exit-Code 1",
    )
    parser.add_argument(
        "--zero-inflated",
        action="store_true",
        help="Nur Zero-Inflated-Modelle (ZI-*) vergleichen; benötigt Nullwerte in den Daten",
    )
    parser.add_argument(
        "--silverman",
        action="store_true",
        help="Zusätzlich den Silverman-Test gegen die Python-Referenz vergleichen",
    )
    parser.add_argument("--silverman-modes", type=int, default=1)
    parser.add_argument("--silverman-simulations", type=int, default=1000)
    parser.add_argument("--silverman-seed", type=int, default=1)
    parser.add_argument(
        "--silverman-tol",
        type=float,
        default=1e-3,
        help="relative Toleranz für die Silverman-Bandbreiten",
    )
    parser.add_argument(
        "--silverman-p-tol",
        type=float,
        default=0.2,
        help="absolute Toleranz für den Silverman-p-Wert (Monte-Carlo, RNGs unterscheiden sich)",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        help="Bootstrap-Wiederholungen für das beste Modell; vergleicht die Konfidenzintervalle mit einer Python-Referenz",
    )
    parser.add_argument(
        "--bootstrap-method",
        choices=["nonparametric", "parametric"],
        default="nonparametric",
    )
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--bootstrap-level", type=float, default=0.95)
    parser.add_argument(
        "--boot-tol",
        type=float,
        default=0.5,
        help="relative Toleranz (bezogen auf die KI-Breite) für den Bootstrap-Vergleich",
    )
    parser.add_argument(
        "--param-tol",
        type=float,
        default=0.05,
        help="relative Toleranz für den Direktvergleich der Modellparameter",
    )
    args = parser.parse_args()

    data, col_name = load_data(args.path, args.column)

    if args.zero_inflated and (np.any(data < 0) or not np.any(data == 0)):
        print(
            "Zero-Inflated-Vergleich übersprungen: die Daten enthalten "
            "keine Nullwerte oder negative Werte."
        )
        return

    extra_args = []
    if args.zero_inflated:
        extra_args.append("-zero-inflated")
    if args.silverman:
        extra_args += [
            "-silverman",
            f"-silverman-modes={args.silverman_modes}",
            f"-silverman-simulations={args.silverman_simulations}",
            f"-silverman-seed={args.silverman_seed}",
        ]
    if args.bootstrap > 0:
        extra_args += [
            f"-bootstrap={args.bootstrap}",
            f"-bootstrap-method={args.bootstrap_method}",
            f"-bootstrap-seed={args.bootstrap_seed}",
            f"-bootstrap-model=best",
            f"-bootstrap-ci={args.bootstrap_level}",
        ]

    with tempfile.TemporaryDirectory() as tmp:
        go_result = run_go(
            build_go_binary(tmp), args.path, args.column, extra_args
        )

    go_models = {
        model["name"]: model
        for model in go_result.get("models", [])
    }

    # Go verwendet eventuell andere Schreibweisen.
    aliases = {
        "LogNormal": "LogNormal",
        "Normal": "Normal",
        "Gaussian": "Normal",
    }

    print(f"\nVergleich: {args.path} / {col_name}")
    print(f"Beobachtungen: {len(data)}")
    print()
    print(
        f"{'Verteilung':<13} {'AIC Go':>10} {'AIC SciPy':>10} "
        f"{'Delta':>10} {'KS Go':>9} {'KS SciPy':>10}"
    )
    print("-" * 68)

    mismatches = []
    scipy_results = {}
    names = ZI_NAMES if args.zero_inflated else BASE_NAMES
    for name in names:
        try:
            scipy_results[name] = fit_scipy(name, data)
        except Exception as exc:
            print(f"{name:<13} SciPy-Fit fehlgeschlagen: {exc}")

    for name, sr in scipy_results.items():
        go_name = aliases.get(name, name)
        gr = go_models.get(go_name)

        if gr is None:
            print(f"{name:<13} {'—':>10} {sr['aic']:>10.2f} "
                  f"{'—':>10} {'—':>9} {sr['ks']:>10.4f}")
            if sr.get("degenerate"):
                # SciPy läuft ebenfalls in den entarteten Grenzfall:
                # Go lehnt den Kandidaten hier zu Recht ab.
                print(f"  ({name}: degenerierter Grenzfall, von Go abgelehnt)")
            else:
                mismatches.append(f"{name}: fehlt im Go-Ergebnis")
            continue

        aic_go = gr["aic"]
        ks_go = gr["ks_statistic"]

        if abs(aic_go - sr["aic"]) > args.tol:
            mismatches.append(f"{name}: AIC-Abweichung {aic_go - sr['aic']:.6f}")
        if abs(ks_go - sr["ks"]) > args.tol:
            mismatches.append(f"{name}: KS-Abweichung {ks_go - sr['ks']:.6f}")

        print(
            f"{name:<13} {aic_go:>10.2f} {sr['aic']:>10.2f} "
            f"{sr['aic'] - aic_go:>10.2f} "
            f"{ks_go:>9.4f} {sr['ks']:>10.4f}"
        )

        print(f"  Go:    {gr.get('params', {})}")
        print(f"  SciPy: {sr['params']}")
        print(
            f"  RMSE Go={gr.get('rmse', float('nan')):.5f}; "
            f"SciPy={sr['rmse']:.5f}; "
            f"LogLik SciPy={sr['loglik']:.3f}"
        )

        # Direkter Parametervergleich: beide Referenzen benennen die
        # Parameter gleich, daher ist ein Abgleich der Werte möglich.
        go_params = gr.get("params") or {}
        sci_params = sr["params"]
        param_keys = set(go_params) | set(sci_params)
        only_go = sorted(k for k in param_keys if k not in sci_params)
        only_sci = sorted(k for k in param_keys if k not in go_params)
        if only_go or only_sci:
            mismatches.append(
                f"{name}: Parametersatz weicht ab "
                f"(nur Go: {only_go}, nur SciPy: {only_sci})"
            )
        max_rel = 0.0
        for key in sorted(param_keys):
            if key not in go_params or key not in sci_params:
                continue
            gv = float(go_params[key])
            sv = float(sci_params[key])
            if not (math.isfinite(gv) and math.isfinite(sv)):
                mismatches.append(
                    f"{name}.{key}: nicht endlich (Go={gv}, SciPy={sv})"
                )
                continue
            if name == "StudentT" and key == "nu" and min(gv, sv) >= STUDENT_T_NU_FLAT:
                # Bei großem ν ist die Likelihood über ν flach (t ≈ Normal), ν ist dort
                # nicht identifizierbar. AIC und KS werden oben bereits verglichen.
                continue
            denom = max(abs(gv), abs(sv), 1e-9)
            rel = abs(gv - sv) / denom
            max_rel = max(max_rel, rel)
            if rel > args.param_tol:
                mismatches.append(
                    f"{name}.{key}: Parameter-Abweichung "
                    f"Go={gv:.6g} SciPy={sv:.6g} (rel {rel:.3g} > {args.param_tol})"
                )
        print(f"  max. Parameter-Rel-Abw.: {max_rel:.3g}")

    # Modellauswahl: Go-Sieger gegen SciPy-Sieger. Degenerierte
    # SciPy-Fits sind ausgeschlossen, weil Go solche Kandidaten ablehnt.
    go_best = go_result.get("best_distribution")
    scipy_best_name, scipy_best = None, None
    for sname, sres in scipy_results.items():
        if sres.get("degenerate"):
            continue
        if scipy_best is None or sres["aic"] < scipy_best["aic"]:
            scipy_best_name, scipy_best = sname, sres
    go_best_aic = (
        go_models[go_best]["aic"] if go_best in go_models else float("nan")
    )
    if scipy_best is None:
        print("\nSieger-Vergleich übersprungen: kein SciPy-Fit erfolgreich.")
    else:
        if go_best != scipy_best_name:
            mismatches.append(
                f"best_distribution: Go={go_best} (AIC {go_best_aic:.2f}) "
                f"SciPy={scipy_best_name} (AIC {scipy_best['aic']:.2f})"
            )
        print(
            f"\nSieger: Go={go_best} (AIC {go_best_aic:.2f}), "
            f"SciPy={scipy_best_name} (AIC {scipy_best['aic']:.2f})"
        )

    desc_rows, desc_mismatches = compare_descriptive(
        go_result.get("descriptive", {}), describe_scipy(data), args.tol
    )
    print("\nDeskriptive Statistik")
    print(f"{'Kennzahl':<10} {'Go':>14} {'SciPy':>14} {'Delta':>12}")
    print("-" * 52)
    for key, go_val, sci_val, diff in desc_rows:
        print(f"{key:<10} {go_val:>14.6f} {sci_val:>14.6f} {diff:>12.2e}")
    mismatches.extend(desc_mismatches)

    if args.silverman:
        go_sil = go_result.get("silverman_test")
        if not go_sil:
            mismatches.append("silverman_test fehlt in der Go-Ausgabe")
        else:
            py_sil = silverman_reference.silverman_test(
                data,
                args.silverman_modes,
                args.silverman_simulations,
                args.silverman_seed,
            )
            print("\nSilverman-Test")
            print(f"{'Feld':<22}{'Go':>16}{'Python':>16}{'Delta':>14}")
            print("-" * 68)
            rows = [
                ("modes", go_sil.get("modes"), py_sil["modes"], 0),
                (
                    "critical_bandwidth",
                    go_sil.get("critical_bandwidth"),
                    py_sil["critical_bandwidth"],
                    None,
                ),
                (
                    "reference_bandwidth",
                    go_sil.get("reference_bandwidth"),
                    py_sil["reference_bandwidth"],
                    None,
                ),
                (
                    "bandwidth_ratio",
                    go_sil.get("bandwidth_ratio"),
                    py_sil["bandwidth_ratio"],
                    None,
                ),
                ("p_value", go_sil.get("p_value"), py_sil["p_value"], args.silverman_p_tol),
                ("simulations", go_sil.get("simulations"), py_sil["simulations"], 0),
                ("seed", go_sil.get("seed"), py_sil["seed"], 0),
            ]
            for key, go_val, py_val, abs_tol in rows:
                diff = (go_val or 0) - py_val
                print(f"{key:<22}{go_val!s:>16}{py_val!s:>16}{diff:>14.3g}")
                if key in ("critical_bandwidth", "reference_bandwidth", "bandwidth_ratio"):
                    scale = max(abs(py_val), 1e-12)
                    if abs(diff) > args.silverman_tol * scale:
                        mismatches.append(
                            f"Silverman {key}: Go={go_val} Python={py_val}"
                        )
                elif abs_tol is not None and abs(diff) > abs_tol:
                    mismatches.append(
                        f"Silverman {key}: Go={go_val} Python={py_val} "
                        f"(Toleranz {abs_tol})"
                    )
                elif key in ("modes", "simulations", "seed") and go_val != py_val:
                    mismatches.append(
                        f"Silverman {key}: Go={go_val} Python={py_val}"
                    )

    if args.bootstrap > 0:
        booted = [
            m for m in go_result.get("models", []) if m.get("bootstrap")
        ]
        if not booted:
            mismatches.append("Bootstrap: kein Modell mit Bootstrap-Ergebnis")
        print("\nBootstrap-Vergleich")
        for model in booted:
            compare_bootstrap(model, data, args, mismatches)

    if mismatches:
        print(f"\nAbweichungen über Toleranz {args.tol}:")
        for m in mismatches:
            print(f"  - {m}")
        sys.exit(1)
    print(f"\nAlle Modelle innerhalb Toleranz {args.tol}.")


if __name__ == "__main__":
    main()
