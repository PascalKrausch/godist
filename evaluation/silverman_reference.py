"""Referenzimplementierung für Silvermans Test auf mehr als k Modi.

Portiert die deterministische Seite von pkg/distribution/silverman.go
(kritische Bandbreite per Bisektion, Silverman-Faustregel) sowie den
Smoothed-Bootstrap. Der Bootstrap nutzt numpy's RNG, daher weicht der
p-Wert vom Go-Lauf (rand/v2 PCG) um Monte-Carlo-Fehler ab; der Vergleich
in compare.py erfolgt daher mit einer eigenen, lockeren Toleranz.

Die Bandbreiten (critical_bandwidth, reference_bandwidth) sind
deterministisch und werden mit enger Toleranz verglichen.
"""

import numpy as np


def _unique_count(sorted_x):
    if len(sorted_x) == 0:
        return 0
    return int(np.count_nonzero(sorted_x[1:] != sorted_x[:-1])) + 1


def silverman_bandwidth(sorted_x, std_dev):
    """h = 0.9 · min(σ, IQR/1.349) · n^(-1/5); Quantile Typ 7 wie in Go."""
    n = len(sorted_x)
    if n < 2 or not np.isfinite(std_dev) or std_dev <= 0:
        return 0.0
    sigma = std_dev
    q1, q3 = np.percentile(sorted_x, [25, 75])
    iqr = q3 - q1
    if iqr > 0:
        robust = iqr / 1.349
        if robust < sigma:
            sigma = robust
    return 0.9 * sigma * n ** (-0.2)


def _kde_derivative(sorted_x, xs, bandwidth):
    """Ablertung der Gauss-KDE an den Stützstellen xs (Fenster ±8h wie in Go)."""
    reach = 8 * bandwidth
    lo = np.searchsorted(sorted_x, xs - reach, side="left")
    hi = np.searchsorted(sorted_x, xs + reach, side="left")
    out = np.empty(len(xs))
    for i in range(len(xs)):
        a, b = lo[i], hi[i]
        if b <= a:
            out[i] = 0.0
            continue
        values = sorted_x[a:b]
        z = (xs[i] - values) / bandwidth
        out[i] = -np.sum(z * np.exp(-0.5 * z * z))
    return out


def count_modes(sorted_x, bandwidth):
    """Zählt die Modi der Gauss-KDE über Vorzeichenwechsel der Ableitung."""
    n = len(sorted_x)
    if n == 0:
        return 0
    if bandwidth <= 0:
        return _unique_count(sorted_x)
    span = sorted_x[-1] - sorted_x[0]
    if span <= 0:
        return 1
    points = int(np.ceil(span / (bandwidth / 10)))
    points = max(256, min(points, 4096))
    left = sorted_x[0] - 4 * bandwidth
    step = (span + 8 * bandwidth) / points
    xs = left + step * np.arange(0, points + 1)
    deriv = _kde_derivative(sorted_x, xs, bandwidth)
    # Vorzeichenwechsel von positiv zu nicht positiv markiert ein Maximum.
    return int(np.count_nonzero((deriv[:-1] > 0) & (deriv[1:] <= 0)))


def critical_bandwidth(sorted_x, modes):
    """Kleinste Bandbreite mit höchstens `modes` Modi, per Bisektion."""
    if len(sorted_x) < 2 or modes >= _unique_count(sorted_x):
        return 0.0
    low = 0.0
    high = float(np.std(sorted_x, ddof=1))
    if not np.isfinite(high) or high <= 0:
        return 0.0
    while count_modes(sorted_x, high) > modes:
        high *= 2
        if np.isinf(high):
            return 0.0
    for _ in range(36):
        mid = low + (high - low) / 2
        if count_modes(sorted_x, mid) <= modes:
            high = mid
        else:
            low = mid
        if high - low <= 1e-5 * high:
            break
    return high


def _rescale_bootstrap(sample, bandwidth, fallback_std, rng):
    """Geglättete Bootstrap-Stichprobe nach Silvermans Rescaling (in place)."""
    mean = float(np.mean(sample))
    variance = float(np.var(sample, ddof=1))
    if variance <= 0:
        variance = fallback_std * fallback_std
    scale = np.sqrt(1 + bandwidth * bandwidth / variance)
    noise = rng.standard_normal(len(sample))
    sample[:] = mean + (sample - mean + bandwidth * noise) / scale


def silverman_test(data, modes, simulations, seed=1):
    """Referenz für distribution.SilvermanTest.

    Liefert ein Dict mit denselben Feldern wie der Go-Report. Der p-Wert
    nutzt einen anderen RNG als Go und ist daher nur näherungsweise gleich.
    """
    values = np.sort(np.asarray(data, dtype=float))
    values = values[np.isfinite(values)]

    result = {
        "modes": modes,
        "critical_bandwidth": 0.0,
        "reference_bandwidth": 0.0,
        "bandwidth_ratio": 0.0,
        "p_value": 1.0,
        "simulations": simulations,
        "seed": seed,
    }
    if len(values) < 2 or values[0] == values[-1]:
        return result

    std_dev = float(np.std(values, ddof=1))
    ref = silverman_bandwidth(values, std_dev)
    crit = critical_bandwidth(values, modes)
    result["reference_bandwidth"] = ref
    result["critical_bandwidth"] = crit
    if ref > 0:
        result["bandwidth_ratio"] = crit / ref
    if modes >= _unique_count(values):
        return result

    rng = np.random.default_rng(seed)
    n = len(values)
    exceed = 0
    sample = np.empty(n)
    for _ in range(simulations):
        sample[:] = values[rng.integers(0, n, n)]
        _rescale_bootstrap(sample, crit, std_dev, rng)
        sample.sort()
        if count_modes(sample, crit) > modes:
            exceed += 1
    result["p_value"] = (exceed + 1) / (simulations + 1)
    return result
