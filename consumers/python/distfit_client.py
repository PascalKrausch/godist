"""Leser für die JSON-Ausgabe von distfit (Vertrag: docs/json.schema.json).

Unbekannte Felder werden ignoriert, damit additive Erweiterungen des Vertrags
bestehende Consumer nicht brechen.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field, fields
from typing import Dict, List, Optional

SUPPORTED_SCHEMA_VERSION = 1


@dataclass
class DipTest:
    dip: float
    p_value: float
    simulations: int
    seed: int


@dataclass
class SilvermanTest:
    modes: int
    critical_bandwidth: float
    reference_bandwidth: float
    bandwidth_ratio: float
    p_value: float
    simulations: int
    seed: int


@dataclass
class LjungBox:
    lags: int
    q: float
    p_value: float


@dataclass
class TimeSeries:
    max_lag: int
    acf: List[float]
    pacf: List[float]
    ljung_box: LjungBox


@dataclass
class BlockBootstrap:
    method: str
    statistic: str
    block_length: int
    requested: int
    replicates: int
    failed: int
    level: float
    seed: int
    mean: float
    lo: float
    hi: float
    duration_ms: Optional[float] = None


@dataclass
class ParameterCI:
    name: str
    mean: float
    lo: float
    hi: float


@dataclass
class MetricCI:
    mean: float
    lo: float
    hi: float
    # Bei method=parametric: Bootstrap-p-Wert, H0: Modell passt; nur
    # metrics["ks"], metrics["ad"] und metrics["cvm"].
    p_value: Optional[float] = None


@dataclass
class BootstrapResult:
    method: str
    requested: int
    replicates: int
    failed: int
    level: float
    seed: int
    params: List[ParameterCI]
    metrics: Dict[str, MetricCI]
    duration_ms: Optional[float] = None
    risk_metrics: Optional[Dict[str, MetricCI]] = None


@dataclass
class CVResult:
    folds: int
    repeats: int
    requested: int
    scored: int
    failed: int
    out_of_support: int
    seed: int
    mean_log_score: Optional[float] = None
    sd_log_score: Optional[float] = None
    duration_ms: Optional[float] = None


@dataclass
class QuantilePoint:
    p: float
    value: Optional[float]
    empirical: Optional[float]


@dataclass
class TailRiskPoint:
    confidence: float
    var: Optional[float]
    expected_shortfall: Optional[float]
    es_status: str
    empirical_exceedance: Optional[float]


@dataclass
class ExceedancePoint:
    threshold: float
    probability: Optional[float]
    empirical: Optional[float]


@dataclass
class RiskResult:
    quantiles: List[QuantilePoint] = field(default_factory=list)
    var_es: List[TailRiskPoint] = field(default_factory=list)
    exceedances: List[ExceedancePoint] = field(default_factory=list)


@dataclass
class FitRow:
    name: str
    params: Dict[str, float]
    aic: float
    delta_aic: float
    bic: float
    ks_statistic: float
    rmse: float
    # null, wenn nicht berechenbar (z. B. aicc bei n <= k+1).
    aicc: Optional[float] = None
    ad_statistic: Optional[float] = None
    cvm_statistic: Optional[float] = None
    akaike_weight: Optional[float] = None
    return_levels: Optional[List[Dict[str, Optional[float]]]] = None
    duration_ms: Optional[float] = None
    bootstrap: Optional[BootstrapResult] = None
    cv: Optional[CVResult] = None
    risk: Optional[RiskResult] = None


@dataclass
class Failure:
    name: str
    error: str


@dataclass
class FitReport:
    schema_version: int
    input: str
    sample_size: int
    discarded: int
    candidates: int
    descriptive: Dict[str, Optional[float]]
    models: List[FitRow]
    failures: List[Failure]
    column: Optional[str] = None
    best_distribution: Optional[str] = None
    total_duration_ms: Optional[float] = None
    dip_test: Optional[DipTest] = None
    silverman_test: Optional[SilvermanTest] = None
    time_series: Optional[TimeSeries] = None
    block_bootstrap: Optional[BlockBootstrap] = None

    @classmethod
    def from_json(cls, text: str) -> "FitReport":
        data = json.loads(text)
        version = data["schema_version"]
        if version != SUPPORTED_SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {version}, expected {SUPPORTED_SCHEMA_VERSION}")
        return cls(
            schema_version=version,
            input=data["input"],
            sample_size=data["sample_size"],
            discarded=data["discarded"],
            candidates=data["candidates"],
            descriptive=data["descriptive"],
            models=[_fit_row(m) for m in data["models"]],
            failures=[_pick(Failure, f) for f in data["failures"]],
            column=data.get("column"),
            best_distribution=data.get("best_distribution"),
            total_duration_ms=data.get("total_duration_ms"),
            dip_test=_optional(DipTest, data.get("dip_test")),
            silverman_test=_optional(SilvermanTest, data.get("silverman_test")),
            time_series=_time_series(data.get("time_series")),
            block_bootstrap=_optional(BlockBootstrap, data.get("block_bootstrap")),
        )


def run_distfit(binary: str, args: List[str]) -> FitReport:
    """Startet distfit und parst stdout. Bei Fehlern wird eine RuntimeError mit stderr ausgelöst."""
    result = subprocess.run([binary, *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"distfit exit {result.returncode}: {result.stderr.strip()}")
    return FitReport.from_json(result.stdout)


def _pick(cls, data: dict):
    known = {f.name for f in fields(cls)}
    return cls(**{key: value for key, value in data.items() if key in known})


def _optional(cls, data: Optional[dict]):
    return None if data is None else _pick(cls, data)


def _time_series(data: Optional[dict]) -> Optional[TimeSeries]:
    if data is None:
        return None
    return _pick(TimeSeries, {**data, "ljung_box": _pick(LjungBox, data["ljung_box"])})


def _bootstrap(data: dict) -> BootstrapResult:
    return _pick(BootstrapResult, {
        **data,
        "params": [_pick(ParameterCI, p) for p in data["params"]],
        "metrics": {k: _pick(MetricCI, v) for k, v in data["metrics"].items()},
        "risk_metrics": _metric_map(data.get("risk_metrics")),
    })


def _metric_map(data: Optional[dict]) -> Optional[Dict[str, MetricCI]]:
    if data is None:
        return None
    return {k: _pick(MetricCI, v) for k, v in data.items()}


def _risk(data: dict) -> RiskResult:
    return RiskResult(
        quantiles=[_pick(QuantilePoint, q) for q in data.get("quantiles", [])],
        var_es=[_pick(TailRiskPoint, v) for v in data.get("var_es", [])],
        exceedances=[_pick(ExceedancePoint, e) for e in data.get("exceedances", [])],
    )


def _fit_row(data: dict) -> FitRow:
    return _pick(FitRow, {
        **data,
        "bootstrap": _optional_with(_bootstrap, data.get("bootstrap")),
        "cv": _optional(CVResult, data.get("cv")),
        "risk": _optional_with(_risk, data.get("risk")),
    })


def _optional_with(convert, data: Optional[dict]):
    return None if data is None else convert(data)
