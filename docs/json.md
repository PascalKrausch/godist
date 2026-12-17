# JSON-Ausgabe

JSON wird mit `-format=json` ausgegeben. Mit `-all` enthält `models` alle erfolgreichen Kandidaten, ohne `-all` nur das AIC-beste Modell (`candidates` und `failures` beschreiben weiterhin den gesamten Kandidatensatz). Der nächste Schritt ist, das JSON-Format als stabile Schnittstelle zu definieren und zu testen. Es soll mindestens Eingabemetadaten, Stichprobengröße, Auswahlkriterium, erfolgreiche Modelle, benannte Parameter, Metriken und fehlgeschlagene Fits enthalten.

Aufruf:

```bash
distfit -file=measurements.csv -column=wind_speed_10m -all -format=json
```

Bei JSON-Ausgabe gehört ausschließlich das JSON-Dokument auf `stdout`; Statusmeldungen und Fehler gehören auf `stderr`. So lässt sich die Ausgabe zuverlässig an andere Werkzeuge weiterleiten.

## Vertrag

Der verbindliche Vertrag ist [`json.schema.json`](json.schema.json) (JSON Schema, Draft 2020-12). Die Tests in `cmd/distfit/json_schema_test.go` prüfen die CLI-Ausgabe dagegen.

- `schema_version` ist immer vorhanden (aktuell `1`). Neue optionale Felder sind nicht-brechend; Umbenennungen oder Entfernungen erhöhen die Version.
- `failures` ist immer vorhanden (ggf. leeres Array).
- `models[].akaike_weight` ist die relative Modellunterstützung `exp(-ΔAIC/2) / Σ exp(-ΔAIC/2)` innerhalb der verglichenen Modelle; die Gewichte summieren sich zu 1. Die Werte hängen von der betrachteten Kandidatenmenge ab (`-include`/`-exclude` ändern sie). Ohne `-all` ist das einzelne Modell gewichtet mit 1.
- `models[].aicc` ist das bias-korrigierte AIC (`AIC + 2k(k+1)/(n−k−1)`); `null`, wenn `n ≤ k+1` (Korrektur nicht definiert). Die Rangfolge bleibt AIC-basiert.
- `models[].ad_statistic` ist die Anderson-Darling-Statistik A² (gewichtete Abweichung, Tail-sensitiv) und `models[].cvm_statistic` die Cramér-von-Mises-Statistik W²; beide `null`, wenn nicht endlich berechenbar. Wie `ks_statistic` sind sie deskriptive Gütemaße — verlässliche p-Werte liefern nur die Bootstrap-Einträge `metrics["ks"|"ad"|"cvm"].p_value` bei `method=parametric`.
- `models[].bootstrap` ist optional und nur vorhanden, wenn `-bootstrap > 0` für dieses Modell lief (siehe [CLI.md, Bootstrap](CLI.md#bootstrap-konfidenzintervalle)). Es enthält `method` (`nonparametric` oder `parametric`), `requested`/`replicates`/`failed` (Anzahl Wiederholungen und Ausfälle), `level` (Konfidenzniveau), `seed` (für `-bootstrap-seed`), `duration_ms`, `params` (Array aus `name`, `mean`, `lo`, `hi`) und `metrics` (`aic`, `aicc`, `bic`, `ks`, `ad`, `cvm`, `rmse` als `mean`/`lo`/`hi`; die Einträge `ks`, `ad` und `cvm` enthalten bei `method=parametric` zusätzlich `p_value`, den Bootstrap-p-Wert der Nullhypothese „das Modell passt“). Optional `risk_metrics` (nur mit `-risk-bootstrap`, erfordert `-risk`): Map aus `mean`/`lo`/`hi` mit Schlüsseln `q:<p>` (Quantil), `var:<α>` und `es:<α>` (VaR/Expected Shortfall der oberen Tail), `x:<t>` (`P(X > t)`); die `es:`-Schlüssel fehlen bei `-risk-bootstrap-es=false`.
- `models[].cv` ist optional und nur vorhanden, wenn `-cv > 0` für dieses Modell lief (siehe [CLI.md, Cross-Validation](CLI.md#cross-validation-out-of-sample-log-score)). Es enthält `folds`, `repeats`, `requested` (= folds × repeats), `scored`/`failed`/`out_of_support` (bewertete, fehlgeschlagene und Trägerverletzungen), `seed` (für `-cv-seed`), optional `mean_log_score`/`sd_log_score` (mittlerer prädiktiver Log-Score über die bewerteten Folds, höher ist besser; fehlen, wenn kein Fold bewertbar war) und `duration_ms`.
- `models[].risk` ist optional und nur vorhanden, wenn `-risk` gesetzt war. Es enthält `quantiles` (Array aus `p`, `value`, `empirical`; `value` ist `null` bei nicht endlichem Quantil, `empirical` das Typ-7-Stichprobenquantil), `var_es` (Array aus `confidence`, `var`, `expected_shortfall`, `es_status` mit `ok`/`infinite`/`unavailable`, `empirical_exceedance` = Anteil der Beobachtungen über VaR, In-sample-Backtest mit Soll `1−α`) und `exceedances` (Array aus `threshold`, `probability` = `P(X > t)`, `empirical` = beobachteter Überschreitungsanteil). VaR/ES beziehen sich auf die obere Tail: `VaR_α = Q(α)`, `ES_α = (1/(1−α))·∫_α^1 Q(u)du`. Die `empirical`-Felder sind `null`, wenn die Kennzahlen ohne Daten berechnet wurden (z. B. Bibliotheksnutzung von `ComputeRisk`); die CLI liefert sie immer. Siehe [CLI.md, Risikomaße](CLI.md#quantil--und-risikomaße--risk).
- `dip_test` ist optional und nur vorhanden, wenn `-dip` gesetzt war. Es enthält `dip` (Dip-Statistik, 0 bis 0.25), `p_value` (Monte-Carlo-p-Wert gegen Unimodalität), `simulations` und `seed` (für `-dip-seed`). Siehe [CLI.md, Dip-Test](CLI.md#dip-test).
- `silverman_test` ist optional und nur vorhanden, wenn `-silverman` gesetzt war. Es enthält das getestete `modes` (k), `critical_bandwidth`, die Silverman-`reference_bandwidth`, deren `bandwidth_ratio`, den Bootstrap-`p_value`, `simulations` und `seed`. Die Nullhypothese lautet „höchstens k Modi“. Siehe [CLI.md, Silverman-Test](CLI.md#silverman-test-kritische-bandbreite).
- `time_series` ist optional und nur vorhanden, wenn `-acf` gesetzt war. Es enthält `max_lag` (wirksamer Maximal-Lag, höchstens `⌊(n−1)/2⌋`), `acf` (biased Sample-ACF, Index = Lag, `acf[0] = 1`), `pacf` (Yule-Walker/PACF, `pacf[0] = 1` als Lag-0-Platzhalter) und `ljung_box` (`lags` = `max_lag`, `q`, `p_value`; Test auf seriell unabhängige Beobachtungen). Siehe [CLI.md, Zeitreihendiagnose](CLI.md#zeitreihendiagnose-acf-block-bootstrap).
- `block_bootstrap` ist optional und nur vorhanden, wenn `-block-bootstrap > 0` gesetzt war. Es enthält `method` (`"circular-block"`), `statistic` (derzeit immer `"mean"`), `block_length` (konfigurierte oder automatisch `⌈n^(1/3)⌉`), `requested`/`replicates`/`failed`, `level` (Konfidenzniveau), `seed` (für `-block-seed`; `0` bedeutet zufälliger Seed — der wirksame Seed steht dann auf stderr und nicht im JSON), `mean`, `lo`, `hi` und optional `duration_ms`. Siehe [CLI.md, Zeitreihendiagnose](CLI.md#zeitreihendiagnose-acf-block-bootstrap).
- `models[].return_levels` ist optional und nur vorhanden, wenn `-return-periods` gesetzt war. Es ist ein Array aus `{ "period": T, "level": z_T }` mit `T > 1` sortiert aufsteigend und `level = Q(1 − 1/T)` des angepassten Modells; `level` ist `null`, wenn das Quantil dort keinen endlichen Wert liefert. Siehe [CLI.md, Return Levels](CLI.md#return-levels-return-periods).
- Nicht berechenbare deskriptive Kennzahlen sind `null`.
- Ist ein Wert nicht darstellbar (NaN/Inf), gibt es keine Teilausgabe: stdout bleibt leer, Exit-Code 1.

## Beispiel

```json
{
  "schema_version": 1,
  "input": "daten.csv",
  "column": "density",
  "sample_size": 1000,
  "discarded": 5,
  "candidates": 9,
  "best_distribution": "Weibull",
  "total_duration_ms": 42.7,
  "dip_test": {
    "dip": 0.0312,
    "p_value": 0.412,
    "simulations": 2000,
    "seed": 1
  },
  "descriptive": {
    "n": 1000,
    "mean": 1.02,
    "median": 0.98,
    "variance": 0.31,
    "std_dev": 0.557,
    "min": 0.01,
    "q1": 0.55,
    "q3": 1.41,
    "max": 3.9,
    "skewness": 0.84,
    "kurtosis": 0.37,
    "ties": 12,
    "tie_rate": 0.012,
    "max_tie_run": 4,
    "max_tie_rate": 0.004,
    "resolution": null,
    "levels": 988,
    "expected_ties": null,
    "heap_ratio": null,
    "heap_value": null
  },
  "models": [
    {
      "name": "Weibull",
      "params": {"k": 2.5, "lambda": 1.2},
      "aic": 1234.5,
      "delta_aic": 0.0,
      "akaike_weight": 0.62,
      "aicc": 1236.1,
      "bic": 1240.2,
      "ks_statistic": 0.0234,
      "ad_statistic": 0.512,
      "cvm_statistic": 0.084,
      "rmse": 0.0156,
      "duration_ms": 12.3,
      "bootstrap": {
        "method": "nonparametric",
        "requested": 1000,
        "replicates": 998,
        "failed": 2,
        "level": 0.95,
        "seed": 42,
        "duration_ms": 512.3,
        "params": [
          {"name": "shape", "mean": 2.51, "lo": 2.3, "hi": 2.75},
          {"name": "scale", "mean": 1.19, "lo": 1.1, "hi": 1.3}
        ],
        "metrics": {
          "aic": {"mean": 1236.1, "lo": 1228.0, "hi": 1245.2},
          "aicc": {"mean": 1237.9, "lo": 1229.8, "hi": 1247.0},
          "bic": {"mean": 1241.8, "lo": 1233.7, "hi": 1250.9},
          "ks": {"mean": 0.0241, "lo": 0.0188, "hi": 0.0312},
          "ad": {"mean": 0.53, "lo": 0.41, "hi": 0.68},
          "cvm": {"mean": 0.086, "lo": 0.07, "hi": 0.11},
          "rmse": {"mean": 0.0159, "lo": 0.0121, "hi": 0.0204}
        }
      }
    }
  ],
  "failures": []
}
```

## Verwendung in anderen Projekten

Die Beispiele sind geprüft: Das Go-Beispiel wird kompiliert, das TypeScript-Beispiel typgeprüft und der Python-Client läuft in der CI (`consumers/python/test_json_contract.py`).

### Go

Die Pakete `internal/...` lassen sich von anderen Modulen nicht importieren. Typen deshalb im eigenen Projekt definieren:

```go
type FitRow struct {
    Name        string             `json:"name"`
    Params      map[string]float64 `json:"params"`
    AIC         float64            `json:"aic"`
    DeltaAIC    float64            `json:"delta_aic"`
    AkaikeWeight float64           `json:"akaike_weight"`
    BIC         float64            `json:"bic"`
    KSStatistic float64            `json:"ks_statistic"`
    // null, wenn nicht berechenbar (z. B. aicc bei n <= k+1)
    AICc         *float64          `json:"aicc"`
    ADStatistic  *float64          `json:"ad_statistic"`
    CVMStatistic *float64          `json:"cvm_statistic"`
    RMSE        float64            `json:"rmse"`
    DurationMs  float64            `json:"duration_ms,omitempty"`
    // Optional; nil ohne -bootstrap. Typen siehe unten.
    Bootstrap   *BootstrapResult   `json:"bootstrap,omitempty"`
    // Optional; nil ohne -cv. Typen siehe unten.
    CV          *CVResult          `json:"cv,omitempty"`
}

type ParameterCI struct {
    Name string  `json:"name"`
    Mean float64 `json:"mean"`
    Lo   float64 `json:"lo"`
    Hi   float64 `json:"hi"`
}

type MetricCI struct {
    Mean   float64  `json:"mean"`
    Lo     float64  `json:"lo"`
    Hi     float64  `json:"hi"`
    // Optional; bei method=parametric nur metrics["ks"], metrics["ad"] und
    // metrics["cvm"]. Bootstrap-p-Wert der Nullhypothese „das Modell passt“
    // (Anteil der Replicate-Werte >= beobachtetem Wert, mit +1-Korrektur).
    PValue *float64 `json:"p_value,omitempty"`
}

type BootstrapResult struct {
    Method     string                `json:"method"`
    Requested  int                   `json:"requested"`
    Replicates int                   `json:"replicates"`
    Failed     int                   `json:"failed"`
    Level      float64               `json:"level"`
    Seed       uint64                `json:"seed"`
    DurationMs float64               `json:"duration_ms,omitempty"`
    Params     []ParameterCI         `json:"params"`
    Metrics    map[string]MetricCI   `json:"metrics"`
    // Optional; nil ohne -risk-bootstrap. Schluessel: q:<p>, var:<alpha>,
    // es:<alpha>, x:<t> (Niveaus wie in models[].risk).
    RiskMetrics map[string]MetricCI  `json:"risk_metrics,omitempty"`
}

type CVResult struct {
    Folds        int      `json:"folds"`
    Repeats      int      `json:"repeats"`
    Requested    int      `json:"requested"`
    Scored       int      `json:"scored"`
    Failed       int      `json:"failed"`
    OutOfSupport int      `json:"out_of_support"`
    Seed         uint64   `json:"seed"`
    MeanLogScore *float64 `json:"mean_log_score,omitempty"`
    SDLogScore   *float64 `json:"sd_log_score,omitempty"`
    DurationMs   float64  `json:"duration_ms,omitempty"`
}

type DipTest struct {
    Dip         float64 `json:"dip"`
    PValue      float64 `json:"p_value"`
    Simulations int     `json:"simulations"`
    Seed        uint64  `json:"seed"`
}

type Failure struct {
    Name  string `json:"name"`
    Error string `json:"error"`
}

// Nicht berechenbare Kennzahlen sind null und werden deshalb als Zeiger gelesen.
type Descriptive struct {
    N        int      `json:"n"`
    Mean     *float64 `json:"mean"`
    Median   *float64 `json:"median"`
    Variance *float64 `json:"variance"`
    StdDev   *float64 `json:"std_dev"`
    Min      *float64 `json:"min"`
    Q1       *float64 `json:"q1"`
    Q3       *float64 `json:"q3"`
    Max      *float64 `json:"max"`
    Skewness *float64 `json:"skewness"`
    Kurtosis *float64 `json:"kurtosis"`
    // Ties: Anzahl doppelter Werte (n minus Anzahl verschiedener Werte).
    Ties      int      `json:"ties"`
    TieRate   *float64 `json:"tie_rate"`
    MaxTieRun int      `json:"max_tie_run"`
    // Diskretheitsdiagnose: resolution ist die geschätzte Mess-/Rundungsauflösung
    // (null ohne Gitter), levels die Anzahl belegter Gitterpositionen,
    // expected_ties die erwartete Tie-Zahl, heap_ratio/heap_value die stärkste
    // Häufung über die geglättete Level-Erwartung hinaus.
    Resolution   *float64 `json:"resolution"`
    Levels       int      `json:"levels"`
    ExpectedTies *float64 `json:"expected_ties"`
    HeapRatio    *float64 `json:"heap_ratio"`
    HeapValue    *float64 `json:"heap_value"`
}

type FitReport struct {
    SchemaVersion    int         `json:"schema_version"`
    Input            string      `json:"input"`
    Column           string      `json:"column,omitempty"`
    SampleSize       int         `json:"sample_size"`
    Discarded        int         `json:"discarded"`
    Candidates       int         `json:"candidates"`
    BestDistribution string      `json:"best_distribution,omitempty"`
    TotalDurationMs  float64     `json:"total_duration_ms,omitempty"`
    Dip              *DipTest    `json:"dip_test,omitempty"`
    Descriptive      Descriptive `json:"descriptive"`
    Models           []FitRow    `json:"models"`
    Failures         []Failure   `json:"failures"`
}

func main() {
    out, err := exec.Command("distfit", "-file=daten.csv", "-column=density", "-all", "-format=json").Output()
    if err != nil {
        fmt.Fprintln(os.Stderr, err)
        os.Exit(1)
    }
    var report FitReport
    if err := json.Unmarshal(out, &report); err != nil {
        panic(err)
    }
    if report.SchemaVersion != 1 {
        panic("unsupported schema_version")
    }
    fmt.Println(report.BestDistribution, report.Models[0].Params)
}
```

### Python

Der Client liegt in [`consumers/python/distfit_client.py`](../consumers/python/distfit_client.py) und wird in der CI getestet. Er ignoriert unbekannte Felder und lehnt unbekannte `schema_version`-Werte ab.

```python
from distfit_client import run_distfit

report = run_distfit("distfit", ["-file=daten.csv", "-column=density", "-all", "-format=json"])

best = report.models[0]
print(report.best_distribution, best.params, best.aic)
```

Ohne den Client, nur mit der Standardbibliothek:

```python
import json
import subprocess

result = subprocess.run(
    ["distfit", "-file=daten.csv", "-column=density", "-all", "-format=json"],
    capture_output=True,
    text=True,
)
if result.returncode != 0:
    raise RuntimeError(result.stderr)

report = json.loads(result.stdout)
assert report["schema_version"] == 1
best_model = report["best_distribution"]
params = report["models"][0]["params"]
```

### TypeScript

```typescript
interface MetricCI {
  mean: number;
  lo: number;
  hi: number;
  p_value?: number; // nur metrics.ks/ad/cvm bei method=parametric; Bootstrap-p-Wert, H0: Modell passt
}

interface BootstrapResult {
  method: "nonparametric" | "parametric";
  requested: number;
  replicates: number;
  failed: number;
  level: number;
  seed: number;
  duration_ms?: number;
  params: { name: string; mean: number; lo: number; hi: number }[];
  metrics: Record<string, MetricCI>; // Schluessel: aic, aicc, bic, ks, ad, cvm, rmse; ks/ad/cvm enthalten bei method=parametric zusaetzlich p_value
  risk_metrics?: Record<string, MetricCI>; // nur mit -risk-bootstrap; Schluessel q:<p>, var:<α>, es:<α>, x:<t>
}

interface CVResult {
  folds: number;
  repeats: number;
  requested: number; // folds x repeats
  scored: number;
  failed: number;
  out_of_support: number; // Holdout ausserhalb des Modelltraegers
  seed: number;
  mean_log_score?: number; // hoeher ist besser; fehlt ohne bewertete Folds
  sd_log_score?: number;
  duration_ms?: number;
}

interface FitRow {
  name: string;
  params: Record<string, number>;
  aic: number;
  delta_aic: number;
  akaike_weight: number;
  bic: number;
  ks_statistic: number;
  aicc: number | null; // null bei n <= k+1
  ad_statistic: number | null;
  cvm_statistic: number | null;
  rmse: number;
  duration_ms?: number;
  bootstrap?: BootstrapResult;
  cv?: CVResult;
}

interface Failure {
  name: string;
  error: string;
}

// Nicht berechenbare Kennzahlen sind null.
interface Descriptive {
  n: number;
  mean: number | null;
  median: number | null;
  variance: number | null;
  std_dev: number | null;
  min: number | null;
  q1: number | null;
  q3: number | null;
  max: number | null;
  skewness: number | null;
  kurtosis: number | null;
  ties: number; // Anzahl doppelter Werte
  tie_rate: number | null; // ties / n
  max_tie_run: number; // längster Lauf gleicher Werte (ECDF-Sprung = max_tie_run / n)
  resolution: number | null; // geschätzte Mess-/Rundungsauflösung; null ohne Gitter
  levels: number; // Anzahl belegter Gitterpositionen
  expected_ties: number | null; // erwartete Ties unter dem Besetzungsmodell
  heap_ratio: number | null; // max. Verhältnis beobachteter zu geglätteter Level-Besetzung
  heap_value: number | null; // Position der stärksten Häufung
}

interface DipTest {
  dip: number;
  p_value: number;
  simulations: number;
  seed: number;
}

interface FitReport {
  schema_version: 1;
  input: string;
  column?: string;
  sample_size: number;
  discarded: number;
  candidates: number;
  best_distribution?: string;
  total_duration_ms?: number;
  dip_test?: DipTest;
  descriptive: Descriptive;
  models: FitRow[];
  failures: Failure[];
}

const report = JSON.parse(output) as FitReport;
if (report.schema_version !== 1) {
  throw new Error("unsupported schema_version");
}
```
