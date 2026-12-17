package distribution

import (
	"errors"
	"time"
)

// ContinuousDistribution beschreibt eine kontinuierliche Wahrscheinlichkeitsverteilung.
type ContinuousDistribution interface {
	PDF(x float64) float64
	CDF(x float64) float64
	LogPDF(x float64) float64
	// Quantile liefert das p-Quantil für p in [0, 1] (Umkehrung der CDF); sonst bzw. bei ungültigen Parametern NaN.
	Quantile(p float64) float64
	Params() []float64
	// ParamNames liefert die Namen der Parameter in derselben Reihenfolge wie Params().
	ParamNames() []string
}

// Fitter beschreibt eine Schnittstelle zur Parameterschätzung für Verteilungen.
type Fitter interface {
	Fit(data []float64) (ContinuousDistribution, error)
	Name() string
}

// FitResult enthält das gefittete Modell und die zugehörigen Qualitätsmetriken.
type FitResult struct {
	Name    string
	Dist    ContinuousDistribution
	Metrics FitMetrics
	// Bootstrap enthält die Bootstrap-Auswertung, falls für dieses Modell Wiederholungen liefen.
	Bootstrap *BootstrapResult
	// CV enthält die Cross-Validation, falls für dieses Modell Folds liefen.
	CV *CVResult
	// Risk enthält die Quantil-, VaR/ES- und Überschreitungskennzahlen,
	// falls -risk gesetzt war.
	Risk *RiskResult
	// ReturnLevels enthält die modellbasierten Rückkehrstufen (Return Levels),
	// falls -return-periods gesetzt war.
	ReturnLevels []ReturnLevel
}

// FitMetrics enthält verschiedene Metriken zur Bewertung der Güte eines Fits.
type FitMetrics struct {
	SampleSize    int // Anzahl der verarbeiteten Datenpunkte
	Discarded     int // Anzahl der ausgeschlossenen Eingabewerte (ungültig bzw. außerhalb des Trägers)
	LogLikelihood float64
	AIC           float64
	// AICc ist das bias-korrigierte AIC (AIC + 2k(k+1)/(n-k-1)); NaN, wenn n <= k+1.
	AICc float64
	BIC  float64
	// KSStatistic ist die Kolmogorow-Smirnow-Statistik (maximaler ECDF-Abstand).
	KSStatistic float64
	// ADStatistic ist die Anderson-Darling-Statistik A²; gewichtet Abweichungen
	// in den Tails stärker als KS. Wie KS setzen AD/CvM eine stetige CDF voraus;
	// p-Werte sind wegen geschätzter Parameter nur per parametrischem Bootstrap
	// kalibriert (BootstrapResult.Metrics["ad"/"cvm"].PValue).
	ADStatistic float64
	// CVMStatistic ist die Cramér-von-Mises-Statistik W².
	CVMStatistic float64
	RMSE         float64
	Converged    bool // true wenn die Optimierung konvergiert ist
	// Duration ist die Walltime des Fits inklusive Metrikberechnung; 0, wenn nicht gemessen.
	Duration time.Duration
}

type FitFailure struct {
	Name  string `json:"name"`
	Error string `json:"error"`
}

// Fehlerdefinitionen
var (
	ErrEmptyData   = errors.New("daten-slice ist leer")
	ErrInvalidData = errors.New("daten enthalten ungültige Werte (<= 0, NaN oder Inf)")
	ErrFitFailed   = errors.New("parameter-schätzung fehlgeschlagen")
)
