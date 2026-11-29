package distribution

import (
	"errors"
	"math"

	"gonum.org/v1/gonum/stat"
)

// Gumbel repräsentiert eine Gumbel-Verteilung (Extremwertverteilung Typ I).
type Gumbel struct {
	Mu   float64 // Lageparameter (Location μ)
	Beta float64 // Skalenparameter (Scale β > 0)
}

func (g Gumbel) Quantile(p float64) float64 {
	if g.Beta <= 0 || !validProbability(p) {
		return math.NaN()
	}
	return g.Mu - g.Beta*math.Log(-math.Log(p))
}

func (g Gumbel) Params() []float64 {
	return []float64{g.Mu, g.Beta}
}

func (g Gumbel) ParamNames() []string {
	return []string{"mu", "beta"}
}

func (g Gumbel) PDF(x float64) float64 {
	if g.Beta <= 0 {
		return 0
	}
	return math.Exp(g.LogPDF(x))
}

func (g Gumbel) LogPDF(x float64) float64 {
	if g.Beta <= 0 {
		return math.Inf(-1)
	}
	z := (x - g.Mu) / g.Beta
	// Log(1/beta * exp(-z - exp(-z))) -> -Log(beta) - z - exp(-z)
	return -math.Log(g.Beta) - z - math.Exp(-z)
}

func (g Gumbel) CDF(x float64) float64 {
	if g.Beta <= 0 {
		return 0
	}
	z := (x - g.Mu) / g.Beta
	return math.Exp(-math.Exp(-z))
}

// GumbelFitter schätzt Mu und Beta präzise per Maximum-Likelihood (MLE).
type GumbelFitter struct{}

func (f GumbelFitter) Name() string {
	return "Gumbel"
}

func (f GumbelFitter) Fit(data []float64) (ContinuousDistribution, error) {
	cleaned := CleanDataWithZero(data)
	n := len(cleaned)
	if n < 2 {
		return nil, errors.New("zu wenige gültige Datenpunkte für Gumbel-Verteilung")
	}

	// 1. Startwerte via Momentenmethode
	mean := stat.Mean(cleaned, nil)
	variance := stat.Variance(cleaned, nil)
	stdDev := math.Sqrt(variance)
	if stdDev == 0 || !IsFinite(stdDev) {
		return nil, ErrFitFailed
	}

	xmin := cleaned[0]
	for _, x := range cleaned {
		if x < xmin {
			xmin = x
		}
	}
	// Momentenschätzer als Initial Guess
	initBeta := (stdDev * math.Sqrt(6)) / math.Pi

	// 2. Newton-Raphson zur numerischen Bestimmung von Beta (MLE)
	beta := initBeta
	const maxIterations = 20
	const tolerance = 1e-8

	converged := false
	for i := 0; i < maxIterations; i++ {
		if beta <= 0 || !IsFinite(beta) {
			break
		}
		invBeta := 1.0 / beta

		// Gewichte w_i = exp(-(x_i - xmin)/beta) liegen in (0, 1]
		var sumW, sumDW float64
		for _, x := range cleaned {
			w := math.Exp(-(x - xmin) * invBeta)
			sumW += w
			sumDW += (x - xmin) * w
		}
		if sumW == 0 {
			break
		}

		// Gewichteter Mittelwert (relativ zu xmin) und zweipassige Varianz
		dBar := sumDW / sumW
		var varW float64
		for _, x := range cleaned {
			w := math.Exp(-(x - xmin) * invBeta)
			diff := (x - xmin) - dBar
			varW += w * diff * diff
		}
		varW /= sumW

		// Newton-Raphson Update: f(beta) = beta - (mean - xmin) + dBar = 0
		f := beta - (mean - xmin) + dBar

		// Ableitung f'(beta) = 1 + varW / beta^2
		fPrime := 1.0 + varW*invBeta*invBeta

		delta := f / fPrime
		beta -= delta

		if math.Abs(delta) < tolerance {
			converged = true
			break
		}
	}

	// Ohne Konvergenz ist kein MLE vorhanden: Fehler statt Momentenschätzer als Ergebnis ausgeben.
	if !converged || beta <= 0 || !IsFinite(beta) {
		return nil, ErrFitFailed
	}

	// mu = xmin - beta * log(sum(w)/n)
	var sumWFinal float64
	for _, x := range cleaned {
		sumWFinal += math.Exp(-(x - xmin) / beta)
	}

	mu := xmin - beta*math.Log(sumWFinal/float64(n))

	if !IsFinite(mu) {
		return nil, errors.New("MLE-Optimierung für Gumbel-Verteilung fehlgeschlagen")
	}

	return Gumbel{Mu: mu, Beta: beta}, nil
}
