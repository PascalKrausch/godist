package cli

import (
	"github.com/PascalKrausch/godist/internal/plot"
	"github.com/PascalKrausch/godist/pkg/distribution"
)

// BuildPlotSource liefert die Datenquelle des Dashboards. Die Payload wird pro Anfrage mit der gewünschten
// Klassenanzahl und dem KDE-Glättungsfaktor berechnet (kdeFactor <= 0 bedeutet Silverman-Standard).
// silverman ist optional und wird nicht neu berechnet; nil lässt den Modentest weg.
func BuildPlotSource(values []float64, results []distribution.FitResult, silverman *distribution.SilvermanTestResult) func(bins int, kdeFactor float64) plot.Payload {
	aics := make([]float64, len(results))
	for i, result := range results {
		aics[i] = result.Metrics.AIC
	}
	// Mit nur einem Modell (z. B. -best) ist das Gewicht trivial 1 und wird weggelassen.
	var weights []float64
	if len(results) > 1 {
		weights = akaikeWeights(aics)
	}

	models := make([]plot.Model, 0, len(results))
	for i, result := range results {
		model := plot.Model{
			Name:    result.Name,
			Dist:    result.Dist,
			Metrics: result.Metrics,
		}
		if weights != nil {
			w := weights[i]
			model.AkaikeWeight = &w
		}
		models = append(models, model)
	}
	return func(bins int, kdeFactor float64) plot.Payload {
		return plot.BuildPayloadWithBins(values, models, bins, kdeFactor, silverman)
	}
}
