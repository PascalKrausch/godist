package distribution

import (
	"fmt"
	"math"
	"sort"
)

// ReturnLevel ist die Modell-Rückkehrstufe (Return Level) für eine
// Wiederkehrperiode T: der Wert, den die Zufallsvariable im Mittel einmal pro
// T Zeiteinheiten überschreitet. Level = Q(1 − 1/T) der angepassten
// Verteilung; nil, wenn Quantile an dieser Stelle keinen endlichen Wert liefert.
type ReturnLevel struct {
	Period float64  `json:"period"`
	Level  *float64 `json:"level"`
}

// ComputeReturnLevels berechnet die modellbasierten Return Levels für die
// gegebenen Wiederkehrperioden. Eine Wiederkehrperiode muss endlich und
// größer als 1 sein (T = 1 ergäbe das 0-Quantil); die Eingabe wird sortiert
// und dedupliziert. Ein leeres periods liefert ein leeres Ergebnis.
func ComputeReturnLevels(dist ContinuousDistribution, periods []float64) ([]ReturnLevel, error) {
	if dist == nil {
		return nil, fmt.Errorf("nil-Verteilung")
	}
	out := make([]float64, 0, len(periods))
	for _, p := range periods {
		if math.IsNaN(p) || math.IsInf(p, 0) || p <= 1 {
			return nil, fmt.Errorf("ungültige Wiederkehrperiode %v (erlaubt: endliche Werte > 1)", p)
		}
		out = append(out, p)
	}
	sort.Float64s(out)
	out = dedupeSorted(out)

	levels := make([]ReturnLevel, 0, len(out))
	for _, period := range out {
		levels = append(levels, ReturnLevel{
			Period: period,
			Level:  finitePtr(dist.Quantile(1 - 1/period)),
		})
	}
	return levels, nil
}
