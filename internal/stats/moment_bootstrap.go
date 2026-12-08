package stats

import (
	"math"
	"math/rand/v2"
)

// DefaultMomentBootstrapReps ist die Standardanzahl nichtparametrischer Bootstrap-Replikate.
const DefaultMomentBootstrapReps = 500

// MomentPoint ist ein Punkt im Cullen-Frey-Diagramm: (Schiefe², Pearson-Kurtosis).
type MomentPoint struct {
	SkewSq   float64
	Kurtosis float64
}

// CullenFreyEmpirical bündelt den empirischen Cullen-Frey-Punkt mit seiner Bootstrap-Wolke.
type CullenFreyEmpirical struct {
	Point MomentPoint
	Cloud []MomentPoint
}

// CullenFreyEmpirical berechnet den Punkt der Stichprobe und reps nichtparametrische Bootstrap-Replikate.
// Nicht endliche Werte werden vor der Berechnung verworfen. ok ist false, wenn der Punkt nicht definiert ist
// (z. B. konstante Daten).
func CullenFreyWithCloud(values []float64, reps int, seed uint64) (result CullenFreyEmpirical, ok bool) {
	finite := make([]float64, 0, len(values))
	for _, v := range values {
		if !math.IsNaN(v) && !math.IsInf(v, 0) {
			finite = append(finite, v)
		}
	}
	skew, kurt := PopulationMoments(finite)
	if math.IsNaN(skew) || math.IsNaN(kurt) {
		return CullenFreyEmpirical{}, false
	}
	return CullenFreyEmpirical{
		Point: MomentPoint{SkewSq: skew * skew, Kurtosis: kurt},
		Cloud: MomentBootstrap(finite, reps, seed),
	}, true
}

// MomentBootstrap zieht reps nichtparametrische Stichproben mit Zurücklegen aus values und
// liefert pro Stichprobe den Punkt (Schiefe², Kurtosis). Replikate mit undefinierten Momenten
// (z. B. konstante Stichprobe) werden verworfen. Derselbe seed liefert dieselbe Wolke.
func MomentBootstrap(values []float64, reps int, seed uint64) []MomentPoint {
	n := len(values)
	if n == 0 || reps <= 0 {
		return nil
	}
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	sample := make([]float64, n)
	cloud := make([]MomentPoint, 0, reps)
	for i := 0; i < reps; i++ {
		for j := range sample {
			sample[j] = values[rng.IntN(n)]
		}
		skew, kurt := PopulationMoments(sample)
		if math.IsNaN(skew) || math.IsNaN(kurt) {
			continue
		}
		cloud = append(cloud, MomentPoint{SkewSq: skew * skew, Kurtosis: kurt})
	}
	return cloud
}
