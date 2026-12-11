package distribution

import (
	"math"

	"gonum.org/v1/gonum/mathext"
)

// SurvivalDistribution ist optional: Verteilungen, die 1 − F(x) numerisch stabil
// direkt auswerten können. Ohne Implementierung fällt exceedancePoint auf 1 − CDF(x) zurück,
// wodurch Überschreitungswahrscheinlichkeiten im Tail durch Auslöschung verloren gehen.
// Ungültige Parameter liefern wie die CDF konsistent 1 (CDF = 0).
type SurvivalDistribution interface {
	Survival(x float64) float64
}

// survival liefert P(X > x) und nutzt die Survival-Funktion, falls die Verteilung eine bereitstellt.
func survival(dist ContinuousDistribution, x float64) float64 {
	if s, ok := dist.(SurvivalDistribution); ok {
		return s.Survival(x)
	}
	return 1 - dist.CDF(x)
}

func (n Normal) Survival(x float64) float64 {
	if n.Sigma <= 0 {
		return 1
	}
	return 0.5 * math.Erfc((x-n.Mu)/(n.Sigma*math.Sqrt2))
}

func (l LogNormal) Survival(x float64) float64 {
	if x <= 0 || l.Sigma <= 0 {
		return 1
	}
	return 0.5 * math.Erfc((math.Log(x)-l.Mu)/(l.Sigma*math.Sqrt2))
}

func (e Exponential) Survival(x float64) float64 {
	if x < 0 || e.Lambda <= 0 {
		return 1
	}
	return math.Exp(-e.Lambda * x)
}

func (p Pareto) Survival(x float64) float64 {
	if !p.Valid() || x < p.Scale {
		return 1
	}
	return math.Exp(p.Shape * math.Log(p.Scale/x))
}

func (w Weibull) Survival(x float64) float64 {
	if x < 0 || w.Shape <= 0 || w.Scale <= 0 {
		return 1
	}
	return math.Exp(-math.Pow(x/w.Scale, w.Shape))
}

func (r Rayleigh) Survival(x float64) float64 {
	if x < 0 || r.Scale <= 0 {
		return 1
	}
	return math.Exp(-(x * x) / (2 * r.Scale * r.Scale))
}

func (c Cauchy) Survival(x float64) float64 {
	if !c.Valid() {
		return 1
	}
	z := (x - c.Mu) / c.Scale
	if z > 0 {
		// arctan(z) + arctan(1/z) = π/2 für z > 0 vermeidet die Auslöschung 1/2 − arctan(z)/π.
		return math.Atan(1/z) / math.Pi
	}
	return 0.5 + math.Atan(-z)/math.Pi
}

func (l Logistic) Survival(x float64) float64 {
	if !l.Valid() {
		return 1
	}
	return 1 / (1 + math.Exp((x-l.Mu)/l.Scale))
}

func (l LogLogistic) Survival(x float64) float64 {
	if x <= 0 || !l.Valid() {
		return 1
	}
	return l.logistic().Survival(math.Log(x))
}

func (g Gumbel) Survival(x float64) float64 {
	if g.Beta <= 0 {
		return 1
	}
	return -math.Expm1(-math.Exp(-(x - g.Mu) / g.Beta))
}

func (l Laplace) Survival(x float64) float64 {
	if !l.Valid() {
		return 1
	}
	diff := x - l.Mu
	if diff < 0 {
		return 1 - 0.5*math.Exp(diff/l.Scale)
	}
	return 0.5 * math.Exp(-diff/l.Scale)
}

func (g Gamma) Survival(x float64) float64 {
	if x <= 0 || g.Alpha <= 0 || g.Beta <= 0 {
		return 1
	}
	return mathext.GammaIncRegComp(g.Alpha, x/g.Beta)
}

func (c ChiSquare) Survival(x float64) float64 {
	if !c.Valid() || x <= 0 {
		return 1
	}
	return mathext.GammaIncRegComp(c.DF/2, x/2)
}

func (s StudentT) Survival(x float64) float64 {
	if !s.Valid() {
		return 1
	}
	// Symmetrie: P(T > t) = P(T < −t)
	return stdStudentTCDF(-(x-s.Mu)/s.Scale, s.Nu)
}

func (b BurrXII) Survival(x float64) float64 {
	if !b.Valid() || x <= 0 {
		return 1
	}
	if math.IsInf(x, 1) {
		return 0
	}
	return math.Exp(-b.ShapeK * b.logOnePlusU(x))
}

func (g GEV) Survival(x float64) float64 {
	if !g.valid() {
		return 1
	}
	if g.Xi == 0 {
		return -math.Expm1(-math.Exp(-(x - g.Mu) / g.Sigma))
	}
	v := g.Xi * (x - g.Mu) / g.Sigma
	if v <= -1 {
		if g.Xi > 0 {
			return 1
		}
		return 0
	}
	if math.IsNaN(v) {
		return math.NaN()
	}
	s := math.Log1p(v) / g.Xi
	return -math.Expm1(-math.Exp(-s))
}

func (g GeneralizedGamma) Survival(x float64) float64 {
	if !g.valid() || x <= 0 {
		return 1
	}
	if math.IsInf(x, 1) {
		return 0
	}
	u := math.Pow(x/g.Scale, g.Power)
	if g.Power > 0 {
		return mathext.GammaIncRegComp(g.Shape, u)
	}
	return mathext.GammaIncReg(g.Shape, u)
}

func (z ZeroInflated) Survival(x float64) float64 {
	if !z.valid() || x < 0 {
		return 1
	}
	return (1 - z.PZero) * survival(z.Base, x)
}
