package distribution

// TailIndexer ist optional: Verteilungen mit bekannter Tail-Asymptotik Q(1−r) ~ C·r^(−β)
// liefern β exakt. Ohne Implementierung schätzt tailParameters β numerisch.
type TailIndexer interface {
	TailIndex() float64
}

// TailIndex: 1 − F(x) ~ (x/x_m)^(−a) ⇒ β = 1/a.
func (p Pareto) TailIndex() float64 { return 1 / p.Shape }

// TailIndex: Student-t mit ν Freiheitsgraden ⇒ β = 1/ν.
func (s StudentT) TailIndex() float64 { return 1 / s.Nu }

// TailIndex: Log-logistic mit Formparameter b ⇒ β = 1/b.
func (l LogLogistic) TailIndex() float64 { return 1 / l.Shape }

// TailIndex: Burr XII mit 1 − F(x) ~ x^(−c·k) ⇒ β = 1/(c·k).
func (b BurrXII) TailIndex() float64 { return 1 / (b.ShapeC * b.ShapeK) }

// TailIndex: Generalisierte Gamma-Verteilung mit Power < 0 hat 1 − F(x) ~ x^(Power·Shape) ⇒ β = 1/(−Power·Shape).
// Für Power > 0 ist der Tail exponentiell leicht, β = 0.
func (g GeneralizedGamma) TailIndex() float64 {
	if g.Power >= 0 {
		return 0
	}
	return 1 / (-g.Power * g.Shape)
}

// TailIndex: GEV mit ξ > 0 hat einen Pareto-Tail mit β = ξ; ξ ≤ 0 ist leichter bzw. beschränkt.
func (g GEV) TailIndex() float64 {
	if g.Xi > 0 {
		return g.Xi
	}
	return 0
}
