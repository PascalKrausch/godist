package distribution

import "math"

// TheoreticalMoments enthält Mittelwert, Varianz, Schiefe und Pearson-Kurtosis (Normal = 3).
type TheoreticalMoments struct {
	Mean     float64
	Variance float64
	Skewness float64
	Kurtosis float64
}

// MomentProvider wird von Verteilungen implementiert, deren theoretische Momente bekannt sind.
// ok ist false, wenn Mittelwert, Varianz, Schiefe oder Kurtosis nicht endlich existieren.
// Cauchy implementiert das Interface bewusst nicht, da keine Momente existieren.
type MomentProvider interface {
	TheoreticalMoments() (TheoreticalMoments, bool)
}

// rawMomentFunc liefert E[X^r] und ob dieser Moment endlich existiert.
type rawMomentFunc func(r int) (float64, bool)

// gevSmallShape ist die Schwelle, unterhalb derer die GEV-Momente durch die Gumbel-Grenzwerte ersetzt werden.
const gevSmallShape = 1e-3

// zetaThree ist ζ(3), benötigt für die Schiefe der Gumbel-Verteilung.
const zetaThree = 1.2020569031595942

func (n Normal) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(n.Sigma > 0) {
		return TheoreticalMoments{}, false
	}
	return TheoreticalMoments{Mean: n.Mu, Variance: n.Sigma * n.Sigma, Skewness: 0, Kurtosis: 3}, true
}

func (l LogNormal) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(l.Sigma > 0) {
		return TheoreticalMoments{}, false
	}
	return momentsFromRaw(func(r int) (float64, bool) {
		fr := float64(r)
		return math.Exp(fr*l.Mu + fr*fr*l.Sigma*l.Sigma/2), true
	})
}

func (g Gamma) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(g.Alpha > 0 && g.Beta > 0) {
		return TheoreticalMoments{}, false
	}
	return gammaMoments(g.Alpha, g.Beta)
}

func (e Exponential) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(e.Lambda > 0) {
		return TheoreticalMoments{}, false
	}
	return gammaMoments(1, 1/e.Lambda)
}

func (c ChiSquare) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(c.DF > 0) {
		return TheoreticalMoments{}, false
	}
	return gammaMoments(c.DF/2, 2)
}

// gammaMoments berechnet die Momente von Gamma(alpha, scale) über E[X^r] = scale^r · Π_{i<r}(alpha+i).
func gammaMoments(alpha, scale float64) (TheoreticalMoments, bool) {
	return momentsFromRaw(func(r int) (float64, bool) {
		v := math.Pow(scale, float64(r))
		for i := 0; i < r; i++ {
			v *= alpha + float64(i)
		}
		return v, true
	})
}

func (w Weibull) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(w.Shape > 0 && w.Scale > 0) {
		return TheoreticalMoments{}, false
	}
	return momentsFromRaw(func(r int) (float64, bool) {
		return math.Pow(w.Scale, float64(r)) * math.Gamma(1+float64(r)/w.Shape), true
	})
}

// Rayleigh(σ) entspricht Weibull(k=2, λ=√2·σ), da CDF = 1 − exp(−x²/(2σ²)).
func (r Rayleigh) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(r.Scale > 0) {
		return TheoreticalMoments{}, false
	}
	return Weibull{Shape: 2, Scale: math.Sqrt2 * r.Scale}.TheoreticalMoments()
}

func (g GeneralizedGamma) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(g.Shape > 0 && g.Scale > 0 && g.Power != 0) {
		return TheoreticalMoments{}, false
	}
	return momentsFromRaw(func(r int) (float64, bool) {
		s := g.Shape + float64(r)/g.Power
		if !(s > 0) {
			return 0, false
		}
		return math.Pow(g.Scale, float64(r)) * math.Gamma(s) / math.Gamma(g.Shape), true
	})
}

func (b BurrXII) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(b.Scale > 0 && b.ShapeC > 0 && b.ShapeK > 0) {
		return TheoreticalMoments{}, false
	}
	return momentsFromRaw(func(r int) (float64, bool) {
		s := float64(r) / b.ShapeC
		if !(b.ShapeK > s) {
			return 0, false
		}
		return math.Pow(b.Scale, float64(r)) * math.Gamma(1+s) * math.Gamma(b.ShapeK-s) / math.Gamma(b.ShapeK), true
	})
}

func (l LogLogistic) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(l.Scale > 0 && l.Shape > 0) {
		return TheoreticalMoments{}, false
	}
	return momentsFromRaw(func(r int) (float64, bool) {
		if float64(r) >= l.Shape {
			return 0, false
		}
		x := math.Pi * float64(r) / l.Shape
		return math.Pow(l.Scale, float64(r)) * x / math.Sin(x), true
	})
}

func (p Pareto) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(p.Shape > 0 && p.Scale > 0) {
		return TheoreticalMoments{}, false
	}
	return momentsFromRaw(func(r int) (float64, bool) {
		if float64(r) >= p.Shape {
			return 0, false
		}
		return p.Shape * math.Pow(p.Scale, float64(r)) / (p.Shape - float64(r)), true
	})
}

func (g GEV) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(g.Sigma > 0) || g.Xi >= 0.25 {
		return TheoreticalMoments{}, false
	}
	if math.Abs(g.Xi) < gevSmallShape {
		return TheoreticalMoments{
			Mean:     g.Mu + g.Sigma*eulerGamma,
			Variance: g.Sigma * g.Sigma * math.Pi * math.Pi / 6,
			Skewness: gumbelSkewness(),
			Kurtosis: 5.4,
		}, true
	}
	// X = μ + σ(W−1)/ξ mit W = T^(−ξ), T ~ Exp(1), also E[W^k] = Γ(1−kξ).
	xi := g.Xi
	g1 := math.Gamma(1 - xi)
	g2 := math.Gamma(1 - 2*xi)
	g3 := math.Gamma(1 - 3*xi)
	g4 := math.Gamma(1 - 4*xi)
	varW := g2 - g1*g1
	c3W := g3 - 3*g1*g2 + 2*g1*g1*g1
	c4W := g4 - 4*g1*g3 + 6*g1*g1*g2 - 3*g1*g1*g1*g1
	variance := g.Sigma * g.Sigma * varW / (xi * xi)
	return TheoreticalMoments{
		Mean:     g.Mu + g.Sigma*(g1-1)/xi,
		Variance: variance,
		Skewness: c3W / math.Pow(varW, 1.5) * math.Copysign(1, xi),
		Kurtosis: c4W / (varW * varW),
	}, true
}

func (g Gumbel) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(g.Beta > 0) {
		return TheoreticalMoments{}, false
	}
	return TheoreticalMoments{
		Mean:     g.Mu + g.Beta*eulerGamma,
		Variance: g.Beta * g.Beta * math.Pi * math.Pi / 6,
		Skewness: gumbelSkewness(),
		Kurtosis: 5.4,
	}, true
}

func (l Laplace) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(l.Scale > 0) {
		return TheoreticalMoments{}, false
	}
	return TheoreticalMoments{Mean: l.Mu, Variance: 2 * l.Scale * l.Scale, Skewness: 0, Kurtosis: 6}, true
}

func (l Logistic) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(l.Scale > 0) {
		return TheoreticalMoments{}, false
	}
	return TheoreticalMoments{
		Mean:     l.Mu,
		Variance: math.Pi * math.Pi * l.Scale * l.Scale / 3,
		Skewness: 0,
		Kurtosis: 4.2,
	}, true
}

func (s StudentT) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(s.Scale > 0) || !(s.Nu > 4) {
		return TheoreticalMoments{}, false
	}
	return TheoreticalMoments{
		Mean:     s.Mu,
		Variance: s.Scale * s.Scale * s.Nu / (s.Nu - 2),
		Skewness: 0,
		Kurtosis: 3 + 6/(s.Nu-4),
	}, true
}

func (g InverseGaussian) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !g.Valid() {
		return TheoreticalMoments{}, false
	}
	return TheoreticalMoments{
		Mean:     g.Mu,
		Variance: g.Mu * g.Mu * g.Mu / g.Lambda,
		Skewness: 3 * math.Sqrt(g.Mu/g.Lambda),
		Kurtosis: 3 + 15*g.Mu/g.Lambda,
	}, true
}

func (s SkewNormal) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(s.Omega > 0) {
		return TheoreticalMoments{}, false
	}
	delta := s.Alpha / math.Sqrt(1+s.Alpha*s.Alpha)
	b := delta * math.Sqrt(2/math.Pi)
	b2 := b * b
	return TheoreticalMoments{
		Mean:     s.Xi + s.Omega*b,
		Variance: s.Omega * s.Omega * (1 - b2),
		Skewness: (4 - math.Pi) / 2 * b2 * b / math.Pow(1-b2, 1.5),
		Kurtosis: 3 + 2*(math.Pi-3)*b2*b2/((1-b2)*(1-b2)),
	}, true
}

// Beta-Momente werden für Beta(α, β) auf [0, 1] berechnet und danach affin auf [Min, Max] transformiert.
func (b Beta) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !(b.Alpha > 0 && b.Beta > 0 && b.Max > b.Min) {
		return TheoreticalMoments{}, false
	}
	std, ok := momentsFromRaw(func(r int) (float64, bool) {
		v := 1.0
		for i := 0; i < r; i++ {
			v *= (b.Alpha + float64(i)) / (b.Alpha + b.Beta + float64(i))
		}
		return v, true
	})
	if !ok {
		return TheoreticalMoments{}, false
	}
	w := b.Max - b.Min
	return TheoreticalMoments{
		Mean:     b.Min + w*std.Mean,
		Variance: w * w * std.Variance,
		Skewness: std.Skewness,
		Kurtosis: std.Kurtosis,
	}, true
}

// ZeroInflated: E[X^r] = (1 − PZero) · E_Base[X^r]; die Momente werden über Rohmomente neu berechnet.
func (z ZeroInflated) TheoreticalMoments() (TheoreticalMoments, bool) {
	if !z.valid() {
		return TheoreticalMoments{}, false
	}
	provider, ok := z.Base.(MomentProvider)
	if !ok {
		return TheoreticalMoments{}, false
	}
	base, ok := provider.TheoreticalMoments()
	if !ok {
		return TheoreticalMoments{}, false
	}
	raw := rawFromTheoretical(base)
	for r := 1; r <= 4; r++ {
		raw[r] *= 1 - z.PZero
	}
	return centralFromRaw(raw[1], raw[2], raw[3], raw[4])
}

// momentsFromRaw berechnet die Momente aus E[X^r] für r = 1..4; ok ist false, sobald ein Rohmoment nicht endlich ist.
func momentsFromRaw(raw rawMomentFunc) (TheoreticalMoments, bool) {
	var m [5]float64
	for r := 1; r <= 4; r++ {
		v, ok := raw(r)
		if !ok || math.IsNaN(v) || math.IsInf(v, 0) {
			return TheoreticalMoments{}, false
		}
		m[r] = v
	}
	return centralFromRaw(m[1], m[2], m[3], m[4])
}

// centralFromRaw leitet Mittelwert, Varianz, Schiefe und Kurtosis aus den Rohmomenten m1..m4 ab.
func centralFromRaw(m1, m2, m3, m4 float64) (TheoreticalMoments, bool) {
	variance := m2 - m1*m1
	if !(variance > 0) {
		return TheoreticalMoments{}, false
	}
	c3 := m3 - 3*m1*m2 + 2*m1*m1*m1
	c4 := m4 - 4*m1*m3 + 6*m1*m1*m2 - 3*m1*m1*m1*m1
	return TheoreticalMoments{
		Mean:     m1,
		Variance: variance,
		Skewness: c3 / math.Pow(variance, 1.5),
		Kurtosis: c4 / (variance * variance),
	}, true
}

// rawFromTheoretical ist die Umkehrung von centralFromRaw; Index r enthält E[X^r], Index 0 bleibt ungenutzt.
func rawFromTheoretical(t TheoreticalMoments) [5]float64 {
	mu := t.Mean
	sigma2 := t.Variance
	c3 := t.Skewness * math.Pow(sigma2, 1.5)
	c4 := t.Kurtosis * sigma2 * sigma2
	return [5]float64{
		1,
		mu,
		sigma2 + mu*mu,
		c3 + 3*mu*sigma2 + mu*mu*mu,
		c4 + 4*mu*c3 + 6*mu*mu*sigma2 + mu*mu*mu*mu,
	}
}

// eulerGamma ist die Euler-Mascheroni-Konstante.
const eulerGamma = 0.5772156649015329

// gumbelSkewness liefert die Schiefe der Standard-Gumbel-Verteilung, 12√6·ζ(3)/π³.
func gumbelSkewness() float64 {
	return 12 * math.Sqrt(6) * zetaThree / (math.Pi * math.Pi * math.Pi)
}
