package distribution

// zeroInflatedPZeros sind die Nullanteile, bei denen ZI-Familien im Diagramm ausgewertet werden.
// Der Nullanteil 0 reproduziert die Basisverteilung.
var zeroInflatedPZeros = linspace(0, 0.9, 19)

type ziSource struct {
	family string
	bases  func() []ContinuousDistribution
}

// zeroInflatedShapes liefert die ZI-Varianten der ZeroInflatable-Familien auf (0, ∞).
// Mit einem Basisparameter ergibt sich eine Fläche über (Basisparameter, PZero), die als konvexe Hülle
// dargestellt wird. Ohne freien Basisparameter (Exponential, Rayleigh) ist es eine Kurve über PZero.
// Die Namen tragen das Präfix "ZI-", Parent bleibt leer, da die Familie die Basis nur für PZero = 0 enthält.
func zeroInflatedShapes() []CFShape {
	sources := ziSources()
	shapes := make([]CFShape, 0, len(sources))
	for _, src := range sources {
		bases := src.bases()
		pts := make([]CFPoint, 0, len(bases)*len(zeroInflatedPZeros))
		for _, b := range bases {
			for _, p := range zeroInflatedPZeros {
				pts = append(pts, cfFromMoments(ZeroInflated{Base: b, PZero: p}.TheoreticalMoments())...)
			}
		}
		if len(pts) == 0 {
			continue
		}
		kind := CFKindRegion
		if len(bases) == 1 {
			kind = CFKindLine
		} else {
			pts = convexHull(pts)
		}
		shapes = append(shapes, CFShape{Family: "ZI-" + src.family, Kind: kind, Points: pts})
	}
	return shapes
}

func ziSources() []ziSource {
	return []ziSource{
		{family: "Exponential", bases: func() []ContinuousDistribution {
			return []ContinuousDistribution{Exponential{Lambda: 1}}
		}},
		{family: "Rayleigh", bases: func() []ContinuousDistribution {
			return []ContinuousDistribution{Rayleigh{Scale: 1}}
		}},
		{family: "Weibull", bases: func() []ContinuousDistribution {
			return singleParam(pow2Grid(-8, 24, 4), func(k float64) ContinuousDistribution {
				return Weibull{Shape: k, Scale: 1}
			})
		}},
		{family: "LogNormal", bases: func() []ContinuousDistribution {
			return singleParam(linspace(0.1, 2.5, 25), func(sigma float64) ContinuousDistribution {
				return LogNormal{Mu: 0, Sigma: sigma}
			})
		}},
		{family: "Gamma", bases: func() []ContinuousDistribution {
			return singleParam(pow2Grid(-12, 24, 4), func(alpha float64) ContinuousDistribution {
				return Gamma{Alpha: alpha, Beta: 1}
			})
		}},
		{family: "ChiSquare", bases: func() []ContinuousDistribution {
			return singleParam(pow2Grid(-8, 24, 4), func(k float64) ContinuousDistribution {
				return ChiSquare{DF: k}
			})
		}},
		{family: "InverseGaussian", bases: func() []ContinuousDistribution {
			return singleParam(pow2Grid(-8, 24, 4), func(lambda float64) ContinuousDistribution {
				return InverseGaussian{Mu: 1, Lambda: lambda}
			})
		}},
		{family: "LogLogistic", bases: func() []ContinuousDistribution {
			return singleParam(shiftedPow2Grid(4, -8, 24, 4), func(beta float64) ContinuousDistribution {
				return LogLogistic{Scale: 1, Shape: beta}
			})
		}},
		{family: "Pareto", bases: func() []ContinuousDistribution {
			return singleParam(shiftedPow2Grid(4, -8, 24, 4), func(alpha float64) ContinuousDistribution {
				return Pareto{Shape: alpha, Scale: 1}
			})
		}},
		{family: "BurrXII", bases: func() []ContinuousDistribution {
			return pairParams(pow2Grid(-4, 8, 2), pow2Grid(-4, 8, 2), func(c, k float64) ContinuousDistribution {
				return BurrXII{Scale: 1, ShapeC: c, ShapeK: k}
			})
		}},
		{family: "GeneralizedGamma", bases: func() []ContinuousDistribution {
			return pairParams(pow2Grid(-8, 12, 4), mirrored(pow2Grid(-8, 8, 4)), func(p, d float64) ContinuousDistribution {
				return GeneralizedGamma{Shape: p, Scale: 1, Power: d}
			})
		}},
	}
}

func singleParam(values []float64, build func(v float64) ContinuousDistribution) []ContinuousDistribution {
	out := make([]ContinuousDistribution, 0, len(values))
	for _, v := range values {
		out = append(out, build(v))
	}
	return out
}

func pairParams(xs, ys []float64, build func(x, y float64) ContinuousDistribution) []ContinuousDistribution {
	out := make([]ContinuousDistribution, 0, len(xs)*len(ys))
	for _, x := range xs {
		for _, y := range ys {
			out = append(out, build(x, y))
		}
	}
	return out
}
