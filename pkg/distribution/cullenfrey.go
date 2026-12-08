package distribution

import (
	"cmp"
	"math"
	"slices"
)

// CFKind unterscheidet die Darstellungsform einer Familie im Cullen-Frey-Diagramm.
type CFKind int

const (
	CFKindLine   CFKind = iota // eindimensionale Kurve, z.B. Gamma
	CFKindRegion               // zweidimensionale Fläche, z.B. Beta
	CFKindPoint                // Einzelpunkt, z.B. Normal
)

// CFPoint ist ein Punkt im Cullen-Frey-Diagramm: x = Schiefe², y = Pearson-Kurtosis.
type CFPoint struct {
	SkewSq   float64
	Kurtosis float64
}

// CFShape beschreibt eine Familie im Cullen-Frey-Diagramm.
// Parent nennt die Familie, deren Kurve diese Form als Spezialfall enthält.
type CFShape struct {
	Family string
	Kind   CFKind
	Parent string
	Points []CFPoint
}

type cfDef struct {
	family string
	kind   CFKind
	parent string
	points func() []CFPoint
}

// CullenFreyShapes liefert die Kurven, Flächen und Punkte aller darstellbaren Familien.
// Cauchy hat keine Momente und ist daher nicht enthalten.
func CullenFreyShapes() []CFShape {
	defs := cfDefs()
	shapes := make([]CFShape, 0, len(defs))
	for _, d := range defs {
		pts := d.points()
		if len(pts) == 0 {
			continue
		}
		if d.kind == CFKindRegion {
			pts = convexHull(pts)
		}
		shapes = append(shapes, CFShape{Family: d.family, Kind: d.kind, Parent: d.parent, Points: pts})
	}
	return append(shapes, zeroInflatedShapes()...)
}

func cfDefs() []cfDef {
	return []cfDef{
		{family: "Normal", kind: CFKindPoint, points: func() []CFPoint {
			return cfFromMoments(Normal{Mu: 0, Sigma: 1}.TheoreticalMoments())
		}},
		{family: "Laplace", kind: CFKindPoint, points: func() []CFPoint {
			return cfFromMoments(Laplace{Mu: 0, Scale: 1}.TheoreticalMoments())
		}},
		{family: "Logistic", kind: CFKindPoint, points: func() []CFPoint {
			return cfFromMoments(Logistic{Mu: 0, Scale: 1}.TheoreticalMoments())
		}},
		{family: "Exponential", kind: CFKindPoint, parent: "Gamma", points: func() []CFPoint {
			return cfFromMoments(Exponential{Lambda: 1}.TheoreticalMoments())
		}},
		{family: "Rayleigh", kind: CFKindPoint, parent: "Weibull", points: func() []CFPoint {
			return cfFromMoments(Rayleigh{Scale: 1}.TheoreticalMoments())
		}},
		{family: "Gumbel", kind: CFKindPoint, parent: "GEV", points: func() []CFPoint {
			return cfFromMoments(Gumbel{Mu: 0, Beta: 1}.TheoreticalMoments())
		}},
		{family: "Gamma", kind: CFKindLine, points: func() []CFPoint {
			return curvePoints(pow2Grid(-24, 48, 8), func(alpha float64) (TheoreticalMoments, bool) {
				return Gamma{Alpha: alpha, Beta: 1}.TheoreticalMoments()
			})
		}},
		{family: "ChiSquare", kind: CFKindLine, parent: "Gamma", points: func() []CFPoint {
			return curvePoints(pow2Grid(-24, 48, 8), func(k float64) (TheoreticalMoments, bool) {
				return ChiSquare{DF: 2 * k}.TheoreticalMoments()
			})
		}},
		{family: "Weibull", kind: CFKindLine, points: func() []CFPoint {
			return curvePoints(pow2Grid(-16, 40, 8), func(k float64) (TheoreticalMoments, bool) {
				return Weibull{Shape: k, Scale: 1}.TheoreticalMoments()
			})
		}},
		{family: "LogNormal", kind: CFKindLine, points: func() []CFPoint {
			return curvePoints(linspace(0.02, 2.5, 250), func(sigma float64) (TheoreticalMoments, bool) {
				return LogNormal{Mu: 0, Sigma: sigma}.TheoreticalMoments()
			})
		}},
		{family: "InverseGaussian", kind: CFKindLine, points: func() []CFPoint {
			return curvePoints(pow2Grid(-24, 48, 8), func(lambda float64) (TheoreticalMoments, bool) {
				return InverseGaussian{Mu: 1, Lambda: lambda}.TheoreticalMoments()
			})
		}},
		{family: "StudentT", kind: CFKindLine, points: func() []CFPoint {
			return curvePoints(shiftedPow2Grid(4, -24, 40, 8), func(nu float64) (TheoreticalMoments, bool) {
				return StudentT{Mu: 0, Scale: 1, Nu: nu}.TheoreticalMoments()
			})
		}},
		{family: "GEV", kind: CFKindLine, points: func() []CFPoint {
			return curvePoints(linspace(-0.5, 0.24, 300), func(xi float64) (TheoreticalMoments, bool) {
				return GEV{Mu: 0, Sigma: 1, Xi: xi}.TheoreticalMoments()
			})
		}},
		{family: "SkewNormal", kind: CFKindLine, points: func() []CFPoint {
			return curvePoints(linspace(-30, 30, 301), func(alpha float64) (TheoreticalMoments, bool) {
				return SkewNormal{Xi: 0, Omega: 1, Alpha: alpha}.TheoreticalMoments()
			})
		}},
		{family: "LogLogistic", kind: CFKindLine, points: func() []CFPoint {
			return curvePoints(shiftedPow2Grid(4, -24, 40, 8), func(beta float64) (TheoreticalMoments, bool) {
				return LogLogistic{Scale: 1, Shape: beta}.TheoreticalMoments()
			})
		}},
		{family: "Pareto", kind: CFKindLine, points: func() []CFPoint {
			return curvePoints(shiftedPow2Grid(4, -24, 40, 8), func(alpha float64) (TheoreticalMoments, bool) {
				return Pareto{Shape: alpha, Scale: 1}.TheoreticalMoments()
			})
		}},
		{family: "Beta", kind: CFKindRegion, points: func() []CFPoint {
			grid := pow2Grid(-16, 16, 4)
			return surfacePoints(grid, grid, func(a, b float64) (TheoreticalMoments, bool) {
				return Beta{Alpha: a, Beta: b, Min: 0, Max: 1}.TheoreticalMoments()
			})
		}},
		{family: "BurrXII", kind: CFKindRegion, points: func() []CFPoint {
			return surfacePoints(pow2Grid(-8, 12, 4), pow2Grid(-8, 16, 4), func(c, k float64) (TheoreticalMoments, bool) {
				return BurrXII{Scale: 1, ShapeC: c, ShapeK: k}.TheoreticalMoments()
			})
		}},
		{family: "GeneralizedGamma", kind: CFKindRegion, points: func() []CFPoint {
			powers := mirrored(pow2Grid(-8, 8, 4))
			return surfacePoints(pow2Grid(-8, 12, 4), powers, func(p, d float64) (TheoreticalMoments, bool) {
				return GeneralizedGamma{Shape: p, Scale: 1, Power: d}.TheoreticalMoments()
			})
		}},
	}
}

// cfFromMoments wandelt Momente in einen CF-Punkt um; nicht definierte oder nicht endliche Momente ergeben keinen Punkt.
func cfFromMoments(m TheoreticalMoments, ok bool) []CFPoint {
	if !ok || !IsFinite(m.Skewness) || !IsFinite(m.Kurtosis) {
		return nil
	}
	return []CFPoint{{SkewSq: m.Skewness * m.Skewness, Kurtosis: m.Kurtosis}}
}

func curvePoints(values []float64, moments func(v float64) (TheoreticalMoments, bool)) []CFPoint {
	pts := make([]CFPoint, 0, len(values))
	for _, v := range values {
		pts = append(pts, cfFromMoments(moments(v))...)
	}
	return pts
}

func surfacePoints(xs, ys []float64, moments func(x, y float64) (TheoreticalMoments, bool)) []CFPoint {
	pts := make([]CFPoint, 0, len(xs)*len(ys))
	for _, x := range xs {
		for _, y := range ys {
			pts = append(pts, cfFromMoments(moments(x, y))...)
		}
	}
	return pts
}

// pow2Grid liefert 2^(j/perOctave) für j = from..to.
func pow2Grid(from, to, perOctave int) []float64 {
	vals := make([]float64, 0, to-from+1)
	for j := from; j <= to; j++ {
		vals = append(vals, math.Pow(2, float64(j)/float64(perOctave)))
	}
	return vals
}

// shiftedPow2Grid liefert base + 2^(j/perOctave) für j = from..to.
func shiftedPow2Grid(base float64, from, to, perOctave int) []float64 {
	vals := pow2Grid(from, to, perOctave)
	for i := range vals {
		vals[i] += base
	}
	return vals
}

func linspace(lo, hi float64, n int) []float64 {
	vals := make([]float64, n)
	for i := range vals {
		vals[i] = lo + (hi-lo)*float64(i)/float64(n-1)
	}
	return vals
}

// mirrored liefert die Werte samt ihrer Negation, z.B. für Potenzparameter mit beiden Vorzeichen.
func mirrored(vals []float64) []float64 {
	out := make([]float64, 0, 2*len(vals))
	out = append(out, vals...)
	for _, v := range vals {
		out = append(out, -v)
	}
	return out
}

// convexHull berechnet die konvexe Hülle (Andrew-Monotonkette) entgegen dem Uhrzeigersinn.
func convexHull(pts []CFPoint) []CFPoint {
	if len(pts) < 3 {
		return slices.Clone(pts)
	}
	sorted := slices.Clone(pts)
	slices.SortFunc(sorted, func(a, b CFPoint) int {
		if c := cmp.Compare(a.SkewSq, b.SkewSq); c != 0 {
			return c
		}
		return cmp.Compare(a.Kurtosis, b.Kurtosis)
	})
	cross := func(o, a, b CFPoint) float64 {
		return (a.SkewSq-o.SkewSq)*(b.Kurtosis-o.Kurtosis) - (a.Kurtosis-o.Kurtosis)*(b.SkewSq-o.SkewSq)
	}
	hull := make([]CFPoint, 0, 2*len(sorted))
	for _, p := range sorted {
		for len(hull) >= 2 && cross(hull[len(hull)-2], hull[len(hull)-1], p) <= 0 {
			hull = hull[:len(hull)-1]
		}
		hull = append(hull, p)
	}
	lower := len(hull) + 1
	for i := len(sorted) - 2; i >= 0; i-- {
		p := sorted[i]
		for len(hull) >= lower && cross(hull[len(hull)-2], hull[len(hull)-1], p) <= 0 {
			hull = hull[:len(hull)-1]
		}
		hull = append(hull, p)
	}
	return hull[:len(hull)-1]
}
