package distribution

import (
	"math"
	"testing"
)

// quantileMoments schätzt die Momente über das Quantil-Gitter p_i = (i+0.5)/n (Mittelpunktsregel).
func quantileMoments(d ContinuousDistribution, n int) TheoreticalMoments {
	var m [5]float64
	for i := 0; i < n; i++ {
		x := d.Quantile((float64(i) + 0.5) / float64(n))
		p := 1.0
		for r := 1; r <= 4; r++ {
			p *= x
			m[r] += p
		}
	}
	for r := 1; r <= 4; r++ {
		m[r] /= float64(n)
	}
	res, _ := centralFromRaw(m[1], m[2], m[3], m[4])
	return res
}

// Schiefe und Kurtosis werden aus Quadratur auf schweren Schwänzen weniger genau approximiert, daher die gröbere Toleranz.
func assertMomentsClose(t *testing.T, name string, got, want TheoreticalMoments) {
	t.Helper()
	check := func(label string, g, w, relTol float64) {
		if math.Abs(g-w) > relTol*math.Max(1, math.Abs(w)) {
			t.Errorf("%s %s: got %.6g, want %.6g", name, label, g, w)
		}
	}
	check("mean", got.Mean, want.Mean, 5e-3)
	check("variance", got.Variance, want.Variance, 5e-3)
	check("skewness", got.Skewness, want.Skewness, 2e-2)
	check("kurtosis", got.Kurtosis, want.Kurtosis, 2e-2)
}

func TestTheoreticalMomentsMatchQuantileIntegration(t *testing.T) {
	cases := []struct {
		name string
		d    ContinuousDistribution
	}{
		{"Normal", Normal{Mu: 1, Sigma: 2}},
		{"LogNormal", LogNormal{Mu: 0.2, Sigma: 0.5}},
		{"Gamma", Gamma{Alpha: 3, Beta: 2}},
		{"Exponential", Exponential{Lambda: 0.5}},
		{"ChiSquare", ChiSquare{DF: 7}},
		{"Weibull", Weibull{Shape: 1.8, Scale: 3}},
		{"Rayleigh", Rayleigh{Scale: 1.5}},
		{"GeneralizedGamma", GeneralizedGamma{Shape: 2, Scale: 1.5, Power: 1.5}},
		{"BurrXII", BurrXII{Scale: 1, ShapeC: 2, ShapeK: 5}},
		{"LogLogistic", LogLogistic{Scale: 2, Shape: 12}},
		{"Pareto", Pareto{Shape: 12, Scale: 1}},
		{"GEV positive shape", GEV{Mu: 0, Sigma: 1, Xi: 0.05}},
		{"GEV negative shape", GEV{Mu: 0, Sigma: 1, Xi: -0.2}},
		{"Gumbel", Gumbel{Mu: 0.5, Beta: 1.5}},
		{"Laplace", Laplace{Mu: 0, Scale: 1}},
		{"Logistic", Logistic{Mu: 0, Scale: 1}},
		{"StudentT", StudentT{Mu: 0, Scale: 1, Nu: 9}},
		{"InverseGaussian", InverseGaussian{Mu: 2, Lambda: 5}},
		{"SkewNormal", SkewNormal{Xi: 0, Omega: 1, Alpha: 2}},
		{"Beta", Beta{Alpha: 2, Beta: 5, Min: -1, Max: 3}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			provider, ok := c.d.(MomentProvider)
			if !ok {
				t.Fatalf("%s implements no MomentProvider", c.name)
			}
			want, ok := provider.TheoreticalMoments()
			if !ok {
				t.Fatalf("%s reports no finite moments", c.name)
			}
			got := quantileMoments(c.d, 400000)
			assertMomentsClose(t, c.name, got, want)
		})
	}
}

func TestTheoreticalMomentsKnownClosedForms(t *testing.T) {
	gumbel, _ := Gumbel{Mu: 0, Beta: 1}.TheoreticalMoments()
	if math.Abs(gumbel.Skewness-1.13955) > 1e-4 {
		t.Errorf("Gumbel skewness: got %v, want 1.13955", gumbel.Skewness)
	}
	gevNearZero, _ := GEV{Mu: 0, Sigma: 1, Xi: 1e-6}.TheoreticalMoments()
	if math.Abs(gevNearZero.Skewness-gumbel.Skewness) > 1e-3 || math.Abs(gevNearZero.Kurtosis-5.4) > 1e-3 {
		t.Errorf("GEV near xi=0 should match Gumbel, got %+v", gevNearZero)
	}
	normal, _ := Normal{Mu: 0, Sigma: 1}.TheoreticalMoments()
	if normal.Kurtosis != 3 || normal.Skewness != 0 {
		t.Errorf("Normal: got %+v", normal)
	}
}

func TestTheoreticalMomentsInfiniteCases(t *testing.T) {
	cases := []struct {
		name string
		d    MomentProvider
	}{
		{"StudentT nu=4", StudentT{Mu: 0, Scale: 1, Nu: 4}},
		{"StudentT nu=2", StudentT{Mu: 0, Scale: 1, Nu: 2}},
		{"Pareto alpha=4", Pareto{Shape: 4, Scale: 1}},
		{"Pareto alpha=1.5", Pareto{Shape: 1.5, Scale: 1}},
		{"LogLogistic beta=4", LogLogistic{Scale: 1, Shape: 4}},
		{"BurrXII ck=4", BurrXII{Scale: 1, ShapeC: 2, ShapeK: 2}},
		{"GEV xi=0.25", GEV{Mu: 0, Sigma: 1, Xi: 0.25}},
		{"GEV xi=0.6", GEV{Mu: 0, Sigma: 1, Xi: 0.6}},
	}
	for _, c := range cases {
		if _, ok := c.d.TheoreticalMoments(); ok {
			t.Errorf("%s: expected no finite moments", c.name)
		}
	}
}

func TestZeroInflatedMomentsMatchQuantileIntegration(t *testing.T) {
	zi := ZeroInflated{Base: Gamma{Alpha: 3, Beta: 2}, PZero: 0.3}
	want, ok := zi.TheoreticalMoments()
	if !ok {
		t.Fatal("zero-inflated gamma reports no finite moments")
	}
	assertMomentsClose(t, "ZeroInflated Gamma", quantileMoments(zi, 400000), want)
}

func TestZeroInflatedInfiniteBaseHasNoMoments(t *testing.T) {
	zi := ZeroInflated{Base: Pareto{Shape: 1.5, Scale: 1}, PZero: 0.2}
	if _, ok := zi.TheoreticalMoments(); ok {
		t.Error("zero-inflated Pareto with alpha=1.5 should have no finite moments")
	}
}
