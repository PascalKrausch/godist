package distribution

import (
	"math"
	"testing"
)

func TestCullenFreyNestedSpecialCases(t *testing.T) {
	cases := []struct {
		name string
		got  func() (TheoreticalMoments, bool)
		want func() (TheoreticalMoments, bool)
	}{
		{"Exponential in Gamma", Exponential{Lambda: 2}.TheoreticalMoments, Gamma{Alpha: 1, Beta: 0.5}.TheoreticalMoments},
		{"ChiSquare in Gamma", ChiSquare{DF: 5}.TheoreticalMoments, Gamma{Alpha: 2.5, Beta: 2}.TheoreticalMoments},
		{"Rayleigh in Weibull", Rayleigh{Scale: 1.5}.TheoreticalMoments, Weibull{Shape: 2, Scale: math.Sqrt2 * 1.5}.TheoreticalMoments},
		{"Gumbel in GEV", Gumbel{Mu: 0, Beta: 1}.TheoreticalMoments, GEV{Mu: 0, Sigma: 1, Xi: 0}.TheoreticalMoments},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, okGot := c.got()
			want, okWant := c.want()
			if !okGot || !okWant {
				t.Fatalf("moments not defined: got ok=%v want ok=%v", okGot, okWant)
			}
			assertMomentsClose(t, c.name, got, want)
		})
	}
}

func TestCullenFreyShapesFinitePoints(t *testing.T) {
	shapes := CullenFreyShapes()
	byFamily := make(map[string]CFShape, len(shapes))
	for _, s := range shapes {
		byFamily[s.Family] = s
		if len(s.Points) == 0 {
			t.Errorf("%s: no points", s.Family)
		}
		for _, p := range s.Points {
			if !IsFinite(p.SkewSq) || !IsFinite(p.Kurtosis) || p.Kurtosis < 1 {
				t.Errorf("%s: invalid point %+v", s.Family, p)
			}
		}
	}
	if _, ok := byFamily["Cauchy"]; ok {
		t.Error("Cauchy has no moments and must not appear")
	}
	if byFamily["Beta"].Kind != CFKindRegion {
		t.Errorf("Beta kind = %v, want region", byFamily["Beta"].Kind)
	}
	if byFamily["Exponential"].Parent != "Gamma" {
		t.Errorf("Exponential parent = %q, want Gamma", byFamily["Exponential"].Parent)
	}
}

func TestCullenFreyBetaRegionContainsUniform(t *testing.T) {
	var beta CFShape
	for _, s := range CullenFreyShapes() {
		if s.Family == "Beta" {
			beta = s
		}
	}
	uniform := CFPoint{SkewSq: 0, Kurtosis: 1.8}
	if !pointInConvexPolygon(uniform, beta.Points) {
		t.Errorf("Beta hull does not contain the uniform point %+v", uniform)
	}
}

func TestConvexHullDropsInteriorPoints(t *testing.T) {
	pts := []CFPoint{{0, 0}, {2, 0}, {2, 2}, {0, 2}, {1, 1}, {1, 0}}
	hull := convexHull(pts)
	if len(hull) != 4 {
		t.Fatalf("hull has %d vertices, want 4: %+v", len(hull), hull)
	}
}

func TestGeneralizedGammaNegativePowerMoments(t *testing.T) {
	// Leichterer Tail als d = -1.5: dort konvergiert das Quantil-Gitter zu langsam gegen die Formel.
	d := GeneralizedGamma{Shape: 4, Scale: 1, Power: -4}
	want, ok := d.TheoreticalMoments()
	if !ok {
		t.Fatal("moments not defined")
	}
	assertMomentsClose(t, "GeneralizedGamma d<0", quantileMoments(d, 400000), want)
}

func TestCullenFreyZeroInflatedRegions(t *testing.T) {
	var gamma CFShape
	for _, s := range CullenFreyShapes() {
		if s.Family == "ZI-Gamma" {
			gamma = s
		}
	}
	if gamma.Kind != CFKindRegion {
		t.Fatalf("ZI-Gamma kind = %v, want region", gamma.Kind)
	}
	zi, ok := ZeroInflated{Base: Gamma{Alpha: 2, Beta: 1}, PZero: 0.3}.TheoreticalMoments()
	if !ok {
		t.Fatal("ZI moments not defined")
	}
	if !pointInConvexPolygon(CFPoint{SkewSq: zi.Skewness * zi.Skewness, Kurtosis: zi.Kurtosis}, gamma.Points) {
		t.Errorf("ZI-Gamma hull does not contain ZI(Gamma(2), 0.3)")
	}
	base, _ := Gamma{Alpha: 1, Beta: 1}.TheoreticalMoments()
	if !pointInConvexPolygon(CFPoint{SkewSq: base.Skewness * base.Skewness, Kurtosis: base.Kurtosis}, gamma.Points) {
		t.Errorf("ZI-Gamma hull does not contain the base Gamma(1) point")
	}
}

func TestCullenFreyZeroInflatedExponentialIsLine(t *testing.T) {
	for _, s := range CullenFreyShapes() {
		if s.Family == "ZI-Exponential" && s.Kind != CFKindLine {
			t.Errorf("ZI-Exponential kind = %v, want line", s.Kind)
		}
	}
}

// pointInConvexPolygon prüft, ob p in der gegen den Uhrzeigersinn orientierten Hülle liegt (Toleranz 1e-9).
func pointInConvexPolygon(p CFPoint, hull []CFPoint) bool {
	for i := range hull {
		a, b := hull[i], hull[(i+1)%len(hull)]
		cross := (b.SkewSq-a.SkewSq)*(p.Kurtosis-a.Kurtosis) - (b.Kurtosis-a.Kurtosis)*(p.SkewSq-a.SkewSq)
		if cross < -1e-9 {
			return false
		}
	}
	return true
}
