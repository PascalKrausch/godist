package distribution

import (
	"encoding/json"
	"fmt"
	"math"
	"testing"

	"gonum.org/v1/gonum/mathext"
)

// mustES berechnet das Expected Shortfall und verlangt Status "ok".
func mustES(t *testing.T, dist ContinuousDistribution, alpha float64) float64 {
	t.Helper()
	es, status := expectedShortfall(dist, alpha)
	if status != ESStatusOK {
		t.Fatalf("expectedShortfall Status = %q, want %q (es=%v)", status, ESStatusOK, es)
	}
	return es
}

func mustRisk(t *testing.T, dist ContinuousDistribution, cfg RiskConfig) RiskResult {
	t.Helper()
	res, err := ComputeRisk(dist, cfg)
	if err != nil {
		t.Fatalf("ComputeRisk: %v", err)
	}
	return res
}

func closeTo(t *testing.T, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol*math.Max(1, math.Abs(want)) {
		t.Fatalf("got %v, want %v (tol %v)", got, want, tol)
	}
}

func TestSurvivalMatchesOneMinusCDF(t *testing.T) {
	dists := []ContinuousDistribution{
		Normal{Mu: 0, Sigma: 1},
		LogNormal{Mu: 0, Sigma: 0.5},
		Exponential{Lambda: 2},
		Pareto{Shape: 2.5, Scale: 1},
		Weibull{Shape: 1.5, Scale: 2},
		Rayleigh{Scale: 1.2},
		Cauchy{Mu: 0, Scale: 1},
		Logistic{Mu: 0, Scale: 1},
		LogLogistic{Scale: 2, Shape: 3},
		Gumbel{Mu: 0, Beta: 1},
		Laplace{Mu: 0, Scale: 1},
		Gamma{Alpha: 2, Beta: 1},
		ChiSquare{DF: 4},
		StudentT{Mu: 0, Scale: 1, Nu: 3},
		BurrXII{Scale: 1, ShapeC: 2, ShapeK: 3},
		GEV{Mu: 0, Sigma: 1, Xi: 0.2},
		GEV{Mu: 0, Sigma: 1, Xi: 0},
		GeneralizedGamma{Shape: 2, Scale: 1, Power: 1.5},
		GeneralizedGamma{Shape: 2, Scale: 1, Power: -1.5},
		ZeroInflated{Base: Normal{Mu: 0, Sigma: 1}, PZero: 0.3},
	}
	for _, dist := range dists {
		for _, p := range []float64{0.3, 0.7} {
			x := dist.Quantile(p)
			got := survival(dist, x)
			want := 1 - dist.CDF(x)
			if math.Abs(got-want) > 1e-9 {
				t.Errorf("%T Survival(%g) = %g, want 1-CDF = %g", dist, x, got, want)
			}
		}
	}
}

func TestExceedanceTailPrecision(t *testing.T) {
	ep := exceedancePoint(Normal{Mu: 0, Sigma: 1}, 10)
	if ep.Probability == nil {
		t.Fatal("Probability = nil")
	}
	want := 0.5 * math.Erfc(10/math.Sqrt2)
	if rel := math.Abs(*ep.Probability-want) / want; rel > 1e-8 {
		t.Errorf("P(X>10) = %g, want %g (rel err %g)", *ep.Probability, want, rel)
	}
}

func TestExpectedShortfallClosedFormHeavyTails(t *testing.T) {
	// Student-t (Skala 1): ES_α = f_ν(t_α)·(ν + t_α²)/((ν−1)(1−α))
	nu, alpha := 1.5, 0.95
	st := StudentT{Mu: 0, Scale: 1, Nu: nu}
	tA := st.Quantile(alpha)
	lg1, _ := math.Lgamma((nu + 1) / 2)
	lg2, _ := math.Lgamma(nu / 2)
	pdf := math.Exp(lg1-lg2) / math.Sqrt(nu*math.Pi) * math.Pow(1+tA*tA/nu, -(nu+1)/2)
	wantT := pdf * (nu + tA*tA) / ((nu - 1) * (1 - alpha))
	if rel := math.Abs(mustES(t, st, alpha)-wantT) / wantT; rel > 1e-5 {
		t.Errorf("StudentT ES rel err = %g", rel)
	}

	// LogNormal: ES_α = exp(μ+σ²/2)·Φ(σ−z_α)/(1−α)
	ln := LogNormal{Mu: 0, Sigma: 2}
	z := math.Sqrt2 * math.Erfinv(2*alpha-1)
	wantL := math.Exp(ln.Sigma*ln.Sigma/2) * 0.5 * math.Erfc(-(ln.Sigma-z)/math.Sqrt2) / (1 - alpha)
	if rel := math.Abs(mustES(t, ln, alpha)-wantL) / wantL; rel > 1e-6 {
		t.Errorf("LogNormal ES rel err = %g", rel)
	}
}

func TestExpectedShortfallExponential(t *testing.T) {
	// Exponential(λ): VaR_α = −ln(1−α)/λ, ES_α = VaR_α + 1/λ
	lambda := 2.0
	dist := Exponential{Lambda: lambda}
	for _, alpha := range []float64{0.9, 0.95, 0.99, 0.999} {
		wantVaR := -math.Log1p(-alpha) / lambda
		wantES := wantVaR + 1/lambda
		es := mustES(t, dist, alpha)
		closeTo(t, es, wantES, 1e-8)
	}
}

func TestExpectedShortfallNormal(t *testing.T) {
	// Normal(μ, σ): ES_α = μ + σ·φ(z_α)/(1−α), z_α = Φ⁻¹(α)
	dist := Normal{Mu: 1.5, Sigma: 2.0}
	alpha := 0.975
	z := stdNormalQuantile(alpha) // standardisiertes Quantil
	pdf := math.Exp(-0.5*z*z) / math.Sqrt(2*math.Pi)
	want := dist.Mu + dist.Sigma*(pdf/(1-alpha))
	es := mustES(t, dist, alpha)
	closeTo(t, es, want, 1e-8)
}

func TestExpectedShortfallPareto(t *testing.T) {
	// Pareto(shape, xm): ES_α = VaR_α · shape/(shape−1) für shape > 1
	dist := Pareto{Shape: 2.5, Scale: 1.0}
	alpha := 0.95
	varVaR := dist.Quantile(alpha)
	wantES := varVaR * 2.5 / (2.5 - 1)
	es := mustES(t, dist, alpha)
	closeTo(t, es, wantES, 1e-8)
}

func TestExpectedShortfallInfiniteCases(t *testing.T) {
	cases := []struct {
		name string
		dist ContinuousDistribution
	}{
		{"Cauchy", Cauchy{Mu: 0, Scale: 1}},
		{"Pareto shape=1", Pareto{Shape: 1, Scale: 1}},
		{"Pareto shape<1", Pareto{Shape: 0.7, Scale: 1}},
		{"StudentT nu=1", StudentT{Mu: 0, Scale: 1, Nu: 1}},
		{"StudentT nu<1", StudentT{Mu: 0, Scale: 1, Nu: 0.5}},
		{"LogLogistic shape=1", LogLogistic{Scale: 1, Shape: 1}},
		{"LogLogistic shape<1", LogLogistic{Scale: 1, Shape: 0.5}},
		{"BurrXII product<=1", BurrXII{Scale: 1, ShapeC: 0.5, ShapeK: 1}}, // 0.5·1 = 0.5
		{"BurrXII product=1", BurrXII{Scale: 1, ShapeC: 1, ShapeK: 1}},    // 1·1 = 1
		{"GeneralizedGamma bad power", GeneralizedGamma{Shape: 1, Scale: 1, Power: -0.5}},
		{"GEV xi=1", GEV{Mu: 0, Sigma: 1, Xi: 1}},
		{"GEV xi>1", GEV{Mu: 0, Sigma: 1, Xi: 1.5}},
		{"ZI Cauchy base", ZeroInflated{Base: Cauchy{Mu: 0, Scale: 1}, PZero: 0.3}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, status := expectedShortfall(tc.dist, 0.95)
			if status != ESStatusInfinite {
				t.Fatalf("Status = %q, want %q", status, ESStatusInfinite)
			}
		})
	}
}

func TestExpectedShortfallFiniteBoundaryCases(t *testing.T) {
	cases := []struct {
		name string
		dist ContinuousDistribution
	}{
		{"StudentT nu=1.5", StudentT{Mu: 0, Scale: 1, Nu: 1.5}},
		{"StudentT nu=2", StudentT{Mu: 0, Scale: 1, Nu: 2}},
		{"Pareto shape=1.5", Pareto{Shape: 1.5, Scale: 1}},
		{"LogLogistic shape=1.5", LogLogistic{Scale: 1, Shape: 1.5}},
		{"BurrXII product>1", BurrXII{Scale: 1, ShapeC: 2, ShapeK: 1}}, // 2·1 = 2
		{"GeneralizedGamma ok", GeneralizedGamma{Shape: 1, Scale: 1, Power: 1}},
		{"GeneralizedGamma pos power", GeneralizedGamma{Shape: 2, Scale: 1, Power: 0.5}},
		{"GEV xi=0.5", GEV{Mu: 0, Sigma: 1, Xi: 0.5}},
		{"GEV xi=-0.3 bounded", GEV{Mu: 0, Sigma: 1, Xi: -0.3}},
		{"GEV xi=0 Gumbel", GEV{Mu: 0, Sigma: 1, Xi: 0}},
		{"Weibull", Weibull{Shape: 1.5, Scale: 2}},
		{"LogNormal", LogNormal{Mu: 0, Sigma: 0.5}},
		{"Gamma", Gamma{Alpha: 2, Beta: 1}},
		{"Gumbel", Gumbel{Mu: 0, Beta: 1}},
		{"Logistic", Logistic{Mu: 0, Scale: 1}},
		{"Laplace", Laplace{Mu: 0, Scale: 1}},
		{"SkewNormal", SkewNormal{Xi: 0, Omega: 1, Alpha: 3}},
		{"Beta", Beta{Alpha: 2, Beta: 5, Min: 0, Max: 1}},
		{"InverseGaussian", InverseGaussian{Mu: 1, Lambda: 2}},
		{"ChiSquare", ChiSquare{DF: 4}},
		{"Rayleigh", Rayleigh{Scale: 1}},
		{"Exponential", Exponential{Lambda: 1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, status := expectedShortfall(tc.dist, 0.95)
			if status != ESStatusOK {
				t.Fatalf("Status = %q, want %q", status, ESStatusOK)
			}
		})
	}
}

// TestExpectedShortfallNumericallyHard prüft, dass endliche, aber schwere Tails
// (GeneralizedGamma mit Power < 0 und Tail-Index nahe 1) ein gültiges Ergebnis liefern.
func TestExpectedShortfallNumericallyHard(t *testing.T) {
	dist := GeneralizedGamma{Shape: 4, Scale: 1, Power: -0.4}
	es := mustES(t, dist, 0.95)
	if !IsFinite(es) || es < dist.Quantile(0.95) {
		t.Fatalf("ungültiges Ergebnis: es=%v, VaR=%v", es, dist.Quantile(0.95))
	}
}

// relClose prüft |got−want|/|want| ≤ tol.
func relClose(t *testing.T, name string, got, want, tol float64) {
	t.Helper()
	if rel := math.Abs(got-want) / math.Abs(want); rel > tol {
		t.Errorf("%s: got %g, want %g (rel err %g > %g)", name, got, want, rel, tol)
	}
}

func TestExpectedShortfallClosedFormFamilies(t *testing.T) {
	const alpha = 0.95
	t.Run("Pareto shape=1.02", func(t *testing.T) {
		// ES_α = x_m · a/(a−1) · (1−α)^(−1/a)
		a := 1.02
		want := 1 * a / (a - 1) * math.Pow(1-alpha, -1/a)
		relClose(t, "ES", mustES(t, Pareto{Shape: a, Scale: 1}, alpha), want, 1e-6)
	})
	t.Run("StudentT nu=1.1", func(t *testing.T) {
		nu := 1.1
		st := StudentT{Mu: 0, Scale: 1, Nu: nu}
		tA := st.Quantile(alpha)
		lg1, _ := math.Lgamma((nu + 1) / 2)
		lg2, _ := math.Lgamma(nu / 2)
		pdf := math.Exp(lg1-lg2) / math.Sqrt(nu*math.Pi) * math.Pow(1+tA*tA/nu, -(nu+1)/2)
		want := pdf * (nu + tA*tA) / ((nu - 1) * (1 - alpha))
		relClose(t, "ES", mustES(t, st, alpha), want, 1e-5)
	})
	t.Run("LogLogistic shape=3", func(t *testing.T) {
		// Q(u) = s·(u/(1−u))^p mit p = 1/b; ∫_α^1 Q = s·B(1+p,1−p)·(1−I_α(1+p,1−p))
		s, b := 2.0, 3.0
		p := 1 / b
		a1, b1 := 1+p, 1-p
		beta := math.Gamma(a1) * math.Gamma(b1)
		want := s * beta * (1 - mathext.RegIncBeta(a1, b1, alpha)) / (1 - alpha)
		relClose(t, "ES", mustES(t, LogLogistic{Scale: s, Shape: b}, alpha), want, 1e-7)
	})
	t.Run("GEV xi=0.3", func(t *testing.T) {
		// ES = μ + σ/ξ · (γ(1−ξ, −ln α)/(1−α) − 1), γ unvollständige untere Gammafunktion
		mu, sigma, xi := 1.0, 2.0, 0.3
		want := mu + sigma/xi*(lowerGamma(1-xi, -math.Log(alpha))/(1-alpha)-1)
		relClose(t, "ES", mustES(t, GEV{Mu: mu, Sigma: sigma, Xi: xi}, alpha), want, 1e-6)
	})
	t.Run("GEV xi=-0.2", func(t *testing.T) {
		mu, sigma, xi := 0.0, 1.0, -0.2
		want := mu + sigma/xi*(lowerGamma(1-xi, -math.Log(alpha))/(1-alpha)-1)
		relClose(t, "ES", mustES(t, GEV{Mu: mu, Sigma: sigma, Xi: xi}, alpha), want, 1e-6)
	})
	t.Run("Burr c=1 (Lomax)", func(t *testing.T) {
		// Q(u) = λ((1−u)^(−1/k) − 1) ⇒ ES = λ·(k/(k−1)·(1−α)^(−1/k) − 1)
		lambda, k := 2.0, 2.5
		want := lambda * (k/(k-1)*math.Pow(1-alpha, -1/k) - 1)
		relClose(t, "ES", mustES(t, BurrXII{Scale: lambda, ShapeC: 1, ShapeK: k}, alpha), want, 1e-6)
	})
}

// lowerGamma liefert γ(a, x) = ∫_0^x t^(a−1) e^(−t) dt für a > 0.
func lowerGamma(a, x float64) float64 {
	return mathext.GammaIncReg(a, x) * math.Gamma(a)
}

func TestExpectedShortfallUnavailableOnInvalidParams(t *testing.T) {
	cases := []ContinuousDistribution{
		Normal{Mu: 0, Sigma: -1},
		Weibull{Shape: 0, Scale: 1},
		Pareto{Shape: 2, Scale: -1},
		GEV{Mu: 0, Sigma: 0, Xi: 0},
	}
	for i, dist := range cases {
		_, status := expectedShortfall(dist, 0.95)
		if status != ESStatusUnavailable {
			t.Fatalf("case %d: Status = %q, want %q", i, status, ESStatusUnavailable)
		}
	}
}

func TestExpectedShortfallZeroInflated(t *testing.T) {
	// ZI(Exponential(1), p_zero=0.3): für α ≤ p_zero ist VaR = 0 und
	// ES_α = (1−p_zero)·E[Base]/(1−α), da Q(u) = 0 für u ≤ p_zero.
	pz := 0.3
	dist := ZeroInflated{Base: Exponential{Lambda: 1}, PZero: pz}

	// α = 0.2 < pz: ∫_{0.2}^1 Q(u)du = (1−pz)·E[Base] = 0.7
	es, status := expectedShortfall(dist, 0.2)
	if status != ESStatusOK {
		t.Fatalf("Status = %q", status)
	}
	closeTo(t, es, 0.7/0.8, 1e-8)

	// α = 0.9 > pz: ES = (1−pz)/(1−α) · ∫_{v0}^1 Q_base(v)dv mit v0 = (α−pz)/(1−pz)
	alpha := 0.9
	v0 := (alpha - pz) / (1 - pz)
	baseES := mustES(t, Exponential{Lambda: 1}, v0)
	want := (1 - pz) / (1 - alpha) * (1 - v0) * baseES
	es, status = expectedShortfall(dist, alpha)
	if status != ESStatusOK {
		t.Fatalf("Status = %q", status)
	}
	closeTo(t, es, want, 1e-8)
}

func TestExpectedShortfallMonotonicInAlpha(t *testing.T) {
	dist := Normal{Mu: 0, Sigma: 1}
	prev := math.Inf(-1)
	for _, alpha := range []float64{0.5, 0.9, 0.95, 0.99, 0.999} {
		es := mustES(t, dist, alpha)
		if es <= prev {
			t.Fatalf("ES nicht monoton steigend: alpha=%v es=%v prev=%v", alpha, es, prev)
		}
		prev = es
	}
}

func TestExpectedShortfallAtLeastVaR(t *testing.T) {
	// Für stetige Verteilungen gilt ES_α ≥ VaR_α (Jensen).
	for _, dist := range []ContinuousDistribution{
		Normal{Mu: 0, Sigma: 1},
		Weibull{Shape: 1.5, Scale: 2},
		LogNormal{Mu: 0, Sigma: 0.5},
		Pareto{Shape: 3, Scale: 1},
	} {
		alpha := 0.95
		es := mustES(t, dist, alpha)
		varVaR := dist.Quantile(alpha)
		if es < varVaR-1e-9 {
			t.Fatalf("%T: ES %v < VaR %v", dist, es, varVaR)
		}
	}
}

func TestComputeRiskTailProperties(t *testing.T) {
	cases := []struct {
		name string
		dist ContinuousDistribution
	}{
		{"normal", Normal{Mu: -2, Sigma: 3}},
		{"exponential", Exponential{Lambda: 2}},
		{"pareto", Pareto{Shape: 2.5, Scale: 1}},
		{"beta", Beta{Alpha: 2, Beta: 3, Min: -2, Max: 4}},
		{"bounded GEV", GEV{Mu: 0, Sigma: 1, Xi: -0.5}},
		{"zero inflated", ZeroInflated{Base: Exponential{Lambda: 1}, PZero: 0.3}},
	}
	levels := []float64{0.001, 0.2, 0.3, 0.7, 0.95, 0.999}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := mustRisk(t, tc.dist, RiskConfig{ConfidenceLevels: levels})
			if len(res.TailRisk) != len(levels) {
				t.Fatalf("len(TailRisk) = %d, want %d", len(res.TailRisk), len(levels))
			}
			prevVaR, prevES := math.Inf(-1), math.Inf(-1)
			for i, point := range res.TailRisk {
				if point.Confidence != levels[i] || point.VaR == nil ||
					point.ESStatus != ESStatusOK || point.ExpectedShortfall == nil {
					t.Fatalf("unerwartetes Ergebnis für alpha=%g: %+v", levels[i], point)
				}
				varVaR, es := *point.VaR, *point.ExpectedShortfall
				if !IsFinite(varVaR) || !IsFinite(es) {
					t.Fatalf("alpha=%g: nicht endliche Werte: VaR=%g ES=%g", point.Confidence, varVaR, es)
				}
				tol := 1e-8 * math.Max(1, math.Max(math.Abs(varVaR), math.Abs(es)))
				if varVaR < prevVaR-tol || es < prevES-tol {
					t.Errorf("alpha=%g: nicht monoton: VaR=%g (vorher %g), ES=%g (vorher %g)",
						point.Confidence, varVaR, prevVaR, es, prevES)
				}
				if es < varVaR-tol {
					t.Errorf("alpha=%g: ES=%g < VaR=%g", point.Confidence, es, varVaR)
				}
				prevVaR, prevES = varVaR, es
			}
		})
	}
}

func TestComputeRiskAffineEquivariance(t *testing.T) {
	cases := []struct {
		name         string
		base, moved  ContinuousDistribution
		scale, shift float64
	}{
		{"normal shift", Normal{Mu: 0, Sigma: 1}, Normal{Mu: -3, Sigma: 1}, 1, -3},
		{"normal scale", Normal{Mu: 0, Sigma: 1}, Normal{Mu: 0, Sigma: 2.5}, 2.5, 0},
		{"normal affine", Normal{Mu: 0, Sigma: 1}, Normal{Mu: 4, Sigma: 2.5}, 2.5, 4},
		{"beta affine", Beta{Alpha: 2, Beta: 3, Min: 0, Max: 1}, Beta{Alpha: 2, Beta: 3, Min: -3, Max: 2}, 5, -3},
		{"pareto scale", Pareto{Shape: 2.5, Scale: 1}, Pareto{Shape: 2.5, Scale: 3}, 3, 0},
		{"student-t affine", StudentT{Mu: 0, Scale: 1, Nu: 1.5}, StudentT{Mu: -3, Scale: 2, Nu: 1.5}, 2, -3},
		{"bounded GEV affine", GEV{Mu: 0, Sigma: 1, Xi: -0.5}, GEV{Mu: -3, Sigma: 2, Xi: -0.5}, 2, -3},
		{"zero inflated scale", ZeroInflated{Base: Exponential{Lambda: 1}, PZero: 0.3}, ZeroInflated{Base: Exponential{Lambda: 0.5}, PZero: 0.3}, 2, 0},
	}
	levels := []float64{0.01, 0.5, 0.95, 0.999}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			base := mustRisk(t, tc.base, RiskConfig{ConfidenceLevels: levels})
			moved := mustRisk(t, tc.moved, RiskConfig{ConfidenceLevels: levels})
			if len(base.TailRisk) != len(levels) || len(moved.TailRisk) != len(levels) {
				t.Fatal("unerwartete Anzahl von TailRisk-Ergebnissen")
			}
			for i, alpha := range levels {
				b, m := base.TailRisk[i], moved.TailRisk[i]
				if b.VaR == nil || m.VaR == nil || b.ExpectedShortfall == nil || m.ExpectedShortfall == nil ||
					b.ESStatus != ESStatusOK || m.ESStatus != ESStatusOK {
					t.Fatalf("alpha=%g: base=%+v moved=%+v", alpha, b, m)
				}
				t.Run(fmt.Sprintf("alpha=%g", alpha), func(t *testing.T) {
					closeTo(t, *m.VaR, tc.scale*(*b.VaR)+tc.shift, 1e-8)
					closeTo(t, *m.ExpectedShortfall, tc.scale*(*b.ExpectedShortfall)+tc.shift, 1e-6)
				})
			}
		})
	}
}

func TestComputeRiskBoundedSupport(t *testing.T) {
	dist := Beta{Alpha: 1, Beta: 1, Min: 2, Max: 6}
	levels := []float64{0.000001, 0.5, 0.999999}
	thresholds := []float64{1.99, 2, 2.01, 5.99, 6, 6.01}
	res := mustRisk(t, dist, RiskConfig{ConfidenceLevels: levels, Thresholds: thresholds})
	if len(res.TailRisk) != len(levels) || len(res.Exceedances) != len(thresholds) {
		t.Fatal("unerwartete Anzahl von Risikoergebnissen")
	}
	for i, point := range res.TailRisk {
		if point.VaR == nil || point.ESStatus != ESStatusOK || point.ExpectedShortfall == nil {
			t.Fatalf("alpha=%g: %+v", levels[i], point)
		}
		varVaR, es := *point.VaR, *point.ExpectedShortfall
		if varVaR < dist.Min || varVaR > dist.Max || es < dist.Min || es > dist.Max+1e-8 {
			t.Errorf("alpha=%g: außerhalb des Trägers: VaR=%g ES=%g", levels[i], varVaR, es)
		}
		closeTo(t, varVaR, 2+4*levels[i], 1e-8)
		closeTo(t, es, (varVaR+dist.Max)/2, 1e-6)
	}
	want := []float64{1, 1, 0.9975, 0.0025, 0, 0}
	for i, point := range res.Exceedances {
		if point.Threshold != thresholds[i] || point.Probability == nil {
			t.Fatalf("Schwelle %g: %+v", thresholds[i], point)
		}
		closeTo(t, *point.Probability, want[i], 1e-12)
	}

	gev := GEV{Mu: 0, Sigma: 1, Xi: -0.5}
	res = mustRisk(t, gev, RiskConfig{Thresholds: []float64{1.99, 2, 2.01}})
	want = []float64{-math.Expm1(-math.Pow(1-1.99/2, 2)), 0, 0}
	if len(res.Exceedances) != len(want) {
		t.Fatal("unerwartete Anzahl von GEV-Überschreitungen")
	}
	for i, point := range res.Exceedances {
		if point.Probability == nil {
			t.Fatalf("GEV-Schwelle %g: Probability = nil", point.Threshold)
		}
		closeTo(t, *point.Probability, want[i], 1e-12)
	}
}

func TestComputeRiskZeroInflatedBoundary(t *testing.T) {
	const pZero = 0.3
	dist := ZeroInflated{Base: Exponential{Lambda: 1}, PZero: pZero}
	levels := []float64{0.299999, pZero, 0.300001}
	res := mustRisk(t, dist, RiskConfig{
		ConfidenceLevels: levels,
		Thresholds:       []float64{-0.000001, 0, 0.000001},
	})
	if len(res.TailRisk) != len(levels) || len(res.Exceedances) != 3 {
		t.Fatal("unerwartete Anzahl von Risikoergebnissen")
	}
	for i, point := range res.TailRisk {
		alpha := levels[i]
		if point.VaR == nil || point.ESStatus != ESStatusOK || point.ExpectedShortfall == nil {
			t.Fatalf("alpha=%g: %+v", alpha, point)
		}
		wantVaR, wantES := 0.0, (1-pZero)/(1-alpha)
		if alpha > pZero {
			wantVaR = -math.Log((1 - alpha) / (1 - pZero))
			wantES = wantVaR + 1
		}
		closeTo(t, *point.VaR, wantVaR, 1e-10)
		closeTo(t, *point.ExpectedShortfall, wantES, 1e-8)
	}
	want := []float64{1, 1 - pZero, (1 - pZero) * math.Exp(-0.000001)}
	for i, point := range res.Exceedances {
		if point.Probability == nil {
			t.Fatalf("Schwelle %g: Probability = nil", point.Threshold)
		}
		closeTo(t, *point.Probability, want[i], 1e-12)
	}
}

func TestComputeRiskNonfiniteESStatuses(t *testing.T) {
	cases := []struct {
		name    string
		dist    ContinuousDistribution
		status  string
		wantVaR bool
	}{
		{"infinite", Pareto{Shape: 1, Scale: 1}, ESStatusInfinite, true},
		{"unavailable", Normal{Mu: 0, Sigma: -1}, ESStatusUnavailable, false},
	}
	levels := []float64{0.001, 0.95, 0.999}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := mustRisk(t, tc.dist, RiskConfig{ConfidenceLevels: levels})
			if len(res.TailRisk) != len(levels) {
				t.Fatalf("len(TailRisk) = %d, want %d", len(res.TailRisk), len(levels))
			}
			for _, point := range res.TailRisk {
				if point.ESStatus != tc.status || point.ExpectedShortfall != nil || (point.VaR != nil) != tc.wantVaR {
					t.Errorf("alpha=%g: %+v", point.Confidence, point)
				}
			}
		})
	}
}

func TestComputeRiskConfidenceNormalization(t *testing.T) {
	res := mustRisk(t, Exponential{Lambda: 1}, RiskConfig{ConfidenceLevels: []float64{0.99, 0.5, 0.95, 0.5}})
	want := []float64{0.5, 0.95, 0.99}
	if len(res.TailRisk) != len(want) {
		t.Fatalf("len(TailRisk) = %d, want %d", len(res.TailRisk), len(want))
	}
	for i, point := range res.TailRisk {
		if point.Confidence != want[i] {
			t.Errorf("TailRisk[%d].Confidence = %g, want %g", i, point.Confidence, want[i])
		}
	}
	for _, alpha := range []float64{0, 1, math.NaN(), math.Inf(-1), math.Inf(1)} {
		if _, err := ComputeRisk(Exponential{Lambda: 1}, RiskConfig{ConfidenceLevels: []float64{alpha}}); err == nil {
			t.Errorf("alpha=%g: Fehler erwartet", alpha)
		}
	}
}

func TestComputeRiskQuantiles(t *testing.T) {
	dist := Normal{Mu: 0, Sigma: 1}
	res := mustRisk(t, dist, RiskConfig{QuantileLevels: []float64{0.5, 0.975, 0.5}})
	if len(res.Quantiles) != 2 { // Duplikat entfernt
		t.Fatalf("len(Quantiles) = %d, want 2", len(res.Quantiles))
	}
	if res.Quantiles[0].P != 0.5 || res.Quantiles[1].P != 0.975 {
		t.Fatalf("Quantiles nicht sortiert: %+v", res.Quantiles)
	}
	closeTo(t, *res.Quantiles[0].Value, 0, 1e-12)
	closeTo(t, *res.Quantiles[1].Value, 1.959964, 1e-5)
}

func TestComputeRiskTailRisk(t *testing.T) {
	dist := Exponential{Lambda: 1}
	res := mustRisk(t, dist, RiskConfig{ConfidenceLevels: []float64{0.95}})
	if len(res.TailRisk) != 1 {
		t.Fatalf("len(TailRisk) = %d", len(res.TailRisk))
	}
	tr := res.TailRisk[0]
	closeTo(t, tr.Confidence, 0.95, 0)
	closeTo(t, *tr.VaR, -math.Log1p(-0.95), 1e-12)
	closeTo(t, *tr.ExpectedShortfall, -math.Log1p(-0.95)+1, 1e-8)
	if tr.ESStatus != ESStatusOK {
		t.Fatalf("ESStatus = %q", tr.ESStatus)
	}
}

func TestComputeRiskInfiniteESInResult(t *testing.T) {
	res := mustRisk(t, Cauchy{Mu: 0, Scale: 1}, RiskConfig{ConfidenceLevels: []float64{0.95}})
	tr := res.TailRisk[0]
	if tr.ESStatus != ESStatusInfinite {
		t.Fatalf("ESStatus = %q", tr.ESStatus)
	}
	if tr.ExpectedShortfall != nil {
		t.Fatalf("ExpectedShortfall = %v, want nil", *tr.ExpectedShortfall)
	}
	if tr.VaR == nil {
		t.Fatal("VaR = nil, Cauchy-Quantil sollte endlich sein")
	}
}

func TestComputeRiskExceedances(t *testing.T) {
	// ZI(Exponential(1), pz=0.3): P(X > 0) = 1 − pz = 0.7; CDF(5) = 0.3 + 0.7·(1−e⁻⁵)
	pz := 0.3
	dist := ZeroInflated{Base: Exponential{Lambda: 1}, PZero: pz}
	res := mustRisk(t, dist, RiskConfig{Thresholds: []float64{0, 5}})
	if len(res.Exceedances) != 2 {
		t.Fatalf("len(Exceedances) = %d", len(res.Exceedances))
	}
	closeTo(t, *res.Exceedances[0].Probability, 1-pz, 1e-12)
	want := 1 - (pz + (1-pz)*(1-math.Exp(-5)))
	closeTo(t, *res.Exceedances[1].Probability, want, 1e-12)
}

func TestComputeRiskExceedanceClamped(t *testing.T) {
	// Numerische CDF-Ränder dürfen die Wahrscheinlichkeit nicht außerhalb [0,1] liefern.
	dist := Exponential{Lambda: 1}
	res := mustRisk(t, dist, RiskConfig{Thresholds: []float64{-10, 100}})
	if p := *res.Exceedances[0].Probability; p != 1 {
		t.Fatalf("P(X > -10) = %v, want 1", p)
	}
	if p, want := *res.Exceedances[1].Probability, math.Exp(-100); math.Abs(p-want) > 1e-12*want {
		t.Fatalf("P(X > 100) = %v, want %v", p, want)
	}
}

func TestComputeRiskConfigValidation(t *testing.T) {
	dist := Normal{Mu: 0, Sigma: 1}
	bad := []RiskConfig{
		{QuantileLevels: []float64{0}},
		{QuantileLevels: []float64{1}},
		{QuantileLevels: []float64{math.NaN()}},
		{ConfidenceLevels: []float64{-0.5}},
		{Thresholds: []float64{math.Inf(1)}},
		{Thresholds: []float64{math.NaN()}},
	}
	for i, cfg := range bad {
		if _, err := ComputeRisk(dist, cfg); err == nil {
			t.Fatalf("case %d: ComputeRisk ohne Fehler, cfg=%+v", i, cfg)
		}
	}
	if _, err := ComputeRisk(nil, RiskConfig{}); err == nil {
		t.Fatal("ComputeRisk(nil) ohne Fehler")
	}
}

func TestComputeRiskEmptyConfig(t *testing.T) {
	res, err := ComputeRisk(Normal{Mu: 0, Sigma: 1}, RiskConfig{})
	if err != nil {
		t.Fatalf("ComputeRisk: %v", err)
	}
	if len(res.Quantiles)+len(res.TailRisk)+len(res.Exceedances) != 0 {
		t.Fatalf("erwartet leeres Ergebnis, got %+v", res)
	}
}

func TestRiskResultJSON(t *testing.T) {
	res := mustRisk(t, Cauchy{Mu: 0, Scale: 1}, RiskConfig{
		QuantileLevels:   []float64{0.5},
		ConfidenceLevels: []float64{0.95},
		Thresholds:       []float64{0},
	})
	data, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	tr := decoded["var_es"].([]any)[0].(map[string]any)
	if tr["es_status"] != ESStatusInfinite {
		t.Fatalf("es_status = %v", tr["es_status"])
	}
	if tr["expected_shortfall"] != nil {
		t.Fatalf("expected_shortfall = %v, want null", tr["expected_shortfall"])
	}
	if tr["var"] == nil {
		t.Fatal("var = null, Cauchy-Quantil sollte endlich sein")
	}
}
