package distribution

import (
	"encoding/json"
	"math"
	"testing"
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

// TestExpectedShortfallNumericallyHard dokumentiert, dass mathematisch endliche,
// aber extrem schwere Tails (hier GeneralizedGamma mit Power < 0 und Tail-Index
// nahe 1) als „unavailable" gemeldet werden, statt einen ungenauen Wert zu liefern.
func TestExpectedShortfallNumericallyHard(t *testing.T) {
	dist := GeneralizedGamma{Shape: 4, Scale: 1, Power: -0.4}
	es, status := expectedShortfall(dist, 0.95)
	if status == ESStatusOK && (!IsFinite(es) || es < dist.Quantile(0.95)) {
		t.Fatalf("ungültiges Ergebnis: es=%v status=%q", es, status)
	}
	if status != ESStatusOK && status != ESStatusUnavailable {
		t.Fatalf("unerwarteter Status %q", status)
	}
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
	if p := *res.Exceedances[1].Probability; p != 0 {
		t.Fatalf("P(X > 100) = %v, want 0", p)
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
