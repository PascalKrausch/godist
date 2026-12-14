package distribution

import (
	"errors"
	"math"
	"strings"
	"testing"
)

func TestZeroInflatedFitSeparatesZerosFromBase(t *testing.T) {
	data := []float64{0, 0, 0, 0, 1, 2, 3, 4, 5, 6}
	dist, err := ZeroInflatedFitter{Base: ExponentialFitter{}}.Fit(data)
	if err != nil {
		t.Fatalf("Fit() error = %v", err)
	}
	zi, ok := dist.(ZeroInflated)
	if !ok {
		t.Fatalf("Fit() returned %T, want ZeroInflated", dist)
	}
	if math.Abs(zi.PZero-0.4) > 1e-12 {
		t.Errorf("PZero = %v, want 0.4", zi.PZero)
	}
	baseWant, err := ExponentialFitter{}.Fit([]float64{1, 2, 3, 4, 5, 6})
	if err != nil {
		t.Fatalf("base Fit() error = %v", err)
	}
	if math.Abs(zi.Base.Params()[0]-baseWant.Params()[0]) > 1e-12 {
		t.Errorf("base rate = %v, want %v (fit on positive values only)", zi.Base.Params()[0], baseWant.Params()[0])
	}
}

func TestZeroInflatedMassAndCDFConsistency(t *testing.T) {
	z := ZeroInflated{Base: Gamma{Alpha: 2, Beta: 1.5}, PZero: 0.3}

	if got := math.Exp(z.LogPDF(0)); math.Abs(got-0.3) > 1e-12 {
		t.Errorf("point mass at 0 = %v, want 0.3", got)
	}
	if got := z.CDF(0); math.Abs(got-0.3) > 1e-12 {
		t.Errorf("CDF(0) = %v, want 0.3", got)
	}
	x := 2.0
	wantLogPDF := math.Log(0.7) + z.Base.LogPDF(x)
	if got := z.LogPDF(x); math.Abs(got-wantLogPDF) > 1e-12 {
		t.Errorf("LogPDF(%v) = %v, want %v", x, got, wantLogPDF)
	}
	if got := z.CDF(1e6); math.Abs(got-1) > 1e-9 {
		t.Errorf("CDF(large) = %v, want 1", got)
	}
	if !math.IsInf(z.LogPDF(-1), -1) || z.CDF(-1) != 0 {
		t.Errorf("negative values must lie outside the support")
	}
}

func TestZeroInflatedQuantileInvertsCDF(t *testing.T) {
	z := ZeroInflated{Base: Exponential{Lambda: 0.5}, PZero: 0.4}

	if got := z.Quantile(0.3); got != 0 {
		t.Errorf("Quantile(0.3) = %v, want 0 (inside point mass)", got)
	}
	for _, x := range []float64{0.5, 1, 4} {
		p := z.CDF(x)
		if got := z.Quantile(p); math.Abs(got-x) > 1e-9 {
			t.Errorf("Quantile(CDF(%v)) = %v, want %v", x, got, x)
		}
	}
}

func TestZeroInflatedFitErrors(t *testing.T) {
	tests := []struct {
		name string
		data []float64
		want error
	}{
		{"empty", []float64{}, ErrEmptyData},
		{"no zeros", []float64{1, 2, 3}, nil},
		{"only zeros", []float64{0, 0, 0}, nil},
		{"negative", []float64{0, -1, 2}, ErrNegativeValues},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := ZeroInflatedFitter{Base: GammaFitter{}}.Fit(tt.data)
			if err == nil {
				t.Fatalf("Fit() error = nil, want error")
			}
			if tt.want != nil && !errors.Is(err, tt.want) {
				t.Fatalf("Fit() error = %v, want %v", err, tt.want)
			}
		})
	}
}

func TestZeroInflatedEvaluateFitCountsPZeroParameter(t *testing.T) {
	data := []float64{0, 0, 1, 2, 3, 4, 5, 6, 7, 8}
	dist, err := ZeroInflatedFitter{Base: GammaFitter{}}.Fit(data)
	if err != nil {
		t.Fatalf("Fit() error = %v", err)
	}
	metrics, err := EvaluateFit(dist, data)
	if err != nil {
		t.Fatalf("EvaluateFit() error = %v", err)
	}
	wantAIC := 2*3 - 2*metrics.LogLikelihood
	if math.Abs(metrics.AIC-wantAIC) > 1e-9 {
		t.Errorf("AIC = %v, want %v (k = 3: alpha, scale, p_zero)", metrics.AIC, wantAIC)
	}
	if math.IsInf(metrics.LogLikelihood, 0) || math.IsNaN(metrics.LogLikelihood) {
		t.Errorf("LogLikelihood = %v, want finite", metrics.LogLikelihood)
	}
}

func TestZeroInflatedKSRespectsPointMassJump(t *testing.T) {
	// Die Modell-CDF springt bei 0 von 0 auf PZero; der KS-Test darf F(0-) nicht mit
	// ECDF-Werten der linken Seite paaren (sonst wird D massiv überschätzt).
	data := []float64{0, 0, 0, 0, 0.5, 1, 2, 3, 4, 5, 6, 2.5, 10}
	dist, err := ZeroInflatedFitter{Base: GammaFitter{}}.Fit(data)
	if err != nil {
		t.Fatalf("Fit() error = %v", err)
	}
	metrics, err := EvaluateFit(dist, data)
	if err != nil {
		t.Fatalf("EvaluateFit() error = %v", err)
	}

	// Referenz: Supremum von |F - G| über alle ECDF-Sprungseiten der Beobachtungen
	// sowie den linksseitigen Grenzwert der Modell-CDF.
	n := float64(len(data))
	ecdf := func(x float64) float64 {
		c := 0
		for _, v := range data {
			if v <= x {
				c++
			}
		}
		return float64(c) / n
	}
	want := 0.0
	check := func(x float64) {
		if d := math.Abs(dist.CDF(x) - ecdf(x)); d > want {
			want = d
		}
	}
	for _, v := range []float64{0, 0.5, 1, 2, 2.5, 3, 4, 5, 6, 10} {
		check(v)
		check(math.Nextafter(v, math.Inf(-1)))
	}

	// PZero = 4/13; ein falscher Vergleich F(0) gegen die linke ECDF-Seite würde D = 4/13 liefern.
	if metrics.KSStatistic >= 0.3 {
		t.Errorf("KSStatistic = %v; F(0) wurde gegen die linke ECDF-Seite verglichen (PZero = %v)", metrics.KSStatistic, 4.0/13.0)
	}
	if math.Abs(metrics.KSStatistic-want) > 1e-9 {
		t.Errorf("KSStatistic = %v, want %v", metrics.KSStatistic, want)
	}
}

func TestZeroInflatedRMSEUsesJumpMidpointForTies(t *testing.T) {
	// Modell: PZero = 0.5, Basis Exp(1). Die Daten sind die exakten Quantile dieses Modells,
	// daher muss der RMSE (Sprungmitte pro Nullen-Gruppe, Hazen-Mitte für Positive) ~0 sein.
	const half = 500
	data := make([]float64, 0, 2*half)
	for i := 0; i < half; i++ {
		data = append(data, 0)
	}
	for k := 0; k < half; k++ {
		p := (float64(k) + 0.5) / half
		data = append(data, -math.Log(1-p))
	}
	dist := ZeroInflated{Base: Exponential{Lambda: 1}, PZero: 0.5}
	metrics, err := EvaluateFit(dist, data)
	if err != nil {
		t.Fatalf("EvaluateFit() error = %v", err)
	}
	if metrics.RMSE > 1e-9 {
		t.Errorf("RMSE = %v, want ~0 (Tie-Gruppe darf nicht über das Sprungintervall verschmiert werden)", metrics.RMSE)
	}
}

func TestSelectAllModelsZeroInflatedPolicyOnlyRanksZIModels(t *testing.T) {
	data := []float64{0, 0, 0, 1, 2, 3, 4, 5, 6, 7}

	results, _, err := SelectAllModelsWithPolicy(data, PolicyZeroInflated)
	if err != nil {
		t.Fatalf("SelectAllModelsWithPolicy() error = %v", err)
	}
	if len(results) == 0 {
		t.Fatal("no ZI candidate fitted")
	}
	for _, r := range results {
		if !strings.HasPrefix(r.Name, "ZI-") {
			t.Errorf("candidate %q is not a ZI model", r.Name)
		}
	}

	fastFail, _, err := SelectAllModelsWithPolicy(data, PolicyFastFail)
	if err != nil {
		t.Fatalf("SelectAllModelsWithPolicy(FastFail) error = %v", err)
	}
	for _, r := range fastFail {
		if strings.HasPrefix(r.Name, "ZI-") {
			t.Errorf("fast-fail policy produced ZI candidate %q", r.Name)
		}
	}
}

func TestZeroInflatedParamsNamesAndPDF(t *testing.T) {
	z := ZeroInflated{Base: Gamma{Alpha: 2, Beta: 1.5}, PZero: 0.3}

	params := z.Params()
	names := z.ParamNames()
	if len(params) != len(names) {
		t.Fatalf("len(Params) = %d, len(ParamNames) = %d", len(params), len(names))
	}
	if names[len(names)-1] != "p_zero" {
		t.Errorf("last ParamName = %q, want p_zero", names[len(names)-1])
	}
	if params[len(params)-1] != 0.3 {
		t.Errorf("last Param = %v, want 0.3", params[len(params)-1])
	}
	if len(params) != 3 {
		t.Errorf("len(Params) = %d, want 3 (alpha, beta, p_zero)", len(params))
	}

	if got, want := z.PDF(1.5), math.Exp(z.LogPDF(1.5)); got != want {
		t.Errorf("PDF(1.5) = %v, want %v", got, want)
	}
}

func TestZeroInflatedInvalidInputs(t *testing.T) {
	valid := ZeroInflated{Base: Exponential{Lambda: 1}, PZero: 0.4}
	for _, p := range []float64{math.NaN(), -0.1, 1.1} {
		if got := valid.Quantile(p); !math.IsNaN(got) {
			t.Errorf("Quantile(%v) = %v, want NaN", p, got)
		}
	}

	invalid := ZeroInflated{PZero: 0.4} // Base == nil
	if got := invalid.Quantile(0.5); !math.IsNaN(got) {
		t.Errorf("Quantile on invalid dist = %v, want NaN", got)
	}
	if got := invalid.CDF(1); got != 0 {
		t.Errorf("CDF on invalid dist = %v, want 0", got)
	}
	if got := invalid.LogPDF(1); !math.IsInf(got, -1) {
		t.Errorf("LogPDF on invalid dist = %v, want -Inf", got)
	}
	if got := invalid.PDF(1); got != 0 {
		t.Errorf("PDF on invalid dist = %v, want 0", got)
	}
}
