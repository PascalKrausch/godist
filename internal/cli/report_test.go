package cli

import (
	"bytes"
	"encoding/json"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/PascalKrausch/godist/internal/stats"
	"github.com/PascalKrausch/godist/pkg/distribution"
)

func ptr(v float64) *float64 { return &v }

func TestGetDistributionNameZeroInflated(t *testing.T) {
	dist := distribution.ZeroInflated{
		Base:  distribution.Gamma{Alpha: 2, Beta: 1},
		PZero: 0.3,
	}
	if got := getDistributionName(dist); got != "ZI-Gamma" {
		t.Fatalf("getDistributionName = %q, want %q", got, "ZI-Gamma")
	}
}

// Anforderung: Ist GEV unter den angepassten Modellen, muss der Bericht auf die
// fachliche Einschränkung der Extremwertverteilung hinweisen.
func TestWriteTextReportWarnsForGEV(t *testing.T) {
	gev := distribution.GEV{Mu: 1, Sigma: 2, Xi: 0.2}
	report := BuildFitReport(
		[]distribution.FitResult{
			{Name: "GEV", Dist: gev, Metrics: distribution.FitMetrics{AIC: 10, BIC: 11}},
			{Name: "Normal", Dist: distribution.Normal{Mu: 0, Sigma: 1}, Metrics: distribution.FitMetrics{AIC: 20, BIC: 21}},
		},
		nil, "test.txt", "", stats.Summary{N: 10}, 0,
	)

	var buf bytes.Buffer
	if err := WriteTextReport(&buf, report); err != nil {
		t.Fatalf("WriteTextReport: %v", err)
	}
	if !strings.Contains(buf.String(), "Extremwertverteilung") {
		t.Error("Textbericht enthält keinen GEV-Hinweis")
	}

	buf.Reset()
	WriteSummary(&buf, gev, distribution.FitMetrics{AIC: 10, BIC: 11}, "", stats.Summary{N: 10}, 0, SummaryOptions{})
	if !strings.Contains(buf.String(), "Extremwertverteilung") {
		t.Error("Zusammenfassung enthält keinen GEV-Hinweis")
	}
}

// Die Fit-Dauer je Modell und die Gesamtzeit müssen in Text- und JSON-Bericht erscheinen.
func TestWriteTextReportShowsRuntime(t *testing.T) {
	report := BuildFitReport(
		[]distribution.FitResult{
			{
				Name:    "Normal",
				Dist:    distribution.Normal{Mu: 0, Sigma: 1},
				Metrics: distribution.FitMetrics{AIC: 10, BIC: 11, Duration: 1500 * time.Microsecond},
			},
		},
		nil, "test.txt", "", stats.Summary{N: 10}, 0,
	)
	report.TotalDurationMs = 3.5

	var buf bytes.Buffer
	if err := WriteTextReport(&buf, report); err != nil {
		t.Fatalf("WriteTextReport: %v", err)
	}
	out := buf.String()
	for _, want := range []string{"Runtime:", "1.5 ms", "3.5 ms total"} {
		if !strings.Contains(out, want) {
			t.Errorf("Textbericht enthält %q nicht:\n%s", want, out)
		}
	}

	buf.Reset()
	if err := WriteJSONReport(&buf, report); err != nil {
		t.Fatalf("WriteJSONReport: %v", err)
	}
	for _, want := range []string{`"duration_ms": 1.5`, `"total_duration_ms": 3.5`} {
		if !strings.Contains(buf.String(), want) {
			t.Errorf("JSON-Bericht enthält %q nicht:\n%s", want, buf.String())
		}
	}
}

// Ohne GEV darf kein Hinweis erscheinen.
func TestWriteTextReportNoGEVNote(t *testing.T) {
	report := BuildFitReport(
		[]distribution.FitResult{
			{Name: "Normal", Dist: distribution.Normal{Mu: 0, Sigma: 1}, Metrics: distribution.FitMetrics{AIC: 10, BIC: 11}},
		},
		nil, "test.txt", "", stats.Summary{N: 10}, 0,
	)

	var buf bytes.Buffer
	if err := WriteTextReport(&buf, report); err != nil {
		t.Fatalf("WriteTextReport: %v", err)
	}
	if strings.Contains(buf.String(), "Extremwertverteilung") {
		t.Error("Textbericht enthält GEV-Hinweis ohne GEV-Modell")
	}
}

func TestWriteTextReportBootstrapSection(t *testing.T) {
	boot := &distribution.BootstrapResult{
		Method:     "nonparametric",
		Requested:  100,
		Replicates: 98,
		Failed:     2,
		Level:      0.95,
		Seed:       42,
		DurationMs: 12.5,
		Params: []distribution.ParameterCI{
			{Name: "mu", Mean: 0.1, Lo: -0.2, Hi: 0.4},
		},
		Metrics: map[string]distribution.MetricCI{
			"aic": {Mean: 10.1, Lo: 9.5, Hi: 10.7},
			"ks":  {Mean: 0.08, Lo: 0.05, Hi: 0.12},
		},
	}
	report := BuildFitReport(
		[]distribution.FitResult{
			{
				Name:      "Normal",
				Dist:      distribution.Normal{Mu: 0, Sigma: 1},
				Metrics:   distribution.FitMetrics{AIC: 10, BIC: 11},
				Bootstrap: boot,
			},
		},
		nil, "test.txt", "", stats.Summary{N: 10}, 0,
	)

	var buf bytes.Buffer
	if err := WriteTextReport(&buf, report); err != nil {
		t.Fatalf("WriteTextReport: %v", err)
	}
	out := buf.String()
	for _, want := range []string{
		"Bootstrap confidence intervals (95%",
		"Normal: 98/100 Replicates erfolgreich",
		"2 fehlgeschlagen",
		"mu:",
		"metrics:",
		"aic [",
		"ks [",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("Textbericht enthält %q nicht:\n%s", want, out)
		}
	}
}

func TestWriteSummaryWithOptionalSections(t *testing.T) {
	boot := &distribution.BootstrapResult{
		Method:     "parametric",
		Requested:  50,
		Replicates: 50,
		Level:      0.9,
		Params:     []distribution.ParameterCI{{Name: "scale", Mean: 1.1, Lo: 0.9, Hi: 1.3}},
	}
	dip := &DipReport{Dip: 0.02, PValue: 0.4, Simulations: 500, Seed: 1}
	silverman := &SilvermanReport{
		Modes: 1, CriticalBandwidth: 0.3, ReferenceBandwidth: 0.4,
		BandwidthRatio: 0.75, PValue: 0.1, Simulations: 200, Seed: 2,
	}

	var buf bytes.Buffer
	WriteSummary(
		&buf,
		distribution.Normal{Mu: 0, Sigma: 1},
		distribution.FitMetrics{AIC: 10, BIC: 11, KSStatistic: 0.05, RMSE: 0.1},
		"col",
		stats.Summary{N: 7},
		2,
		SummaryOptions{Bootstrap: boot, Dip: dip, Silverman: silverman},
	)
	out := buf.String()

	for _, want := range []string{
		"=== GODIST FITTER ERGEBNIS ===",
		"Spalte:",
		"(verworfen: 2)",
		"Beste Kurve:",
		"Bootstrap (parametric, Perzentil, 50/50 Replicates):",
		"scale:",
		"Dip test (Hartigan)",
		"Silverman critical-bandwidth test",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("Zusammenfassung enthält %q nicht:\n%s", want, out)
		}
	}
}

func TestWriteTextReportRiskSection(t *testing.T) {
	risk := &distribution.RiskResult{
		Quantiles: []distribution.QuantilePoint{
			{P: 0.5, Value: ptr(2.0), Empirical: ptr(1.9)},
			{P: 0.99, Value: ptr(4.5), Empirical: ptr(4.4)},
		},
		TailRisk: []distribution.TailRiskPoint{
			{Confidence: 0.95, VaR: ptr(3.5), ExpectedShortfall: ptr(4.2), ESStatus: distribution.ESStatusOK, EmpiricalExceedance: ptr(0.07)},
			{Confidence: 0.99, VaR: ptr(4.5), ExpectedShortfall: nil, ESStatus: distribution.ESStatusInfinite, EmpiricalExceedance: ptr(0.02)},
		},
		Exceedances: []distribution.ExceedancePoint{
			{Threshold: 5, Probability: ptr(0.012), Empirical: ptr(0.02)},
		},
	}
	report := BuildFitReport(
		[]distribution.FitResult{
			{
				Name:    "Weibull",
				Dist:    distribution.Weibull{Shape: 2, Scale: 3},
				Metrics: distribution.FitMetrics{AIC: 10, BIC: 11},
				Risk:    risk,
			},
			{
				Name:    "Gamma",
				Dist:    distribution.Gamma{Alpha: 2, Beta: 1},
				Metrics: distribution.FitMetrics{AIC: 12, BIC: 13},
				Risk:    risk,
			},
		},
		nil, "test.txt", "", stats.Summary{N: 10}, 0,
	)

	var buf bytes.Buffer
	if err := WriteTextReport(&buf, report); err != nil {
		t.Fatalf("WriteTextReport: %v", err)
	}
	out := buf.String()
	for _, want := range []string{
		"Risk measures (upper tail, model-based",
		"95% VaR",
		"99% ES",
		"obs>VaR",
		"∞",
		"Quantiles (best fit)",
		"Empirical",
		"Exceedance probabilities P(X > t) (best fit)",
		"0.012",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("Textbericht enthält %q nicht:\n%s", want, out)
		}
	}
	// Quantile/Exceedance nur für das beste (AIC-kleinste) Modell — eine Tabelle.
	if n := strings.Count(out, "Quantiles (best fit)"); n != 1 {
		t.Errorf("Quantiles-Sektion %d-mal, want 1", n)
	}
}

func TestWriteSummaryWithRisk(t *testing.T) {
	risk := &distribution.RiskResult{
		TailRisk: []distribution.TailRiskPoint{
			{Confidence: 0.95, VaR: ptr(3.5), ExpectedShortfall: ptr(4.2), ESStatus: distribution.ESStatusOK, EmpiricalExceedance: ptr(0.07)},
		},
	}

	var buf bytes.Buffer
	WriteSummary(
		&buf,
		distribution.Normal{Mu: 0, Sigma: 1},
		distribution.FitMetrics{AIC: 10, BIC: 11, KSStatistic: 0.05, RMSE: 0.1},
		"col",
		stats.Summary{N: 7},
		0,
		SummaryOptions{Risk: risk},
	)
	out := buf.String()
	for _, want := range []string{"Risikokennzahlen (obere Tail", "95%: VaR =", "ES =", "obs>VaR = 0.07"} {
		if !strings.Contains(out, want) {
			t.Errorf("Zusammenfassung enthält %q nicht:\n%s", want, out)
		}
	}
}

// Akaike-Gewichte müssen im Text- und JSON-Bericht erscheinen und sich zu 1 summieren.
func TestWriteReportsShowAkaikeWeights(t *testing.T) {
	report := BuildFitReport(
		[]distribution.FitResult{
			{Name: "A", Dist: distribution.Normal{Mu: 0, Sigma: 1}, Metrics: distribution.FitMetrics{AIC: 10, BIC: 11}},
			{Name: "B", Dist: distribution.Normal{Mu: 0, Sigma: 2}, Metrics: distribution.FitMetrics{AIC: 12, BIC: 13}},
			{Name: "C", Dist: distribution.Normal{Mu: 0, Sigma: 3}, Metrics: distribution.FitMetrics{AIC: 14, BIC: 15}},
		},
		nil, "test.txt", "", stats.Summary{N: 10}, 0,
	)

	var buf bytes.Buffer
	if err := WriteTextReport(&buf, report); err != nil {
		t.Fatalf("WriteTextReport: %v", err)
	}
	if !strings.Contains(buf.String(), "Weight") {
		t.Errorf("Textbericht enthält keine Weight-Spalte:\n%s", buf.String())
	}

	buf.Reset()
	if err := WriteJSONReport(&buf, report); err != nil {
		t.Fatalf("WriteJSONReport: %v", err)
	}
	out := buf.String()
	if !strings.Contains(out, `"akaike_weight"`) {
		t.Errorf("JSON-Bericht enthält kein akaike_weight:\n%s", out)
	}

	// ΔAIC = 0, 2, 4 → Rohgewichte 1, e^-1, e^-2; normalisiert ≈ 0.665, 0.245, 0.090.
	var parsed FitReport
	if err := json.Unmarshal(buf.Bytes(), &parsed); err != nil {
		t.Fatalf("JSON unmarshal: %v", err)
	}
	sum := 0.0
	for _, m := range parsed.Models {
		sum += m.AkaikeWeight
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Errorf("Akaike-Gewichte summieren sich zu %v, want 1", sum)
	}
	if parsed.Models[0].AkaikeWeight < parsed.Models[1].AkaikeWeight ||
		parsed.Models[1].AkaikeWeight < parsed.Models[2].AkaikeWeight {
		t.Errorf("Gewichte müssen mit steigendem AIC fallen: %v", parsed.Models)
	}
}

func TestAkaikeWeights(t *testing.T) {
	weights := akaikeWeights([]float64{10, 12, 14})
	if len(weights) != 3 {
		t.Fatalf("len(weights) = %d, want 3", len(weights))
	}
	sum := 0.0
	for _, w := range weights {
		sum += w
	}
	if math.Abs(sum-1) > 1e-12 {
		t.Errorf("sum(weights) = %v, want 1", sum)
	}
	// Einzelnes Modell hat triviales Gewicht 1.
	if w := akaikeWeights([]float64{5}); w[0] != 1 {
		t.Errorf("akaikeWeights([5])[0] = %v, want 1", w[0])
	}
	if w := akaikeWeights(nil); len(w) != 0 {
		t.Errorf("akaikeWeights(nil) = %v, want empty", w)
	}
}

func TestGetDistributionNameAllTypes(t *testing.T) {
	tests := []struct {
		dist distribution.ContinuousDistribution
		want string
	}{
		{distribution.Normal{}, "Normal"},
		{distribution.LogNormal{}, "LogNormal"},
		{distribution.Gamma{}, "Gamma"},
		{distribution.Weibull{}, "Weibull"},
		{distribution.SkewNormal{}, "SkewNormal"},
		{distribution.Beta{}, "Beta"},
		{distribution.Exponential{}, "Exponential"},
		{distribution.Gumbel{}, "Gumbel"},
		{distribution.GEV{}, "GEV"},
		{distribution.Laplace{}, "Laplace"},
		{distribution.Logistic{}, "Logistic"},
		{distribution.LogLogistic{}, "LogLogistic"},
		{distribution.BurrXII{}, "BurrXII"},
		{distribution.Rayleigh{}, "Rayleigh"},
		{distribution.Pareto{}, "Pareto"},
		{distribution.ChiSquare{}, "ChiSquare"},
		{distribution.Cauchy{}, "Cauchy"},
		{distribution.StudentT{}, "StudentT"},
		{distribution.InverseGaussian{}, "InverseGaussian"},
		{distribution.GeneralizedGamma{}, "GeneralizedGamma"},
		{distribution.ZeroInflated{Base: distribution.Gamma{}}, "ZI-Gamma"},
		{distribution.ZeroInflated{}, "ZI-Unknown"},
		{nil, "Unknown"},
	}
	for _, tt := range tests {
		if got := getDistributionName(tt.dist); got != tt.want {
			t.Errorf("getDistributionName(%T) = %q, want %q", tt.dist, got, tt.want)
		}
	}
}

func TestFormatRuntime(t *testing.T) {
	tests := []struct {
		ms   float64
		want string
	}{
		{0, "0.0 ms"},
		{999.9, "999.9 ms"},
		{1500, "1.50 s"},
		{2500, "2.50 s"},
	}
	for _, tt := range tests {
		if got := formatRuntime(tt.ms); got != tt.want {
			t.Errorf("formatRuntime(%v) = %q, want %q", tt.ms, got, tt.want)
		}
	}
}

func TestDiscardedSuffix(t *testing.T) {
	if got := discardedSuffix(0); got != "" {
		t.Errorf("discardedSuffix(0) = %q, want empty", got)
	}
	if got := discardedSuffix(3); got != " (verworfen: 3)" {
		t.Errorf("discardedSuffix(3) = %q, want %q", got, " (verworfen: 3)")
	}
}

func TestFormatParams(t *testing.T) {
	if got := formatParams(nil); got != "-" {
		t.Errorf("formatParams(nil) = %q, want -", got)
	}
	got := formatParams(map[string]float64{"b": 2, "a": 1})
	if got != "a=1, b=2" {
		t.Errorf("formatParams = %q, want sorted %q", got, "a=1, b=2")
	}
}

func TestPercentLabel(t *testing.T) {
	if got := percentLabel(0.95); got != "95%" {
		t.Errorf("percentLabel(0.95) = %q, want 95%%", got)
	}
	if got := percentLabel(0.9); got != "90%" {
		t.Errorf("percentLabel(0.9) = %q, want 90%%", got)
	}
}
