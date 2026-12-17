package distribution

import (
	"math"
	"testing"
)

func fitWeibullForBootstrap(t *testing.T, data []float64) (ContinuousDistribution, FitMetrics) {
	t.Helper()
	dist, err := WeibullFitter{}.Fit(data)
	if err != nil {
		t.Fatalf("Fit: %v", err)
	}
	metrics, err := EvaluateFit(dist, data)
	if err != nil {
		t.Fatalf("EvaluateFit: %v", err)
	}
	return dist, metrics
}

func bootstrapConfigForTest(b int, method BootstrapMethod) BootstrapConfig {
	return BootstrapConfig{B: b, Method: method, Level: 0.95, Seed: 12345}
}

// Nicht-parametrisches Bootstrap auf Weibull-Daten: Die Intervalle der Parameter
// sollten die MLE-Schätzung einschließen und eine endliche Breite haben.
func TestBootstrapFitNonParametricWeibull(t *testing.T) {
	data := sampleWeibull(newTestRNG(), 2.0, 3.0, 500)
	dist, _ := fitWeibullForBootstrap(t, data)

	res, err := BootstrapFit(WeibullFitter{}, dist, data, bootstrapConfigForTest(200, BootNonParametric))
	if err != nil {
		t.Fatalf("BootstrapFit: %v", err)
	}
	if res.Replicates != 200 || res.Failed != 0 {
		t.Fatalf("Replicates = %d, Failed = %d; want 200/0", res.Replicates, res.Failed)
	}
	if res.Method != "nonparametric" || res.Level != 0.95 || res.Seed != 12345 {
		t.Errorf(" unerwartete Metadaten: %+v", res)
	}
	if len(res.Params) != 2 {
		t.Fatalf("Params = %d, want 2", len(res.Params))
	}
	for _, p := range res.Params {
		if !(p.Lo <= p.Mean && p.Mean <= p.Hi) || p.Lo >= p.Hi {
			t.Errorf("Param %s: ungültiges Intervall mean=%g [%g, %g]", p.Name, p.Mean, p.Lo, p.Hi)
		}
	}
	for _, key := range []string{"aic", "aicc", "bic", "ks", "ad", "cvm", "rmse"} {
		ci, ok := res.Metrics[key]
		if !ok {
			t.Errorf("Metrics fehlt %q", key)
			continue
		}
		if ci.PValue != nil {
			t.Errorf("Metrics[%q].PValue = %v, will nil beim nichtparametrischen Bootstrap", key, *ci.PValue)
		}
	}
}

// Parametrisches Bootstrap: Stichproben aus der gefitteten Verteilung, gleiche Prüfung.
func TestBootstrapFitParametricWeibull(t *testing.T) {
	data := sampleWeibull(newTestRNG(), 2.0, 3.0, 500)
	dist, _ := fitWeibullForBootstrap(t, data)

	res, err := BootstrapFit(WeibullFitter{}, dist, data, bootstrapConfigForTest(200, BootParametric))
	if err != nil {
		t.Fatalf("BootstrapFit: %v", err)
	}
	if res.Method != "parametric" {
		t.Errorf("Method = %q, want parametric", res.Method)
	}
	if res.Replicates < 190 {
		t.Fatalf("Replicates = %d, zu viele Fehlschläge", res.Replicates)
	}
	for _, p := range res.Params {
		if math.IsNaN(p.Mean) || math.IsNaN(p.Lo) || math.IsNaN(p.Hi) {
			t.Errorf("Param %s: NaN im Intervall", p.Name)
		}
	}
	for _, key := range []string{"ks", "ad", "cvm"} {
		ci, ok := res.Metrics[key]
		if !ok || ci.PValue == nil {
			t.Fatalf("parametrischer Bootstrap: %s-p-Wert fehlt", key)
		}
		if *ci.PValue <= 0 || *ci.PValue > 1 {
			t.Errorf("%s-p-Wert = %v, want in (0, 1]", key, *ci.PValue)
		}
	}
}

// Ein schlecht passendes Modell muss einen kleinen KS-p-Wert liefern:
// Schiefe Weibull-Daten, fälschlich mit der Normalverteilung gefittet.
func TestBootstrapFitParametricKSPValueDetectsBadFit(t *testing.T) {
	data := sampleWeibull(newTestRNG(), 2.0, 3.0, 500)
	dist, err := NormalFitter{}.Fit(data)
	if err != nil {
		t.Fatalf("Fit: %v", err)
	}

	res, err := BootstrapFit(NormalFitter{}, dist, data, bootstrapConfigForTest(200, BootParametric))
	if err != nil {
		t.Fatalf("BootstrapFit: %v", err)
	}
	for _, key := range []string{"ks", "ad", "cvm"} {
		ci, ok := res.Metrics[key]
		if !ok || ci.PValue == nil {
			t.Fatalf("%s-p-Wert fehlt", key)
		}
		if *ci.PValue > 0.05 {
			t.Errorf("%s-p-Wert = %v für falsch spezifiziertes Modell, want klein", key, *ci.PValue)
		}
	}
}

// Mit BootstrapConfig.Risk werden pro Replicate die Risikokennzahlen des
// refitteten Modells gebootstrapt; die Intervalle müssen endliche Breite haben.
func TestBootstrapFitRiskMetrics(t *testing.T) {
	data := sampleWeibull(newTestRNG(), 2.0, 3.0, 300)
	dist, _ := fitWeibullForBootstrap(t, data)

	cfg := bootstrapConfigForTest(100, BootNonParametric)
	cfg.Risk = &RiskConfig{
		QuantileLevels:   []float64{0.5, 0.95},
		ConfidenceLevels: []float64{0.95},
		Thresholds:       []float64{4},
	}

	res, err := BootstrapFit(WeibullFitter{}, dist, data, cfg)
	if err != nil {
		t.Fatalf("BootstrapFit: %v", err)
	}
	want := []string{"q:0.5", "q:0.95", "var:0.95", "es:0.95", "x:4"}
	for _, key := range want {
		ci, ok := res.RiskMetrics[key]
		if !ok {
			t.Errorf("RiskMetrics fehlt %q (vorhanden: %v)", key, res.RiskMetrics)
			continue
		}
		if math.IsNaN(ci.Mean) || math.IsNaN(ci.Lo) || math.IsNaN(ci.Hi) || !(ci.Lo <= ci.Hi) {
			t.Errorf("RiskMetrics[%q] = %+v, ungültiges Intervall", key, ci)
		}
	}
}

// RiskSkipES lässt die ES-Quadratur weg; VaR bleibt bootstrapped.
func TestBootstrapFitRiskSkipES(t *testing.T) {
	data := sampleWeibull(newTestRNG(), 2.0, 3.0, 200)
	dist, _ := fitWeibullForBootstrap(t, data)

	cfg := bootstrapConfigForTest(50, BootNonParametric)
	cfg.Risk = &RiskConfig{ConfidenceLevels: []float64{0.95}}
	cfg.RiskSkipES = true

	res, err := BootstrapFit(WeibullFitter{}, dist, data, cfg)
	if err != nil {
		t.Fatalf("BootstrapFit: %v", err)
	}
	if _, ok := res.RiskMetrics["es:0.95"]; ok {
		t.Error("es:0.95 vorhanden trotz RiskSkipES")
	}
	if _, ok := res.RiskMetrics["var:0.95"]; !ok {
		t.Error("var:0.95 fehlt")
	}
}

// Ungültige RiskConfig-Werte müssen vor den Replicates als Fehler zurückkommen.
func TestBootstrapFitRiskInvalidConfig(t *testing.T) {
	data := sampleWeibull(newTestRNG(), 2.0, 3.0, 100)
	dist, _ := fitWeibullForBootstrap(t, data)

	cfg := bootstrapConfigForTest(10, BootNonParametric)
	cfg.Risk = &RiskConfig{QuantileLevels: []float64{1.5}}
	if _, err := BootstrapFit(WeibullFitter{}, dist, data, cfg); err == nil {
		t.Fatal("erwarteter Fehler bei ungültigem Quantilniveau")
	}
}

// Fester Seed muss identische Ergebnisse liefern (Reproduzierbarkeit).
func TestBootstrapFitDeterministicWithSeed(t *testing.T) {
	data := sampleNormal(newTestRNG(), 5, 2, 200)
	normal, err := NormalFitter{}.Fit(data)
	if err != nil {
		t.Fatalf("Fit: %v", err)
	}
	cfg := bootstrapConfigForTest(50, BootNonParametric)
	r1, err := BootstrapFit(NormalFitter{}, normal, data, cfg)
	if err != nil {
		t.Fatalf("BootstrapFit 1: %v", err)
	}
	r2, err := BootstrapFit(NormalFitter{}, normal, data, cfg)
	if err != nil {
		t.Fatalf("BootstrapFit 2: %v", err)
	}
	if len(r1.Params) != len(r2.Params) {
		t.Fatal("unterschiedliche Parameterzahl")
	}
	for i := range r1.Params {
		if r1.Params[i] != r2.Params[i] {
			t.Errorf("Param %d unterscheidet sich: %+v vs %+v", i, r1.Params[i], r2.Params[i])
		}
	}
}

// Seed 0 darf nicht reproduzierbar sein müssen, aber muss ein Ergebnis liefern.
func TestBootstrapFitRandomSeed(t *testing.T) {
	data := sampleWeibull(newTestRNG(), 1.5, 2.0, 200)
	dist, _ := fitWeibullForBootstrap(t, data)
	cfg := bootstrapConfigForTest(20, BootNonParametric)
	cfg.Seed = 0
	res, err := BootstrapFit(WeibullFitter{}, dist, data, cfg)
	if err != nil {
		t.Fatalf("BootstrapFit: %v", err)
	}
	if res.Seed == 0 {
		t.Error("Seed wurde nicht intern erzeugt")
	}
}

func TestBootstrapFitRejectsInvalidConfig(t *testing.T) {
	data := sampleWeibull(newTestRNG(), 2, 3, 100)
	dist, _ := fitWeibullForBootstrap(t, data)

	cases := []BootstrapConfig{
		{B: 0, Method: BootNonParametric, Level: 0.95, Seed: 1},
		{B: -5, Method: BootNonParametric, Level: 0.95, Seed: 1},
		{B: 10, Method: BootNonParametric, Level: 0, Seed: 1},
		{B: 10, Method: BootNonParametric, Level: 1, Seed: 1},
		{B: 10, Method: BootstrapMethod(99), Level: 0.95, Seed: 1},
		{B: MaxBootstrapReplicates + 1, Method: BootNonParametric, Level: 0.95, Seed: 1},
	}
	for i, cfg := range cases {
		if _, err := BootstrapFit(WeibullFitter{}, dist, data, cfg); err == nil {
			t.Errorf("Fall %d: erwarteter Fehler", i)
		}
	}
}

// Zu wenig erfolgreiche Replicates müssen einen Fehler ergeben, nicht stille CIs.
func TestBootstrapFitFailsWhenAllReplicatesFail(t *testing.T) {
	// Pareto-Fit auf Daten mit Negativwerten schlägt in jeder Replicate fehl.
	data := []float64{-1, -2, -3, -4, -5}
	dist := Pareto{Shape: 2, Scale: 1}
	_, err := BootstrapFit(ParetoFitter{}, dist, data, bootstrapConfigForTest(10, BootNonParametric))
	if err == nil {
		t.Fatal("erwarteter Fehler bei durchgehend fehlgeschlagenen Replicates")
	}
}

// Leere Daten sind ein Fehler.
func TestBootstrapFitEmptyData(t *testing.T) {
	dist := Normal{Mu: 0, Sigma: 1}
	if _, err := BootstrapFit(NormalFitter{}, dist, nil, bootstrapConfigForTest(10, BootNonParametric)); err == nil {
		t.Fatal("erwarteter Fehler bei leeren Daten")
	}
}

// Benchmark: nicht-parametrisches Bootstrap auf realistic-sized Daten,
// damit die Performance der Worker-Pool-Implementierung messbar bleibt.
func BenchmarkBootstrapFitNonParametric(b *testing.B) {
	data := sampleWeibull(newTestRNG(), 2.0, 3.0, 1000)
	dist, err := WeibullFitter{}.Fit(data)
	if err != nil {
		b.Fatal(err)
	}
	cfg := bootstrapConfigForTest(100, BootNonParametric)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := BootstrapFit(WeibullFitter{}, dist, data, cfg); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkBootstrapFitParametric(b *testing.B) {
	data := sampleWeibull(newTestRNG(), 2.0, 3.0, 1000)
	dist, err := WeibullFitter{}.Fit(data)
	if err != nil {
		b.Fatal(err)
	}
	cfg := bootstrapConfigForTest(100, BootParametric)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := BootstrapFit(WeibullFitter{}, dist, data, cfg); err != nil {
			b.Fatal(err)
		}
	}
}

func TestParseBootstrapMethod(t *testing.T) {
	tests := []struct {
		name    string
		input   string
		want    BootstrapMethod
		wantErr bool
	}{
		{"nonparametric", "nonparametric", BootNonParametric, false},
		{"parametric", "parametric", BootParametric, false},
		{"empty", "", BootNonParametric, true},
		{"unknown", "bayesian", BootNonParametric, true},
		{"case sensitive", "Parametric", BootNonParametric, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ParseBootstrapMethod(tt.input)
			if (err != nil) != tt.wantErr {
				t.Fatalf("ParseBootstrapMethod(%q) error = %v, wantErr %v", tt.input, err, tt.wantErr)
			}
			if !tt.wantErr && got != tt.want {
				t.Errorf("ParseBootstrapMethod(%q) = %v, want %v", tt.input, got, tt.want)
			}
		})
	}
}
