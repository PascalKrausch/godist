package distribution

import (
	"math"
	"testing"
)

func TestSelectBestModel(t *testing.T) {
	tests := []struct {
		name        string
		data        []float64
		wantDist    bool
		wantMetrics bool
		wantErr     bool
	}{
		{
			name:        "gültige Daten",
			data:        []float64{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0},
			wantDist:    true,
			wantMetrics: true,
			wantErr:     false,
		},
		{
			name:        "leere Daten",
			data:        []float64{},
			wantDist:    false,
			wantMetrics: false,
			wantErr:     true,
		},
		{
			name:        "ungleiche Daten",
			data:        []float64{0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0},
			wantDist:    true,
			wantMetrics: true,
			wantErr:     false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dist, metrics, err := SelectBestModel(tt.data)

			if (err != nil) != tt.wantErr {
				t.Errorf("SelectBestModel() error = %v, wantErr %v", err, tt.wantErr)
				return
			}

			if tt.wantDist && dist == nil {
				t.Error("SelectBestModel() dist ist nil, aber erwartet nicht-nil")
			}

			if tt.wantMetrics {
				if metrics.SampleSize == 0 {
					t.Error("SelectBestModel() metrics.SampleSize ist 0")
				}
				if math.IsNaN(metrics.AIC) || math.IsInf(metrics.AIC, 0) {
					t.Errorf("SelectBestModel() metrics.AIC ist ungültig: %v", metrics.AIC)
				}
				if math.IsNaN(metrics.BIC) || math.IsInf(metrics.BIC, 0) {
					t.Errorf("SelectBestModel() metrics.BIC ist ungültig: %v", metrics.BIC)
				}
			}
		})
	}
}

func TestSelectBestModelLowestAIC(t *testing.T) {
	data := []float64{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0}

	_, bestMetrics, err := SelectBestModel(data)
	if err != nil {
		t.Fatalf("SelectBestModel() unexpected error: %v", err)
	}

	results, _, err := SelectAllModels(data)
	if err != nil {
		t.Fatalf("SelectAllModels() unexpected error: %v", err)
	}

	if len(results) == 0 {
		t.Fatal("SelectAllModels() keine Ergebnisse")
	}

	lowestAIC := results[0].Metrics.AIC
	for _, result := range results {
		if result.Metrics.AIC < lowestAIC {
			lowestAIC = result.Metrics.AIC
		}
	}

	if bestMetrics.AIC != lowestAIC {
		t.Errorf("SelectBestModel() AIC = %v, aber niedrigster AIC ist %v", bestMetrics.AIC, lowestAIC)
	}

	for _, result := range results {
		if result.Metrics.AIC == lowestAIC {
			if result.Dist.Params() == nil {
				t.Error("SelectBestModel() Dist hat keine Parameter")
			}
			break
		}
	}
}

func TestSelectBestModelConsistencyWithSelectAllModels(t *testing.T) {
	data := []float64{0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0}

	_, bestMetrics, err := SelectBestModel(data)
	if err != nil {
		t.Fatalf("SelectBestModel() unexpected error: %v", err)
	}

	results, _, err := SelectAllModels(data)
	if err != nil {
		t.Fatalf("SelectAllModels() unexpected error: %v", err)
	}

	if len(results) == 0 {
		t.Fatal("SelectAllModels() keine Ergebnisse")
	}

	minAIC := math.Inf(1)
	var matchingResult *FitResult
	for i := range results {
		if results[i].Metrics.AIC < minAIC {
			minAIC = results[i].Metrics.AIC
			matchingResult = &results[i]
		}
	}

	if matchingResult == nil {
		t.Fatal("Kein Modell mit gültigem AIC gefunden")
	}

	if bestMetrics.AIC != matchingResult.Metrics.AIC {
		t.Errorf("SelectBestModel() AIC %v != SelectAllModels() niedrigster AIC %v",
			bestMetrics.AIC, matchingResult.Metrics.AIC)
	}

	if bestMetrics.BIC != matchingResult.Metrics.BIC {
		t.Errorf("SelectBestModel() BIC %v != SelectAllModels() BIC %v",
			bestMetrics.BIC, matchingResult.Metrics.BIC)
	}

	if bestMetrics.SampleSize != matchingResult.Metrics.SampleSize {
		t.Errorf("SelectBestModel() SampleSize %v != SelectAllModels() SampleSize %v",
			bestMetrics.SampleSize, matchingResult.Metrics.SampleSize)
	}
}

func TestEvaluateFitParallelTiesConsistency(t *testing.T) {
	// Erzeuge > parallelReduceThreshold Werte mit großen Tie-Blöcken über Chunk-Grenzen hinweg.
	const n = 120_000
	data := make([]float64, n)
	for i := range data {
		switch {
		case i < 30_000:
			data[i] = 0
		case i < 70_000:
			data[i] = 1.5
		default:
			data[i] = 1.5 + float64(i-70_000)*1e-4
		}
	}

	zi := ZeroInflated{Base: Exponential{Lambda: 0.5}, PZero: 0.25}
	m, err := EvaluateFit(zi, data)
	if err != nil {
		t.Fatalf("EvaluateFit(ZeroInflated) error: %v", err)
	}
	// Bei PZero = 0.25 und 30000/120000 = 0.25 Nullen ist bei x=0: F(0-) = 0, F(0) = 0.25;
	// ECDF(0-) = 0, ECDF(0) = 0.25 -> kein Sprung-Artefakt bei 0.
	if m.SampleSize != n || !m.Converged || !IsFinite(m.KSStatistic) || !IsFinite(m.RMSE) {
		t.Fatalf("unexpected ZeroInflated metrics: %+v", m)
	}
	if m.KSStatistic < 0.2 {
		t.Errorf("expected noticeable KSStatistic on tie block at 1.5, got %v", m.KSStatistic)
	}
}

func TestOwenTAccuracy(t *testing.T) {
	// Referenzwerte via feinerer Simpson-Quadratur auf [0, min(a, 12/|h|)].
	refOwenT := func(h, a float64) float64 {
		if a == 0 {
			return 0
		}
		if a < 0 {
			return -owenT(h, -a)
		}
		upper := a
		if ah := math.Abs(h); ah > 0 && 12/ah < upper {
			upper = 12 / ah
		}
		const steps = 4096 // gerade
		dx := upper / steps
		f := func(x float64) float64 {
			return math.Exp(-0.5*h*h*(1+x*x)) / (1 + x*x)
		}
		sum := f(0) + f(upper)
		for i := 1; i < steps; i++ {
			w := 4.0
			if i%2 == 0 {
				w = 2.0
			}
			sum += w * f(float64(i)*dx)
		}
		return (sum * dx / 3) / (2 * math.Pi)
	}

	hs := []float64{0, 0.1, 0.5, 1.5, 3.0, 6.0, 10.0}
	as := []float64{-3.0, -0.5, 0, 0.25, 0.99, 1.0, 1.5, 4.0, 20.0}
	for _, h := range hs {
		for _, a := range as {
			got := owenT(h, a)
			want := refOwenT(h, a)
			if math.Abs(got-want) > 1e-13 {
				t.Errorf("owenT(%g, %g) = %.15g, want %.15g (diff=%g)", h, a, got, want, math.Abs(got-want))
			}
		}
	}
}

func TestFitOneSuccessAndFailure(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}

	ok := fitOne(ExponentialFitter{}, data)
	if ok.failure != nil {
		t.Fatalf("fitOne() failure = %+v, want success", ok.failure)
	}
	if ok.result.Name != "Exponential" || ok.result.Dist == nil {
		t.Errorf("fitOne() result = %+v, want Exponential model", ok.result)
	}
	if ok.result.Metrics.SampleSize != len(data) {
		t.Errorf("SampleSize = %d, want %d", ok.result.Metrics.SampleSize, len(data))
	}

	bad := fitOne(ExponentialFitter{}, []float64{-1, 2, 3})
	if bad.failure == nil {
		t.Fatal("fitOne() with negative data returned no failure")
	}
	if bad.failure.Name != "Exponential" || bad.failure.Error == "" {
		t.Errorf("failure = %+v, want named error", bad.failure)
	}
}
