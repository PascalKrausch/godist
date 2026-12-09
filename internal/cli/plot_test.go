package cli

import (
	"testing"

	"github.com/PascalKrausch/godist/internal/plot"
	"github.com/PascalKrausch/godist/pkg/distribution"
)

func TestBuildPlotSource(t *testing.T) {
	values := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	results := []distribution.FitResult{
		{
			Name:    "Normal",
			Dist:    distribution.Normal{Mu: 5, Sigma: 2},
			Metrics: distribution.FitMetrics{AIC: 10, BIC: 12, KSStatistic: 0.1, RMSE: 0.2},
		},
		{
			Name:    "Exponential",
			Dist:    distribution.Exponential{Lambda: 0.2},
			Metrics: distribution.FitMetrics{AIC: 20, BIC: 21},
		},
	}

	source := BuildPlotSource(values, results, nil)

	payload := source(12, 1.5)
	if payload.SampleSize != len(values) {
		t.Errorf("SampleSize = %d, want %d", payload.SampleSize, len(values))
	}
	if len(payload.Models) != 2 {
		t.Fatalf("len(Models) = %d, want 2", len(payload.Models))
	}
	if payload.Models[0].Name != "Normal" {
		t.Errorf("Models[0].Name = %q, want Normal", payload.Models[0].Name)
	}
	if len(payload.Histogram.Counts) != 12 {
		t.Errorf("len(Histogram.Counts) = %d, want 12", len(payload.Histogram.Counts))
	}
	if payload.SilvermanTest != nil {
		t.Error("SilvermanTest = non-nil, want nil")
	}

	// Mit mehreren Modellen erhält jedes ein Akaike-Gewicht; die Summe ist 1.
	weightSum := 0.0
	for _, m := range payload.Models {
		if m.Metrics.AkaikeWeight == nil {
			t.Fatalf("model %s: AkaikeWeight = nil, want weight", m.Name)
		}
		weightSum += *m.Metrics.AkaikeWeight
	}
	if weightSum < 0.999 || weightSum > 1.001 {
		t.Errorf("Akaike weights sum = %v, want 1", weightSum)
	}
	// Das Modell mit dem niedrigsten AIC (Normal, AIC 10) trägt das größte Gewicht.
	if *payload.Models[0].Metrics.AkaikeWeight <= *payload.Models[1].Metrics.AkaikeWeight {
		t.Error("bestes Modell (kleinste AIC) sollte das größte Gewicht haben")
	}

	// Eine zweite Abfrage mit anderer Klassenzahl muss die Parameter der Quelle respektieren.
	payload = source(5, 0)
	if len(payload.Histogram.Counts) != 5 {
		t.Errorf("len(Histogram.Counts) = %d, want 5", len(payload.Histogram.Counts))
	}
}

func TestBuildPlotSourceWithSilverman(t *testing.T) {
	values := []float64{1, 2, 3, 4, 5}
	results := []distribution.FitResult{
		{Name: "Normal", Dist: distribution.Normal{Mu: 3, Sigma: 1}},
	}
	silverman := &distribution.SilvermanTestResult{
		Modes:              1,
		CriticalBandwidth:  0.4,
		ReferenceBandwidth: 0.5,
		BandwidthRatio:     0.8,
		PValue:             0.02,
		Simulations:        100,
		Seed:               7,
	}

	payload := BuildPlotSource(values, results, silverman)(0, 0)
	if payload.Models[0].Metrics.AkaikeWeight != nil {
		t.Error("AkaikeWeight = non-nil, want nil für einzelnes Modell")
	}
	if payload.SilvermanTest == nil {
		t.Fatal("SilvermanTest = nil, want test result")
	}
	if payload.SilvermanTest.PValue != 0.02 {
		t.Errorf("SilvermanTest.PValue = %v, want 0.02", payload.SilvermanTest.PValue)
	}
	if len(payload.KDE.CriticalDensity) == 0 {
		t.Error("KDE.CriticalDensity is empty, want critical-bandwidth curve")
	}
}

func TestBuildPlotSourceEmptyResults(t *testing.T) {
	source := BuildPlotSource([]float64{1, 2, 3}, nil, nil)
	payload := source(0, 0)
	if len(payload.Models) != 0 {
		t.Errorf("len(Models) = %d, want 0", len(payload.Models))
	}
	if payload.SampleSize != 3 {
		t.Errorf("SampleSize = %d, want 3", payload.SampleSize)
	}
	var _ plot.Payload = payload
}
