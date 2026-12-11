package distribution

import (
	"math"
	"testing"
)

// Daten 1..10: sortiert identisch, Typ-7-Quantile und Überschreitungsanteile exakt bekannt.
var empiricalData = []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}

func TestComputeRiskWithEmpiricalQuantiles(t *testing.T) {
	res, err := ComputeRiskWithEmpirical(Normal{Mu: 0, Sigma: 1}, empiricalData, RiskConfig{
		QuantileLevels: []float64{0.5, 0.9},
	})
	if err != nil {
		t.Fatalf("ComputeRiskWithEmpirical: %v", err)
	}
	if len(res.Quantiles) != 2 {
		t.Fatalf("len(Quantiles) = %d", len(res.Quantiles))
	}
	// Typ 7: p=0.5 → pos 4.5 → (5+6)/2 = 5.5; p=0.9 → pos 8.1 → 9.1
	closeTo(t, *res.Quantiles[0].Empirical, 5.5, 1e-12)
	closeTo(t, *res.Quantiles[1].Empirical, 9.1, 1e-12)
}

func TestComputeRiskWithEmpiricalExceedances(t *testing.T) {
	res, err := ComputeRiskWithEmpirical(Exponential{Lambda: 1}, empiricalData, RiskConfig{
		Thresholds: []float64{0, 5, 5.5, 10, 11},
	})
	if err != nil {
		t.Fatalf("ComputeRiskWithEmpirical: %v", err)
	}
	want := []float64{1, 0.5, 0.5, 0, 0}
	for i, point := range res.Exceedances {
		if point.Empirical == nil {
			t.Fatalf("Schwelle %g: Empirical = nil", point.Threshold)
		}
		closeTo(t, *point.Empirical, want[i], 1e-12)
	}
}

func TestComputeRiskWithEmpiricalVaRBacktest(t *testing.T) {
	// Normal(0,1): VaR_0.5 = 0 → alle 10 Werte > 0; VaR_0.95 ≈ 1.6449 → 9 von 10 > VaR.
	res, err := ComputeRiskWithEmpirical(Normal{Mu: 0, Sigma: 1}, empiricalData, RiskConfig{
		ConfidenceLevels: []float64{0.5, 0.95},
	})
	if err != nil {
		t.Fatalf("ComputeRiskWithEmpirical: %v", err)
	}
	if len(res.TailRisk) != 2 {
		t.Fatalf("len(TailRisk) = %d", len(res.TailRisk))
	}
	closeTo(t, *res.TailRisk[0].EmpiricalExceedance, 1.0, 1e-12)
	closeTo(t, *res.TailRisk[1].EmpiricalExceedance, 0.9, 1e-12)
}

func TestComputeRiskWithEmpiricalMatchesComputeRisk(t *testing.T) {
	cfg := RiskConfig{
		QuantileLevels:   []float64{0.25, 0.75},
		ConfidenceLevels: []float64{0.95},
		Thresholds:       []float64{3, 8},
	}
	plain, err := ComputeRisk(Weibull{Shape: 2, Scale: 3}, cfg)
	if err != nil {
		t.Fatalf("ComputeRisk: %v", err)
	}
	withData, err := ComputeRiskWithEmpirical(Weibull{Shape: 2, Scale: 3}, empiricalData, cfg)
	if err != nil {
		t.Fatalf("ComputeRiskWithEmpirical: %v", err)
	}
	for i := range plain.Quantiles {
		if plain.Quantiles[i].Value == nil || withData.Quantiles[i].Value == nil ||
			*plain.Quantiles[i].Value != *withData.Quantiles[i].Value {
			t.Fatalf("Quantile[%d] weicht ab: %+v vs %+v", i, plain.Quantiles[i], withData.Quantiles[i])
		}
	}
	for i := range plain.TailRisk {
		if (plain.TailRisk[i].VaR == nil) != (withData.TailRisk[i].VaR == nil) ||
			plain.TailRisk[i].ESStatus != withData.TailRisk[i].ESStatus {
			t.Fatalf("TailRisk[%d] weicht ab", i)
		}
	}
}

func TestComputeRiskLeavesEmpiricalNil(t *testing.T) {
	res := mustRisk(t, Normal{Mu: 0, Sigma: 1}, RiskConfig{
		QuantileLevels:   []float64{0.5},
		ConfidenceLevels: []float64{0.95},
		Thresholds:       []float64{1},
	})
	if res.Quantiles[0].Empirical != nil || res.TailRisk[0].EmpiricalExceedance != nil || res.Exceedances[0].Empirical != nil {
		t.Fatal("ComputeRisk ohne Daten darf keine empirischen Werte liefern")
	}
}

func TestComputeRiskWithEmpiricalNilVaR(t *testing.T) {
	// Ungültige Parameter → VaR nil → EmpiricalExceedance bleibt nil.
	res, err := ComputeRiskWithEmpirical(Normal{Mu: 0, Sigma: -1}, empiricalData, RiskConfig{
		ConfidenceLevels: []float64{0.95},
	})
	if err != nil {
		t.Fatalf("ComputeRiskWithEmpirical: %v", err)
	}
	if res.TailRisk[0].VaR != nil || res.TailRisk[0].EmpiricalExceedance != nil {
		t.Fatalf("erwartet nil VaR/EmpiricalExceedance, got %+v", res.TailRisk[0])
	}
}

func TestComputeRiskWithEmpiricalInvalidData(t *testing.T) {
	cfg := RiskConfig{QuantileLevels: []float64{0.5}}
	for _, data := range [][]float64{nil, {}, {math.NaN(), math.Inf(1), math.Inf(-1)}} {
		if _, err := ComputeRiskWithEmpirical(Normal{Mu: 0, Sigma: 1}, data, cfg); err == nil {
			t.Errorf("data=%v: Fehler erwartet", data)
		}
	}
	// ComputeRisk-Fehler werden durchgereicht.
	if _, err := ComputeRiskWithEmpirical(nil, empiricalData, cfg); err == nil {
		t.Error("nil-Verteilung: Fehler erwartet")
	}
}

func TestEmpiricalExceedanceEdges(t *testing.T) {
	sorted := SortedCopy(empiricalData)
	if got := empiricalExceedance(sorted, 0.5); got != 1 {
		t.Errorf("x unter Minimum: got %v, want 1", got)
	}
	if got := empiricalExceedance(sorted, 10); got != 0 {
		t.Errorf("x = Maximum: got %v, want 0", got)
	}
	if got := empiricalExceedance(sorted, 10.5); got != 0 {
		t.Errorf("x über Maximum: got %v, want 0", got)
	}
	if got := empiricalExceedance([]float64{5}, 4); got != 1 {
		t.Errorf("Single Value: got %v, want 1", got)
	}
}
