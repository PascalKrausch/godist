package distribution

import (
	"math"
	"testing"
)

// TestComputeReturnLevelsNormal: Für die Standardnormalverteilung sind die
// Return Levels Q(1 − 1/T) bekannt: T=2 → 0, T=10 → Φ⁻¹(0.9) ≈ 1.2816,
// T=100 → Φ⁻¹(0.99) ≈ 2.3263.
func TestComputeReturnLevelsNormal(t *testing.T) {
	dist := Normal{Mu: 0, Sigma: 1}
	levels, err := ComputeReturnLevels(dist, []float64{2, 10, 100})
	if err != nil {
		t.Fatal(err)
	}
	if len(levels) != 3 {
		t.Fatalf("len(levels) = %d, want 3", len(levels))
	}
	want := []float64{0, 1.2815515655446004, 2.3263478740408408}
	for i, rl := range levels {
		if rl.Level == nil {
			t.Fatalf("level %g: nil", rl.Period)
		}
		if math.Abs(*rl.Level-want[i]) > 1e-9 {
			t.Errorf("period %g: level = %.10f, want %.10f", rl.Period, *rl.Level, want[i])
		}
	}
}

// TestComputeReturnLevelsGumbel: Return Level der Gumbel-Verteilung ist
// geschlossen: z_T = μ − β·ln(−ln(1 − 1/T)). Für μ=0, β=1, T=100:
// −ln(0.99) ≈ 0.0100503, −ln davon ≈ 4.60015.
func TestComputeReturnLevelsGumbel(t *testing.T) {
	dist := Gumbel{Mu: 0, Beta: 1}
	levels, err := ComputeReturnLevels(dist, []float64{100})
	if err != nil {
		t.Fatal(err)
	}
	want := -math.Log(-math.Log(0.99))
	if levels[0].Level == nil || math.Abs(*levels[0].Level-want) > 1e-12 {
		t.Errorf("level = %v, want %.10f", levels[0].Level, want)
	}
}

// TestComputeReturnLevelsMonotonic: Höhere Wiederkehrperioden ergeben
// schwellenwertmäßig nicht fallende Return Levels.
func TestComputeReturnLevelsMonotonic(t *testing.T) {
	dist := Normal{Mu: 5, Sigma: 2}
	levels, err := ComputeReturnLevels(dist, []float64{1000, 10, 100, 2})
	if err != nil {
		t.Fatal(err)
	}
	if len(levels) != 4 {
		t.Fatalf("len(levels) = %d, want 4 (Sortierung/Deduplizierung)", len(levels))
	}
	for i := 1; i < len(levels); i++ {
		if levels[i].Period <= levels[i-1].Period {
			t.Errorf("Perioden nicht aufsteigend: %v", levels)
		}
		if *levels[i].Level < *levels[i-1].Level {
			t.Errorf("Return Level fällt bei Periodenanstieg: %v", levels)
		}
	}
}

// TestComputeReturnLevelsSortedDedup: periods werden sortiert und
// dedupliziert; Duplikate und unsortierte Eingabe sind zulässig.
func TestComputeReturnLevelsSortedDedup(t *testing.T) {
	dist := Gumbel{Mu: 0, Beta: 1}
	levels, err := ComputeReturnLevels(dist, []float64{100, 10, 100, 2})
	if err != nil {
		t.Fatal(err)
	}
	if len(levels) != 3 {
		t.Fatalf("len(levels) = %d, want 3", len(levels))
	}
	for i, p := range []float64{2, 10, 100} {
		if levels[i].Period != p {
			t.Errorf("levels[%d].Period = %g, want %g", i, levels[i].Period, p)
		}
	}
}

// TestComputeReturnLevelsEmpty: Eine leere Periodenliste liefert ein leeres
// Ergebnis ohne Fehler.
func TestComputeReturnLevelsEmpty(t *testing.T) {
	levels, err := ComputeReturnLevels(Normal{Mu: 0, Sigma: 1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(levels) != 0 {
		t.Errorf("len(levels) = %d, want 0", len(levels))
	}
}

func TestComputeReturnLevelsRejectsInvalidInput(t *testing.T) {
	dist := Normal{Mu: 0, Sigma: 1}
	if _, err := ComputeReturnLevels(nil, []float64{10}); err == nil {
		t.Error("nil-Verteilung ohne Fehler")
	}
	for _, p := range []float64{1, 0.5, -2, math.NaN(), math.Inf(1)} {
		if _, err := ComputeReturnLevels(dist, []float64{p}); err == nil {
			t.Errorf("Period %v ohne Fehler", p)
		}
	}
	// Eine einzige ungültige Periode reicht, auch zwischen gültigen.
	if _, err := ComputeReturnLevels(dist, []float64{10, 1}); err == nil {
		t.Error("gemischte Liste mit Period 1 ohne Fehler")
	}
}

// TestComputeReturnLevelsNonFinite: Wenn Quantile an der Stelle keinen
// endlichen Wert liefert, ist Level nil (z. B. ungültige Parameter).
func TestComputeReturnLevelsNonFinite(t *testing.T) {
	dist := Normal{Mu: 0, Sigma: -1} // ungültig: Quantile liefert NaN
	levels, err := ComputeReturnLevels(dist, []float64{10})
	if err != nil {
		t.Fatal(err)
	}
	if levels[0].Level != nil {
		t.Errorf("Level = %v, want nil bei ungültigem Modell", *levels[0].Level)
	}
}
