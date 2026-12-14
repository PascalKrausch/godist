package stats

import (
	"encoding/json"
	"math"
	"testing"
)

// alcoholData erzeugt das Beispiel aus der Anforderungsdiskussion: 1500 Werte
// auf einem 0.1-Gitter über [8, 14], annähernd uniform belegt.
func alcoholData() []float64 {
	data := make([]float64, 1500)
	for i := range data {
		data[i] = 8.0 + 0.1*float64(i%61)
	}
	return data
}

func TestDiscretenessDetectsMeasurementGrid(t *testing.T) {
	s := Describe(alcoholData())
	if math.IsNaN(s.Resolution) {
		t.Fatal("Resolution should be finite for grid data")
	}
	assertClose(t, "Resolution", s.Resolution, 0.1)
	if s.Levels != 61 {
		t.Errorf("Levels = %d, want 61", s.Levels)
	}
	if s.Ties != 1439 {
		t.Errorf("Ties = %d, want 1439", s.Ties)
	}
	// 61 uniforme Level à ~24-25 Besetzungen: praktisch alle Level sind belegt,
	// daher müssen fast alle 1439 Ties erwartet sein.
	assertClose(t, "ExpectedTies", s.ExpectedTies, 1439)
	if math.Abs(s.ExpectedTies-float64(s.Ties)) > 2 {
		t.Errorf("ExpectedTies %.2f weicht zu stark von Ties %d ab", s.ExpectedTies, s.Ties)
	}
	if s.HeapRatio >= HeapWarnRatio {
		t.Errorf("HeapRatio = %.3f, uniform grid data should not heap", s.HeapRatio)
	}
}

func TestDiscretenessContinuousDataHasNoGrid(t *testing.T) {
	data := make([]float64, 800)
	for i := range data {
		data[i] = math.Sin(float64(i)*0.7)*100 + float64(i)*0.001
	}
	s := Describe(data)
	if !math.IsNaN(s.Resolution) {
		t.Errorf("Resolution = %v, want NaN for continuous data", s.Resolution)
	}
	if !math.IsNaN(s.ExpectedTies) || !math.IsNaN(s.HeapRatio) || !math.IsNaN(s.HeapValue) {
		t.Error("grid-dependent fields should be NaN without a grid")
	}
	if s.Levels != s.N {
		t.Errorf("Levels = %d, want %d (all values distinct)", s.Levels, s.N)
	}
}

func TestDiscretenessIntegerGrid(t *testing.T) {
	data := make([]float64, 0, 1000)
	for v := 1.0; v <= 50; v++ {
		for j := 0; j < 20; j++ {
			data = append(data, v)
		}
	}
	s := Describe(data)
	assertClose(t, "Resolution", s.Resolution, 1)
	if s.Levels != 50 {
		t.Errorf("Levels = %d, want 50", s.Levels)
	}
	assertClose(t, "ExpectedTies", s.ExpectedTies, 950)
}

func TestDiscretenessDetectsHeaping(t *testing.T) {
	// 800 exakte Treffer auf 3.0, Rest annähernd uniform auf dem 0.1-Gitter.
	// Die Ties sind weiterhin durch das Gitter erklärt, aber die Punktmasse
	// auf 3.0 muss als Häufung sichtbar werden.
	data := make([]float64, 0, 1500)
	for i := 0; i < 800; i++ {
		data = append(data, 3.0)
	}
	for i := 0; i < 700; i++ {
		data = append(data, 0.1*float64(i%61))
	}
	s := Describe(data)
	if math.IsNaN(s.Resolution) {
		t.Fatal("Resolution should be finite for grid data")
	}
	if !(s.HeapRatio >= HeapWarnRatio) {
		t.Errorf("HeapRatio = %.3f, want >= %.1f for heaped data", s.HeapRatio, HeapWarnRatio)
	}
	assertClose(t, "HeapValue", s.HeapValue, 3.0)
	// Die erwarteten Ties bleiben auf Gitter-Niveau: die Atomarität zeigt sich
	// in heap_ratio, nicht in der Tie-Gesamtzahl.
	if math.Abs(s.ExpectedTies-float64(s.Ties)) > 1 {
		t.Errorf("ExpectedTies %.4f weicht von Ties %d ab", s.ExpectedTies, s.Ties)
	}
}

func TestDiscretenessTiesWithoutGrid(t *testing.T) {
	// 500 eindeutige, nicht gitterförmige Werte plus 50 Duplikate: Ties ohne
	// detektierbare Auflösung müssen als solche erkennbar bleiben.
	data := make([]float64, 0, 550)
	for i := 0; i < 500; i++ {
		data = append(data, math.Sqrt(float64(i)+1.3)*7.77)
	}
	for i := 0; i < 50; i++ {
		data = append(data, data[0])
	}
	s := Describe(data)
	if !math.IsNaN(s.Resolution) {
		t.Errorf("Resolution = %v, want NaN", s.Resolution)
	}
	if s.Ties != 50 {
		t.Errorf("Ties = %d, want 50", s.Ties)
	}
	if s.Levels != 500 {
		t.Errorf("Levels = %d, want 500", s.Levels)
	}
}

func TestDiscretenessEdgeCases(t *testing.T) {
	t.Run("leer", func(t *testing.T) {
		s := Describe(nil)
		if s.Levels != 0 {
			t.Errorf("Levels = %d, want 0", s.Levels)
		}
		if !math.IsNaN(s.Resolution) {
			t.Errorf("Resolution = %v, want NaN", s.Resolution)
		}
	})

	t.Run("konstant", func(t *testing.T) {
		s := Describe([]float64{5, 5, 5, 5, 5})
		if s.Levels != 1 {
			t.Errorf("Levels = %d, want 1", s.Levels)
		}
		if !math.IsNaN(s.Resolution) {
			t.Errorf("Resolution = %v, want NaN for constant data", s.Resolution)
		}
	})

	t.Run("zu wenige Werte", func(t *testing.T) {
		s := Describe([]float64{1, 2, 3})
		if s.Levels != 3 {
			t.Errorf("Levels = %d, want 3", s.Levels)
		}
	})
}

func TestSummaryMarshalJSONIncludesDiscreteness(t *testing.T) {
	data, err := json.Marshal(Describe(alcoholData()))
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	var got map[string]any
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	for _, key := range []string{"resolution", "levels", "expected_ties", "heap_ratio", "heap_value"} {
		if _, ok := got[key]; !ok {
			t.Errorf("JSON fehlt Feld %q", key)
		}
	}
	if got["resolution"] == nil {
		t.Error("resolution should not be null for grid data")
	}
}
