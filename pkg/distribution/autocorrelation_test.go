package distribution

import (
	"math"
	"testing"
)

// TestAutocorrelationKnownValues prüft die biased ACF an einer handgerechnet
// kleinen Reihe: x = [1,2,3,4], x̄ = 2.5, Σd² = 5.
func TestAutocorrelationKnownValues(t *testing.T) {
	acf, err := Autocorrelation([]float64{1, 2, 3, 4}, 3)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{1, 0.25, -0.3, -0.45}
	for k, w := range want {
		if math.Abs(acf[k]-w) > 1e-12 {
			t.Errorf("acf[%d] = %.12g, want %.12g", k, acf[k], w)
		}
	}
}

// TestAutocorrelationProperties prüft Invarianten: acf[0] = 1, |acf| <= 1 und
// affine Äquivarianz (Verschiebung und Skalierung ändern die ACF nicht).
func TestAutocorrelationProperties(t *testing.T) {
	data := sampleNormal(newTestRNG(), 3, 2, 200)
	acf, err := Autocorrelation(data, 10)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(acf[0]-1) > 1e-12 {
		t.Errorf("acf[0] = %g, want 1", acf[0])
	}
	for k, v := range acf {
		if math.IsNaN(v) || math.Abs(v) > 1+1e-9 {
			t.Errorf("acf[%d] = %g außerhalb [-1, 1]", k, v)
		}
	}

	transformed := make([]float64, len(data))
	for i, v := range data {
		transformed[i] = 4 - 7*v
	}
	acfT, err := Autocorrelation(transformed, 10)
	if err != nil {
		t.Fatal(err)
	}
	for k := range acf {
		if math.Abs(acfT[k]-acf[k]) > 1e-10 {
			t.Errorf("affine transform ändert acf[%d]: %g vs %g", k, acfT[k], acf[k])
		}
	}
}

// TestAutocorrelationDetectsAR1 prüft, dass eine simulierte AR(1)-Reihe mit
// ρ = 0.7 eine ACF zeigt, die bei Lag 1 nahe ρ liegt.
func TestAutocorrelationDetectsAR1(t *testing.T) {
	rng := newTestRNG()
	n := 4000
	const rho = 0.7
	x := make([]float64, n)
	x[0] = rng.NormFloat64()
	innov := math.Sqrt(1 - rho*rho)
	for t := 1; t < n; t++ {
		x[t] = rho*x[t-1] + innov*rng.NormFloat64()
	}
	acf, err := Autocorrelation(x, 10)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(acf[1]-rho) > 0.08 {
		t.Errorf("acf[1] = %.4f, want nahe %.2f", acf[1], rho)
	}
	// ACF eines AR(1) fällt geometrisch ab: ρ̂(k) ≈ ρ^k.
	for _, k := range []int{2, 5} {
		if math.Abs(acf[k]-math.Pow(rho, float64(k))) > 0.15 {
			t.Errorf("acf[%d] = %.4f, want nahe %.4f", k, acf[k], math.Pow(rho, float64(k)))
		}
	}
}

func TestAutocorrelationRejectsInvalidInput(t *testing.T) {
	valid := []float64{1, 2, 3, 4, 5}
	for _, tc := range []struct {
		name string
		data []float64
		lag  int
	}{
		{"leer", nil, 1},
		{"ein Wert", []float64{1}, 0},
		{"konstant", []float64{3, 3, 3, 3}, 1},
		{"NaN", []float64{1, math.NaN(), 3, 4, 5}, 2},
		{"Inf", []float64{1, 2, math.Inf(-1), 4, 5}, 2},
		{"negativer Lag", valid, -1},
		{"Lag >= n", valid, 5},
	} {
		if _, err := Autocorrelation(tc.data, tc.lag); err == nil {
			t.Errorf("%s: Autocorrelation(%v, %d) ohne Fehler", tc.name, tc.data, tc.lag)
		}
	}
}

// TestPACFDetectsAR1: Eine AR(1)-Reihe hat PACF(1) ≈ ρ und verschwindende
// PACF für k > 1.
func TestPACFDetectsAR1(t *testing.T) {
	rng := newTestRNG()
	n := 3000
	const rho = 0.6
	x := make([]float64, n)
	x[0] = rng.NormFloat64()
	innov := math.Sqrt(1 - rho*rho)
	for t := 1; t < n; t++ {
		x[t] = rho*x[t-1] + innov*rng.NormFloat64()
	}
	pacf, err := PACF(x, 8)
	if err != nil {
		t.Fatal(err)
	}
	if len(pacf) != 9 || math.Abs(pacf[0]-1) > 1e-12 {
		t.Fatalf("pacf = %v, want Länge 9 mit pacf[0] = 1", pacf)
	}
	if math.Abs(pacf[1]-rho) > 0.1 {
		t.Errorf("pacf[1] = %.4f, want nahe %.2f", pacf[1], rho)
	}
	for k := 2; k <= 8; k++ {
		if math.Abs(pacf[k]) > 0.15 {
			t.Errorf("pacf[%d] = %.4f, AR(1) erwartet Werte nahe 0", k, pacf[k])
		}
	}
}

// TestPACFKnownValues: Für AR(2)-Strukturen ist pacf[1] = ρ̂(1) und
// pacf[2] = (ρ̂(2) − ρ̂(1)²)/(1 − ρ̂(1)²) (Yule-Walker, Ordnung 2).
func TestPACFKnownValues(t *testing.T) {
	// Deterministische Reihe mit bekannter ACF über Referenzwerte.
	data := sampleNormal(newTestRNG(), 0, 1, 500)
	acf, err := Autocorrelation(data, 3)
	if err != nil {
		t.Fatal(err)
	}
	pacf, err := PACF(data, 3)
	if err != nil {
		t.Fatal(err)
	}
	// pacf[1] = acf[1]
	if math.Abs(pacf[1]-acf[1]) > 1e-12 {
		t.Errorf("pacf[1] = %g, want acf[1] = %g", pacf[1], acf[1])
	}
	// pacf[2] = (acf[2] − acf[1]²) / (1 − acf[1]²)
	want2 := (acf[2] - acf[1]*acf[1]) / (1 - acf[1]*acf[1])
	if math.Abs(pacf[2]-want2) > 1e-10 {
		t.Errorf("pacf[2] = %g, want %g", pacf[2], want2)
	}
}

func TestPACFRejectsInvalidInput(t *testing.T) {
	if _, err := PACF([]float64{1, 1, 1}, 1); err == nil {
		t.Error("PACF auf konstanten Daten ohne Fehler")
	}
	if _, err := PACF([]float64{1, 2, math.NaN(), 4}, 2); err == nil {
		t.Error("PACF mit NaN ohne Fehler")
	}
}

// TestLjungBoxWhiteNoise: Bei weißem Rauschen sollte der p-Wert nicht
// signifikant klein sein.
func TestLjungBoxWhiteNoise(t *testing.T) {
	data := sampleNormal(newTestRNG(), 0, 1, 1000)
	res, err := LjungBoxTest(data, 10)
	if err != nil {
		t.Fatal(err)
	}
	if res.Lags != 10 || res.Q <= 0 || res.PValue <= 0 || res.PValue > 1 {
		t.Fatalf("ungültiges Ergebnis: %+v", res)
	}
	if res.PValue < 0.001 {
		t.Errorf("weißes Rauschen: p = %g, unerwartet klein", res.PValue)
	}
}

// TestLjungBoxAutocorrelated: Eine stark autokorrelierte Reihe muss
// einen winzigen p-Wert liefern.
func TestLjungBoxAutocorrelated(t *testing.T) {
	rng := newTestRNG()
	n := 500
	x := make([]float64, n)
	const rho = 0.9
	x[0] = rng.NormFloat64()
	innov := math.Sqrt(1 - rho*rho)
	for t := 1; t < n; t++ {
		x[t] = rho*x[t-1] + innov*rng.NormFloat64()
	}
	res, err := LjungBoxTest(x, 10)
	if err != nil {
		t.Fatal(err)
	}
	if res.PValue > 1e-6 {
		t.Errorf("autokorrelierte Reihe: p = %g, want sehr klein", res.PValue)
	}
}

func TestLjungBoxRejectsInvalidInput(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 6}
	for _, lags := range []int{0, -1, 6, 10} {
		if _, err := LjungBoxTest(data, lags); err == nil {
			t.Errorf("LjungBoxTest(lags=%d) ohne Fehler", lags)
		}
	}
	if _, err := LjungBoxTest([]float64{1, 2, math.Inf(1), 4, 5, 6}, 3); err == nil {
		t.Error("LjungBoxTest mit Inf ohne Fehler")
	}
}
