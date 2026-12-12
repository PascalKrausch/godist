package distribution

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// tsFixture ist ein Referenzfall aus evaluation/timeseries_fixtures.json,
// erzeugt von evaluation/timeseries_reference.py mit statsmodels
// (acf adjusted=False, pacf method="ywm", acorr_ljungbox).
type tsFixture struct {
	Data  []float64 `json:"data"`
	NLag  int       `json:"nlag"`
	ACF   []float64 `json:"acf"`
	PACF  []float64 `json:"pacf"`
	LBLag int       `json:"lb_lags"`
	LBQ   float64   `json:"lb_q"`
	LBP   float64   `json:"lb_p"`
}

// TestAutocorrelationAgainstReference vergleicht ACF, PACF und die
// Ljung-Box-Statistik gegen statsmodels-Referenzwerte. ACF und PACF sind
// deterministisch und werden mit enger Toleranz geprüft; der Ljung-Box-p-Wert
// kommt aus verschiedenen Chi-Quadrat-Implementierungen (scipy vs. gonum).
func TestAutocorrelationAgainstReference(t *testing.T) {
	path := filepath.Join("..", "..", "evaluation", "timeseries_fixtures.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("Referenz-Fixtures nicht lesbar (%s): %v", path, err)
	}

	var fixtures map[string]tsFixture
	if err := json.Unmarshal(raw, &fixtures); err != nil {
		t.Fatalf("Referenz-Fixtures ungültig: %v", err)
	}
	if len(fixtures) == 0 {
		t.Fatal("keine Referenz-Fixtures gefunden")
	}

	const tol = 1e-9

	for name, fx := range fixtures {
		t.Run(name, func(t *testing.T) {
			gotACF, err := Autocorrelation(fx.Data, fx.NLag)
			if err != nil {
				t.Fatalf("Autocorrelation: %v", err)
			}
			if len(gotACF) != len(fx.ACF) {
				t.Fatalf("acf Länge = %d, Referenz = %d", len(gotACF), len(fx.ACF))
			}
			for k := range gotACF {
				if math.Abs(gotACF[k]-fx.ACF[k]) > tol {
					t.Errorf("acf[%d] = %.12g, Referenz = %.12g", k, gotACF[k], fx.ACF[k])
				}
			}

			gotPACF, err := PACF(fx.Data, fx.NLag)
			if err != nil {
				t.Fatalf("PACF: %v", err)
			}
			if len(gotPACF) != len(fx.PACF) {
				t.Fatalf("pacf Länge = %d, Referenz = %d", len(gotPACF), len(fx.PACF))
			}
			for k := range gotPACF {
				if math.Abs(gotPACF[k]-fx.PACF[k]) > tol {
					t.Errorf("pacf[%d] = %.12g, Referenz = %.12g", k, gotPACF[k], fx.PACF[k])
				}
			}

			lb, err := LjungBoxTest(fx.Data, fx.LBLag)
			if err != nil {
				t.Fatalf("LjungBoxTest: %v", err)
			}
			if math.Abs(lb.Q-fx.LBQ) > tol*math.Max(1, math.Abs(fx.LBQ)) {
				t.Errorf("lb_q = %.12g, Referenz = %.12g", lb.Q, fx.LBQ)
			}
			switch {
			case fx.LBP < 1e-8:
				// Referenz-p-Wert ist numerisch null: go muss ebenfalls winzig sein.
				if lb.PValue > 1e-6 {
					t.Errorf("lb_p = %g, Referenz %g (winzig erwartet)", lb.PValue, fx.LBP)
				}
			case math.Abs(lb.PValue-fx.LBP) > 1e-6:
				t.Errorf("lb_p = %.8g, Referenz = %.8g", lb.PValue, fx.LBP)
			}
		})
	}
}
