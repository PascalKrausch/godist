package distribution

import (
	"errors"
	"fmt"
	"math"

	"gonum.org/v1/gonum/stat/distuv"
)

// LjungBoxResult enthält die Ljung-Box-Statistik für die Hypothese, dass die
// ersten Lags Autokorrelationen null sind (Weißes Rauschen).
type LjungBoxResult struct {
	// Lags ist die Anzahl der einbezogenen Autokorrelationen.
	Lags int `json:"lags"`
	// Q ist die Teststatistik Q = n(n+2)·Σ ρ̂²(k)/(n−k).
	Q float64 `json:"q"`
	// PValue ist der p-Wert aus der Chi-Quadrat-Verteilung mit Lags Freiheitsgraden.
	PValue float64 `json:"p_value"`
}

// checkTimeSeries validiert die Eingabe für die Zeitreihendiagnostik: Fast-Fail
// bei nicht-endlichen Werten, weil Lücken die Lag-Struktur verschieben würden,
// und bei konstanter Reihe, weil die Autokorrelation dann nicht definiert ist.
func checkTimeSeries(values []float64, minLen int) error {
	for i, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("wert an position %d ist nicht endlich (NaN oder Inf)", i)
		}
	}
	if len(values) < minLen {
		return fmt.Errorf("zu wenige werte: n=%d, mindestens %d erforderlich", len(values), minLen)
	}
	for _, v := range values[1:] {
		if v != values[0] {
			return nil
		}
	}
	return errors.New("alle werte sind identisch; autokorrelation nicht definiert")
}

// Autocorrelation berechnet die biased Sample-Autokorrelationsfunktion (ACF)
// für die Lags 0 bis maxLag. Der Nenner ist durchgehend n (Box-Jenkins-
// Definition, analog statsmodels acf mit adjusted=False):
//
//	ρ̂(k) = Σ_{t=0}^{n-k-1} (x_t − x̄)(x_{t+k} − x̄) / Σ_{t=0}^{n-1} (x_t − x̄)²
//
// Das Ergebnis hat die Länge maxLag+1 mit acf[0] = 1. Die Reihenfolge der Werte
// ist die Zeitreihenordnung; die Funktion setzt äquidistante Beobachtungen
// voraus. Nicht-endliche Werte, konstante Reihen und maxLag ≥ n sind ein Fehler.
func Autocorrelation(values []float64, maxLag int) ([]float64, error) {
	if err := checkTimeSeries(values, 2); err != nil {
		return nil, err
	}
	n := len(values)
	if maxLag < 0 || maxLag >= n {
		return nil, fmt.Errorf("ungültiger maxLag %d (erlaubt: 0 bis %d)", maxLag, n-1)
	}

	mean := 0.0
	for _, v := range values {
		mean += v
	}
	mean /= float64(n)

	// gamma[k] = Σ (x_t − x̄)(x_{t+k} − x̄) / n für k = 0..maxLag.
	gamma := make([]float64, maxLag+1)
	for k := 0; k <= maxLag; k++ {
		sum := 0.0
		for t := 0; t+k < n; t++ {
			sum += (values[t] - mean) * (values[t+k] - mean)
		}
		gamma[k] = sum / float64(n)
	}

	acf := make([]float64, maxLag+1)
	if gamma[0] == 0 {
		return nil, errors.New("varianz ist null; autokorrelation nicht definiert")
	}
	for k := range acf {
		acf[k] = gamma[k] / gamma[0]
	}
	return acf, nil
}

// PACF berechnet die partielle Autokorrelationsfunktion (PACF) für die Lags
// 1 bis maxLag über das Yule-Walker-System mit der biased ACF (Durbin-Levinson-
// Rekursion, äquivalent statsmodels pacf mit method="ywm"). Das Ergebnis hat die
// Länge maxLag+1; pacf[0] = 1 ist nur ein Platzhalter für die Lag-0-Konvention.
// Die Voraussetzungen sind die von Autocorrelation.
func PACF(values []float64, maxLag int) ([]float64, error) {
	acf, err := Autocorrelation(values, maxLag)
	if err != nil {
		return nil, err
	}
	n := len(acf)
	pacf := make([]float64, n)
	pacf[0] = 1
	if n == 1 {
		return pacf, nil
	}

	// Durbin-Levinson: phi hält die AR-Koeffizienten der aktuellen Ordnung,
	// v die verbleibende Fehlervarianz (v_0 = ρ̂(0) = 1).
	phi := make([]float64, n)
	v := acf[0]
	for k := 1; k < n; k++ {
		acc := acf[k]
		for j := 1; j < k; j++ {
			acc -= phi[j] * acf[k-j]
		}
		if v <= 0 {
			return nil, errors.New("partielle autokorrelation nicht definiert (singuläre Yule-Walker-Matrix)")
		}
		pacf[k] = acc / v
		if !IsFinite(pacf[k]) {
			return nil, fmt.Errorf("partielle autokorrelation an lag %d nicht endlich", k)
		}
		// Koeffizienten auf Ordnung k aktualisieren (alte Werte von phi[j]
		// für j < k werden benötigt, daher erst in ein temporäres Feld schreiben).
		updated := make([]float64, n)
		copy(updated, phi)
		for j := 1; j < k; j++ {
			updated[j] = phi[j] - pacf[k]*phi[k-j]
		}
		updated[k] = pacf[k]
		phi = updated
		v *= 1 - pacf[k]*pacf[k]
	}
	return pacf, nil
}

// LjungBoxTest prüft mit der Ljung-Box-Statistik die Nullhypothese, dass die
// Autokorrelationen der ersten lags Lags null sind (unseriell verteilte
// Beobachtungen). Der p-Wert stammt aus der Chi-Quadrat-Verteilung mit lags
// Freiheitsgraden. lags muss zwischen 1 und n−1 liegen.
func LjungBoxTest(values []float64, lags int) (LjungBoxResult, error) {
	if err := checkTimeSeries(values, 3); err != nil {
		return LjungBoxResult{}, err
	}
	n := len(values)
	if lags < 1 || lags >= n {
		return LjungBoxResult{}, fmt.Errorf("ungültige lag-zahl %d (erlaubt: 1 bis %d)", lags, n-1)
	}

	acf, err := Autocorrelation(values, lags)
	if err != nil {
		return LjungBoxResult{}, err
	}
	q := 0.0
	for k := 1; k <= lags; k++ {
		q += acf[k] * acf[k] / float64(n-k)
	}
	q *= float64(n) * float64(n+2)

	return LjungBoxResult{
		Lags:   lags,
		Q:      q,
		PValue: distuv.ChiSquared{K: float64(lags)}.Survival(q),
	}, nil
}
