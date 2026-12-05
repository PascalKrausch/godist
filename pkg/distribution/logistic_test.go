package distribution

import (
	"math"
	"testing"
)

// logisticSample ist ein Datensatz, auf dem der Newton-Solver konvergiert.
func logisticSample() []float64 {
	return []float64{0.5, 1.2, 2.3, 3.1, 4.0, 5.5, 7.0, 8.9, 10.2}
}

func TestLogisticNewtonConverges(t *testing.T) {
	data := logisticSample()
	mean := 0.0
	for _, x := range data {
		mean += x
	}
	mean /= float64(len(data))

	mu, scale, ok := logisticNewton(data, mean, 0)
	if !ok {
		t.Fatal("logisticNewton did not converge")
	}
	if !IsFinite(mu) || !IsFinite(scale) || scale <= 0 {
		t.Fatalf("logisticNewton returned invalid params mu=%v scale=%v", mu, scale)
	}
	if got := math.Abs(logisticScaleScore(data, mu, scale)); got > 1e-6*float64(len(data)) {
		t.Errorf("scale score residual = %v, want ~0", got)
	}
}

func TestLogisticMuForScaleFindsMedianRoot(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	s := 2.0
	lo, hi := data[0], data[len(data)-1]

	mu := logisticMuForScale(data, lo, hi, s, 5.5)

	// An der Lösung gilt Summe tanh((x-mu)/(2s)) = 0; für symmetrische Daten ist mu der Median.
	var g float64
	for _, x := range data {
		g += math.Tanh((x - mu) / (2 * s))
	}
	if math.Abs(g) > 1e-8 {
		t.Errorf("sum tanh((x-mu)/2s) = %v at mu=%v, want ~0", g, mu)
	}
	if mu < lo || mu > hi {
		t.Errorf("mu = %v outside [%v, %v]", mu, lo, hi)
	}
}

func TestLogisticScaleScore(t *testing.T) {
	data := logisticSample()

	dist, err := LogisticFitter{}.Fit(data)
	if err != nil {
		t.Fatalf("Fit() error = %v", err)
	}
	l, ok := dist.(Logistic)
	if !ok {
		t.Fatalf("Fit() returned %T, want Logistic", dist)
	}

	if got := logisticScaleScore(data, l.Mu, l.Scale); math.Abs(got) > 1e-6*float64(len(data)) {
		t.Errorf("logisticScaleScore at fitted params = %v, want ~0", got)
	}

	// Für eine viel zu kleine Skale muss die Score-Gleichung positiv sein
	// (alle z·tanh(z/2) dominieren), für eine große Skale negativ.
	if got := logisticScaleScore(data, l.Mu, l.Scale*1e-3); got <= 0 {
		t.Errorf("logisticScaleScore with tiny scale = %v, want > 0", got)
	}
	if got := logisticScaleScore(data, l.Mu, l.Scale*1e3); got >= 0 {
		t.Errorf("logisticScaleScore with huge scale = %v, want < 0", got)
	}
}

func TestLogisticBisectFallback(t *testing.T) {
	data := logisticSample()

	lo, hi := data[0], data[len(data)-1]
	spread := hi - lo
	mean := 0.0
	for _, x := range data {
		mean += x
	}
	mean /= float64(len(data))
	var variance float64
	for _, x := range data {
		variance += (x - mean) * (x - mean)
	}
	sd := math.Sqrt(variance / float64(len(data)))

	mu, scale := logisticBisect(data, lo, hi, spread, mean, sd)

	if !IsFinite(mu) || !IsFinite(scale) || scale <= 0 {
		t.Fatalf("logisticBisect returned invalid params mu=%v scale=%v", mu, scale)
	}
	// Die Lösung muss die beiden Score-Gleichungen näherungsweise erfüllen.
	var gMu float64
	for _, x := range data {
		gMu += math.Tanh((x - mu) / (2 * scale))
	}
	if math.Abs(gMu) > 1e-6*float64(len(data)) {
		t.Errorf("mu-score residual = %v, want ~0", gMu)
	}
	if got := logisticScaleScore(data, mu, scale); math.Abs(got) > 1e-6*float64(len(data)) {
		t.Errorf("scale-score residual = %v, want ~0", got)
	}
}
