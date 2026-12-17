package distribution

import (
	"math"
	"testing"
)

// naiveGOF ist eine Referenzimplementierung der GOF-Statistiken ohne
// Parallelisierung und ohne Tie-Gruppen-Optimierung: jede Beobachtung
// wird einzeln mit ihrem Rang verarbeitet. Sie dient als Abgleich für
// evaluateFitSorted.
func naiveGOF(dist ContinuousDistribution, data []float64) (aicc, ad, cvm float64) {
	cleaned := CleanDataWithZero(data)
	sorted := SortedCopy(cleaned)
	n := float64(len(sorted))
	k := float64(freeParamCount(dist))

	var ll, adSum, cvmSum float64
	for i, x := range sorted {
		rank := float64(i + 1)
		ll += dist.LogPDF(x)

		f := dist.CDF(x)
		fc := math.Min(math.Max(f, gofClamp), 1-gofClamp)
		lnF := math.Log(fc)
		ln1mF := math.Log1p(-fc)
		adSum += (2*rank-1)*lnF + (2*n+1-2*rank)*ln1mF

		u := (2*rank - 1) / (2 * n)
		d := fc - u
		cvmSum += d * d
	}

	aic := 2*k - 2*ll
	if n > k+1 {
		aicc = aic + 2*k*(k+1)/(n-k-1)
	} else {
		aicc = math.NaN()
	}
	ad = -n - adSum/n
	cvm = cvmSum + 1/(12*n)
	return aicc, ad, cvm
}

func assertMetricsMatchNaive(t *testing.T, dist ContinuousDistribution, data []float64) FitMetrics {
	t.Helper()
	m, err := EvaluateFit(dist, data)
	if err != nil {
		t.Fatalf("EvaluateFit: %v", err)
	}
	wantAicc, wantAD, wantCVM := naiveGOF(dist, data)

	if math.IsNaN(wantAicc) {
		if !math.IsNaN(m.AICc) {
			t.Errorf("AICc = %v, want NaN (n <= k+1)", m.AICc)
		}
	} else if math.Abs(m.AICc-wantAicc) > 1e-9*math.Max(1, math.Abs(wantAicc)) {
		t.Errorf("AICc = %v, want %v", m.AICc, wantAicc)
	}

	if math.Abs(m.ADStatistic-wantAD) > 1e-9*math.Max(1, math.Abs(wantAD)) {
		t.Errorf("ADStatistic = %v, want %v", m.ADStatistic, wantAD)
	}
	if math.Abs(m.CVMStatistic-wantCVM) > 1e-9*math.Max(1, math.Abs(wantCVM)) {
		t.Errorf("CVMStatistic = %v, want %v", m.CVMStatistic, wantCVM)
	}
	return m
}

// EvaluateFit muss auf verschiedenen Datensätzen (auch mit Ties und jenseits
// der Parallelisierungs-Schwelle) dieselben Werte wie die naive Referenz liefern.
func TestEvaluateFitGOFMatchesNaive(t *testing.T) {
	rng := newTestRNG()
	weibullData := sampleWeibull(rng, 2.0, 3.0, 300)
	normalData := sampleNormal(rng, 5, 2, 300)

	// Datensatz mit großen Tie-Blöcken (Zero-Inflation).
	ziData := make([]float64, 120_000)
	for i := range ziData {
		if i < 30_000 {
			ziData[i] = 0
		} else {
			ziData[i] = 1.5 + float64(i-30_000)*1e-4
		}
	}

	cases := []struct {
		name string
		dist ContinuousDistribution
		data []float64
	}{
		{"weibull fit on weibull", Weibull{Shape: 2, Scale: 3}, weibullData},
		{"normal fit on normal", Normal{Mu: 5, Sigma: 2}, normalData},
		{"exponential", Exponential{Lambda: 0.5}, weibullData},
		{"zero-inflated with ties", ZeroInflated{Base: Exponential{Lambda: 0.5}, PZero: 0.25}, ziData},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := assertMetricsMatchNaive(t, tc.dist, tc.data)
			if math.IsNaN(m.AICc) {
				t.Error("AICc ist NaN trotz n > k+1")
			}
			if m.ADStatistic < 0 || m.CVMStatistic < 0 {
				t.Errorf("AD = %v, CvM = %v; Statistiken müssen nichtnegativ sein", m.ADStatistic, m.CVMStatistic)
			}
		})
	}
}

// AICc-Korrektur: AICc = AIC + 2k(k+1)/(n-k-1); für n <= k+1 undefiniert (NaN).
func TestEvaluateFitAICcFormula(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}

	m, err := EvaluateFit(Exponential{Lambda: 0.1}, data)
	if err != nil {
		t.Fatalf("EvaluateFit: %v", err)
	}
	k := 1.0
	n := float64(len(data))
	want := m.AIC + 2*k*(k+1)/(n-k-1)
	if math.Abs(m.AICc-want) > 1e-9 {
		t.Errorf("AICc = %v, want %v", m.AICc, want)
	}
	// AICc straft die Parameterzahl stärker ab als AIC: bei k > 0 ist die
	// Korrektur positiv.
	if m.AICc <= m.AIC {
		t.Errorf("AICc = %v sollte größer als AIC = %v sein", m.AICc, m.AIC)
	}
}

// Degenerierter Fall: n <= k+1 muss AICc = NaN liefern, ohne den Fit zu brechen.
// ZeroInflated{Beta} hat k = 5 freie Parameter; mit n = 5 Datenpunkten ist
// die Korrektur nicht definiert.
func TestEvaluateFitAICcUndefined(t *testing.T) {
	ziBeta := ZeroInflated{
		Base:  Beta{Alpha: 2, Beta: 2, Min: 0, Max: 1, boundsEstimated: true},
		PZero: 0.0,
	}
	if k := freeParamCount(ziBeta); k != 5 {
		t.Fatalf("freeParamCount = %d, want 5", k)
	}
	data := []float64{0.1, 0.3, 0.5, 0.7, 0.9}
	m, err := EvaluateFit(ziBeta, data)
	if err != nil {
		t.Fatalf("EvaluateFit: %v", err)
	}
	if !math.IsNaN(m.AICc) {
		t.Errorf("AICc = %v, want NaN für n <= k+1", m.AICc)
	}
	if math.IsNaN(m.ADStatistic) || math.IsNaN(m.CVMStatistic) {
		t.Errorf("AD/CvM dürfen bei n <= k+1 nicht NaN sein: %v / %v", m.ADStatistic, m.CVMStatistic)
	}
}

// Ein schlecht spezifiziertes Modell muss deutlich größere GOF-Statistiken
// liefern als das korrekt spezifizierte Modell auf denselben Daten.
func TestGOFStatisticsRankBadFitWorse(t *testing.T) {
	rng := newTestRNG()
	data := sampleWeibull(rng, 2.0, 3.0, 500)

	goodDist, err := WeibullFitter{}.Fit(data)
	if err != nil {
		t.Fatalf("Weibull fit: %v", err)
	}
	badDist, err := NormalFitter{}.Fit(data)
	if err != nil {
		t.Fatalf("Normal fit: %v", err)
	}

	good, err := EvaluateFit(goodDist, data)
	if err != nil {
		t.Fatalf("EvaluateFit good: %v", err)
	}
	bad, err := EvaluateFit(badDist, data)
	if err != nil {
		t.Fatalf("EvaluateFit bad: %v", err)
	}

	for _, pair := range []struct {
		name      string
		good, bad float64
	}{
		{"KS", good.KSStatistic, bad.KSStatistic},
		{"AD", good.ADStatistic, bad.ADStatistic},
		{"CvM", good.CVMStatistic, bad.CVMStatistic},
	} {
		if !(pair.bad > pair.good) {
			t.Errorf("%s: schlecht passendes Modell (%v) nicht schlechter als gutes (%v)", pair.name, pair.bad, pair.good)
		}
	}
}
