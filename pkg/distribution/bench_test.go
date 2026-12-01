package distribution

import (
	"fmt"
	"math"
	"testing"
)

// benchSizes sind die Stichprobengrößen für alle Benchmarks; evaluation/bench.py nutzt dieselben.
var benchSizes = []int{100, 10_000, 100_000, 1_000_000}

// benchFitters enthält dieselben Verteilungen wie evaluation/compare.py, zusätzlich LogLogistic.
var benchFitters = []Fitter{
	BetaFitter{},
	ExponentialFitter{},
	NormalFitter{},
	GumbelFitter{},
	GEVFitter{},
	GammaFitter{},
	LogNormalFitter{},
	LogLogisticFitter{},
	WeibullFitter{},
	LaplaceFitter{},
	LogisticFitter{},
	RayleighFitter{},
	ParetoFitter{},
	ChiSquareFitter{},
	CauchyFitter{},
	StudentTFitter{},
	SkewNormalFitter{},
	BurrXIIFitter{},
	InverseGaussianFitter{},
	GeneralizedGammaFitter{},
}

// benchData erzeugt exponentialverteilte Daten aus SplitMix64 (Seed 42) per Inversionsmethode.
// evaluation/bench.py (gen_data) implementiert dieselbe Erzeugung, sodass beide Seiten identische Eingaben fitten.
func benchData(n int) []float64 {
	return benchDataProfile("exp", n)
}

type benchProfile struct {
	name string
}

var benchProfiles = []benchProfile{
	{name: "exp"},
	{name: "normal"},
	{name: "smallscale"},
	{name: "heavy"},
	{name: "posnormal"},
	{name: "shiftednormal"},
}

// benchDataProfile erzeugt deterministische Testdaten aus SplitMix64 (Seed 42) für
// verschiedene Verteilungsstrukturen:
//   - "exp":           Exp(1), rechtsschief, positiv
//   - "normal":        N(0, 1), symmetrisch, mit Negativwerten (Box-Muller)
//   - "smallscale":    N(1, 0.002), positiv, kleine Skala (analog zu realen Messdaten wie density)
//   - "heavy":         Pareto(1, 1.5), positiv, schwere Ränder (unendliche Varianz)
//   - "posnormal":     N(6, 1), positiv, normale Streuung
//   - "shiftednormal": N(100, 1), positiv, hohe Lage bei σ=1 (kleiner Variationskoeffizient)
func benchDataProfile(profile string, n int) []float64 {
	const (
		seed        uint64 = 42
		goldenGamma uint64 = 0x9E3779B97F4A7C15
	)
	nextU := func(state *uint64) float64 {
		*state += goldenGamma
		z := *state
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
		z = (z ^ (z >> 27)) * 0x94D049BB133111EB
		z ^= z >> 31
		return (float64(z>>11) + 0.5) / (1 << 53)
	}

	data := make([]float64, n)
	state := seed
	switch profile {
	case "exp":
		for i := range data {
			data[i] = -math.Log(nextU(&state))
		}
	case "normal", "smallscale", "posnormal", "shiftednormal":
		scale := 1.0
		shift := 0.0
		switch profile {
		case "smallscale":
			shift, scale = 1.0, 0.002
		case "posnormal":
			shift, scale = 6.0, 1.0
		case "shiftednormal":
			shift, scale = 100.0, 1.0
		}
		for i := 0; i < n; {
			u1 := nextU(&state)
			u2 := nextU(&state)
			r := math.Sqrt(-2 * math.Log(u1))
			theta := 2 * math.Pi * u2
			data[i] = shift + scale*(r*math.Cos(theta))
			i++
			if i < n {
				data[i] = shift + scale*(r*math.Sin(theta))
				i++
			}
		}
	case "heavy":
		for i := range data {
			data[i] = math.Pow(nextU(&state), -1.0/1.5)
		}
	default:
		panic("unbekanntes Benchmark-Profil: " + profile)
	}
	return data
}

func TestBenchDataReference(t *testing.T) {
	// Referenzwerte aus evaluation/bench.py (gen_data); sichern die Übereinstimmung mit der Python-Seite.
	want := []float64{0.29899262457387227, 1.8331416651510681, 1.2779741607346153}
	got := benchData(len(want))
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-12 {
			t.Fatalf("benchData[%d] = %.17g, want %.17g", i, got[i], want[i])
		}
	}
}

func BenchmarkFit(b *testing.B) {
	for _, n := range benchSizes {
		data := benchData(n)
		for _, f := range benchFitters {
			b.Run(fmt.Sprintf("%s/n=%d", f.Name(), n), func(b *testing.B) {
				// Einzelne Fitter dürfen auf degenerierten Datensätzen scheitern
				// (z. B. BurrXII läuft bei exponentiellen Daten an die Formgrenze);
				// der Benchmark wird dann übersprungen statt abgebrochen.
				if _, err := f.Fit(data); err != nil {
					b.Skipf("%s fit failed: %v", f.Name(), err)
				}
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					if _, err := f.Fit(data); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// BenchmarkFitProfiles misst einzelne Fitter auf nicht-exponentiellen Datenstrukturen
// (normalverteilt, kleinskaliert, schwere Ränder) bei n = 10_000.
func BenchmarkFitProfiles(b *testing.B) {
	const n = 10_000
	for _, p := range benchProfiles {
		if p.name == "exp" {
			continue
		}
		data := benchDataProfile(p.name, n)
		for _, f := range benchFitters {
			b.Run(fmt.Sprintf("%s/%s/n=%d", p.name, f.Name(), n), func(b *testing.B) {
				if _, err := f.Fit(data); err != nil {
					b.Skipf("%s fit failed on %s: %v", f.Name(), p.name, err)
				}
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					if _, err := f.Fit(data); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// BenchmarkSelectAllModels entspricht Fit plus Gütemetriken für alle Modelle; Vergleich zu AllModels in SciPy.
func BenchmarkSelectAllModels(b *testing.B) {
	for _, p := range benchProfiles {
		for _, n := range benchSizes {
			data := benchDataProfile(p.name, n)
			b.Run(fmt.Sprintf("%s/n=%d", p.name, n), func(b *testing.B) {
				b.ReportAllocs()
				var okCount, failCount int
				for i := 0; i < b.N; i++ {
					results, failures, err := SelectAllModels(data)
					if err != nil {
						b.Fatal(err)
					}
					okCount = len(results)
					failCount = len(failures)
				}
				b.ReportMetric(float64(okCount), "fits_ok")
				b.ReportMetric(float64(failCount), "fits_fail")
			})
		}
	}
}

// selectAllModelsSequential ist die sequenzielle Referenzimplementierung für den Crossover-Benchmark.
func selectAllModelsSequential(data []float64) ([]FitResult, []FitFailure, error) {
	fitters := []Fitter{
		WeibullFitter{}, LogNormalFitter{}, LogLogisticFitter{}, GammaFitter{}, NormalFitter{}, BetaFitter{},
		ExponentialFitter{}, GumbelFitter{}, GEVFitter{}, RayleighFitter{}, LaplaceFitter{}, LogisticFitter{},
		BurrXIIFitter{}, ParetoFitter{}, ChiSquareFitter{}, CauchyFitter{}, StudentTFitter{}, SkewNormalFitter{}, InverseGaussianFitter{},
		GeneralizedGammaFitter{},
	}
	var results []FitResult
	var failures []FitFailure
	for _, fitter := range fitters {
		o := fitOne(fitter, data)
		if o.failure != nil {
			failures = append(failures, *o.failure)
		} else {
			results = append(results, o.result)
		}
	}
	return results, failures, nil
}

// BenchmarkCrossover vergleicht sequenziell und parallel über Stichprobengrößen, um den Schwellenwert zu finden.
func BenchmarkCrossover(b *testing.B) {
	sizes := []int{10, 20, 30, 50, 100, 200, 500, 1_000, 5_000, 10_000, 50_000, 100_000, 500_000, 1_000_000}
	for _, n := range sizes {
		data := benchData(n)
		b.Run(fmt.Sprintf("seq/n=%d", n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				if _, _, err := selectAllModelsSequential(data); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(fmt.Sprintf("par/n=%d", n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				if _, _, err := SelectAllModels(data); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
