package distribution

import (
	"math"
	"math/rand/v2"
	"sync/atomic"
	"testing"
)

// meanStat ist eine einfache Teststatistik für den Block-Bootstrap.
func meanStat(sample []float64) float64 {
	sum := 0.0
	for _, v := range sample {
		sum += v
	}
	return sum / float64(len(sample))
}

func TestCircularBlockSampleRotation(t *testing.T) {
	// Eindeutige Werte: Bei blockLen >= n besteht die Stichprobe aus genau
	// einem Block und ist daher eine zyklische Rotation der Eingabe.
	data := []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
	out := CircularBlockSample(data, len(data), rand.New(rand.NewPCG(7, 9)))
	if len(out) != len(data) {
		t.Fatalf("Länge = %d, want %d", len(out), len(data))
	}
	// out[0] identifiziert den Start eindeutig; danach muss out die Eingabe
	// rotiert fortsetzen.
	start := -1
	for i, v := range data {
		if v == out[0] {
			start = i
			break
		}
	}
	if start < 0 {
		t.Fatalf("Ausgabewert %g kommt in der Eingabe nicht vor", out[0])
	}
	for i, v := range out {
		if v != data[(start+i)%len(data)] {
			t.Fatalf("Position %d: %g, erwartet Rotation ab Start %d: %g", i, v, start, data[(start+i)%len(data)])
		}
	}
}

func TestCircularBlockSampleTruncatesToN(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5}
	for _, blockLen := range []int{1, 2, 3, 4, 7, 100} {
		out := CircularBlockSample(data, blockLen, rand.New(rand.NewPCG(3, 1)))
		if len(out) != len(data) {
			t.Errorf("blockLen=%d: Länge = %d, want %d", blockLen, len(out), len(data))
		}
		for _, v := range out {
			found := false
			for _, d := range data {
				if v == d {
					found = true
					break
				}
			}
			if !found {
				t.Errorf("blockLen=%d: Wert %g nicht in der Eingabe", blockLen, v)
			}
		}
	}
}

// TestBlockBootstrapCIReproducible: Gleicher Seed muss identische Ergebnisse
// liefern, unabhängig von der Worker-Verteilung.
func TestBlockBootstrapCIReproducible(t *testing.T) {
	data := sampleNormal(newTestRNG(), 0, 1, 300)
	cfg := BlockBootstrapConfig{BlockLength: 10, B: 200, Level: 0.95, Seed: 42}
	first, err := BlockBootstrapCI(data, meanStat, cfg)
	if err != nil {
		t.Fatal(err)
	}
	second, err := BlockBootstrapCI(data, meanStat, cfg)
	if err != nil {
		t.Fatal(err)
	}
	// DurationMs ist eine Messgröße und wird nicht auf Gleichheit geprüft.
	first.DurationMs, second.DurationMs = 0, 0
	if *first != *second {
		t.Errorf("gleicher Seed, andere Ergebnisse:\n%+v\n%+v", first, second)
	}
	if first.Method != "circular-block" || first.Replicates != 200 || first.Failed != 0 {
		t.Errorf("unerwartete Metadaten: %+v", first)
	}
	if !(first.Lo <= first.Mean && first.Mean <= first.Hi) || first.Lo >= first.Hi {
		t.Errorf("ungültiges Intervall: mean=%g [%g, %g]", first.Mean, first.Lo, first.Hi)
	}
}

// TestBlockBootstrapCISeedZero: Seed 0 wird intern ersetzt und im Ergebnis
// dokumentiert.
func TestBlockBootstrapCISeedZero(t *testing.T) {
	data := sampleNormal(newTestRNG(), 0, 1, 100)
	res, err := BlockBootstrapCI(data, meanStat, BlockBootstrapConfig{BlockLength: 5, B: 20, Level: 0.9, Seed: 0})
	if err != nil {
		t.Fatal(err)
	}
	if res.Seed == 0 {
		t.Error("Seed 0 wurde nicht ersetzt")
	}
}

// TestBlockBootstrapStatistikLaenge: stat muss auf jeder Replikatstichprobe
// genau n Werte sehen.
func TestBlockBootstrapStatistikLaenge(t *testing.T) {
	data := sampleNormal(newTestRNG(), 0, 1, 150)
	var bad atomic.Int64
	stat := func(sample []float64) float64 {
		if len(sample) != len(data) {
			bad.Add(1)
		}
		return meanStat(sample)
	}
	_, err := BlockBootstrapCI(data, stat, BlockBootstrapConfig{BlockLength: 7, B: 50, Level: 0.95, Seed: 5})
	if err != nil {
		t.Fatal(err)
	}
	if bad.Load() != 0 {
		t.Errorf("stat bekam %d Stichproben falscher Länge", bad.Load())
	}
}

// TestCircularBlockSampleHugeBlockLength: blockLen weit über n darf weder in
// eine riesige Allokation noch in eine Endlosschleife laufen; das Ergebnis ist
// eine einzelne zyklische Rotation.
func TestCircularBlockSampleHugeBlockLength(t *testing.T) {
	data := []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
	out := CircularBlockSample(data, 1<<40, rand.New(rand.NewPCG(7, 9)))
	if len(out) != len(data) {
		t.Fatalf("Länge = %d, want %d", len(out), len(data))
	}
	start := -1
	for i, v := range data {
		if v == out[0] {
			start = i
			break
		}
	}
	for i, v := range out {
		if v != data[(start+i)%len(data)] {
			t.Fatalf("Position %d: %g, erwartet Rotation ab Start %d", i, v, start)
		}
	}
}

// TestBlockBootstrapCIBlockLengthEins: L = 1 ist zulässig und muss laufen.
func TestBlockBootstrapCIBlockLengthEins(t *testing.T) {
	data := sampleNormal(newTestRNG(), 2, 1, 200)
	res, err := BlockBootstrapCI(data, meanStat, BlockBootstrapConfig{BlockLength: 1, B: 100, Level: 0.95, Seed: 11})
	if err != nil {
		t.Fatal(err)
	}
	if res.Replicates != 100 {
		t.Errorf("Replicates = %d, want 100", res.Replicates)
	}
}

// TestBlockBootstrapCIWiderForDependentData: Bei stark autokorrelierter
// Reihe (AR(1), ρ = 0.9) muss ein Block-Bootstrap mit langen Blöcken ein
// deutlich breiteres Intervall für den Mittelwert liefern als der iid-Fall
// L = 1, der die Abhängigkeit zerstört. Theoretisch wächst die Varianz um
// den Faktor (1+ρ)/(1−ρ) ≈ 19, die Intervallbreite also um etwa 4.4.
func TestBlockBootstrapCIWiderForDependentData(t *testing.T) {
	rng := newTestRNG()
	n := 2000
	const rho = 0.9
	x := make([]float64, n)
	x[0] = rng.NormFloat64()
	innov := math.Sqrt(1 - rho*rho)
	for t := 1; t < n; t++ {
		x[t] = rho*x[t-1] + innov*rng.NormFloat64()
	}

	width := func(blockLen int) float64 {
		res, err := BlockBootstrapCI(x, meanStat, BlockBootstrapConfig{BlockLength: blockLen, B: 400, Level: 0.95, Seed: 17})
		if err != nil {
			t.Fatal(err)
		}
		return res.Hi - res.Lo
	}
	iid := width(1)
	block := width(50)
	if block < 2*iid {
		t.Errorf("Intervallbreite Block(L=50) = %.4f, iid(L=1) = %.4f; Block-Bootstrap sollte bei Abhängigkeit deutlich breiter sein", block, iid)
	}
}

func TestBlockBootstrapCIRejectsInvalidInput(t *testing.T) {
	valid := sampleNormal(newTestRNG(), 0, 1, 50)
	cases := []struct {
		name string
		data []float64
		stat func([]float64) float64
		cfg  BlockBootstrapConfig
	}{
		{"nil stat", valid, nil, BlockBootstrapConfig{BlockLength: 5, B: 10, Level: 0.95, Seed: 1}},
		{"leere Daten", nil, meanStat, BlockBootstrapConfig{BlockLength: 5, B: 10, Level: 0.95, Seed: 1}},
		{"konstante Daten", []float64{2, 2, 2, 2, 2}, meanStat, BlockBootstrapConfig{BlockLength: 5, B: 10, Level: 0.95, Seed: 1}},
		{"NaN", []float64{1, math.NaN(), 3, 4, 5, 6}, meanStat, BlockBootstrapConfig{BlockLength: 2, B: 10, Level: 0.95, Seed: 1}},
		{"blockLength 0", valid, meanStat, BlockBootstrapConfig{BlockLength: 0, B: 10, Level: 0.95, Seed: 1}},
		{"B 0", valid, meanStat, BlockBootstrapConfig{BlockLength: 5, B: 0, Level: 0.95, Seed: 1}},
		{"B zu groß", valid, meanStat, BlockBootstrapConfig{BlockLength: 5, B: MaxBlockBootstrapReplicates + 1, Level: 0.95, Seed: 1}},
		{"level 0", valid, meanStat, BlockBootstrapConfig{BlockLength: 5, B: 10, Level: 0, Seed: 1}},
		{"level 1", valid, meanStat, BlockBootstrapConfig{BlockLength: 5, B: 10, Level: 1, Seed: 1}},
		{"alle Fehlschläge", valid, func([]float64) float64 { return math.NaN() }, BlockBootstrapConfig{BlockLength: 5, B: 10, Level: 0.95, Seed: 1}},
	}
	for _, tc := range cases {
		if _, err := BlockBootstrapCI(tc.data, tc.stat, tc.cfg); err == nil {
			t.Errorf("%s: BlockBootstrapCI ohne Fehler", tc.name)
		}
	}
}

// TestBlockBootstrapFailedReplicates: Statistiken mit vereinzelten
// nicht-endlichen Ergebnissen werden als Failed gezählt.
func TestBlockBootstrapFailedReplicates(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 6, 7, 8}
	stat := func(sample []float64) float64 {
		if sample[0] == 1 {
			return math.NaN()
		}
		return meanStat(sample)
	}
	res, err := BlockBootstrapCI(data, stat, BlockBootstrapConfig{BlockLength: 2, B: 30, Level: 0.9, Seed: 13})
	if err != nil {
		t.Fatal(err)
	}
	if res.Failed == 0 || res.Failed+res.Replicates != res.Requested {
		t.Errorf("Replicates=%d Failed=%d Requested=%d", res.Replicates, res.Failed, res.Requested)
	}
}
