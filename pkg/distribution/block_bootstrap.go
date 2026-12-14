package distribution

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"runtime"
	"sync"
	"time"
)

// BlockBootstrapConfig steuert die zirkuläre Block-Bootstrap-Wiederholung.
// Anders als das iid-Bootstrap in BootstrapFit bleiben Blöcke von
// BlockLength aufeinanderfolgenden Beobachtungen erhalten, sodass
// Autokorrelation in der Stichprobe widergespiegelt wird.
type BlockBootstrapConfig struct {
	// BlockLength ist die Länge L jedes resampelten Blocks (>= 1).
	// L = 1 entspricht dem gewöhnlichen nichtparametrischen Bootstrap.
	BlockLength int
	// B ist die Anzahl der Bootstrap-Replikate.
	B int
	// Level ist das Perzentil-Konfidenzniveau in (0, 1).
	Level float64
	// Seed macht den Lauf reproduzierbar. 0 bedeutet: intern erzeugter Seed.
	Seed uint64
}

// BlockBootstrapResult fasst die Bootstrap-Auswertung einer Stichproben-
// Kennzahl zusammen. Mean, Lo und Hi sind Mittelwert und Perzentil-Intervall
// der Replikatwerte.
type BlockBootstrapResult struct {
	Method string `json:"method"`
	// BlockLength ist die wirksame Blocklänge L des Laufs.
	BlockLength int     `json:"block_length"`
	Requested   int     `json:"requested"`
	Replicates  int     `json:"replicates"`
	Failed      int     `json:"failed"`
	Level       float64 `json:"level"`
	Seed        uint64  `json:"seed"`
	DurationMs  float64 `json:"duration_ms,omitempty"`
	Mean        float64 `json:"mean"`
	Lo          float64 `json:"lo"`
	Hi          float64 `json:"hi"`
}

// CircularBlockSample zieht eine Bootstrap-Stichprobe der Länge len(data) aus
// data, indem Blöcke der Länge blockLen mit Zurücklegen gestartet werden
// (zirkulär: ein Block, der über das Ende läuft, wird am Anfang fortgesetzt).
// Die Anzahl der Blöcke ist ceil(n/L); der letzte Block wird auf n gekürzt.
// data darf nicht leer sein und blockLen muss >= 1 sein; kleinere Werte werden
// auf 1 erhöht, Werte größer als n liefern eine einzelne zyklische Rotation.
func CircularBlockSample(data []float64, blockLen int, rng *rand.Rand) []float64 {
	n := len(data)
	if blockLen < 1 {
		blockLen = 1
	}
	out := make([]float64, n)
	for i := 0; i < n; {
		start := rng.IntN(n)
		for j := 0; j < blockLen && i < n; j++ {
			out[i] = data[(start+j)%n]
			i++
		}
	}
	return out
}

// BlockBootstrapCI schätzt ein Perzentil-Konfidenzintervall für die Statistik
// stat unter dem zirkulären Block-Bootstrap. stat wird auf jeder Replikat-
// stichprobe aufgerufen; Replikate mit nicht-endlichem Ergebnis werden als
// fehlgeschlagen gezählt. Die Replikate laufen parallel in einem Worker-Pool
// der Größe GOMAXPROCS; jeder Replicate hat einen eigenen RNG, daher ist der
// Lauf bei festem Seed reproduzierbar.
func BlockBootstrapCI(values []float64, stat func([]float64) float64, cfg BlockBootstrapConfig) (*BlockBootstrapResult, error) {
	if stat == nil {
		return nil, errors.New("block-bootstrap: stat-funktion fehlt")
	}
	if err := checkTimeSeries(values, 2); err != nil {
		return nil, err
	}
	if cfg.BlockLength < 1 {
		return nil, fmt.Errorf("block-bootstrap: block-length muss >= 1 sein, erhalten: %d", cfg.BlockLength)
	}
	if cfg.B < 1 {
		return nil, errors.New("block-bootstrap: B muss mindestens 1 sein")
	}
	if cfg.B > MaxBlockBootstrapReplicates {
		return nil, fmt.Errorf("block-bootstrap: B=%d überschreitet das Maximum von %d", cfg.B, MaxBlockBootstrapReplicates)
	}
	if cfg.Level <= 0 || cfg.Level >= 1 {
		return nil, errors.New("block-bootstrap: level muss in (0, 1) liegen")
	}

	seed := cfg.Seed
	if seed == 0 {
		seed = RandomBootstrapSeed()
	}

	statVals := make([]float64, cfg.B)
	failed := make([]bool, cfg.B)

	start := time.Now()
	workers := min(runtime.GOMAXPROCS(0), cfg.B)
	jobs := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				rng := rand.New(rand.NewPCG(seed, uint64(i)+1))
				sample := CircularBlockSample(values, cfg.BlockLength, rng)
				statVals[i] = stat(sample)
				failed[i] = !IsFinite(statVals[i])
			}
		}()
	}
	for i := 0; i < cfg.B; i++ {
		jobs <- i
	}
	close(jobs)
	wg.Wait()

	res := &BlockBootstrapResult{
		Method:      "circular-block",
		BlockLength: cfg.BlockLength,
		Requested:   cfg.B,
		Level:       cfg.Level,
		Seed:        seed,
		DurationMs:  float64(time.Since(start)) / float64(time.Millisecond),
	}

	flat := make([]float64, 0, cfg.B)
	for i, v := range statVals {
		if failed[i] {
			res.Failed++
			continue
		}
		res.Replicates++
		flat = append(flat, v)
	}
	if res.Replicates == 0 {
		return nil, errors.New("block-bootstrap: keine erfolgreichen Wiederholungen")
	}

	res.Mean, res.Lo, res.Hi = bootstrapCI(flat, cfg.Level)
	return res, nil
}
