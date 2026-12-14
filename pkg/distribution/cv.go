package distribution

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"sort"
	"sync"
	"time"
)

// CVConfig steuert die wiederholte K-Fold-Cross-Validation. Repeats ist die
// Anzahl der Wiederholungen mit jeweils neu gewürfelter Fold-Aufteilung;
// Folds die Anzahl der Teilmengen pro Wiederholung. Seed macht den Lauf
// reproduzierbar; 0 bedeutet: intern erzeugter, nicht reproduzierbarer Seed.
// Alle Kandidaten werden bei gleichem Seed und gleichen Daten anhand
// identischer Aufteilungen verglichen.
type CVConfig struct {
	Folds   int
	Repeats int
	Seed    uint64
}

// CVResult fasst die Cross-Validation eines einzelnen Fits zusammen.
// Bewertet wird der mittlere prädiktive Log-Score: pro Fold wird das Modell
// auf den übrigen Daten geschätzt und der mittlere Logarithmus der Dichte
// auf den zurückgehaltenen Beobachtungen gebildet (höher ist besser).
// Folds, deren Fit scheitert, zählen in Failed; Folds, in denen eine
// Testbeobachtung außerhalb des Trägers des Modells liegt (z. B. Daten mit
// geschätzten Trägergrenzen), zählen in OutOfSupport und gehen nicht in den
// Score ein — sie werden nicht numerisch kaschiert.
type CVResult struct {
	Folds        int      `json:"folds"`
	Repeats      int      `json:"repeats"`
	Requested    int      `json:"requested"`
	Scored       int      `json:"scored"`
	Failed       int      `json:"failed"`
	OutOfSupport int      `json:"out_of_support"`
	Seed         uint64   `json:"seed"`
	MeanLogScore *float64 `json:"mean_log_score,omitempty"`
	SDLogScore   *float64 `json:"sd_log_score,omitempty"`
	DurationMs   float64  `json:"duration_ms,omitempty"`
}

// foldStatus beschreibt das Ergebnis eines einzelnen Fold-Durchlaufs.
type foldStatus int

const (
	foldScored       foldStatus = iota // Fit und Holdout-Bewertung erfolgreich
	foldFitFailed                      // Fit auf den Trainingsdaten fehlgeschlagen
	foldOutOfSupport                   // Holdout-Wert außerhalb des Modellträgers
)

// foldOutcome ist das Ergebnis eines Fold-Durchlaufs.
type foldOutcome struct {
	score  float64
	status foldStatus
}

// CrossValidate führt eine wiederholte K-Fold-Cross-Validation für einen
// Fitter aus. Die Tasks (Repeat × Fold) laufen parallel in einem Worker-Pool
// der Größe GOMAXPROCS; jeder Fold hat einen eigenen RNG-Ableger, daher ist
// der Lauf bei festem Seed reproduzierbar.
func CrossValidate(fitter Fitter, data []float64, cfg CVConfig) (*CVResult, error) {
	if fitter == nil {
		return nil, errors.New("cross-validation benötigt einen fitter")
	}
	if cfg.Folds < 2 {
		return nil, errors.New("cross-validation: folds muss mindestens 2 sein")
	}
	if cfg.Repeats < 1 {
		return nil, errors.New("cross-validation: repeats muss mindestens 1 sein")
	}
	if cfg.Repeats > MaxCVTasks/cfg.Folds {
		return nil, fmt.Errorf("cross-validation: folds*repeats überschreitet das Maximum von %d", MaxCVTasks)
	}
	cleaned := CleanDataWithZero(data)
	n := len(cleaned)
	if n == 0 {
		return nil, ErrEmptyData
	}
	if n <= cfg.Folds {
		return nil, errors.New("cross-validation: zu wenige Werte für die gewünschte Fold-Zahl")
	}

	seed := cfg.Seed
	if seed == 0 {
		for {
			if seed = rand.Uint64(); seed != 0 {
				break
			}
		}
	}

	total := cfg.Folds * cfg.Repeats
	outcomes := make([]foldOutcome, total)

	start := time.Now()
	workers := min(runtime.GOMAXPROCS(0), total)
	jobs := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for t := range jobs {
				rep := t / cfg.Folds
				fold := t % cfg.Folds
				outcomes[t] = runCVFold(fitter, cleaned, cfg.Folds, seed, rep, fold)
			}
		}()
	}
	for t := 0; t < total; t++ {
		jobs <- t
	}
	close(jobs)
	wg.Wait()

	res := &CVResult{
		Folds:      cfg.Folds,
		Repeats:    cfg.Repeats,
		Requested:  total,
		Seed:       seed,
		DurationMs: float64(time.Since(start)) / float64(time.Millisecond),
	}

	var scores []float64
	for _, o := range outcomes {
		switch o.status {
		case foldScored:
			res.Scored++
			scores = append(scores, o.score)
		case foldFitFailed:
			res.Failed++
		case foldOutOfSupport:
			res.OutOfSupport++
		}
	}

	if len(scores) > 0 {
		sort.Float64s(scores)
		var sum float64
		for _, s := range scores {
			sum += s
		}
		mean := sum / float64(len(scores))
		res.MeanLogScore = &mean
		if len(scores) > 1 {
			var sq float64
			for _, s := range scores {
				d := s - mean
				sq += d * d
			}
			sd := math.Sqrt(sq / float64(len(scores)-1))
			res.SDLogScore = &sd
		}
	}

	return res, nil
}

// runCVFold führt einen einzelnen Fold aus: wiederholtes Ziehen der Permutation
// über (seed, rep) hält die Aufteilung über alle Modelle hinweg identisch.
func runCVFold(fitter Fitter, cleaned []float64, folds int, seed uint64, rep, fold int) foldOutcome {
	n := len(cleaned)
	rng := rand.New(rand.NewPCG(seed, uint64(rep)+1))
	perm := rng.Perm(n)

	// Fold-Größen: die ersten n%folds Folds erhalten einen Wert mehr.
	base := n / folds
	rem := n % folds
	start := fold*base + min(fold, rem)
	size := base
	if fold < rem {
		size++
	}
	end := start + size

	test := make([]float64, size)
	for i, idx := range perm[start:end] {
		test[i] = cleaned[idx]
	}

	train := make([]float64, 0, n-size)
	for i, idx := range perm {
		if i < start || i >= end {
			train = append(train, cleaned[idx])
		}
	}

	dist, err := fitter.Fit(train)
	if err != nil {
		return foldOutcome{status: foldFitFailed}
	}

	var ll float64
	for _, x := range test {
		lp := dist.LogPDF(x)
		if !IsFinite(lp) {
			return foldOutcome{status: foldOutOfSupport}
		}
		ll += lp
	}
	return foldOutcome{score: ll / float64(len(test)), status: foldScored}
}
