package distribution

import (
	"cmp"
	"errors"
	"runtime"
	"slices"
	"sync"

	"gonum.org/v1/gonum/optimize"
)

const (
	// subsampleThreshold ist die Stichprobengröße, ab der die Multi-Start-Exploration
	// zunächst auf einem deterministischen Subsample läuft, bevor auf den vollen Daten
	// nachoptimiert wird.
	subsampleThreshold = 20_000

	// parallelReduceThreshold ist die Mindestlänge, ab der O(n)-Likelihood-/EM-Schleifen
	// über mehrere Goroutinen aufgeteilt werden.
	parallelReduceThreshold = 50_000
)

// subsampleDeterministic wählt bis zu maxN gleichmäßig über data verteilte Elemente aus.
// Für len(data) <= maxN wird data unverändert zurückgegeben.
func subsampleDeterministic(data []float64, maxN int) []float64 {
	n := len(data)
	if n <= maxN || maxN <= 0 {
		return data
	}
	sub := make([]float64, maxN)
	step := float64(n) / float64(maxN)
	for i := range maxN {
		idx := int(float64(i) * step)
		if idx >= n {
			idx = n - 1
		}
		sub[i] = data[idx]
	}
	return sub
}

// runParallel führt run für jeden Eintrag nebenläufig aus und liefert die Ergebnisse
// in Eingabereihenfolge zurück.
func runParallel[S, T any](starts []S, run func(i int, s S) T) []T {
	out := make([]T, len(starts))
	var wg sync.WaitGroup
	for i, s := range starts {
		wg.Add(1)
		go func(i int, s S) {
			defer wg.Done()
			out[i] = run(i, s)
		}(i, s)
	}
	wg.Wait()
	return out
}

// rankIndices liefert die Indizes gültiger Kandidaten, absteigend nach score sortiert.
// Bei Gleichstand gewinnt der frühere Index.
func rankIndices[T any](cands []T, valid func(T) bool, score func(T) float64) []int {
	order := make([]int, 0, len(cands))
	for i, c := range cands {
		if valid(c) {
			order = append(order, i)
		}
	}
	slices.SortStableFunc(order, func(i, j int) int {
		return cmp.Compare(score(cands[j]), score(cands[i]))
	})
	return order
}

// isBenignOptimizeErr meldet Abbrüche des Optimierers, die keine Nicht-Konvergenz
// bedeuten und daher als Ergebnis weiterverwendet werden dürfen.
func isBenignOptimizeErr(err error) bool {
	return errors.Is(err, optimize.ErrNoProgress) || errors.Is(err, optimize.ErrLinesearcherFailure)
}

// parallelReduce teilt [0, n) bei n >= parallelReduceThreshold deterministisch auf
// Arbeiter auf und führt die Teilergebnisse in fester Indexreihenfolge zusammen.
func parallelReduce[T any](n int, fn func(start, end int) T, combine func([]T) T) T {
	workers := runtime.GOMAXPROCS(0)
	if workers < 2 || n < parallelReduceThreshold {
		return combine([]T{fn(0, n)})
	}
	if maxWorkers := n / parallelReduceThreshold; maxWorkers < workers {
		workers = maxWorkers
	}
	if workers < 2 {
		return combine([]T{fn(0, n)})
	}

	partials := make([]T, workers)
	var wg sync.WaitGroup
	for w := range workers {
		start := w * n / workers
		end := (w + 1) * n / workers
		wg.Add(1)
		go func(w, start, end int) {
			defer wg.Done()
			partials[w] = fn(start, end)
		}(w, start, end)
	}
	wg.Wait()
	return combine(partials)
}
