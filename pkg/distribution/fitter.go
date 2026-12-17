package distribution

import (
	"errors"
	"math"
	"sync"
	"time"
)

// leftCDFer ist eine optionale Schnittstelle für Verteilungen mit Sprungstellen in der CDF
// (z. B. ZeroInflated), bei denen F(x-) != F(x) gelten kann.
type leftCDFer interface {
	cdfLeft(x float64) float64
}

// EvaluateFit berechnet alle Gütemetriken für eine beliebige ContinuousDistribution.
func EvaluateFit(dist ContinuousDistribution, data []float64) (FitMetrics, error) {
	cleaned := CleanDataWithZero(data)
	n := len(cleaned)
	if n == 0 {
		return FitMetrics{Converged: false}, ErrEmptyData
	}

	// Sortierte Kopie für empirische CDF (KS-Test / RMSE) erstellen
	sortedData := SortedCopy(cleaned)
	return evaluateFitSorted(dist, sortedData, len(data)-n)
}

func evaluateFitSorted(dist ContinuousDistribution, sortedData []float64, discarded int) (FitMetrics, error) {
	n := len(sortedData)
	if n == 0 {
		return FitMetrics{Converged: false}, ErrEmptyData
	}

	k := float64(freeParamCount(dist))
	nFloat := float64(n)
	leftCDF, hasJumps := dist.(leftCDFer)

	type evalChunk struct {
		ll     float64
		ks     float64
		sse    float64
		ad     float64
		cvm    float64
		failed bool
	}

	res := parallelReduce(n, func(start, end int) evalChunk {
		// Tie-Grenzen einhalten, damit jede Gruppe gleicher Werte vollständig in einem Chunk liegt.
		if start > 0 {
			for start < n && sortedData[start] == sortedData[start-1] {
				start++
			}
		}
		if end < n {
			for end < n && sortedData[end] == sortedData[end-1] {
				end++
			}
		}

		var c evalChunk
		for i := start; i < end; {
			j := i + 1
			for j < end && sortedData[j] == sortedData[i] {
				j++
			}
			x := sortedData[i]
			logPdf := dist.LogPDF(x)
			if !IsFinite(logPdf) {
				// Außerhalb des Trägers (-Inf), singuläre Dichte (+Inf) oder numerischer Fehler (NaN)
				c.failed = true
				return c
			}
			c.ll += logPdf * float64(j-i)

			ecdfLeft := float64(i) / nFloat
			ecdfRight := float64(j) / nFloat

			modelRight := dist.CDF(x)
			modelLeft := modelRight
			if hasJumps {
				modelLeft = leftCDF.cdfLeft(x)
			}
			if !IsFinite(modelRight) || (hasJumps && !IsFinite(modelLeft)) {
				// Eine nicht-endliche CDF macht KS, RMSE und die GOF-Statistiken
				// bedeutungslos; der Fit gilt als fehlgeschlagen.
				c.failed = true
				return c
			}

			if d := math.Abs(modelLeft - ecdfLeft); d > c.ks {
				c.ks = d
			}
			if d := math.Abs(modelRight - ecdfRight); d > c.ks {
				c.ks = d
			}

			// RMSE gegen die Mitte des ECDF-Sprungs der Gruppe und die Mitte des Modell-Sprungs.
			// Für stetige Werte (j-i == 1) entspricht das Hazens Plotting-Position (i + 0.5) / N.
			ecdfMid := float64(i+j) / (2 * nFloat)
			modelMid := (modelLeft + modelRight) / 2
			err := modelMid - ecdfMid
			c.sse += float64(j-i) * err * err

			// Anderson-Darling- und Cramér-von-Mises-Summen. Jede Beobachtung
			// geht mit ihrem Rang (1-basiert) ein und nutzt die rechtsstetige
			// Modell-CDF F(x); bei Sprüngen (z. B. ZeroInflated) ist das die
			// CDF inklusive Punktmasse. Für die Logarithmen wird F in (0,1)
			// geklemmt, damit durch Rundung entstehende F = 0/1 endliche,
			// aber extreme Beiträge liefern.
			fc := math.Min(math.Max(modelRight, gofClamp), 1-gofClamp)
			lnF := math.Log(fc)
			ln1mF := math.Log1p(-fc)
			for r := i; r < j; r++ {
				rank := float64(r + 1)
				w := 2*rank - 1
				// AD: A² = -n - (1/n)·Σ (2i-1)·[ln F_i + ln(1-F_{n+1-i})];
				// die zweite Summe wird auf den Rang der Beobachtung selbst
				// umgestellt: Σ_k (2n+1-2k)·ln(1-F_k).
				c.ad += w*lnF + (2*nFloat+1-2*rank)*ln1mF
				// CvM: W² = Σ (F_i - (2i-1)/(2n))² + 1/(12n)
				u := w / (2 * nFloat)
				d := fc - u
				c.cvm += d * d
			}
			i = j
		}
		return c
	}, func(chunks []evalChunk) evalChunk {
		var total evalChunk
		for _, c := range chunks {
			if c.failed {
				total.failed = true
				return total
			}
			total.ll += c.ll
			if c.ks > total.ks {
				total.ks = c.ks
			}
			total.sse += c.sse
			total.ad += c.ad
			total.cvm += c.cvm
		}
		return total
	})

	if res.failed {
		return FitMetrics{LogLikelihood: math.Inf(-1), Converged: false}, ErrFitFailed
	}

	// Informationskriterien berechnen (AIC, AICc & BIC)
	aic := 2.0*k - 2.0*res.ll
	aicc := math.NaN()
	if nFloat > k+1 {
		aicc = aic + 2.0*k*(k+1)/(nFloat-k-1)
	}
	bic := k*math.Log(nFloat) - 2.0*res.ll
	rmse := math.Sqrt(res.sse / nFloat)

	return FitMetrics{
		SampleSize:    n,
		Discarded:     discarded,
		LogLikelihood: res.ll,
		AIC:           aic,
		AICc:          aicc,
		BIC:           bic,
		KSStatistic:   res.ks,
		ADStatistic:   -nFloat - res.ad/nFloat,
		CVMStatistic:  res.cvm + 1.0/(12.0*nFloat),
		RMSE:          rmse,
		Converged:     true,
	}, nil
}

// gofClamp begrenzt die Modell-CDF für die Logarithmen der GOF-Statistiken
// auf (0, 1); kleinere Abstände sind numerisch nicht auflösbar.
const gofClamp = 1e-300

// freeParamCounter liefert die Anzahl der tatsächlich geschätzten Parameter (k für AIC/BIC),
// falls diese von Params() abweicht.
type freeParamCounter interface {
	freeParamCount() int
}

// freeParamCount nutzt freeParamCounter, falls implementiert, sonst len(Params()).
func freeParamCount(dist ContinuousDistribution) int {
	if c, ok := dist.(freeParamCounter); ok {
		return c.freeParamCount()
	}
	return len(dist.Params())
}

// ZeroPolicy legt fest, welche Kandidaten bei Nullwerten gewertet werden.
type ZeroPolicy int

const (
	// ZeroFastFail: Verteilungen mit Träger (0, ∞) scheitern bei Nullwerten.
	PolicyFastFail ZeroPolicy = iota
	// PolicyZeroInflated: Nur Zero-Inflated-Varianten; Nullen werden als Punktmasse modelliert.
	// Stetige Kandidaten werden nicht gewertet, da sie auf einem anderen Maß liegen.
	PolicyZeroInflated
)

func SelectBestModel(data []float64) (ContinuousDistribution, FitMetrics, error) {
	return SelectBestModelWithPolicy(data, PolicyFastFail)
}

func SelectBestModelWithPolicy(data []float64, policy ZeroPolicy) (ContinuousDistribution, FitMetrics, error) {
	return SelectBestModelFromFitters(data, candidateFitters(policy))
}

// SelectBestModelFromFitters wählt unter den gegebenen Fittern das Modell mit dem kleinsten AIC.
func SelectBestModelFromFitters(data []float64, fitters []Fitter) (ContinuousDistribution, FitMetrics, error) {
	results, _, err := SelectAllModelsFromFitters(data, fitters)
	if err != nil {
		return nil, FitMetrics{}, err
	}

	if len(results) == 0 {
		return nil, FitMetrics{}, errors.New("kein geeignetes Modell gefunden")
	}

	bestIdx := 0
	bestAIC := results[0].Metrics.AIC
	for i, result := range results {
		if result.Metrics.AIC < bestAIC {
			bestAIC = result.Metrics.AIC
			bestIdx = i
		}
	}

	return results[bestIdx].Dist, results[bestIdx].Metrics, nil
}

func SelectAllModels(data []float64) ([]FitResult, []FitFailure, error) {
	return SelectAllModelsWithPolicy(data, PolicyFastFail)
}

// candidateFitters liefert die Kandidaten für die gewählte Nullwert-Policy.
func candidateFitters(policy ZeroPolicy) []Fitter {
	var fitters []Fitter
	for _, spec := range Catalog() {
		switch {
		case policy != PolicyZeroInflated:
			fitters = append(fitters, spec.Fitter)
		case spec.ZeroInflatable:
			fitters = append(fitters, ZeroInflatedFitter{Base: spec.Fitter})
		}
	}
	return fitters
}

func SelectAllModelsWithPolicy(data []float64, policy ZeroPolicy) ([]FitResult, []FitFailure, error) {
	return SelectAllModelsFromFitters(data, candidateFitters(policy))
}

// SelectAllModelsFromFitters fittet alle gegebenen Fitter parallel und trennt Ergebnisse von Fehlschlägen.
func SelectAllModelsFromFitters(data []float64, fitters []Fitter) ([]FitResult, []FitFailure, error) {
	cleaned := CleanDataWithZero(data)
	sortedData := SortedCopy(cleaned)
	discarded := len(data) - len(cleaned)

	// Jede Verteilung läuft in einer eigenen Goroutine; Slots pro Index halten die Reihenfolge von fitters bei.
	outcomes := make([]fitOutcome, len(fitters))
	var wg sync.WaitGroup
	for i, fitter := range fitters {
		wg.Add(1)
		go func(i int, fitter Fitter) {
			defer wg.Done()
			outcomes[i] = fitOneSorted(fitter, data, sortedData, discarded)
		}(i, fitter)
	}
	wg.Wait()

	var results []FitResult
	var failures []FitFailure
	for _, o := range outcomes {
		if o.failure != nil {
			failures = append(failures, *o.failure)
		} else {
			results = append(results, o.result)
		}
	}

	return results, failures, nil
}

// fitOutcome ist das Ergebnis eines einzelnen Fitters: entweder Result oder Failure.
type fitOutcome struct {
	result  FitResult
	failure *FitFailure
}

// fitOne fittet eine Verteilung und bewertet sie mit EvaluateFit.
func fitOne(fitter Fitter, data []float64) fitOutcome {
	cleaned := CleanDataWithZero(data)
	return fitOneSorted(fitter, data, SortedCopy(cleaned), len(data)-len(cleaned))
}

func fitOneSorted(fitter Fitter, data, sortedData []float64, discarded int) fitOutcome {
	start := time.Now()
	dist, err := fitter.Fit(data)
	if err != nil {
		return fitOutcome{failure: &FitFailure{Name: fitter.Name(), Error: err.Error()}}
	}

	metrics, err := evaluateFitSorted(dist, sortedData, discarded)
	if err != nil {
		return fitOutcome{failure: &FitFailure{Name: fitter.Name(), Error: err.Error()}}
	}
	metrics.Duration = time.Since(start)

	return fitOutcome{result: FitResult{Name: fitter.Name(), Dist: dist, Metrics: metrics}}
}
