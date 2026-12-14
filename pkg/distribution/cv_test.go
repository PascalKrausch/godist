package distribution

import (
	"errors"
	"testing"
)

func cvConfigForTest(folds, repeats int) CVConfig {
	return CVConfig{Folds: folds, Repeats: repeats, Seed: 12345}
}

// Weibull-Daten: alle Folds sollten bewertet werden, der Score endlich sein.
func TestCrossValidateWeibull(t *testing.T) {
	data := sampleWeibull(newTestRNG(), 2.0, 3.0, 300)

	res, err := CrossValidate(WeibullFitter{}, data, cvConfigForTest(5, 3))
	if err != nil {
		t.Fatalf("CrossValidate: %v", err)
	}
	if res.Folds != 5 || res.Repeats != 3 || res.Requested != 15 {
		t.Fatalf("unerwartete Dimensionen: %+v", res)
	}
	if res.Scored != 15 || res.Failed != 0 || res.OutOfSupport != 0 {
		t.Fatalf("Scored=%d Failed=%d OutOfSupport=%d; want 15/0/0", res.Scored, res.Failed, res.OutOfSupport)
	}
	if res.Seed != 12345 {
		t.Errorf("Seed = %d, want 12345", res.Seed)
	}
	if res.MeanLogScore == nil || res.SDLogScore == nil {
		t.Fatal("MeanLogScore/SDLogScore fehlen")
	}
	if !IsFinite(*res.MeanLogScore) || *res.SDLogScore < 0 {
		t.Errorf("ungültige Scores: mean=%v sd=%v", *res.MeanLogScore, *res.SDLogScore)
	}
}

// Fester Seed muss identische Ergebnisse liefern (Reproduzierbarkeit).
func TestCrossValidateDeterministicWithSeed(t *testing.T) {
	data := sampleNormal(newTestRNG(), 5, 2, 200)
	cfg := cvConfigForTest(4, 2)

	r1, err := CrossValidate(NormalFitter{}, data, cfg)
	if err != nil {
		t.Fatalf("CrossValidate 1: %v", err)
	}
	r2, err := CrossValidate(NormalFitter{}, data, cfg)
	if err != nil {
		t.Fatalf("CrossValidate 2: %v", err)
	}
	if r1.MeanLogScore == nil || r2.MeanLogScore == nil {
		t.Fatal("MeanLogScore fehlt")
	}
	if *r1.MeanLogScore != *r2.MeanLogScore {
		t.Errorf("MeanLogScore unterscheidet sich: %v vs %v", *r1.MeanLogScore, *r2.MeanLogScore)
	}
	if r1.Scored != r2.Scored {
		t.Errorf("Scored unterscheidet sich: %d vs %d", r1.Scored, r2.Scored)
	}
}

// Seed 0 wird intern ersetzt und als wirksamer Seed gemeldet.
func TestCrossValidateRandomSeed(t *testing.T) {
	data := sampleWeibull(newTestRNG(), 1.5, 2.0, 200)
	cfg := cvConfigForTest(3, 2)
	cfg.Seed = 0
	res, err := CrossValidate(WeibullFitter{}, data, cfg)
	if err != nil {
		t.Fatalf("CrossValidate: %v", err)
	}
	if res.Seed == 0 {
		t.Error("Seed wurde nicht intern erzeugt")
	}
}

func TestCrossValidateRejectsInvalidConfig(t *testing.T) {
	data := sampleWeibull(newTestRNG(), 2, 3, 100)

	cases := []CVConfig{
		{Folds: 1, Repeats: 1, Seed: 1},
		{Folds: 0, Repeats: 1, Seed: 1},
		{Folds: 5, Repeats: 0, Seed: 1},
		{Folds: 5, Repeats: -1, Seed: 1},
		{Folds: 200, Repeats: 1, Seed: 1},              // n <= folds
		{Folds: 5, Repeats: MaxCVTasks/5 + 1, Seed: 1}, // folds*repeats > MaxCVTasks
	}
	for i, cfg := range cases {
		if _, err := CrossValidate(WeibullFitter{}, data, cfg); err == nil {
			t.Errorf("Fall %d: erwarteter Fehler", i)
		}
	}
	if _, err := CrossValidate(nil, data, cvConfigForTest(5, 1)); err == nil {
		t.Error("erwarteter Fehler bei nil-Fitter")
	}
	if _, err := CrossValidate(WeibullFitter{}, nil, cvConfigForTest(5, 1)); err == nil {
		t.Error("erwarteter Fehler bei leeren Daten")
	}
}

// stubFitter liefert eine feste Verteilung mit endlichem Träger; Holdout-Werte
// außerhalb des Trägers müssen als OutOfSupport gezählt werden, nicht kaschiert.
type stubFitter struct {
	dist ContinuousDistribution
	err  error
}

func (s stubFitter) Fit([]float64) (ContinuousDistribution, error) { return s.dist, s.err }
func (s stubFitter) Name() string                                  { return "stub" }

func TestCrossValidateOutOfSupport(t *testing.T) {
	// Daten in [0, 1], Modell nur auf [0, 0.5] gestützt: Holdout-Punkte > 0.5
	// liegen außerhalb des Trägers.
	data := make([]float64, 0, 120)
	for i := 0; i < 120; i++ {
		data = append(data, float64(i)/119.0)
	}
	fitter := stubFitter{dist: Beta{Alpha: 2, Beta: 2, Min: 0, Max: 0.5}}

	res, err := CrossValidate(fitter, data, cvConfigForTest(4, 2))
	if err != nil {
		t.Fatalf("CrossValidate: %v", err)
	}
	if res.OutOfSupport == 0 {
		t.Error("erwartet OutOfSupport > 0 für Holdout außerhalb des Trägers")
	}
	if res.Scored+res.Failed+res.OutOfSupport != res.Requested {
		t.Errorf("Zählung stimmt nicht: %+v", res)
	}
}

func TestCrossValidateFitFailure(t *testing.T) {
	data := sampleWeibull(newTestRNG(), 2.0, 3.0, 200)
	fitter := stubFitter{err: errors.New("fit boom")}

	res, err := CrossValidate(fitter, data, cvConfigForTest(3, 2))
	if err != nil {
		t.Fatalf("CrossValidate: %v", err)
	}
	if res.Failed != res.Requested || res.Scored != 0 {
		t.Errorf("Failed=%d Scored=%d, want %d/0", res.Failed, res.Scored, res.Requested)
	}
	if res.MeanLogScore != nil {
		t.Error("MeanLogScore sollte bei null bewerteten Folds fehlen")
	}
}
