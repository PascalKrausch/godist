package distribution

import (
	"math"
	"testing"
)

func TestSummarize(t *testing.T) {
	t.Run("empty", func(t *testing.T) {
		s := Summarize(nil)
		if s != (SampleSummary{}) {
			t.Errorf("Summarize(nil) = %+v, want zero value", s)
		}
	})

	t.Run("single value", func(t *testing.T) {
		s := Summarize([]float64{5})
		if s.Mean != 5 || s.Min != 5 || s.Max != 5 || s.StdDev != 0 {
			t.Errorf("Summarize({5}) = %+v, want mean=min=max=5, stddev=0", s)
		}
	})

	t.Run("constant data", func(t *testing.T) {
		s := Summarize([]float64{2, 2, 2, 2})
		if s.Mean != 2 || s.StdDev != 0 {
			t.Errorf("Summarize(constant) = %+v, want mean=2, stddev=0", s)
		}
	})

	t.Run("spread", func(t *testing.T) {
		s := Summarize([]float64{1, 2, 3, 4, 5})
		if s.Mean != 3 {
			t.Errorf("Mean = %v, want 3", s.Mean)
		}
		if s.Min != 1 || s.Max != 5 {
			t.Errorf("Min/Max = %v/%v, want 1/5", s.Min, s.Max)
		}
		wantSD := math.Sqrt(2.5) // Stichprobenvarianz von {1..5} = 2.5
		if math.Abs(s.StdDev-wantSD) > 1e-12 {
			t.Errorf("StdDev = %v, want %v", s.StdDev, wantSD)
		}
	})
}
