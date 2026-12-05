package distribution

import (
	"reflect"
	"testing"
)

func TestSubsampleDeterministic(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}

	t.Run("maxN <= 0 returns input", func(t *testing.T) {
		for _, maxN := range []int{0, -3} {
			if got := subsampleDeterministic(data, maxN); !reflect.DeepEqual(got, data) {
				t.Errorf("subsampleDeterministic(data, %d) changed the data", maxN)
			}
		}
	})

	t.Run("n <= maxN returns input", func(t *testing.T) {
		if got := subsampleDeterministic(data, 10); !reflect.DeepEqual(got, data) {
			t.Error("subsampleDeterministic(data, len(data)) changed the data")
		}
		if got := subsampleDeterministic(data, 100); !reflect.DeepEqual(got, data) {
			t.Error("subsampleDeterministic(data, >len(data)) changed the data")
		}
	})

	t.Run("evenly spaced selection", func(t *testing.T) {
		// step = 10/5 = 2 -> Indizes 0, 2, 4, 6, 8
		want := []float64{1, 3, 5, 7, 9}
		if got := subsampleDeterministic(data, 5); !reflect.DeepEqual(got, want) {
			t.Errorf("subsampleDeterministic(data, 5) = %v, want %v", got, want)
		}
	})

	t.Run("length and bounds", func(t *testing.T) {
		large := make([]float64, 1000)
		for i := range large {
			large[i] = float64(i)
		}
		got := subsampleDeterministic(large, 7)
		if len(got) != 7 {
			t.Fatalf("len = %d, want 7", len(got))
		}
		for i := 1; i < len(got); i++ {
			if got[i] <= got[i-1] {
				t.Fatalf("subsample not increasing: %v", got)
			}
		}
		if got[0] != large[0] {
			t.Errorf("first element = %v, want %v", got[0], large[0])
		}
	})
}
