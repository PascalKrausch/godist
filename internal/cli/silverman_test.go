package cli

import (
	"bytes"
	"strings"
	"testing"
)

func TestWriteSilvermanSection(t *testing.T) {
	t.Run("nil report writes nothing", func(t *testing.T) {
		var buf bytes.Buffer
		writeSilvermanSection(&buf, nil)
		if buf.Len() != 0 {
			t.Errorf("writeSilvermanSection(nil) wrote %q, want empty output", buf.String())
		}
	})

	t.Run("report is rendered", func(t *testing.T) {
		report := &SilvermanReport{
			Modes:              2,
			CriticalBandwidth:  0.35,
			ReferenceBandwidth: 0.5,
			BandwidthRatio:     0.7,
			PValue:             0.031,
			Simulations:        1000,
			Seed:               42,
		}
		var buf bytes.Buffer
		writeSilvermanSection(&buf, report)
		out := buf.String()

		for _, want := range []string{
			"höchstens 2 Modi",
			"Kritische Bandbreite:",
			"Silverman-Referenz:",
			"p-value:",
			"1000 Simulationen",
			"Seed 42",
		} {
			if !strings.Contains(out, want) {
				t.Errorf("output does not contain %q:\n%s", want, out)
			}
		}
	})
}
