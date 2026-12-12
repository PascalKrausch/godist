package cli

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/PascalKrausch/godist/internal/stats"
	"github.com/PascalKrausch/godist/pkg/distribution"
)

// Mit TimeSeriesReport/BlockBootstrapReport/ReturnLevels muss der
// Textbericht die neuen Abschnitte enthalten, ohne sie nicht. JSON muss
// die Felder nur bei gesetzten Reports tragen.
func TestTimeSeriesReportRendering(t *testing.T) {
	lv10, lv100 := 1.5, 2.5
	results := []distribution.FitResult{
		{
			Name: "Normal", Dist: distribution.Normal{Mu: 0, Sigma: 1},
			Metrics:      distribution.FitMetrics{AIC: 10, BIC: 11},
			ReturnLevels: []distribution.ReturnLevel{{Period: 10, Level: &lv10}, {Period: 100, Level: &lv100}},
		},
	}
	ts := &TimeSeriesReport{
		MaxLag: 2,
		ACF:    []float64{1, 0.8, 0.3},
		PACF:   []float64{1, 0.8, -0.05},
		LjungBox: distribution.LjungBoxResult{
			Lags: 2, Q: 12.5, PValue: 0.0019,
		},
	}
	bb := &BlockBootstrapReport{
		Statistic: "mean",
		BlockBootstrapResult: distribution.BlockBootstrapResult{
			Method: "circular-block", BlockLength: 3,
			Requested: 100, Replicates: 100, Failed: 0,
			Level: 0.95, Seed: 7, DurationMs: 1.5,
			Mean: 0.42, Lo: 0.31, Hi: 0.55,
		},
	}

	report := BuildFitReport(results, nil, "test.txt", "", stats.Summary{N: 50}, 0)
	report.TimeSeries = ts
	report.BlockBootstrap = bb

	var buf bytes.Buffer
	if err := WriteTextReport(&buf, report); err != nil {
		t.Fatalf("WriteTextReport: %v", err)
	}
	out := buf.String()
	for _, want := range []string{
		"Time-series diagnostics",
		"Ljung-Box",
		"Block bootstrap (circular-block",
		"Return levels (model-based",
		"T=10",
		"T=100",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("Textbericht enthält %q nicht:\n%s", want, out)
		}
	}

	buf.Reset()
	if err := WriteJSONReport(&buf, report); err != nil {
		t.Fatalf("WriteJSONReport: %v", err)
	}
	var decoded struct {
		TimeSeries     *TimeSeriesReport     `json:"time_series"`
		BlockBootstrap *BlockBootstrapReport `json:"block_bootstrap"`
		Models         []struct {
			ReturnLevels []distribution.ReturnLevel `json:"return_levels"`
		} `json:"models"`
	}
	if err := json.Unmarshal(buf.Bytes(), &decoded); err != nil {
		t.Fatalf("JSON unlesbar: %v", err)
	}
	if decoded.TimeSeries == nil || decoded.TimeSeries.MaxLag != 2 || len(decoded.TimeSeries.ACF) != 3 {
		t.Errorf("time_series = %+v", decoded.TimeSeries)
	}
	if decoded.BlockBootstrap == nil || decoded.BlockBootstrap.Statistic != "mean" || decoded.BlockBootstrap.BlockLength != 3 {
		t.Errorf("block_bootstrap = %+v", decoded.BlockBootstrap)
	}
	if len(decoded.Models) != 1 || len(decoded.Models[0].ReturnLevels) != 2 {
		t.Errorf("models[].return_levels fehlt: %+v", decoded.Models)
	}

	// Ohne die Reports bleiben die Abschnitte weg.
	report.TimeSeries = nil
	report.BlockBootstrap = nil
	report.Models[0].ReturnLevels = nil
	buf.Reset()
	if err := WriteTextReport(&buf, report); err != nil {
		t.Fatalf("WriteTextReport: %v", err)
	}
	out = buf.String()
	for _, absent := range []string{"Time-series diagnostics", "Block bootstrap", "Return levels"} {
		if strings.Contains(out, absent) {
			t.Errorf("Textbericht enthält %q ohne Report:\n%s", absent, out)
		}
	}
	buf.Reset()
	if err := WriteJSONReport(&buf, report); err != nil {
		t.Fatalf("WriteJSONReport: %v", err)
	}
	for _, absent := range []string{"time_series", "block_bootstrap", "return_levels"} {
		if strings.Contains(buf.String(), absent) {
			t.Errorf("JSON enthält %q ohne Report:\n%s", absent, buf.String())
		}
	}
}

// WriteSummary zeigt die neuen Blöcke über SummaryOptions.
func TestWriteSummaryTimeSeriesOptions(t *testing.T) {
	lv := 1.25
	ts := &TimeSeriesReport{
		MaxLag:   2,
		ACF:      []float64{1, 0.7, 0.2},
		PACF:     []float64{1, 0.7, -0.02},
		LjungBox: distribution.LjungBoxResult{Lags: 2, Q: 9.4, PValue: 0.009},
	}
	bb := &BlockBootstrapReport{
		Statistic: "mean",
		BlockBootstrapResult: distribution.BlockBootstrapResult{
			Method: "circular-block", BlockLength: 4,
			Requested: 50, Replicates: 50,
			Level: 0.95, Seed: 3,
			Mean: 1.0, Lo: 0.8, Hi: 1.2,
		},
	}
	opts := SummaryOptions{
		TimeSeries:     ts,
		BlockBootstrap: bb,
		ReturnLevels:   []distribution.ReturnLevel{{Period: 10, Level: &lv}},
	}

	var buf bytes.Buffer
	WriteSummary(&buf, distribution.Normal{Mu: 0, Sigma: 1}, distribution.FitMetrics{AIC: 10, BIC: 11}, "", stats.Summary{N: 50}, 0, opts)
	out := buf.String()
	for _, want := range []string{"Time-series diagnostics", "Ljung-Box", "Block bootstrap", "Return Levels", "T=10"} {
		if !strings.Contains(out, want) {
			t.Errorf("Zusammenfassung enthält %q nicht:\n%s", want, out)
		}
	}
}
