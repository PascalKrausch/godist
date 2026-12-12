package main

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestRunACFTextOutput(t *testing.T) {
	path := writeSampleFile(t)

	code, stdout, stderr := runCLI(t, "fit", path, "-acf", "-acf-maxlag=5")
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	for _, want := range []string{
		"Time-series diagnostics",
		"Lag",
		"ACF",
		"PACF",
		"Ljung-Box",
	} {
		if !strings.Contains(stdout, want) {
			t.Errorf("stdout enthält %q nicht:\n%s", want, stdout)
		}
	}
}

func TestRunACFJSONOutput(t *testing.T) {
	path := writeSampleFile(t)

	code, stdout, stderr := runCLI(t, "fit", path, "-all", "-format=json", "-acf", "-acf-maxlag=5")
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	var report struct {
		TimeSeries *struct {
			MaxLag int       `json:"max_lag"`
			ACF    []float64 `json:"acf"`
			PACF   []float64 `json:"pacf"`
			LB     struct {
				Lags   int     `json:"lags"`
				Q      float64 `json:"q"`
				PValue float64 `json:"p_value"`
			} `json:"ljung_box"`
		} `json:"time_series"`
	}
	if err := json.Unmarshal([]byte(stdout), &report); err != nil {
		t.Fatalf("stdout ist kein JSON: %v", err)
	}
	ts := report.TimeSeries
	if ts == nil {
		t.Fatalf("time_series fehlt in JSON:\n%s", stdout)
	}
	// n=10 → wirksamer Max-Lag = min(5, (10-1)/2=4) = 4, Arrays Länge 5.
	if ts.MaxLag != 4 {
		t.Errorf("max_lag = %d, want 4 (Obergrenze (n-1)/2)", ts.MaxLag)
	}
	if len(ts.ACF) != ts.MaxLag+1 || len(ts.PACF) != ts.MaxLag+1 {
		t.Errorf("acf/pacf Länge = %d/%d, want %d", len(ts.ACF), len(ts.PACF), ts.MaxLag+1)
	}
	if ts.ACF[0] != 1 || ts.PACF[0] != 1 {
		t.Errorf("Lag-0-Platzhalter falsch: acf[0]=%v pacf[0]=%v", ts.ACF[0], ts.PACF[0])
	}
	if ts.LB.Lags != ts.MaxLag || ts.LB.Q < 0 || ts.LB.PValue < 0 || ts.LB.PValue > 1 {
		t.Errorf("ljung_box ungültig: %+v", ts.LB)
	}
}

func TestRunBlockBootstrapJSONOutput(t *testing.T) {
	path := writeSampleFile(t)

	code, stdout, stderr := runCLI(t, "fit", path, "-format=json", "-block-bootstrap=40", "-block-length=3", "-block-ci=0.9", "-block-seed=7")
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	var report struct {
		BB *struct {
			Method      string  `json:"method"`
			Statistic   string  `json:"statistic"`
			BlockLength int     `json:"block_length"`
			Requested   int     `json:"requested"`
			Replicates  int     `json:"replicates"`
			Failed      int     `json:"failed"`
			Level       float64 `json:"level"`
			Seed        uint64  `json:"seed"`
			Mean        float64 `json:"mean"`
			Lo          float64 `json:"lo"`
			Hi          float64 `json:"hi"`
		} `json:"block_bootstrap"`
	}
	if err := json.Unmarshal([]byte(stdout), &report); err != nil {
		t.Fatalf("stdout ist kein JSON: %v", err)
	}
	bb := report.BB
	if bb == nil {
		t.Fatalf("block_bootstrap fehlt in JSON:\n%s", stdout)
	}
	if bb.Method != "circular-block" || bb.Statistic != "mean" {
		t.Errorf("method/statistic = %q/%q", bb.Method, bb.Statistic)
	}
	if bb.BlockLength != 3 || bb.Requested != 40 || bb.Replicates != 40 || bb.Failed != 0 {
		t.Errorf("block_bootstrap Zählwerte = %+v", bb)
	}
	if bb.Level != 0.9 || bb.Seed != 7 {
		t.Errorf("level/seed = %v/%d, want 0.9/7", bb.Level, bb.Seed)
	}
	if bb.Lo > bb.Mean || bb.Mean > bb.Hi {
		t.Errorf("Intervall ungeordnet: lo=%v mean=%v hi=%v", bb.Lo, bb.Mean, bb.Hi)
	}
}

func TestRunBlockBootstrapAutoBlockLength(t *testing.T) {
	path := writeSampleFile(t) // n = 10 → ceil(10^(1/3)) = 3

	code, stdout, stderr := runCLI(t, "fit", path, "-format=json", "-block-bootstrap=10", "-block-seed=1")
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	var report struct {
		BB *struct {
			BlockLength int `json:"block_length"`
		} `json:"block_bootstrap"`
	}
	if err := json.Unmarshal([]byte(stdout), &report); err != nil {
		t.Fatalf("stdout ist kein JSON: %v", err)
	}
	if report.BB == nil || report.BB.BlockLength != 3 {
		t.Errorf("block_length = %+v, want auto = 3 (ceil(n^(1/3)))", report.BB)
	}
}

func TestRunReturnPeriodsJSONOutput(t *testing.T) {
	path := writeSampleFile(t)

	code, stdout, stderr := runCLI(t, "fit", path, "-all", "-format=json", "-return-periods=100,10,10", "-return-model=all", "-include=weibull,gamma")
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	var report struct {
		Models []struct {
			Name         string `json:"name"`
			ReturnLevels []struct {
				Period float64  `json:"period"`
				Level  *float64 `json:"level"`
			} `json:"return_levels"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(stdout), &report); err != nil {
		t.Fatalf("stdout ist kein JSON: %v", err)
	}
	if len(report.Models) == 0 {
		t.Fatal("keine Modelle im JSON")
	}
	for _, m := range report.Models {
		if len(m.ReturnLevels) != 2 {
			t.Fatalf("%s: return_levels = %d Einträge, want 2 (dedupliziert)", m.Name, len(m.ReturnLevels))
		}
		if m.ReturnLevels[0].Period != 10 || m.ReturnLevels[1].Period != 100 {
			t.Errorf("%s: Perioden = %v, %v; want sortiert 10, 100", m.Name, m.ReturnLevels[0].Period, m.ReturnLevels[1].Period)
		}
		if m.ReturnLevels[0].Level == nil || m.ReturnLevels[1].Level == nil {
			t.Errorf("%s: level = nil, want endliche Return Levels", m.Name)
		}
		if *m.ReturnLevels[0].Level >= *m.ReturnLevels[1].Level {
			t.Errorf("%s: Return Level nicht monoton in T: T=10 → %v, T=100 → %v", m.Name, *m.ReturnLevels[0].Level, *m.ReturnLevels[1].Level)
		}
	}
}

func TestRunWithoutTimeSeriesFlagsHasNoSections(t *testing.T) {
	path := writeSampleFile(t)

	code, stdout, _ := runCLI(t, "fit", path)
	if code != 0 {
		t.Fatalf("exit = %d", code)
	}
	for _, absent := range []string{"Time-series diagnostics", "Block bootstrap", "Return levels", "Return Levels"} {
		if strings.Contains(stdout, absent) {
			t.Errorf("ohne Flags darf %q nicht erscheinen:\n%s", absent, stdout)
		}
	}

	code, stdout, _ = runCLI(t, "fit", path, "-all", "-format=json")
	if code != 0 {
		t.Fatalf("exit = %d", code)
	}
	for _, absent := range []string{"time_series", "block_bootstrap", "return_levels"} {
		if strings.Contains(stdout, absent) {
			t.Errorf("JSON ohne Flags darf %q nicht enthalten:\n%s", absent, stdout)
		}
	}
}

func TestACFWarnsOnDiscardedValues(t *testing.T) {
	path := writeFile(t, "d.txt", "1.5\nabc\n2.5\n3.1\n4.2\n2.2\n1.8\n3.3\n2.4\n1.9\n")

	code, _, stderr := runCLI(t, "fit", path, "-acf")
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	if !strings.Contains(stderr, "äquidistante") {
		t.Errorf("stderr ohne Warnung zu verworfenen Werten:\n%s", stderr)
	}
}

func TestTimeSeriesFlagValidation(t *testing.T) {
	path := writeSampleFile(t)
	tests := []struct {
		name string
		args []string
	}{
		{"acf-maxlag ohne acf", []string{"fit", path, "-acf-maxlag=5"}},
		{"acf mit plot", []string{"fit", path, "-all", "-format=plot", "-acf"}},
		{"acf-maxlag null", []string{"fit", path, "-acf", "-acf-maxlag=0"}},
		{"block-length ohne bootstrap", []string{"fit", path, "-block-length=5"}},
		{"block-ci ohne bootstrap", []string{"fit", path, "-block-ci=0.9"}},
		{"block-seed ohne bootstrap", []string{"fit", path, "-block-seed=3"}},
		{"block-bootstrap negativ", []string{"fit", path, "-block-bootstrap=-1"}},
		{"block-length negativ", []string{"fit", path, "-block-bootstrap=10", "-block-length=-2"}},
		{"block-ci grenze", []string{"fit", path, "-block-bootstrap=10", "-block-ci=1.0"}},
		{"return-model ohne periods", []string{"fit", path, "-return-model=best"}},
		{"return-model ungültig", []string{"fit", path, "-return-periods=10", "-return-model=top3"}},
		{"return-period T gleich 1", []string{"fit", path, "-return-periods=10,1"}},
		{"return-period T null", []string{"fit", path, "-return-periods=0"}},
		{"return-period negativ", []string{"fit", path, "-return-periods=-5,10"}},
		{"return-period kein Float", []string{"fit", path, "-return-periods=abc"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if code, _, _ := runCLI(t, tt.args...); code != 2 {
				t.Fatalf("exit = %d, want 2", code)
			}
		})
	}
}

func TestReturnPeriodsSingleModelSummary(t *testing.T) {
	path := writeSampleFile(t)

	code, stdout, stderr := runCLI(t, "fit", path, "-return-periods=10,100")
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	if !strings.Contains(stdout, "Return Levels") {
		t.Errorf("Einzelmodellausgabe ohne Return-Levels-Block:\n%s", stdout)
	}
}

func TestAutoBlockLengthAndSampleMean(t *testing.T) {
	if got := autoBlockLength(0); got != 1 {
		t.Errorf("autoBlockLength(0) = %d, want 1", got)
	}
	if got := autoBlockLength(10); got != 3 {
		t.Errorf("autoBlockLength(10) = %d, want ceil(10^(1/3)) = 3", got)
	}
	if got := autoBlockLength(1000); got != 10 {
		t.Errorf("autoBlockLength(1000) = %d, want 10", got)
	}
	if got := sampleMean([]float64{1, 2, 3, 4}); got != 2.5 {
		t.Errorf("sampleMean = %v, want 2.5", got)
	}
}
