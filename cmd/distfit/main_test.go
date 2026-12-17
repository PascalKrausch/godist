package main

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const wineCSV = "../../testdata/wine/winequality-red.csv"

func runCLI(t *testing.T, args ...string) (int, string, string) {
	t.Helper()
	var stdout, stderr bytes.Buffer
	code := run(args, &stdout, &stderr)
	return code, stdout.String(), stderr.String()
}

func writeFile(t *testing.T, name, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestRunExitCodes(t *testing.T) {
	txt := writeFile(t, "d.txt", "1.5\n2.5\n3.1\n4.2\n2.2\n")
	tests := []struct {
		name     string
		args     []string
		wantCode int
	}{
		{"help", []string{"-h"}, 0},
		{"single model ok", []string{"-file=" + txt}, 0},
		{"missing file flag", []string{}, 2},
		{"unknown flag", []string{"-nope"}, 2},
		{"positional argument", []string{"-file=" + txt, "extra"}, 2},
		{"invalid format", []string{"-file=" + txt, "-format=xml"}, 2},
		{"invalid decimal", []string{"-file=" + txt, "-decimal=;"}, 2},
		{"invalid delimiter", []string{"-file=" + wineCSV, "-delimiter=x"}, 2},
		{"delimiter on txt", []string{"-file=" + txt, "-delimiter=;"}, 2},
		{"json without all", []string{"-file=" + txt, "-format=json"}, 0},
		{"column on txt", []string{"-file=" + txt, "-column=a"}, 2},
		{"unsupported extension", []string{"-file=d.xlsx"}, 2},
		{"ambiguous csv without column", []string{"-file=" + wineCSV}, 1},
		{"missing input file", []string{"-file=does-not-exist.txt"}, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			code, _, _ := runCLI(t, tt.args...)
			if code != tt.wantCode {
				t.Fatalf("exit = %d, want %d", code, tt.wantCode)
			}
		})
	}
}

func TestRunSingleModeSummaryHasNoGoTypeNames(t *testing.T) {
	code, stdout, _ := runCLI(t, "-file="+wineCSV, "-column=density")
	if code != 0 {
		t.Fatalf("exit = %d, want 0", code)
	}
	if strings.Contains(stdout, "distribution.") || strings.Contains(stdout, "%!") {
		t.Errorf("summary contains Go type info:\n%s", stdout)
	}
	if !strings.Contains(stdout, "Spalte:         density") || !strings.Contains(stdout, "Datenpunkte:    1599") {
		t.Errorf("summary missing column or sample size:\n%s", stdout)
	}
}

func TestRunJSONReportContainsDiscardedCount(t *testing.T) {
	path := writeFile(t, "d.txt", "1.5\nabc\n2.5\n3.1\n4.2\n2.2\n")
	code, stdout, stderr := runCLI(t, "-file="+path, "-all", "-format=json")
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	var report struct {
		SampleSize int `json:"sample_size"`
		Discarded  int `json:"discarded"`
		Models     []struct {
			Name string `json:"name"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(stdout), &report); err != nil {
		t.Fatalf("stdout is not valid JSON: %v\n%s", err, stdout)
	}
	if report.SampleSize != 5 || report.Discarded != 1 {
		t.Errorf("sample_size=%d discarded=%d, want 5 and 1", report.SampleSize, report.Discarded)
	}
	if len(report.Models) == 0 {
		t.Error("expected models in JSON output")
	}
	if !strings.Contains(stderr, "Warnung: 1 von 6 Werten verworfen") {
		t.Errorf("stderr missing warning, got: %q", stderr)
	}
}

func TestRunJSONWithoutAllContainsOnlyBestModel(t *testing.T) {
	path := writeFile(t, "d.txt", "1.5\n2.5\n3.1\n4.2\n2.2\n")
	code, stdout, stderr := runCLI(t, "-file="+path, "-format=json")
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	var report struct {
		Candidates       int    `json:"candidates"`
		BestDistribution string `json:"best_distribution"`
		Models           []struct {
			Name string  `json:"name"`
			AIC  float64 `json:"aic"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(stdout), &report); err != nil {
		t.Fatalf("stdout is not valid JSON: %v\n%s", err, stdout)
	}
	if len(report.Models) != 1 {
		t.Fatalf("models = %d, want exactly the AIC winner", len(report.Models))
	}
	if report.BestDistribution == "" {
		t.Error("best_distribution missing")
	}
	if report.Candidates < 1 {
		t.Errorf("candidates = %d, want >= 1", report.Candidates)
	}
}

func TestRunSampleSizePolicy(t *testing.T) {
	small := writeFile(t, "small.txt", "1.5\n2.5\n3.1\n4.2\n")
	constant := writeFile(t, "const.txt", "5\n5\n5\n5\n5\n5\n")
	mid := writeFile(t, "mid.txt", "1.5\n2.5\n3.1\n4.2\n2.2\n3.3\n2.8\n")

	code, _, stderr := runCLI(t, "-file="+small)
	if code != 1 || !strings.Contains(stderr, "zu wenige Werte") {
		t.Errorf("n=4: exit=%d stderr=%q, want exit 1 with error", code, stderr)
	}

	code, _, stderr = runCLI(t, "-file="+constant)
	if code != 1 || !strings.Contains(stderr, "identisch") {
		t.Errorf("constant: exit=%d stderr=%q, want exit 1 with error", code, stderr)
	}

	code, stdout, stderr := runCLI(t, "-file="+mid)
	if code != 0 {
		t.Fatalf("n=7: exit=%d, stderr=%s", code, stderr)
	}
	if !strings.Contains(stderr, "hohe Parameterunsicherheit") {
		t.Errorf("n=7: missing uncertainty warning, stderr=%q", stderr)
	}
	if !strings.Contains(stdout, "Datenpunkte:    7") {
		t.Errorf("n=7: stdout missing sample size:\n%s", stdout)
	}
}

// TestRunAllEmptyResultsWithDiagnostics: Schlagen alle Fits fehl (hier:
// Gamma auf negativen Daten), dürfen Bootstrap, CV, Risiko und Return Levels
// nicht in einen Index-Panic laufen; der Lauf endet mit Exit 1.
func TestRunAllEmptyResultsWithDiagnostics(t *testing.T) {
	path := writeFile(t, "neg.txt", "-1\n-2\n-3\n-4\n-5\n-6\n")
	tests := [][]string{
		{"-bootstrap=50"},
		{"-bootstrap=50", "-bootstrap-model=all"},
		{"-cv=5"},
		{"-cv=5", "-cv-model=all"},
		{"-risk", "-risk-model=best"},
		{"-return-periods=10", "-return-model=best"},
	}
	for _, extra := range tests {
		args := append([]string{"-file=" + path, "-all", "-distribution=gamma"}, extra...)
		code, _, stderr := runCLI(t, args...)
		if code != 1 {
			t.Errorf("args %v: exit = %d, want 1 (stderr: %s)", args, code, stderr)
		}
	}
}

// TestRunRejectsExcessiveReplicationCounts: Die Replikat- und
// Simulationszahlen sind nach oben begrenzt, damit Flags keine
// unangemessene Allokation oder Laufzeit auslösen.
func TestRunRejectsExcessiveReplicationCounts(t *testing.T) {
	path := writeFile(t, "d.txt", "1.5\n2.5\n3.1\n4.2\n2.2\n")
	tests := []struct {
		name string
		args []string
	}{
		{"bootstrap", []string{"-file=" + path, "-bootstrap=200000"}},
		{"block-bootstrap", []string{"-file=" + path, "-block-bootstrap=2000000"}},
		{"cv", []string{"-file=" + path, "-cv=200000"}},
		{"dip", []string{"-file=" + path, "-dip", "-dip-simulations=200000"}},
		{"silverman", []string{"-file=" + path, "-silverman", "-silverman-simulations=200000"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			code, _, _ := runCLI(t, tt.args...)
			if code != 2 {
				t.Errorf("exit = %d, want 2", code)
			}
		})
	}
}

// TestRunBlockBootstrapHugeBlockLength: -block-length weit über n ist zulässig
// und darf weder allokieren noch hängen bleiben (eine zyklische Rotation).
func TestRunBlockBootstrapHugeBlockLength(t *testing.T) {
	path := writeFile(t, "d.txt", "1.5\n2.5\n3.1\n4.2\n2.2\n")
	code, _, stderr := runCLI(t, "-file="+path, "-block-bootstrap=20", "-block-length=999999999")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (stderr: %s)", code, stderr)
	}
}

func TestRunWarningsGoToStderrNotStdout(t *testing.T) {
	path := writeFile(t, "d.txt", "1.5\nabc\n2.5\n3.1\n4.2\n2.2\n")
	code, stdout, stderr := runCLI(t, "-file="+path, "-all", "-format=json")
	if code != 0 {
		t.Fatalf("exit = %d", code)
	}
	if strings.Contains(stdout, "Warnung") {
		t.Error("warning leaked into stdout, which must stay parseable JSON")
	}
	if !strings.Contains(stderr, "Warnung") {
		t.Error("warning missing from stderr")
	}
}

func FuzzBuildReturnPeriods(f *testing.F) {
	f.Add("10,50,100")
	f.Add("   ")
	f.Add("1, NaN")
	f.Add("1e308,Inf")
	f.Add("1.0000001")
	f.Fuzz(func(t *testing.T, list string) {
		periods, err := buildReturnPeriods(list)
		if err != nil {
			if periods != nil {
				t.Fatalf("error %v with non-nil periods %v for %q", err, periods, list)
			}
			return
		}
		for _, p := range periods {
			if math.IsNaN(p) || math.IsInf(p, 0) || p <= 1 {
				t.Fatalf("accepted invalid return period %v for %q", p, list)
			}
		}
	})
}

func FuzzRunArgs(f *testing.F) {
	f.Add("-format=json -dip")
	f.Add("list distributions -format=xml")
	f.Add("-bootstrap 0 -risk-model=best")
	f.Add("fit -all -- -x")
	f.Fuzz(func(t *testing.T, line string) {
		args := strings.Fields(line)
		if len(args) == 0 || args[0] != "list" {
			args = append(args, "-file="+writeFile(t, "d.txt", "1.5\n2.5\n3.1\n4.2\n2.2\n"))
		}
		var stdout, stderr bytes.Buffer
		code := run(args, &stdout, &stderr)
		switch code {
		case exitOK, exitFailure, exitUsage:
		default:
			t.Fatalf("unexpected exit code %d for args %q", code, args)
		}
	})
}
