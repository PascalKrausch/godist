package main

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestCVFlagValidation(t *testing.T) {
	path := writeFile(t, "d.txt", "1.5\n2.5\n3.1\n4.2\n2.2\n3.3\n2.8\n1.9\n3.7\n2.6\n")

	valid := [][]string{
		{"-cv=2"},
		{"-cv=2", "-cv-model=all"},
		{"-cv=2", "-cv-model=3"},
		{"-cv=1", "-cv-folds=2", "-cv-seed=7"},
	}
	for _, extra := range valid {
		args := append([]string{"-file=" + path}, extra...)
		if code, _, stderr := runCLI(t, args...); code != 0 {
			t.Errorf("args %v: exit = %d, want 0; stderr = %s", extra, code, stderr)
		}
	}

	invalid := [][]string{
		{"-cv=-1"},
		{"-cv=2", "-cv-folds=1"},
		{"-cv=2", "-cv-model=bogus"},
		{"-cv=2", "-cv-model=0"},
		{"-cv-folds=4"},   // Unterflag ohne -cv
		{"-cv-seed=1"},    // Unterflag ohne -cv
		{"-cv-model=all"}, // Unterflag ohne -cv
	}
	for _, extra := range invalid {
		args := append([]string{"-file=" + path}, extra...)
		if code, _, _ := runCLI(t, args...); code != 2 {
			t.Errorf("args %v: exit = %d, want 2", extra, code)
		}
	}
}

func TestCVAppearsInJSONReport(t *testing.T) {
	path := writeFile(t, "d.txt", "1.5\n2.5\n3.1\n4.2\n2.2\n3.3\n2.8\n1.9\n3.7\n2.6\n1.1\n2.9\n3.4\n2.4\n1.8\n")
	code, stdout, stderr := runCLI(t,
		"-file="+path, "-include=weibull,gamma", "-all", "-format=json",
		"-cv=2", "-cv-folds=3", "-cv-seed=1", "-cv-model=all",
	)
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	var report struct {
		Models []struct {
			Name string `json:"name"`
			CV   *struct {
				Folds        int      `json:"folds"`
				Repeats      int      `json:"repeats"`
				Requested    int      `json:"requested"`
				Scored       int      `json:"scored"`
				MeanLogScore *float64 `json:"mean_log_score"`
				Seed         uint64   `json:"seed"`
			} `json:"cv"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(stdout), &report); err != nil {
		t.Fatalf("stdout ist kein JSON: %v", err)
	}
	if len(report.Models) == 0 {
		t.Fatal("keine Modelle im Bericht")
	}
	for _, m := range report.Models {
		if m.CV == nil {
			t.Errorf("Modell %s ohne cv-Feld", m.Name)
			continue
		}
		if m.CV.Folds != 3 || m.CV.Repeats != 2 || m.CV.Requested != 6 {
			t.Errorf("Modell %s: unerwartete CV-Dimensionen %+v", m.Name, m.CV)
		}
		if m.CV.MeanLogScore == nil {
			t.Errorf("Modell %s: mean_log_score fehlt", m.Name)
		}
	}
}

func TestCVOnlyBestModelByDefault(t *testing.T) {
	path := writeFile(t, "d.txt", "1.5\n2.5\n3.1\n4.2\n2.2\n3.3\n2.8\n1.9\n3.7\n2.6\n1.1\n2.9\n3.4\n2.4\n1.8\n")
	code, stdout, stderr := runCLI(t,
		"-file="+path, "-include=weibull,gamma", "-all", "-format=json",
		"-cv=1", "-cv-folds=3", "-cv-seed=1",
	)
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	var report struct {
		Models []struct {
			CV *json.RawMessage `json:"cv"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(stdout), &report); err != nil {
		t.Fatalf("stdout ist kein JSON: %v", err)
	}
	cvCount := 0
	for _, m := range report.Models {
		if m.CV != nil {
			cvCount++
		}
	}
	if cvCount != 1 {
		t.Errorf("cv-Felder = %d, want genau 1 (cv-model=best)", cvCount)
	}
}

func TestCVTextReportShowsSection(t *testing.T) {
	path := writeFile(t, "d.txt", "1.5\n2.5\n3.1\n4.2\n2.2\n3.3\n2.8\n1.9\n3.7\n2.6\n1.1\n2.9\n3.4\n2.4\n1.8\n")
	code, stdout, stderr := runCLI(t,
		"-file="+path, "-include=weibull", "-all", "-cv=2", "-cv-folds=3", "-cv-seed=1",
	)
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	if !strings.Contains(stdout, "Cross-validation") || !strings.Contains(stdout, "log-score") {
		t.Errorf("Textbericht ohne CV-Abschnitt:\n%s", stdout)
	}
}
