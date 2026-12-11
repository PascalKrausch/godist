package main

import (
	"encoding/json"
	"math"
	"strconv"
	"strings"
	"testing"
)

func TestRiskFlagValidation(t *testing.T) {
	path := writeFile(t, "d.txt", "1.5\n2.5\n3.1\n4.2\n2.2\n3.3\n2.8\n1.9\n3.7\n2.6\n")

	valid := [][]string{
		{"-risk"},
		{"-risk", "-risk-quantiles=0.5,0.9"},
		{"-risk", "-risk-confidence=0.99,0.999"},
		{"-risk", "-risk-thresholds=2,5,10"},
		{"-risk", "-risk-model=best"},
		{"-risk", "-risk-model=all"},
		{"-risk", "-risk-quantiles=0.9,0.5,0.5"}, // unsortiert/Duplikat wird normalisiert
	}
	for _, extra := range valid {
		args := append([]string{"-file=" + path, "-distribution=normal"}, extra...)
		if code, _, stderr := runCLI(t, args...); code != 0 {
			t.Errorf("args %v: exit = %d, want 0; stderr = %s", extra, code, stderr)
		}
	}

	invalid := [][]string{
		{"-risk-quantiles=0.5"},  // Unterflag ohne -risk
		{"-risk-confidence=0.9"}, // Unterflag ohne -risk
		{"-risk-thresholds=2"},   // Unterflag ohne -risk
		{"-risk-model=all"},      // Unterflag ohne -risk
		{"-risk", "-risk-model=bogus"},
		{"-risk", "-risk-quantiles=0"},
		{"-risk", "-risk-quantiles=1"},
		{"-risk", "-risk-quantiles=abc"},
		{"-risk", "-risk-confidence=-0.5"},
		{"-risk", "-risk-confidence=1"},
	}
	for _, extra := range invalid {
		args := append([]string{"-file=" + path, "-distribution=normal"}, extra...)
		if code, _, _ := runCLI(t, args...); code != 2 {
			t.Errorf("args %v: exit = %d, want 2", extra, code)
		}
	}
}

func TestRiskAppearsInJSONReport(t *testing.T) {
	data := []float64{1.5, 2.5, 3.1, 4.2, 2.2, 3.3, 2.8, 1.9, 3.7, 2.6, 1.1, 2.9, 3.4, 2.4, 1.8}
	var buf strings.Builder
	for _, v := range data {
		buf.WriteString(strconv.FormatFloat(v, 'g', -1, 64))
		buf.WriteByte('\n')
	}
	path := writeFile(t, "d.txt", buf.String())
	code, stdout, stderr := runCLI(t,
		"-file="+path, "-include=weibull,gamma", "-all", "-format=json",
		"-risk", "-risk-confidence=0.95", "-risk-thresholds=3",
	)
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	var report struct {
		Models []struct {
			Name string `json:"name"`
			Risk *struct {
				Quantiles []struct {
					P         float64  `json:"p"`
					Value     *float64 `json:"value"`
					Empirical *float64 `json:"empirical"`
				} `json:"quantiles"`
				VarES []struct {
					Confidence          float64  `json:"confidence"`
					Var                 *float64 `json:"var"`
					ExpectedShortfall   *float64 `json:"expected_shortfall"`
					ESStatus            string   `json:"es_status"`
					EmpiricalExceedance *float64 `json:"empirical_exceedance"`
				} `json:"var_es"`
				Exceedances []struct {
					Threshold   float64  `json:"threshold"`
					Probability *float64 `json:"probability"`
					Empirical   *float64 `json:"empirical"`
				} `json:"exceedances"`
			} `json:"risk"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(stdout), &report); err != nil {
		t.Fatalf("stdout ist kein JSON: %v", err)
	}
	if len(report.Models) == 0 {
		t.Fatal("keine Modelle im Bericht")
	}
	for _, m := range report.Models {
		if m.Risk == nil {
			t.Errorf("Modell %s ohne risk-Feld", m.Name)
			continue
		}
		if len(m.Risk.Quantiles) == 0 || len(m.Risk.VarES) == 0 {
			t.Errorf("Modell %s: leere risk-Listen %+v", m.Name, m.Risk)
		}
		for _, q := range m.Risk.Quantiles {
			if q.Empirical == nil {
				t.Errorf("Modell %s: quantile p=%v ohne empirical", m.Name, q.P)
			}
		}
		for _, tr := range m.Risk.VarES {
			if tr.Confidence != 0.95 {
				t.Errorf("Modell %s: confidence = %v, want 0.95", m.Name, tr.Confidence)
			}
			if tr.Var == nil || tr.ExpectedShortfall == nil {
				t.Errorf("Modell %s: var/expected_shortfall null, Status %q", m.Name, tr.ESStatus)
			}
			if tr.ESStatus != "ok" {
				t.Errorf("Modell %s: es_status = %q, want ok", m.Name, tr.ESStatus)
			}
			if tr.EmpiricalExceedance == nil {
				t.Errorf("Modell %s: var_es ohne empirical_exceedance", m.Name)
			} else if tr.Var != nil {
				// empirical_exceedance muss dem Anteil der Daten > VaR entsprechen.
				var want float64
				for _, v := range data {
					if v > *tr.Var {
						want++
					}
				}
				want /= float64(len(data))
				if math.Abs(*tr.EmpiricalExceedance-want) > 1e-12 {
					t.Errorf("Modell %s: empirical_exceedance = %v, want %v", m.Name, *tr.EmpiricalExceedance, want)
				}
			}
		}
		if len(m.Risk.Exceedances) != 1 || m.Risk.Exceedances[0].Threshold != 3 {
			t.Errorf("Modell %s: unerwartete exceedances %+v", m.Name, m.Risk.Exceedances)
		} else {
			x := m.Risk.Exceedances[0]
			if x.Empirical == nil {
				t.Errorf("Modell %s: exceedance ohne empirical", m.Name)
			} else {
				// Daten > 3: 3.1, 4.2, 3.3, 3.7, 3.4 → 5/15.
				want := 5.0 / 15.0
				if math.Abs(*x.Empirical-want) > 1e-12 {
					t.Errorf("Modell %s: empirical = %v, want %v", m.Name, *x.Empirical, want)
				}
			}
		}
	}
}

func TestRiskModelBestOnly(t *testing.T) {
	path := writeFile(t, "d.txt", "1.5\n2.5\n3.1\n4.2\n2.2\n3.3\n2.8\n1.9\n3.7\n2.6\n1.1\n2.9\n3.4\n2.4\n1.8\n")
	code, stdout, stderr := runCLI(t,
		"-file="+path, "-include=weibull,gamma", "-all", "-format=json",
		"-risk", "-risk-model=best",
	)
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	var report struct {
		Models []struct {
			Risk *json.RawMessage `json:"risk"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(stdout), &report); err != nil {
		t.Fatalf("stdout ist kein JSON: %v", err)
	}
	riskCount := 0
	for _, m := range report.Models {
		if m.Risk != nil {
			riskCount++
		}
	}
	if riskCount != 1 {
		t.Errorf("risk-Felder = %d, want genau 1 (risk-model=best)", riskCount)
	}
}

func TestRiskTextReportShowsSection(t *testing.T) {
	path := writeFile(t, "d.txt", "1.5\n2.5\n3.1\n4.2\n2.2\n3.3\n2.8\n1.9\n3.7\n2.6\n1.1\n2.9\n3.4\n2.4\n1.8\n")
	code, stdout, stderr := runCLI(t,
		"-file="+path, "-include=weibull,gamma", "-all", "-risk",
		"-risk-confidence=0.95", "-risk-thresholds=3",
	)
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	for _, want := range []string{"Risk measures (upper tail", "VaR", "Exceedance probabilities"} {
		if !strings.Contains(stdout, want) {
			t.Errorf("Textbericht enthält %q nicht:\n%s", want, stdout)
		}
	}
}

func TestRiskAbsentWithoutFlag(t *testing.T) {
	path := writeFile(t, "d.txt", "1.5\n2.5\n3.1\n4.2\n2.2\n3.3\n2.8\n1.9\n3.7\n2.6\n")
	code, stdout, stderr := runCLI(t, "-file="+path, "-distribution=normal", "-format=json")
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	var report struct {
		Models []struct {
			Risk json.RawMessage `json:"risk"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(stdout), &report); err != nil {
		t.Fatalf("stdout ist kein JSON: %v", err)
	}
	for _, m := range report.Models {
		if string(m.Risk) != "null" && len(m.Risk) > 0 {
			t.Errorf("risk-Feld ohne -risk vorhanden: %s", m.Risk)
		}
	}
}
