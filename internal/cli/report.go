package cli

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/PascalKrausch/godist/internal/stats"
	"github.com/PascalKrausch/godist/pkg/distribution"

	"io"
	"sort"
	"strings"
	"unicode/utf8"
)

// FitRow enthält die Kennzahlen und Parameter eines angepassten Modells.
type FitRow struct {
	Name     string             `json:"name"`
	Params   map[string]float64 `json:"params"`
	AIC      float64            `json:"aic"`
	DeltaAIC float64            `json:"delta_aic"`
	// AkaikeWeight ist die relative Modellunterstützung innerhalb der verglichenen Kandidaten;
	// die Gewichte summieren sich über alle Modelle zu 1.
	AkaikeWeight float64 `json:"akaike_weight"`
	BIC          float64 `json:"bic"`
	KSStatistic  float64 `json:"ks_statistic"`
	// AICc ist das bias-korrigierte AIC; null, wenn n <= k+1 (Korrektur nicht definiert).
	AICc *float64 `json:"aicc"`
	// ADStatistic ist die Anderson-Darling-Statistik A²; null, wenn nicht endlich berechenbar.
	ADStatistic *float64 `json:"ad_statistic"`
	// CVMStatistic ist die Cramér-von-Mises-Statistik W²; null, wenn nicht endlich berechenbar.
	CVMStatistic *float64 `json:"cvm_statistic"`
	RMSE         float64  `json:"rmse"`
	// DurationMs ist die Walltime des Fits in Millisekunden; 0, wenn nicht gemessen.
	DurationMs float64 `json:"duration_ms,omitempty"`
	// Bootstrap enthält die Bootstrap-Auswertung; nil, wenn keine Wiederholungen liefen.
	Bootstrap *distribution.BootstrapResult `json:"bootstrap,omitempty"`
	// CV enthält die Cross-Validation; nil, wenn keine Folds liefen.
	CV *distribution.CVResult `json:"cv,omitempty"`
	// Risk enthält die Quantil-, VaR/ES- und Überschreitungskennzahlen; nil, wenn -risk nicht gesetzt war.
	Risk *distribution.RiskResult `json:"risk,omitempty"`
	// ReturnLevels enthält die modellbasierten Rückkehrstufen; nil, wenn -return-periods nicht gesetzt war.
	ReturnLevels []distribution.ReturnLevel `json:"return_levels,omitempty"`
}

// JSONSchemaVersion ist die Version des JSON-Vertrags (docs/json.schema.json).
// Nicht-brechende Erweiterungen behalten die Version; Umbenennungen oder Entfernungen erhöhen sie.
const JSONSchemaVersion = 1

// FitReport enthält die zusammengefassten Ergebnisse eines Verteilungsfits.
type FitReport struct {
	SchemaVersion    int                       `json:"schema_version"`
	Input            string                    `json:"input"`
	Column           string                    `json:"column,omitempty"`
	SampleSize       int                       `json:"sample_size"`
	Discarded        int                       `json:"discarded"`
	Candidates       int                       `json:"candidates"`
	BestDistribution string                    `json:"best_distribution,omitempty"`
	Descriptive      stats.Summary             `json:"descriptive"`
	Models           []FitRow                  `json:"models"`
	Failures         []distribution.FitFailure `json:"failures"`
	// Dip enthält das Ergebnis des Hartigan-Dip-Tests; nil, wenn -dip nicht gesetzt war.
	Dip *DipReport `json:"dip_test,omitempty"`
	// Silverman enthält den Test auf mehr als k Modi; nil, wenn -silverman nicht gesetzt war.
	Silverman *SilvermanReport `json:"silverman_test,omitempty"`
	// TimeSeries enthält die Zeitreihendiagnose (ACF, PACF, Ljung-Box);
	// nil, wenn -acf nicht gesetzt war.
	TimeSeries *TimeSeriesReport `json:"time_series,omitempty"`
	// BlockBootstrap enthält das Block-Bootstrap-Konfidenzintervall des
	// Mittelwerts; nil, wenn -block-bootstrap nicht gesetzt war.
	BlockBootstrap *BlockBootstrapReport `json:"block_bootstrap,omitempty"`
	// TotalDurationMs ist die Walltime aller Fits zusammen in Millisekunden; 0, wenn nicht gemessen.
	TotalDurationMs float64 `json:"total_duration_ms,omitempty"`
}

// Öffentliche Berichtsfunktionen

// BuildFitReport erstellt einen Bericht aus erfolgreichen Fits und Fehlern.
// sampleSize ist die Anzahl verwendeter Werte, discarded die Anzahl verworfener Eingaben.
func BuildFitReport(results []distribution.FitResult, failures []distribution.FitFailure, input string, column string, descriptive stats.Summary, discarded int) FitReport {
	if failures == nil {
		failures = []distribution.FitFailure{}
	}

	report := FitReport{
		SchemaVersion: JSONSchemaVersion,
		Input:         input,
		Column:        column,
		SampleSize:    descriptive.N,
		Discarded:     discarded,
		Descriptive:   descriptive,
		Models:        make([]FitRow, 0, len(results)),
		Failures:      failures,
	}

	for _, result := range results {
		report.Models = append(report.Models, FitRow{
			Name:         result.Name,
			Params:       paramsToMap(result.Dist),
			AIC:          result.Metrics.AIC,
			BIC:          result.Metrics.BIC,
			KSStatistic:  result.Metrics.KSStatistic,
			AICc:         finitePtr(result.Metrics.AICc),
			ADStatistic:  finitePtr(result.Metrics.ADStatistic),
			CVMStatistic: finitePtr(result.Metrics.CVMStatistic),
			RMSE:         result.Metrics.RMSE,
			DurationMs:   result.Metrics.Duration.Seconds() * 1000,
			Bootstrap:    result.Bootstrap,
			CV:           result.CV,
			Risk:         result.Risk,
			ReturnLevels: result.ReturnLevels,
		})
	}

	return report
}

// WriteTextReport schreibt den Bericht als lesbare Textausgabe.
// Ohne erfolgreiches Modell werden nur die Fehlschläge ausgegeben; die Entscheidung über den Exit-Code trifft der Aufrufer.
func WriteTextReport(w io.Writer, report FitReport) error {
	report = prepareReport(report)

	fmt.Fprintln(w, "GODIST — Distribution Analysis")
	if len(report.Models) == 0 {
		fmt.Fprintln(w, "Kein Modell konnte erfolgreich angepasst werden.")
		for _, failure := range report.Failures {
			fmt.Fprintf(w, "  %s: %s\n", failure.Name, failure.Error)
		}
		fmt.Fprintln(w)
		writeDescriptive(w, report.Descriptive)
		writeDipSection(w, report.Dip)
		writeSilvermanSection(w, report.Silverman)
		writeTimeSeriesSection(w, report.TimeSeries)
		writeBlockBootstrapSection(w, report.BlockBootstrap)
		return nil
	}
	fmt.Fprintln(w)

	if report.Input != "" {
		fmt.Fprintf(w, "Input:        %s\n", report.Input)
	}
	if report.Column != "" {
		fmt.Fprintf(w, "Column:       %s\n", report.Column)
	}

	successful := len(report.Models)
	failed := len(report.Failures)

	fmt.Fprintf(w, "Observations: %d%s\n", report.SampleSize, discardedSuffix(report.Discarded))
	fmt.Fprintf(
		w,
		"Candidates:   %d (%d successful, %d failed)\n",
		report.Candidates,
		successful,
		failed,
	)
	fmt.Fprintln(w, "Criterion:    AIC (lower is better); Weight: Akaike weight, relative to the compared models")
	if report.TotalDurationMs > 0 {
		fmt.Fprintf(w, "Runtime:      %s total (parallel)\n", formatRuntime(report.TotalDurationMs))
	}
	fmt.Fprintln(w)

	writeDescriptive(w, report.Descriptive)
	writeDipSection(w, report.Dip)
	writeSilvermanSection(w, report.Silverman)
	writeTimeSeriesSection(w, report.TimeSeries)
	writeBlockBootstrapSection(w, report.BlockBootstrap)

	best := report.Models[0]

	fmt.Fprintln(w, "Best fit")
	fmt.Fprintln(w, "--------")
	fmt.Fprintf(w, "Distribution: %s\n", best.Name)
	fmt.Fprintf(w, "Parameters:   %s\n", formatParams(best.Params))
	fmt.Fprintf(w, "AIC / AICc / BIC: %.2f / %s / %.2f\n", best.AIC, formatMetricPtr(best.AICc, "%.2f"), best.BIC)
	if best.DurationMs > 0 {
		fmt.Fprintf(w, "Runtime:      %s\n", formatRuntime(best.DurationMs))
	}
	fmt.Fprintln(w)

	tableRows := make([][]string, 0, len(report.Models))

	for i, model := range report.Models {
		tableRows = append(tableRows, []string{
			fmt.Sprintf("%d", i+1),
			model.Name,
			formatParams(model.Params),
			fmt.Sprintf("%.2f", model.AIC),
			formatMetricPtr(model.AICc, "%.2f"),
			fmt.Sprintf("%.2f", model.DeltaAIC),
			fmt.Sprintf("%.3f", model.AkaikeWeight),
			fmt.Sprintf("%.2f", model.BIC),
			fmt.Sprintf("%.4f", model.KSStatistic),
			formatMetricPtr(model.ADStatistic, "%.4f"),
			formatMetricPtr(model.CVMStatistic, "%.4f"),
			fmt.Sprintf("%.4f", model.RMSE),
			formatRuntime(model.DurationMs),
		})
	}

	fmt.Fprintln(w, "Model comparison")

	writeTable(w, []string{
		"Rank",
		"Distribution",
		"Parameters",
		"AIC",
		"AICc",
		"Delta AIC",
		"Weight",
		"BIC",
		"KS",
		"AD",
		"CvM",
		"RMSE",
		"Runtime",
	}, tableRows)

	writeBootstrapSection(w, report.Models)
	writeCVSection(w, report.Models)
	writeRiskSection(w, report.Models)
	writeReturnLevelsSection(w, report.Models)

	if len(report.Failures) > 0 {
		fmt.Fprintln(w)
		fmt.Fprintln(w, "Models that could not be fitted:")
		for _, failure := range report.Failures {
			fmt.Fprintf(w, "  - %s: %s\n", failure.Name, failure.Error)
		}
	}

	if containsModel(report.Models, "GEV") {
		fmt.Fprintln(w)
		fmt.Fprintln(w, extremeValueNote)
	}

	fmt.Fprintln(w)
	return nil
}

// extremeValueNote weist darauf hin, dass ein gutes Abschneiden der GEV in der
// Modellrangfolge nur für Extremwertdaten (z. B. Blockmaxima) fachlich plausibel ist.
const extremeValueNote = "Hinweis: GEV ist eine Extremwertverteilung und nur für entsprechende Daten (z. B. Blockmaxima) fachlich sinnvoll; ein gutes AIC-Ranking ersetzt keine fachliche Prüfung der Datenherkunft und Modellannahmen."

// writeBootstrapSection gibt die Bootstrap-Konfidenzintervalle der Modelle aus,
// für die Wiederholungen gelaufen sind. Ohne Bootstrap bleibt der Bericht unverändert.
func writeBootstrapSection(w io.Writer, models []FitRow) {
	type entry struct {
		model FitRow
		boot  *distribution.BootstrapResult
	}
	var entries []entry
	for _, m := range models {
		if m.Bootstrap != nil {
			entries = append(entries, entry{model: m, boot: m.Bootstrap})
		}
	}
	if len(entries) == 0 {
		return
	}

	fmt.Fprintln(w)
	fmt.Fprintf(w, "Bootstrap confidence intervals (%s, Perzentil-Methode)\n", percentLabel(entries[0].boot.Level))
	fmt.Fprintln(w, "----------------------------------------")
	for _, e := range entries {
		b := e.boot
		fmt.Fprintf(w, "%s: %d/%d Replicates erfolgreich", e.model.Name, b.Replicates, b.Requested)
		if b.Failed > 0 {
			fmt.Fprintf(w, ", %d fehlgeschlagen", b.Failed)
		}
		fmt.Fprintf(w, " (%s)\n", formatRuntime(b.DurationMs))
		for _, p := range b.Params {
			fmt.Fprintf(w, "  %s: %.4g  [%.4g, %.4g]\n", p.Name, p.Mean, p.Lo, p.Hi)
		}
		var metricParts []string
		for _, key := range []string{"aic", "aicc", "bic", "ks", "ad", "cvm", "rmse"} {
			if ci, ok := b.Metrics[key]; ok {
				part := fmt.Sprintf("%s [%.4g, %.4g]", key, ci.Lo, ci.Hi)
				if ci.PValue != nil {
					part += fmt.Sprintf(" p=%.4g", *ci.PValue)
				}
				metricParts = append(metricParts, part)
			}
		}
		if len(metricParts) > 0 {
			fmt.Fprintf(w, "  metrics: %s\n", strings.Join(metricParts, ", "))
		}
		for _, k := range sortedRiskKeys(b.RiskMetrics) {
			m := b.RiskMetrics[k]
			fmt.Fprintf(w, "  risk %s: %.4g  [%.4g, %.4g]\n", k, m.Mean, m.Lo, m.Hi)
		}
	}
	fmt.Fprintln(w)
}

// sortedRiskKeys liefert die Schlüssel einer RiskMetrics-Map sortiert für eine
// stabile Ausgabe.
func sortedRiskKeys(m map[string]distribution.MetricCI) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// writeRiskSection gibt die Quantil-, VaR/ES- und Überschreitungskennzahlen aus,
// für die -risk lief. VaR und Expected Shortfall beziehen sich auf die obere Tail
// (VaR_α = Q(α), ES_α = bedingter Erwartungswert der schwersten (1−α)-Masse).
// Quantile und Überschreitungswahrscheinlichkeiten werden nur für das beste Modell
// ausgegeben, um die Tabelle bei vielen Kandidaten lesbar zu halten.
func writeRiskSection(w io.Writer, models []FitRow) {
	type entry struct {
		model FitRow
		risk  *distribution.RiskResult
	}
	var entries []entry
	for _, m := range models {
		if m.Risk != nil && len(m.Risk.TailRisk) > 0 {
			entries = append(entries, entry{model: m, risk: m.Risk})
		}
	}
	if len(entries) == 0 {
		return
	}

	levels := entries[0].risk.TailRisk
	headers := []string{"Model"}
	for _, tr := range levels {
		headers = append(headers, fmt.Sprintf("%.0f%% VaR", tr.Confidence*100), fmt.Sprintf("%.0f%% ES", tr.Confidence*100), fmt.Sprintf("%.0f%% obs>VaR", tr.Confidence*100))
	}
	rows := make([][]string, 0, len(entries))
	for _, e := range entries {
		row := []string{e.model.Name}
		for _, tr := range e.risk.TailRisk {
			row = append(row, formatNullable(tr.VaR), formatES(tr), formatNullable(tr.EmpiricalExceedance))
		}
		rows = append(rows, row)
	}

	fmt.Fprintln(w)
	fmt.Fprintln(w, "Risk measures (upper tail, model-based; obs>VaR = empirical share of observations above VaR)")
	fmt.Fprintln(w, "-------------------------")
	writeTable(w, headers, rows)

	// Quantile und Überschreitungen nur für das AIC-beste Modell mit Risk-Daten.
	best := entries[0]
	for _, e := range entries {
		if e.model.Name == models[0].Name {
			best = e
			break
		}
	}
	if len(best.risk.Quantiles) > 0 {
		fmt.Fprintln(w)
		fmt.Fprintln(w, "Quantiles (best fit)")
		qRows := make([][]string, 0, len(best.risk.Quantiles))
		for _, q := range best.risk.Quantiles {
			qRows = append(qRows, []string{fmt.Sprintf("%.4g", q.P*100) + "%", formatNullable(q.Value), formatNullable(q.Empirical)})
		}
		writeTable(w, []string{"Level", "Quantile", "Empirical"}, qRows)
	}
	if len(best.risk.Exceedances) > 0 {
		fmt.Fprintln(w)
		fmt.Fprintln(w, "Exceedance probabilities P(X > t) (best fit)")
		xRows := make([][]string, 0, len(best.risk.Exceedances))
		for _, x := range best.risk.Exceedances {
			xRows = append(xRows, []string{fmt.Sprintf("%.4g", x.Threshold), formatNullable(x.Probability), formatNullable(x.Empirical)})
		}
		writeTable(w, []string{"Threshold", "Probability", "Empirical"}, xRows)
	}
	fmt.Fprintln(w)
}

// formatES formatiert den Expected Shortfall; bei unendlichem oder nicht
// berechenbarem Wert erscheint der Status (∞ bzw. –).
func formatES(tr distribution.TailRiskPoint) string {
	switch tr.ESStatus {
	case distribution.ESStatusInfinite:
		return "∞"
	case distribution.ESStatusOK:
		return formatNullable(tr.ExpectedShortfall)
	default:
		return "–"
	}
}

// formatNullable formatiert einen optionalen Wert; nil erscheint als Gedankenstrich.
func formatNullable(v *float64) string {
	if v == nil {
		return "–"
	}
	return fmt.Sprintf("%.4g", *v)
}

// writeCVSection gibt die Cross-Validation der Modelle aus, für die Folds
// liefen. Der mittlere prädiktive Log-Score ist ein Out-of-Sample-Kriterium
// (höher ist besser) und ergänzt die AIC-Rangfolge, ersetzt sie aber nicht.
func writeCVSection(w io.Writer, models []FitRow) {
	type entry struct {
		model FitRow
		cv    *distribution.CVResult
	}
	var entries []entry
	for _, m := range models {
		if m.CV != nil {
			entries = append(entries, entry{model: m, cv: m.CV})
		}
	}
	if len(entries) == 0 {
		return
	}

	fmt.Fprintln(w)
	fmt.Fprintf(w, "Cross-validation (%d folds x %d repeats, mean predictive log-score, higher is better)\n", entries[0].cv.Folds, entries[0].cv.Repeats)
	fmt.Fprintln(w, "----------------")
	for _, e := range entries {
		c := e.cv
		fmt.Fprintf(w, "%s: %d/%d scored", e.model.Name, c.Scored, c.Requested)
		if c.MeanLogScore != nil {
			fmt.Fprintf(w, ", mean %.4f", *c.MeanLogScore)
			if c.SDLogScore != nil {
				fmt.Fprintf(w, " ± %.4f", *c.SDLogScore)
			}
		}
		if c.Failed > 0 {
			fmt.Fprintf(w, ", %d fit failed", c.Failed)
		}
		if c.OutOfSupport > 0 {
			fmt.Fprintf(w, ", %d out of support", c.OutOfSupport)
		}
		if c.DurationMs > 0 {
			fmt.Fprintf(w, " (%s)", formatRuntime(c.DurationMs))
		}
		fmt.Fprintln(w)
	}
	fmt.Fprintln(w)
}

// percentLabel formatiert das Konfidenzniveau als Prozentzahl, z. B. "95%".
func percentLabel(level float64) string {
	return fmt.Sprintf("%.0f%%", level*100)
}

// WriteSummary schreibt das Ergebnis des Einzelmodells (bestes Modell) als Zusammenfassung.
// opts darf Nullfelder enthalten, wenn die jeweiligen Tests nicht liefen.
func WriteSummary(w io.Writer, dist distribution.ContinuousDistribution, metrics distribution.FitMetrics, column string, descriptive stats.Summary, discarded int, opts SummaryOptions) {
	fmt.Fprintln(w, "=== GODIST FITTER ERGEBNIS ===")
	if column != "" {
		fmt.Fprintf(w, "Spalte:         %s\n", column)
	}
	fmt.Fprintf(w, "Datenpunkte:    %d%s\n", descriptive.N, discardedSuffix(discarded))
	fmt.Fprintf(w, "Beste Kurve:    %s\n", getDistributionName(dist))
	fmt.Fprintf(w, "Parameter:      %s\n", formatParams(paramsToMap(dist)))
	fmt.Fprintf(w, "AIC / AICc / BIC: %.2f / %s / %.2f\n", metrics.AIC, formatMetric(metrics.AICc, "%.2f"), metrics.BIC)
	fmt.Fprintf(w, "GOF (KS/AD/CvM):  %.4f / %s / %s (RMSE: %.4f)\n",
		metrics.KSStatistic,
		formatMetric(metrics.ADStatistic, "%.4f"),
		formatMetric(metrics.CVMStatistic, "%.4f"),
		metrics.RMSE)
	if metrics.Duration > 0 {
		fmt.Fprintf(w, "Runtime:        %s\n", formatRuntime(metrics.Duration.Seconds()*1000))
	}
	if getDistributionName(dist) == "GEV" {
		fmt.Fprintln(w, extremeValueNote)
	}
	if opts.Bootstrap != nil {
		writeBootstrapBlock(w, opts.Bootstrap)
	}
	if opts.CV != nil {
		writeCVBlock(w, opts.CV)
	}
	if opts.Risk != nil {
		writeRiskBlock(w, opts.Risk)
	}
	if len(opts.ReturnLevels) > 0 {
		writeReturnLevelsBlock(w, opts.ReturnLevels)
	}
	fmt.Fprintln(w)
	writeDescriptive(w, descriptive)
	writeDipSection(w, opts.Dip)
	writeSilvermanSection(w, opts.Silverman)
	writeTimeSeriesSection(w, opts.TimeSeries)
	writeBlockBootstrapSection(w, opts.BlockBootstrap)
}

// writeCVBlock gibt die Cross-Validation eines einzelnen Modells aus.
func writeCVBlock(w io.Writer, c *distribution.CVResult) {
	fmt.Fprintf(w, "Cross-Validation (%d folds x %d repeats):\n", c.Folds, c.Repeats)
	fmt.Fprintf(w, "  scored:      %d/%d", c.Scored, c.Requested)
	if c.MeanLogScore != nil {
		fmt.Fprintf(w, ", mean log-score %.4f", *c.MeanLogScore)
		if c.SDLogScore != nil {
			fmt.Fprintf(w, " ± %.4f", *c.SDLogScore)
		}
	}
	fmt.Fprintln(w)
	if c.Failed > 0 || c.OutOfSupport > 0 {
		fmt.Fprintf(w, "  failed:      %d fit, %d out of support\n", c.Failed, c.OutOfSupport)
	}
	if c.DurationMs > 0 {
		fmt.Fprintf(w, "  runtime:     %s\n", formatRuntime(c.DurationMs))
	}
}

// writeRiskBlock gibt die Quantil-, VaR/ES- und Überschreitungskennzahlen eines
// einzelnen Modells aus. VaR und ES beziehen sich auf die obere Tail
// (VaR_α = Q(α)); „∞" markiert ein divergentes Expected Shortfall.
func writeRiskBlock(w io.Writer, risk *distribution.RiskResult) {
	if len(risk.TailRisk) == 0 && len(risk.Quantiles) == 0 && len(risk.Exceedances) == 0 {
		return
	}
	fmt.Fprintln(w, "Risikokennzahlen (obere Tail, modellbasiert; obs>VaR = empirischer Anteil der Beobachtungen über VaR)")
	for _, tr := range risk.TailRisk {
		fmt.Fprintf(w, "  %.0f%%: VaR = %s, ES = %s, obs>VaR = %s\n",
			tr.Confidence*100, formatNullable(tr.VaR), formatES(tr), formatNullable(tr.EmpiricalExceedance))
	}
	if len(risk.Quantiles) > 0 {
		parts := make([]string, 0, len(risk.Quantiles))
		for _, q := range risk.Quantiles {
			parts = append(parts, fmt.Sprintf("%.4g→%s (emp. %s)", q.P*100, formatNullable(q.Value), formatNullable(q.Empirical)))
		}
		fmt.Fprintf(w, "  Quantile:    %s\n", strings.Join(parts, ", "))
	}
	for _, x := range risk.Exceedances {
		fmt.Fprintf(w, "  P(X > %s) = %s (emp. %s)\n", formatStat(x.Threshold), formatNullable(x.Probability), formatNullable(x.Empirical))
	}
}

// writeBootstrapBlock gibt die Bootstrap-Konfidenzintervalle eines einzelnen Modells aus.
func writeBootstrapBlock(w io.Writer, b *distribution.BootstrapResult) {
	fmt.Fprintf(w, "Bootstrap (%s, Perzentil, %d/%d Replicates):\n", b.Method, b.Replicates, b.Requested)
	for _, p := range b.Params {
		fmt.Fprintf(w, "  %s: %.4g  [%.4g, %.4g]\n", p.Name, p.Mean, p.Lo, p.Hi)
	}
	for _, key := range []string{"ks", "ad", "cvm"} {
		if ci, ok := b.Metrics[key]; ok && ci.PValue != nil {
			fmt.Fprintf(w, "  %s p-Wert (Bootstrap, H0: Modell passt): %.4g\n", strings.ToUpper(key), *ci.PValue)
		}
	}
	for _, k := range sortedRiskKeys(b.RiskMetrics) {
		m := b.RiskMetrics[k]
		fmt.Fprintf(w, "  risk %s: %.4g  [%.4g, %.4g]\n", k, m.Mean, m.Lo, m.Hi)
	}
}

// writeDescriptive schreibt die deskriptiven Kennzahlen als Block. Nicht berechenbare Werte erscheinen als Gedankenstrich.
func writeDescriptive(w io.Writer, s stats.Summary) {
	fmt.Fprintln(w, "Descriptive statistics")
	fmt.Fprintln(w, "----------------------")
	fmt.Fprintf(w, "Mean:         %s\n", formatStat(s.Mean))
	fmt.Fprintf(w, "Median:       %s\n", formatStat(s.Median))
	fmt.Fprintf(w, "Variance:     %s\n", formatStat(s.Variance))
	fmt.Fprintf(w, "Std. dev.:    %s\n", formatStat(s.StdDev))
	fmt.Fprintf(w, "Min / Max:    %s / %s\n", formatStat(s.Min), formatStat(s.Max))
	fmt.Fprintf(w, "Q1 / Q3:      %s / %s\n", formatStat(s.Q1), formatStat(s.Q3))
	fmt.Fprintf(w, "Skewness:     %s\n", formatStat(s.Skewness))
	fmt.Fprintf(w, "Kurtosis:     %s (excess)\n", formatStat(s.Kurtosis))
	fmt.Fprintf(w, "Ties:         %d (%s)\n", s.Ties, formatStat(s.TieRate))
	fmt.Fprintf(w, "Max tie run:  %d (%s)\n", s.MaxTieRun, formatStat(s.MaxTieRate))
	writeDiscreteness(w, s)
	fmt.Fprintln(w)
}

// rawTieWarnRate ist der Schwellenwert für Ties in Daten ohne detektiertes
// Messgitter: Bei stetigen float64-Daten sind Duplikate fast immer auf
// Rundung oder Punktmassen zurückzuführen.
const rawTieWarnRate = 0.001

// writeDiscreteness gibt die Messauflösungs-Diagnose aus: das geschätzte
// Gitter, die erwartete Tie-Zahl und Warnungen bei Häufungen jenseits der
// Rundung oder bei Ties ohne erkennbares Gitter.
func writeDiscreteness(w io.Writer, s stats.Summary) {
	// Resolution > 0 deckt sowohl NaN (kein Gitter) als auch den Nullwert
	// eines manuell gebauten Summary ab.
	if s.Resolution > 0 && s.Levels > 1 {
		fmt.Fprintf(w, "Measurement grid: resolution ≈ %.4g, %d levels\n", s.Resolution, s.Levels)
		if s.ExpectedTies > 0 {
			fmt.Fprintf(w, "Expected ties:   ≈ %.1f (ties are explained by rounding if close to %d)\n", s.ExpectedTies, s.Ties)
		}
		if s.HeapRatio >= stats.HeapWarnRatio {
			fmt.Fprintf(w, "Warning: heaping at ≈ %.4g (%.2gx smoothed level expectation) — possible point mass beyond rounding\n", s.HeapValue, s.HeapRatio)
		}
		return
	}
	if s.Ties > 0 && s.N > 0 && float64(s.Ties)/float64(s.N) > rawTieWarnRate {
		fmt.Fprintf(w, "Warning: %d ties without a detectable measurement grid — check for rounding below detection or point masses\n", s.Ties)
	}
}

// formatRuntime formatiert eine Laufzeit in Millisekunden; ab einer Sekunde wird in Sekunden ausgegeben.
func formatRuntime(ms float64) string {
	if ms >= 1000 {
		return fmt.Sprintf("%.2f s", ms/1000)
	}
	return fmt.Sprintf("%.1f ms", ms)
}

// finitePtr liefert einen Zeiger auf den Wert, wenn er endlich ist; sonst nil.
// Wird für optionale Metriken genutzt, die im JSON als null erscheinen.
func finitePtr(v float64) *float64 {
	if !distribution.IsFinite(v) {
		return nil
	}
	p := v
	return &p
}

// formatMetric formatiert einen Metrikwert; nicht-endliche Werte erscheinen als Gedankenstrich.
func formatMetric(v float64, verb string) string {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return "–"
	}
	return fmt.Sprintf(verb, v)
}

// formatMetricPtr formatiert einen optionalen Metrikwert; nil erscheint als Gedankenstrich.
func formatMetricPtr(p *float64, verb string) string {
	if p == nil {
		return "–"
	}
	return fmt.Sprintf(verb, *p)
}

// formatStat formatiert eine Kennzahl mit vier Nachkommastellen; NaN erscheint als Gedankenstrich.
func formatStat(v float64) string {
	if math.IsNaN(v) {
		return "–"
	}
	return fmt.Sprintf("%.4f", v)
}

// WriteJSONReport schreibt den Bericht als eingerücktes JSON.
func WriteJSONReport(w io.Writer, report FitReport) error {
	report = prepareReport(report)

	encoder := json.NewEncoder(w)
	encoder.SetIndent("", "  ")
	return encoder.Encode(report)
}

// Interne Hilfsfunktionen

// prepareReport sortiert Modelle und berechnet Rangfolge sowie Delta-AIC.
func prepareReport(report FitReport) FitReport {
	report.Models = append(make([]FitRow, 0, len(report.Models)), report.Models...)

	sort.Slice(report.Models, func(i, j int) bool {
		return report.Models[i].AIC < report.Models[j].AIC
	})

	if report.Candidates == 0 {
		report.Candidates = len(report.Models) + len(report.Failures)
	}

	if len(report.Models) > 0 {
		bestAIC := report.Models[0].AIC
		report.BestDistribution = report.Models[0].Name

		aics := make([]float64, len(report.Models))
		for i := range report.Models {
			aics[i] = report.Models[i].AIC
			report.Models[i].DeltaAIC =
				report.Models[i].AIC - bestAIC
		}
		weights := akaikeWeights(aics)
		for i := range report.Models {
			report.Models[i].AkaikeWeight = weights[i]
		}
	}

	return report
}

// akaikeWeights berechnet die Akaike-Gewichte w_i = exp(-Δ_i/2) / Σ_j exp(-Δ_j/2)
// aus einer Menge von AIC-Werten. Die Eingabereihenfolge bleibt erhalten.
func akaikeWeights(aics []float64) []float64 {
	weights := make([]float64, len(aics))
	if len(aics) == 0 {
		return weights
	}
	minAIC := aics[0]
	for _, aic := range aics {
		if aic < minAIC {
			minAIC = aic
		}
	}
	sum := 0.0
	for i, aic := range aics {
		weights[i] = math.Exp(-(aic - minAIC) / 2)
		sum += weights[i]
	}
	for i := range weights {
		weights[i] /= sum
	}
	return weights
}

// discardedSuffix hängt bei verworfenen Eingaben einen Hinweis an die Beobachtungszahl an.
func discardedSuffix(discarded int) string {
	if discarded == 0 {
		return ""
	}
	return fmt.Sprintf(" (verworfen: %d)", discarded)
}

// formatParams formatiert Modellparameter in stabiler, sortierter Reihenfolge.
func formatParams(params map[string]float64) string {
	if len(params) == 0 {
		return "-"
	}

	keys := make([]string, 0, len(params))
	for key := range params {
		keys = append(keys, key)
	}
	sort.Strings(keys)

	parts := make([]string, 0, len(keys))
	for _, key := range keys {
		parts = append(
			parts,
			fmt.Sprintf("%s=%.4g", key, params[key]),
		)
	}

	return strings.Join(parts, ", ")
}

// writeTable schreibt eine Tabelle mit an den Inhalt angepassten Spaltenbreiten.
func writeTable(
	w io.Writer,
	headers []string,
	rows [][]string,
) {
	widths := make([]int, len(headers))

	for i, header := range headers {
		widths[i] = utf8.RuneCountInString(header)
	}

	for _, row := range rows {
		for i, cell := range row {
			width := utf8.RuneCountInString(cell)
			if width > widths[i] {
				widths[i] = width
			}
		}
	}

	printBorder := func() {
		fmt.Fprint(w, "+")
		for _, width := range widths {
			fmt.Fprintf(w, "%s+", strings.Repeat("-", width+2))
		}
		fmt.Fprintln(w)
	}

	printRow := func(cells []string) {
		fmt.Fprint(w, "|")
		for i, cell := range cells {
			fmt.Fprintf(w, " %-*s |", widths[i], cell)
		}
		fmt.Fprintln(w)
	}

	printBorder()
	printRow(headers)
	printBorder()

	for _, row := range rows {
		printRow(row)
	}

	printBorder()
}

// containsModel meldet, ob ein Modell mit dem gegebenen Namen in der Liste ist.
func containsModel(models []FitRow, name string) bool {
	for _, m := range models {
		if m.Name == name {
			return true
		}
	}
	return false
}

// getDistributionName liefert den Anzeigenamen einer Verteilung.
func getDistributionName(dist distribution.ContinuousDistribution) string {
	switch d := dist.(type) {
	case distribution.ZeroInflated:
		return "ZI-" + getDistributionName(d.Base)
	case distribution.Weibull:
		return "Weibull"
	case distribution.LogNormal:
		return "LogNormal"
	case distribution.Gamma:
		return "Gamma"
	case distribution.Normal:
		return "Normal"
	case distribution.SkewNormal:
		return "SkewNormal"
	case distribution.Beta:
		return "Beta"
	case distribution.Exponential:
		return "Exponential"
	case distribution.Gumbel:
		return "Gumbel"
	case distribution.GEV:
		return "GEV"
	case distribution.Laplace:
		return "Laplace"
	case distribution.Logistic:
		return "Logistic"
	case distribution.LogLogistic:
		return "LogLogistic"
	case distribution.BurrXII:
		return "BurrXII"
	case distribution.Rayleigh:
		return "Rayleigh"
	case distribution.Pareto:
		return "Pareto"
	case distribution.ChiSquare:
		return "ChiSquare"
	case distribution.Cauchy:
		return "Cauchy"
	case distribution.StudentT:
		return "StudentT"
	case distribution.InverseGaussian:
		return "InverseGaussian"
	case distribution.GeneralizedGamma:
		return "GeneralizedGamma"
	default:
		return "Unknown"
	}
}

// paramsToMap ordnet Verteilungsparameter ihren benannten Schlüsseln zu.
func paramsToMap(dist distribution.ContinuousDistribution) map[string]float64 {
	values := dist.Params()
	names := dist.ParamNames()
	m := make(map[string]float64, len(values))
	for i, p := range values {
		m[names[i]] = p
	}
	return m
}
