package cli

import (
	"fmt"
	"io"
	"strings"

	"github.com/PascalKrausch/godist/pkg/distribution"
)

// TimeSeriesReport bündelt die Zeitreihendiagnose der Eingabestichprobe in
// ihrer ursprünglichen Reihenfolge: biased ACF und PACF (Yule-Walker) für die
// Lags 0 bis MaxLag sowie der Ljung-Box-Test auf seriell unabhängige
// Beobachtungen. Die Diagnose setzt äquidistante Beobachtungen voraus.
type TimeSeriesReport struct {
	MaxLag   int                         `json:"max_lag"`
	ACF      []float64                   `json:"acf"`
	PACF     []float64                   `json:"pacf"`
	LjungBox distribution.LjungBoxResult `json:"ljung_box"`
}

// BlockBootstrapReport ist das Ergebnis des zirkulären Block-Bootstrap für
// eine Stichprobenstatistik (derzeit der Mittelwert). Statistic benennt die
// ausgewertete Funktion, damit der Bericht ohne Rückgriff auf den Aufruf
// lesbar bleibt.
type BlockBootstrapReport struct {
	Statistic string `json:"statistic"`
	distribution.BlockBootstrapResult
}

// SummaryOptions bündelt die optionalen Zusatzinformationen für WriteSummary.
// Alle Felder dürfen nil sein, wenn die jeweilige Diagnose nicht lief.
type SummaryOptions struct {
	Bootstrap      *distribution.BootstrapResult
	CV             *distribution.CVResult
	Risk           *distribution.RiskResult
	Dip            *DipReport
	Silverman      *SilvermanReport
	TimeSeries     *TimeSeriesReport
	BlockBootstrap *BlockBootstrapReport
	// ReturnLevels sind die modellbasierten Rückkehrstufen des Einzelmodells
	// (WriteSummary); nil, wenn -return-periods nicht gesetzt war.
	ReturnLevels []distribution.ReturnLevel
}

// writeTimeSeriesSection gibt die Zeitreihendiagnose als Block aus.
// ts == nil (Flag nicht gesetzt) lässt den Bericht unverändert.
func writeTimeSeriesSection(w io.Writer, ts *TimeSeriesReport) {
	if ts == nil {
		return
	}
	fmt.Fprintln(w, "Time-series diagnostics (input order; assumes equidistant observations)")
	fmt.Fprintln(w, "---------------------------------------------")
	if len(ts.ACF) > 1 {
		rows := make([][]string, 0, len(ts.ACF)-1)
		for k := 1; k < len(ts.ACF); k++ {
			pacf := "–"
			if k < len(ts.PACF) {
				pacf = formatStat(ts.PACF[k])
			}
			rows = append(rows, []string{
				fmt.Sprintf("%d", k),
				formatStat(ts.ACF[k]),
				pacf,
			})
		}
		writeTable(w, []string{"Lag", "ACF", "PACF"}, rows)
	}
	lb := ts.LjungBox
	fmt.Fprintf(w, "Ljung-Box (lags=%d): Q = %.4f, p = %.4g\n", lb.Lags, lb.Q, lb.PValue)
	fmt.Fprintln(w)
}

// writeBlockBootstrapSection gibt das Block-Bootstrap-Konfidenzintervall
// aus. bb == nil (Flag nicht gesetzt) lässt den Bericht unverändert.
func writeBlockBootstrapSection(w io.Writer, bb *BlockBootstrapReport) {
	if bb == nil {
		return
	}
	fmt.Fprintf(w, "Block bootstrap (%s, statistic=%s, L=%d)\n", bb.Method, bb.Statistic, bb.BlockLength)
	fmt.Fprintln(w, "----------------------------------------")
	fmt.Fprintf(w, "%d/%d Replicates erfolgreich", bb.Replicates, bb.Requested)
	if bb.Failed > 0 {
		fmt.Fprintf(w, ", %d fehlgeschlagen", bb.Failed)
	}
	fmt.Fprintf(w, " (%s, Seed %d, %s)\n", percentLabel(bb.Level), bb.Seed, formatRuntime(bb.DurationMs))
	fmt.Fprintf(w, "%s: %.4g  [%.4g, %.4g]\n", bb.Statistic, bb.Mean, bb.Lo, bb.Hi)
	fmt.Fprintln(w)
}

// writeReturnLevelsSection gibt die modellbasierten Return Levels der Modelle
// aus, für die -return-periods lief. Modelle ohne Return Levels werden
// übersprungen; die Spalten sind die konfigurierten Wiederkehrperioden.
func writeReturnLevelsSection(w io.Writer, models []FitRow) {
	type entry struct {
		model  FitRow
		levels []distribution.ReturnLevel
	}
	var entries []entry
	for _, m := range models {
		if len(m.ReturnLevels) > 0 {
			entries = append(entries, entry{model: m, levels: m.ReturnLevels})
		}
	}
	if len(entries) == 0 {
		return
	}

	headers := []string{"Model"}
	for _, rl := range entries[0].levels {
		headers = append(headers, fmt.Sprintf("T=%g", rl.Period))
	}
	rows := make([][]string, 0, len(entries))
	for _, e := range entries {
		row := []string{e.model.Name}
		for _, rl := range e.levels {
			row = append(row, formatNullable(rl.Level))
		}
		rows = append(rows, row)
	}

	fmt.Fprintln(w)
	fmt.Fprintln(w, "Return levels (model-based, z_T = Q(1 - 1/T))")
	fmt.Fprintln(w, "--------------------------------------------")
	writeTable(w, headers, rows)
	fmt.Fprintln(w, returnLevelNote)
	fmt.Fprintln(w)
}

// writeReturnLevelsBlock gibt die Rückkehrstufen eines einzelnen Modells aus.
func writeReturnLevelsBlock(w io.Writer, levels []distribution.ReturnLevel) {
	if len(levels) == 0 {
		return
	}
	fmt.Fprintln(w, "Return Levels (modellbasiert, z_T = Q(1 - 1/T); setzt Stationarität voraus)")
	parts := make([]string, 0, len(levels))
	for _, rl := range levels {
		parts = append(parts, fmt.Sprintf("T=%g → %s", rl.Period, formatNullable(rl.Level)))
	}
	fmt.Fprintf(w, "  %s\n", strings.Join(parts, ", "))
}

// returnLevelNote weist darauf hin, dass Return Levels die (bedingte)
// Stationarität der Zeitreihe voraussetzen.
const returnLevelNote = "Hinweis: Return Levels setzen (bedingte) Stationarität der Zeitreihe voraus; die Zeitreihendiagnose (ACF, Ljung-Box) oben gibt Hinweise auf Abhängigkeit."
