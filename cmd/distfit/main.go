package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/PascalKrausch/godist/internal/cli"
	"github.com/PascalKrausch/godist/internal/plotserver"
	"github.com/PascalKrausch/godist/internal/stats"
	"github.com/PascalKrausch/godist/pkg/distribution"
)

const (
	exitOK      = 0
	exitFailure = 1
	exitUsage   = 2
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

// run führt die CLI aus und liefert den Exit-Code.
// Ergebnisse gehen nach stdout, Warnungen und Fehler nach stderr.
// Ohne Unterbefehl gilt der Flag-Aufruf (-file=…) unverändert.
func run(args []string, stdout, stderr io.Writer) int {
	if len(args) > 0 {
		switch args[0] {
		case "fit":
			return runFitCommand("distfit fit", args[1:], true, stdout, stderr)
		case "list":
			return runListCommand(args[1:], stdout, stderr)
		}
	}
	return runFitCommand("distfit", args, false, stdout, stderr)
}

// runFitCommand parst die Fit-Optionen und führt den Fit aus. Mit allowPositional
// darf die Datei alternativ als einziges Positionsargument angegeben werden.
func runFitCommand(name string, args []string, allowPositional bool, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() { writeUsage(stderr, fs) }

	fileFlag := fs.String("file", "", "Pfad zur Datei (.csv, .json, .txt)")
	column := fs.String("column", "", "CSV/JSON: Spaltenname, Index oder JSON-Pfad (z. B. data.temperatur); ohne Angabe automatische Auswahl")
	delimiter := fs.String("delimiter", "", "CSV: Feldtrennzeichen (auto, ;, ,, tab, |); Standard: auto")
	allModels := fs.Bool("all", false, "Alle Modelle vergleichen statt nur das beste anzuzeigen")
	format := fs.String("format", "text", "Ausgabeformat: text, json oder plot (ohne -all nur das AIC-beste Modell)")
	decimal := fs.String("decimal", "auto", "Dezimaltrennzeichen: auto, . oder ,")
	zeroInflated := fs.Bool("zero-inflated", false, "Nullwerte als Zero-Inflated-Modell (Punktmasse bei 0) modellieren; nur ZI-Kandidaten werden verglichen (Standard: Nullwerte lassen Kandidaten mit Träger (0, ∞) scheitern)")
	distName := fs.String("distribution", "", "Genau eine Verteilung fitten, ohne Vergleich (z. B. weibull)")
	include := fs.String("include", "", "Nur diese Verteilungen verwenden, kommasepariert (z. B. weibull,gamma)")
	exclude := fs.String("exclude", "", "Diese Verteilungen auslassen, kommasepariert (z. B. cauchy,laplace)")
	bootstrap := fs.Int("bootstrap", 0, "Bootstrap-Wiederholungen für Konfidenzintervalle von Parametern und Metriken (0 = aus)")
	bootstrapMethod := fs.String("bootstrap-method", "nonparametric", "Bootstrap-Methode: nonparametric (Datenresampling) oder parametric (Sampling aus dem gefitteten Modell)")
	bootstrapCI := fs.Float64("bootstrap-ci", 0.95, "Konfidenzniveau der Bootstrap-Intervalle in (0, 1)")
	bootstrapSeed := fs.Uint64("bootstrap-seed", 0, "Seed für reproduzierbare Bootstrap-Läufe (0 = zufällig, wird auf stderr ausgegeben)")
	bootstrapModel := fs.String("bootstrap-model", "best", "Für welche Modelle Bootstrap läuft: best (niedrigster AIC) oder all")
	dip := fs.Bool("dip", false, "Hartigan-Dip-Test auf die Stichprobe (Unimodalität; p-Wert per Monte-Carlo)")
	dipSimulations := fs.Int("dip-simulations", 2000, "Monte-Carlo-Simulationen für -dip (2000 bis 10000 empfohlen)")
	dipSeed := fs.Uint64("dip-seed", 1, "Seed für reproduzierbare -dip-Läufe")
	silverman := fs.Bool("silverman", false, "Silverman-Test auf mehr als k Modi (kritische KDE-Bandbreite; p-Wert per Bootstrap)")
	silvermanModes := fs.Int("silverman-modes", 1, "Modenzahl k unter der Nullhypothese von -silverman")
	silvermanSimulations := fs.Int("silverman-simulations", 1000, "Smoothed-Bootstrap-Wiederholungen für -silverman (1000 empfohlen)")
	silvermanSeed := fs.Uint64("silverman-seed", 1, "Seed für reproduzierbare -silverman-Läufe")
	cv := fs.Int("cv", 0, "Cross-Validation-Wiederholungen (wiederholte K-Folds; 0 = aus)")
	cvFolds := fs.Int("cv-folds", 5, "Folds pro Cross-Validation-Wiederholung")
	cvSeed := fs.Uint64("cv-seed", 0, "Seed für reproduzierbare CV-Läufe (0 = zufällig, wird auf stderr ausgegeben)")
	cvModel := fs.String("cv-model", "best", "Für welche Modelle CV läuft: best, all oder eine Zahl (Top-N nach AIC)")
	risk := fs.Bool("risk", false, "Quantil-, VaR/ES- (obere Tail) und Überschreitungskennzahlen für die angepassten Verteilungen berechnen")
	riskQuantiles := fs.String("risk-quantiles", "0.01,0.05,0.25,0.5,0.75,0.9,0.95,0.99,0.999", "Quantilniveaus für -risk, kommasepariert (Werte in (0, 1))")
	riskConfidence := fs.String("risk-confidence", "0.95,0.99", "Konfidenzniveaus für VaR und Expected Shortfall, kommasepariert (Werte in (0, 1))")
	riskThresholds := fs.String("risk-thresholds", "", "Schwellenwerte für Überschreitungswahrscheinlichkeiten P(X > t), kommasepariert (leer = keine)")
	riskModel := fs.String("risk-model", "all", "Für welche Modelle Risiko-Kennzahlen laufen: best oder all")
	riskBootstrap := fs.Bool("risk-bootstrap", false, "Risiko-Kennzahlen zusätzlich pro Bootstrap-Replicate auswerten und als Konfidenzintervalle ausgeben (erfordert -risk und -bootstrap)")
	riskBootstrapES := fs.Bool("risk-bootstrap-es", true, "Expected Shortfall in die Bootstrap-Risikokennzahlen aufnehmen; false spart die ES-Quadratur pro Replicate (erfordert -risk-bootstrap)")
	acf := fs.Bool("acf", false, "Zeitreihendiagnose auf die Stichprobe in Eingabereihenfolge: ACF, PACF und Ljung-Box-Test (setzt äquidistante Beobachtungen voraus)")
	acfMaxLag := fs.Int("acf-maxlag", 10, "Maximaler Lag für -acf (ACF, PACF und Ljung-Box)")
	blockBootstrap := fs.Int("block-bootstrap", 0, "Zirkuläre Block-Bootstrap-Wiederholungen für das Konfidenzintervall des Mittelwerts (0 = aus; erhält Autokorrelation)")
	blockLength := fs.Int("block-length", 0, "Blocklänge L des Block-Bootstraps; 0 = automatisch (n^(1/3) aufgerundet)")
	blockCI := fs.Float64("block-ci", 0.95, "Konfidenzniveau der Block-Bootstrap-Intervalle in (0, 1)")
	blockSeed := fs.Uint64("block-seed", 0, "Seed für reproduzierbare Block-Bootstrap-Läufe (0 = zufällig, wird auf stderr ausgegeben)")
	returnPeriods := fs.String("return-periods", "", "Wiederkehrperioden T für modellbasierte Return Levels, kommasepariert (z. B. 10,50,100; leer = aus)")
	returnModel := fs.String("return-model", "all", "Für welche Modelle Return Levels laufen: best oder all")

	positional, err := parseArgs(fs, args)
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return exitOK
		}
		return exitUsage
	}

	filePath, err := resolveFilePath(*fileFlag, positional, allowPositional)
	if err == nil {
		err = validateFlags(filePath, *column, *delimiter, *format, *decimal)
	}
	bootMethod, bootErr := distribution.ParseBootstrapMethod(*bootstrapMethod)
	if err == nil {
		err = bootErr
	}
	if err == nil {
		err = validateBootstrapFlags(fs, *bootstrap, bootMethod, *bootstrapCI, *bootstrapModel)
	}
	if err == nil {
		err = validateDipFlags(fs, *dip, *dipSimulations, *format)
	}
	if err == nil {
		err = validateSilvermanFlags(fs, *silverman, *silvermanModes, *silvermanSimulations)
	}
	if err == nil {
		err = validateCVFlags(fs, *cv, *cvFolds, *cvModel)
	}
	var riskCfg distribution.RiskConfig
	if err == nil {
		riskCfg, err = buildRiskConfig(*risk, *riskQuantiles, *riskConfidence, *riskThresholds)
	}
	if err == nil {
		err = validateRiskFlags(fs, *risk, riskCfg, *riskModel)
	}
	if err == nil {
		err = validateRiskBootstrapFlags(fs, *riskBootstrap, *bootstrap)
	}
	if err == nil {
		err = validateACFFlags(fs, *acf, *acfMaxLag, *format)
	}
	if err == nil {
		err = validateBlockBootstrapFlags(fs, *blockBootstrap, *blockLength, *blockCI)
	}
	var returnPeriodsList []float64
	if err == nil {
		returnPeriodsList, err = buildReturnPeriods(*returnPeriods)
	}
	if err == nil {
		err = validateReturnLevelFlags(fs, *returnPeriods, *returnModel)
	}
	if err != nil {
		fmt.Fprintf(stderr, "Fehler: %v\n\n", err)
		fs.Usage()
		return exitUsage
	}

	ds, err := cli.ReadDataset(filePath, cli.ReadOptions{Column: *column, Delimiter: *delimiter, Decimal: *decimal})
	if err != nil {
		fmt.Fprintf(stderr, "Fehler beim Einlesen von %s: %v\n", filePath, err)
		return exitFailure
	}
	ds.WriteWarnings(stderr)

	warning, err := cli.ValidateSample(ds.Values)
	if err != nil {
		fmt.Fprintf(stderr, "Fehler: %v\n", err)
		return exitFailure
	}
	if warning != "" {
		fmt.Fprintf(stderr, "Warnung: %s\n", warning)
	}
	policy := distribution.PolicyFastFail
	if *zeroInflated {
		policy = distribution.PolicyZeroInflated
	}
	fitters, err := selectFitters(policy, *distName, *include, *exclude)
	if err != nil {
		fmt.Fprintf(stderr, "Fehler: %v\n\n", err)
		fs.Usage()
		return exitUsage
	}
	bootCfg := distribution.BootstrapConfig{
		B:      *bootstrap,
		Method: bootMethod,
		Level:  *bootstrapCI,
		Seed:   *bootstrapSeed,
	}
	if *riskBootstrap {
		rc := riskCfg
		bootCfg.Risk = &rc
		bootCfg.RiskSkipES = !*riskBootstrapES
	}
	if bootCfg.B > 0 {
		if bootCfg.Seed == 0 {
			bootCfg.Seed = distribution.RandomBootstrapSeed()
		}
		fmt.Fprintf(stderr, "Bootstrap: %d Wiederholungen (%s, %.0f%%-KI, Seed %d, Modell: %s)\n",
			bootCfg.B, bootCfg.Method, bootCfg.Level*100, bootCfg.Seed, *bootstrapModel)
	}
	var dipReport *cli.DipReport
	if *dip {
		res := distribution.DipTest(ds.Values, *dipSimulations, *dipSeed)
		dipReport = &cli.DipReport{
			Dip:         res.Dip,
			PValue:      res.PValue,
			Simulations: *dipSimulations,
			Seed:        *dipSeed,
		}
	}
	var silvermanReport *cli.SilvermanReport
	var silvermanResult *distribution.SilvermanTestResult
	if *silverman {
		res, testErr := distribution.SilvermanTest(ds.Values, *silvermanModes, *silvermanSimulations, *silvermanSeed)
		if testErr != nil {
			fmt.Fprintf(stderr, "Fehler: Silverman-Test fehlgeschlagen: %v\n", testErr)
			return exitFailure
		}
		silvermanResult = &res
		silvermanReport = &cli.SilvermanReport{
			Modes:              res.Modes,
			CriticalBandwidth:  res.CriticalBandwidth,
			ReferenceBandwidth: res.ReferenceBandwidth,
			BandwidthRatio:     res.BandwidthRatio,
			PValue:             res.PValue,
			Simulations:        res.Simulations,
			Seed:               res.Seed,
		}
	}
	if (*acf || *blockBootstrap > 0) && len(ds.Discarded) > 0 {
		fmt.Fprintf(stderr, "Warnung: %d Werte wurden verworfen; die Zeitreihendiagnose (-acf, -block-bootstrap) setzt lückenlose, äquidistante Beobachtungen voraus\n", len(ds.Discarded))
	}
	var timeSeriesReport *cli.TimeSeriesReport
	if *acf {
		// Der effektive Maximal-Lag folgt der statsmodels-Konvention nlags < n/2,
		// damit das Yule-Walker-System für die PACF stabil bleibt.
		effectiveLag := min(*acfMaxLag, max(1, (len(ds.Values)-1)/2))
		acfVals, acfErr := distribution.Autocorrelation(ds.Values, effectiveLag)
		if acfErr != nil {
			fmt.Fprintf(stderr, "Fehler: ACF fehlgeschlagen: %v\n", acfErr)
			return exitFailure
		}
		pacfVals, pacfErr := distribution.PACF(ds.Values, effectiveLag)
		if pacfErr != nil {
			fmt.Fprintf(stderr, "Fehler: PACF fehlgeschlagen: %v\n", pacfErr)
			return exitFailure
		}
		lb, lbErr := distribution.LjungBoxTest(ds.Values, effectiveLag)
		if lbErr != nil {
			fmt.Fprintf(stderr, "Fehler: Ljung-Box-Test fehlgeschlagen: %v\n", lbErr)
			return exitFailure
		}
		timeSeriesReport = &cli.TimeSeriesReport{
			MaxLag:   effectiveLag,
			ACF:      acfVals,
			PACF:     pacfVals,
			LjungBox: lb,
		}
	}
	var blockBootReport *cli.BlockBootstrapReport
	if *blockBootstrap > 0 {
		L := *blockLength
		if L == 0 {
			L = autoBlockLength(len(ds.Values))
		}
		blockCfg := distribution.BlockBootstrapConfig{
			BlockLength: L,
			B:           *blockBootstrap,
			Level:       *blockCI,
			Seed:        *blockSeed,
		}
		if blockCfg.Seed == 0 {
			blockCfg.Seed = distribution.RandomBootstrapSeed()
		}
		res, bbErr := distribution.BlockBootstrapCI(ds.Values, sampleMean, blockCfg)
		if bbErr != nil {
			fmt.Fprintf(stderr, "Fehler: Block-Bootstrap fehlgeschlagen: %v\n", bbErr)
			return exitFailure
		}
		blockBootReport = &cli.BlockBootstrapReport{
			Statistic:            "mean",
			BlockBootstrapResult: *res,
		}
		fmt.Fprintf(stderr, "Block-Bootstrap: %d Wiederholungen (L=%d, %.0f%%-KI, Seed %d, Statistik: mean)\n",
			blockCfg.B, L, blockCfg.Level*100, res.Seed)
	}
	cvCfg := distribution.CVConfig{
		Folds:   *cvFolds,
		Repeats: *cv,
		Seed:    *cvSeed,
	}
	if cvCfg.Repeats > 0 {
		if cvCfg.Seed == 0 {
			cvCfg.Seed = distribution.RandomBootstrapSeed()
		}
		fmt.Fprintf(stderr, "Cross-Validation: %d Wiederholungen x %d Folds (Seed %d, Modell: %s)\n",
			cvCfg.Repeats, cvCfg.Folds, cvCfg.Seed, *cvModel)
	}
	cfg := runConfig{
		format:         *format,
		fitters:        fitters,
		bootstrap:      bootCfg,
		bootstrapScope: *bootstrapModel,
		cv:             cvCfg,
		cvScope:        *cvModel,
		risk:           riskCfg,
		riskScope:      *riskModel,
		returnPeriods:  returnPeriodsList,
		returnScope:    *returnModel,
		diagnostics: diagnostics{
			dip:          dipReport,
			silverman:    silvermanReport,
			silvermanRes: silvermanResult,
			timeSeries:   timeSeriesReport,
			blockBoot:    blockBootReport,
		},
	}
	if *allModels {
		return runAll(stdout, stderr, ds, filePath, cfg)
	}
	return runBest(stdout, stderr, ds, filePath, cfg)
}

// runConfig bündelt die Fit- und Diagnoseoptionen für runAll und runBest.
// Scopes steuern, für welche Modelle Bootstrap, CV, Risiko-Kennzahlen und
// Return Levels berechnet werden ("best", "all" oder bei cv eine Zahl).
type runConfig struct {
	format         string
	fitters        []distribution.Fitter
	bootstrap      distribution.BootstrapConfig
	bootstrapScope string
	cv             distribution.CVConfig
	cvScope        string
	risk           distribution.RiskConfig
	riskScope      string
	returnPeriods  []float64
	returnScope    string
	diagnostics
}

// diagnostics sind die fertig berechneten Berichte der stichprobenbasierten
// Diagnosen; alle Felder dürfen nil sein, wenn die jeweilige Option aus ist.
type diagnostics struct {
	dip          *cli.DipReport
	silverman    *cli.SilvermanReport
	silvermanRes *distribution.SilvermanTestResult
	timeSeries   *cli.TimeSeriesReport
	blockBoot    *cli.BlockBootstrapReport
}

// selectFitters übersetzt die Auswahl-Flags in Kandidaten. -distribution ist ein Sonderfall
// von -include mit genau einem Namen und schließt include und exclude aus.
func selectFitters(policy distribution.ZeroPolicy, distName, include, exclude string) ([]distribution.Fitter, error) {
	if distName != "" && (include != "" || exclude != "") {
		return nil, errors.New("-distribution schließt -include und -exclude aus")
	}
	if distName != "" {
		include = distName
	}
	return distribution.SelectFitters(policy, splitNames(include), splitNames(exclude))
}

func splitNames(list string) []string {
	if list == "" {
		return nil
	}
	return strings.Split(list, ",")
}

// runListCommand führt `distfit list distributions` aus.
func runListCommand(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 || args[0] != "distributions" {
		fmt.Fprintln(stderr, "Fehler: unbekannter oder fehlender Befehl, erwartet: distfit list distributions")
		return exitUsage
	}

	fs := flag.NewFlagSet("distfit list distributions", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprintln(stderr, "Verwendung: distfit list distributions [-format=text|json]")
		fs.PrintDefaults()
	}
	format := fs.String("format", "text", "Ausgabeformat: text oder json")

	positional, err := parseArgs(fs, args[1:])
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return exitOK
		}
		return exitUsage
	}
	if len(positional) > 0 {
		fmt.Fprintf(stderr, "Fehler: unerwartete Argumente: %s\n\n", strings.Join(positional, " "))
		fs.Usage()
		return exitUsage
	}

	specs := distribution.Catalog()
	switch *format {
	case "text":
		err = cli.WriteDistributionsText(stdout, specs)
	case "json":
		err = cli.WriteDistributionsJSON(stdout, specs)
	default:
		fmt.Fprintf(stderr, "Fehler: ungültiges -format %q (erlaubt: text, json)\n\n", *format)
		fs.Usage()
		return exitUsage
	}
	if err != nil {
		fmt.Fprintf(stderr, "Fehler: Ausgabe fehlgeschlagen: %v\n", err)
		return exitFailure
	}
	return exitOK
}

// parseArgs parst Flags und sammelt Positionsargumente, auch wenn sie vor den Flags stehen
// (`distfit fit daten.csv -all`). Nach einem `--` gilt alles Weitere als Positionsargument.
func parseArgs(fs *flag.FlagSet, args []string) ([]string, error) {
	var positional []string
	for {
		if err := fs.Parse(args); err != nil {
			return nil, err
		}
		rest := fs.Args()
		if len(rest) == 0 {
			return positional, nil
		}
		if idx := len(args) - len(rest); idx > 0 && args[idx-1] == "--" {
			return append(positional, rest...), nil
		}
		positional = append(positional, rest[0])
		args = rest[1:]
	}
}

// resolveFilePath bestimmt die Datei aus -file oder dem Positionsargument.
func resolveFilePath(flagValue string, positional []string, allowPositional bool) (string, error) {
	if !allowPositional {
		if len(positional) > 0 {
			return "", fmt.Errorf("unerwartete Argumente: %s", strings.Join(positional, " "))
		}
		return flagValue, nil
	}
	switch {
	case len(positional) == 0:
		return flagValue, nil
	case len(positional) > 1:
		return "", fmt.Errorf("unerwartete Argumente: %s", strings.Join(positional[1:], " "))
	case flagValue != "":
		return "", errors.New("Datei entweder als Argument oder mit -file angeben, nicht beides")
	}
	return positional[0], nil
}

// validateFlags prüft Flag-Kombinationen, bevor Daten gelesen werden.
func validateFlags(filePath, column, delimiter, format, decimal string) error {
	if filePath == "" {
		return errors.New("bitte eine Datei angeben: -file=daten.csv oder distfit fit daten.csv")
	}
	switch strings.ToLower(filepath.Ext(filePath)) {
	case ".csv", ".json", ".txt":
	default:
		return fmt.Errorf("nicht unterstütztes Dateiformat für %s (erlaubt: .csv, .json, .txt)", filePath)
	}
	ext := strings.ToLower(filepath.Ext(filePath))
	if column != "" && ext != ".csv" && ext != ".json" {
		return errors.New("-column wird nur für CSV- und JSON-Dateien unterstützt")
	}
	if delimiter != "" && ext != ".csv" {
		return errors.New("-delimiter wird nur für CSV-Dateien unterstützt")
	}
	if delimiter != "" && !cli.ValidDelimiterSpec(delimiter) {
		return fmt.Errorf("ungültiges -delimiter %q (erlaubt: auto, ;, ,, tab, |)", delimiter)
	}
	switch format {
	case "text", "json", "plot":
	default:
		return fmt.Errorf("ungültiges -format %q (erlaubt: text, json, plot)", format)
	}
	if decimal != "auto" && decimal != "." && decimal != "," {
		return fmt.Errorf("ungültiges -decimal %q (erlaubt: auto, . oder ,)", decimal)
	}
	return nil
}

// validateBootstrapFlags prüft die Bootstrap-Optionen. Die bootstrap-Optionen ohne
// -bootstrap > 0 sind ein Fehler, damit ein versehentlich gesetzter Flag nicht ignoriert wird.
func validateBootstrapFlags(fs *flag.FlagSet, b int, method distribution.BootstrapMethod, level float64, scope string) error {
	if b < 0 {
		return errors.New("-bootstrap muss >= 0 sein")
	}
	if b > distribution.MaxBootstrapReplicates {
		return fmt.Errorf("-bootstrap überschreitet das Maximum von %d", distribution.MaxBootstrapReplicates)
	}
	if level <= 0 || level >= 1 {
		return fmt.Errorf("ungültiges -bootstrap-ci %v (erlaubt: Wert in (0, 1))", level)
	}
	if scope != "best" && scope != "all" {
		return fmt.Errorf("ungültiges -bootstrap-model %q (erlaubt: best, all)", scope)
	}
	if b == 0 {
		var stray []string
		fs.Visit(func(f *flag.Flag) {
			switch f.Name {
			case "bootstrap-method", "bootstrap-ci", "bootstrap-seed", "bootstrap-model":
				stray = append(stray, "-"+f.Name)
			}
		})
		if len(stray) > 0 {
			return fmt.Errorf("%s erfordert -bootstrap > 0", strings.Join(stray, ", "))
		}
	}
	return nil
}

// validateDipFlags prüft die Dip-Optionen. Wie bei -bootstrap sind die
// Unteroptionen ohne -dip ein Aufruffehler; -dip ist mit -format=plot nicht
// kombinierbar, weil das Dashboard das Ergebnis nicht anzeigt.
func validateDipFlags(fs *flag.FlagSet, enabled bool, simulations int, format string) error {
	if enabled {
		if simulations < 1 {
			return fmt.Errorf("-dip-simulations muss >= 1 sein, erhalten: %d", simulations)
		}
		if simulations > distribution.MaxMonteCarloSimulations {
			return fmt.Errorf("-dip-simulations überschreitet das Maximum von %d", distribution.MaxMonteCarloSimulations)
		}
		if format == "plot" {
			return errors.New("-dip ist mit -format=plot nicht kombinierbar (Text- oder JSON-Ausgabe verwenden)")
		}
		return nil
	}
	var stray []string
	fs.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "dip-simulations", "dip-seed":
			stray = append(stray, "-"+f.Name)
		}
	})
	if len(stray) > 0 {
		return fmt.Errorf("%s erfordert -dip", strings.Join(stray, ", "))
	}
	return nil
}

func validateSilvermanFlags(fs *flag.FlagSet, enabled bool, modes, simulations int) error {
	if enabled {
		if modes < 1 {
			return fmt.Errorf("-silverman-modes muss >= 1 sein, erhalten: %d", modes)
		}
		if simulations < 1 {
			return fmt.Errorf("-silverman-simulations muss >= 1 sein, erhalten: %d", simulations)
		}
		if simulations > distribution.MaxMonteCarloSimulations {
			return fmt.Errorf("-silverman-simulations überschreitet das Maximum von %d", distribution.MaxMonteCarloSimulations)
		}
		return nil
	}
	var stray []string
	fs.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "silverman-modes", "silverman-simulations", "silverman-seed":
			stray = append(stray, "-"+f.Name)
		}
	})
	if len(stray) > 0 {
		return fmt.Errorf("%s erfordert -silverman", strings.Join(stray, ", "))
	}
	return nil
}

// validateCVFlags prüft die Cross-Validation-Optionen. Wie bei -bootstrap sind
// die Unteroptionen ohne -cv > 0 ein Aufruffehler.
func validateCVFlags(fs *flag.FlagSet, repeats, folds int, scope string) error {
	if repeats < 0 {
		return errors.New("-cv muss >= 0 sein")
	}
	if folds < 2 {
		return fmt.Errorf("-cv-folds muss >= 2 sein, erhalten: %d", folds)
	}
	if repeats > distribution.MaxCVTasks/folds {
		return fmt.Errorf("-cv × -cv-folds überschreitet das Maximum von %d Tasks", distribution.MaxCVTasks)
	}
	if repeats == 0 {
		var stray []string
		fs.Visit(func(f *flag.Flag) {
			switch f.Name {
			case "cv-folds", "cv-seed", "cv-model":
				stray = append(stray, "-"+f.Name)
			}
		})
		if len(stray) > 0 {
			return fmt.Errorf("%s erfordert -cv > 0", strings.Join(stray, ", "))
		}
		return nil
	}
	switch scope {
	case "best", "all":
		return nil
	}
	if n, err := strconv.Atoi(scope); err == nil && n >= 1 {
		return nil
	}
	return fmt.Errorf("ungültiges -cv-model %q (erlaubt: best, all oder eine Zahl >= 1)", scope)
}

// validateACFFlags prüft die -acf-Optionen. -acf ist mit -format=plot nicht
// kombinierbar, weil das Dashboard die Diagnose nicht anzeigt; -acf-maxlag
// ohne -acf ist ein Aufruffehler.
func validateACFFlags(fs *flag.FlagSet, enabled bool, maxLag int, format string) error {
	if enabled {
		if maxLag < 1 {
			return fmt.Errorf("-acf-maxlag muss >= 1 sein, erhalten: %d", maxLag)
		}
		if format == "plot" {
			return errors.New("-acf ist mit -format=plot nicht kombinierbar (Text- oder JSON-Ausgabe verwenden)")
		}
		return nil
	}
	var stray []string
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "acf-maxlag" {
			stray = append(stray, "-"+f.Name)
		}
	})
	if len(stray) > 0 {
		return fmt.Errorf("%s erfordert -acf", strings.Join(stray, ", "))
	}
	return nil
}

// validateBlockBootstrapFlags prüft die Block-Bootstrap-Optionen. Wie bei
// -bootstrap sind die Unteroptionen ohne -block-bootstrap > 0 ein Aufruffehler.
func validateBlockBootstrapFlags(fs *flag.FlagSet, b, blockLen int, level float64) error {
	if b < 0 {
		return errors.New("-block-bootstrap muss >= 0 sein")
	}
	if b > distribution.MaxBlockBootstrapReplicates {
		return fmt.Errorf("-block-bootstrap überschreitet das Maximum von %d", distribution.MaxBlockBootstrapReplicates)
	}
	if blockLen < 0 {
		return fmt.Errorf("-block-length muss >= 0 sein, erhalten: %d", blockLen)
	}
	if level <= 0 || level >= 1 {
		return fmt.Errorf("ungültiges -block-ci %v (erlaubt: Wert in (0, 1))", level)
	}
	if b == 0 {
		var stray []string
		fs.Visit(func(f *flag.Flag) {
			switch f.Name {
			case "block-length", "block-ci", "block-seed":
				stray = append(stray, "-"+f.Name)
			}
		})
		if len(stray) > 0 {
			return fmt.Errorf("%s erfordert -block-bootstrap > 0", strings.Join(stray, ", "))
		}
	}
	return nil
}

// buildReturnPeriods parst -return-periods. Jede Wiederkehrperiode muss
// endlich und größer als 1 sein (T = 1 ergäbe das 0-Quantil). Ein leerer
// String ergibt nil.
func buildReturnPeriods(list string) ([]float64, error) {
	if strings.TrimSpace(list) == "" {
		return nil, nil
	}
	periods, err := parseFloatList(list)
	if err != nil {
		return nil, fmt.Errorf("-return-periods: %w", err)
	}
	for _, p := range periods {
		if p <= 1 {
			return nil, fmt.Errorf("-return-periods: Wiederkehrperiode %v muss > 1 sein", p)
		}
	}
	return periods, nil
}

// validateReturnLevelFlags prüft den Return-Level-Scope. -return-model ohne
// gesetzte -return-periods ist ein Aufruffehler.
func validateReturnLevelFlags(fs *flag.FlagSet, periods, scope string) error {
	if strings.TrimSpace(periods) == "" {
		var stray []string
		fs.Visit(func(f *flag.Flag) {
			if f.Name == "return-model" {
				stray = append(stray, "-"+f.Name)
			}
		})
		if len(stray) > 0 {
			return errors.New("-return-model erfordert -return-periods")
		}
		return nil
	}
	if scope != "best" && scope != "all" {
		return fmt.Errorf("ungültiges -return-model %q (erlaubt: best, all)", scope)
	}
	return nil
}

// sampleMean ist die Bootstrap-Statistik für -block-bootstrap: der
// Stichprobenmittelwert.
func sampleMean(sample []float64) float64 {
	sum := 0.0
	for _, v := range sample {
		sum += v
	}
	return sum / float64(len(sample))
}

// autoBlockLength wählt die Blocklänge nach der Faustregel ceil(n^(1/3)).
func autoBlockLength(n int) int {
	if n < 1 {
		return 1
	}
	return max(1, int(math.Ceil(math.Pow(float64(n), 1.0/3.0))))
}

// applyBootstrap führt die Bootstrap-Wiederholungen für die gewählten Modelle aus
// und hängt das Ergebnis an FitResult.Bootstrap. scope "best" beschränkt auf das
// Modell mit dem kleinsten AIC, "all" auf alle erfolgreichen Fits.
func applyBootstrap(results []distribution.FitResult, fitters []distribution.Fitter, data []float64, cfg distribution.BootstrapConfig, scope string, stderr io.Writer) {
	if cfg.B <= 0 || len(results) == 0 {
		return
	}
	byName := make(map[string]distribution.Fitter, len(fitters))
	for _, f := range fitters {
		byName[f.Name()] = f
	}

	idxs := make([]int, 0, len(results))
	if scope == "all" {
		for i := range results {
			idxs = append(idxs, i)
		}
	} else {
		best := 0
		for i := range results {
			if results[i].Metrics.AIC < results[best].Metrics.AIC {
				best = i
			}
		}
		idxs = []int{best}
	}

	for _, i := range idxs {
		fitter, ok := byName[results[i].Name]
		if !ok {
			fmt.Fprintf(stderr, "Warnung: kein Fitter für %s, Bootstrap übersprungen\n", results[i].Name)
			continue
		}
		res, err := distribution.BootstrapFit(fitter, results[i].Dist, data, cfg)
		if err != nil {
			fmt.Fprintf(stderr, "Warnung: Bootstrap für %s fehlgeschlagen: %v\n", results[i].Name, err)
			continue
		}
		results[i].Bootstrap = res
	}
}

// buildRiskConfig parst die -risk-Listen in eine RiskConfig. Ohne -risk wird die
// Standardkonfiguration geliefert, die später ignoriert wird.
func buildRiskConfig(enabled bool, quantiles, confidence, thresholds string) (distribution.RiskConfig, error) {
	if !enabled {
		return distribution.RiskConfig{}, nil
	}
	q, err := parseFloatList(quantiles)
	if err != nil {
		return distribution.RiskConfig{}, fmt.Errorf("-risk-quantiles: %w", err)
	}
	c, err := parseFloatList(confidence)
	if err != nil {
		return distribution.RiskConfig{}, fmt.Errorf("-risk-confidence: %w", err)
	}
	th, err := parseFloatList(thresholds)
	if err != nil {
		return distribution.RiskConfig{}, fmt.Errorf("-risk-thresholds: %w", err)
	}
	return distribution.RiskConfig{QuantileLevels: q, ConfidenceLevels: c, Thresholds: th}, nil
}

// parseFloatList parst eine kommaseparierte Liste endlicher Zahlen; Leerzeichen
// werden toleriert, leere Einträge und nicht-endliche Werte sind ein Fehler.
// Ein leerer String ergibt nil.
func parseFloatList(s string) ([]float64, error) {
	if strings.TrimSpace(s) == "" {
		return nil, nil
	}
	parts := strings.Split(s, ",")
	out := make([]float64, 0, len(parts))
	for _, part := range parts {
		v, err := strconv.ParseFloat(strings.TrimSpace(part), 64)
		if err != nil {
			return nil, fmt.Errorf("ungültiger Wert %q", part)
		}
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("ungültiger Wert %q (nicht endlich)", part)
		}
		out = append(out, v)
	}
	return out, nil
}

// validateRiskFlags prüft die Risiko-Optionen. Wie bei -bootstrap sind die
// Unteroptionen ohne -risk ein Aufruffehler; die Niveaus müssen in (0, 1) liegen.
func validateRiskFlags(fs *flag.FlagSet, enabled bool, cfg distribution.RiskConfig, scope string) error {
	if !enabled {
		var stray []string
		fs.Visit(func(f *flag.Flag) {
			switch f.Name {
			case "risk-quantiles", "risk-confidence", "risk-thresholds", "risk-model", "risk-bootstrap", "risk-bootstrap-es":
				stray = append(stray, "-"+f.Name)
			}
		})
		if len(stray) > 0 {
			return fmt.Errorf("%s erfordert -risk", strings.Join(stray, ", "))
		}
		return nil
	}
	if scope != "best" && scope != "all" {
		return fmt.Errorf("ungültiges -risk-model %q (erlaubt: best, all)", scope)
	}
	for _, p := range cfg.QuantileLevels {
		if p <= 0 || p >= 1 {
			return fmt.Errorf("ungültiges Quantilniveau %v in -risk-quantiles (erlaubt: Werte in (0, 1))", p)
		}
	}
	for _, a := range cfg.ConfidenceLevels {
		if a <= 0 || a >= 1 {
			return fmt.Errorf("ungültiges Konfidenzniveau %v in -risk-confidence (erlaubt: Werte in (0, 1))", a)
		}
	}
	return nil
}

// validateRiskBootstrapFlags prüft die Bootstrap-Risiko-Optionen.
// -risk-bootstrap erfordert -bootstrap > 0 (neben -risk, das validateRiskFlags
// prüft); -risk-bootstrap-es ist nur mit -risk-bootstrap gesetzt sinnvoll.
func validateRiskBootstrapFlags(fs *flag.FlagSet, riskBoot bool, bootstrapB int) error {
	if riskBoot {
		if bootstrapB <= 0 {
			return errors.New("-risk-bootstrap erfordert -bootstrap > 0")
		}
		return nil
	}
	var stray []string
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "risk-bootstrap-es" {
			stray = append(stray, "-"+f.Name)
		}
	})
	if len(stray) > 0 {
		return fmt.Errorf("%s erfordert -risk-bootstrap", strings.Join(stray, ", "))
	}
	return nil
}

// applyRisk berechnet die Risiko-Kennzahlen samt empirischer Benchmarks für die
// gewählten Modelle und hängt das Ergebnis an FitResult.Risk. scope "best"
// beschränkt auf das Modell mit dem kleinsten AIC, "all" auf alle erfolgreichen Fits.
func applyRisk(results []distribution.FitResult, data []float64, cfg distribution.RiskConfig, scope string, stderr io.Writer) {
	if len(results) == 0 || len(cfg.QuantileLevels)+len(cfg.ConfidenceLevels)+len(cfg.Thresholds) == 0 {
		return
	}
	idxs := make([]int, 0, len(results))
	if scope == "all" {
		for i := range results {
			idxs = append(idxs, i)
		}
	} else {
		best := 0
		for i := range results {
			if results[i].Metrics.AIC < results[best].Metrics.AIC {
				best = i
			}
		}
		idxs = []int{best}
	}
	for _, i := range idxs {
		res, err := distribution.ComputeRiskWithEmpirical(results[i].Dist, data, cfg)
		if err != nil {
			fmt.Fprintf(stderr, "Warnung: Risiko-Kennzahlen für %s fehlgeschlagen: %v\n", results[i].Name, err)
			continue
		}
		results[i].Risk = &res
	}
}

// applyCV führt die Cross-Validation für die gewählten Modelle aus und hängt
// das Ergebnis an FitResult.CV. scope "best" beschränkt auf das Modell mit dem
// kleinsten AIC, "all" auf alle erfolgreichen Fits, eine Zahl n auf die n
// besten Modelle nach AIC. Alle Modelle nutzen dieselben Fold-Aufteilungen,
// solange Seed und Daten gleich sind.
func applyCV(results []distribution.FitResult, fitters []distribution.Fitter, data []float64, cfg distribution.CVConfig, scope string, stderr io.Writer) {
	if cfg.Repeats <= 0 || len(results) == 0 {
		return
	}
	byName := make(map[string]distribution.Fitter, len(fitters))
	for _, f := range fitters {
		byName[f.Name()] = f
	}

	for _, i := range cvScopeIndices(results, scope) {
		fitter, ok := byName[results[i].Name]
		if !ok {
			fmt.Fprintf(stderr, "Warnung: kein Fitter für %s, Cross-Validation übersprungen\n", results[i].Name)
			continue
		}
		res, err := distribution.CrossValidate(fitter, data, cfg)
		if err != nil {
			fmt.Fprintf(stderr, "Warnung: Cross-Validation für %s fehlgeschlagen: %v\n", results[i].Name, err)
			continue
		}
		results[i].CV = res
	}
}

// cvScopeIndices liefert die Indizes der Modelle, für die CV läuft:
// "best" das Modell mit dem kleinsten AIC, "all" alle, eine Zahl n die n
// besten Modelle nach AIC.
func cvScopeIndices(results []distribution.FitResult, scope string) []int {
	if len(results) == 0 {
		return nil
	}
	if scope == "all" {
		idxs := make([]int, len(results))
		for i := range results {
			idxs[i] = i
		}
		return idxs
	}

	order := make([]int, len(results))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(a, b int) bool {
		return results[order[a]].Metrics.AIC < results[order[b]].Metrics.AIC
	})
	if scope == "best" {
		return order[:1]
	}
	if n, err := strconv.Atoi(scope); err == nil {
		if n > len(order) {
			n = len(order)
		}
		return order[:n]
	}
	return order[:1]
}

// applyReturnLevels berechnet die modellbasierten Return Levels für die
// konfigurierten Wiederkehrperioden und hängt das Ergebnis an
// FitResult.ReturnLevels. scope "best" beschränkt auf das Modell mit dem
// kleinsten AIC, "all" auf alle erfolgreichen Fits.
func applyReturnLevels(results []distribution.FitResult, periods []float64, scope string, stderr io.Writer) {
	if len(periods) == 0 || len(results) == 0 {
		return
	}
	for _, i := range cvScopeIndices(results, scope) {
		levels, err := distribution.ComputeReturnLevels(results[i].Dist, periods)
		if err != nil {
			fmt.Fprintf(stderr, "Warnung: Return Levels für %s fehlgeschlagen: %v\n", results[i].Name, err)
			continue
		}
		results[i].ReturnLevels = levels
	}
}

// runAll vergleicht alle Verteilungen und gibt den Bericht aus.
func runAll(stdout, stderr io.Writer, ds cli.Dataset, filePath string, cfg runConfig) int {
	start := time.Now()
	results, failures, err := distribution.SelectAllModelsFromFitters(ds.Values, cfg.fitters)
	if err != nil {
		fmt.Fprintf(stderr, "Fehler: Fitting fehlgeschlagen: %v\n", err)
		return exitFailure
	}
	applyBootstrap(results, cfg.fitters, ds.Values, cfg.bootstrap, cfg.bootstrapScope, stderr)
	applyCV(results, cfg.fitters, ds.Values, cfg.cv, cfg.cvScope, stderr)
	applyRisk(results, ds.Values, cfg.risk, cfg.riskScope, stderr)
	applyReturnLevels(results, cfg.returnPeriods, cfg.returnScope, stderr)
	totalDuration := time.Since(start)

	if cfg.format == "plot" {
		return runPlot(stderr, ds.Values, results, totalDuration, cfg.silvermanRes)
	}

	report := cli.BuildFitReport(results, failures, filePath, ds.Column, stats.Describe(ds.Values), len(ds.Discarded))
	report.Dip = cfg.dip
	report.Silverman = cfg.silverman
	report.TimeSeries = cfg.timeSeries
	report.BlockBootstrap = cfg.blockBoot
	report.TotalDurationMs = float64(totalDuration) / float64(time.Millisecond)

	if cfg.format == "json" {
		if err := cli.WriteJSONReport(stdout, report); err != nil {
			fmt.Fprintf(stderr, "Fehler: JSON-Ausgabe fehlgeschlagen: %v\n", err)
			return exitFailure
		}
	} else if err := cli.WriteTextReport(stdout, report); err != nil {
		fmt.Fprintf(stderr, "Fehler: Report-Erstellung fehlgeschlagen: %v\n", err)
		return exitFailure
	}

	if len(results) == 0 {
		fmt.Fprintln(stderr, "Fehler: Kein Modell konnte angepasst werden.")
		return exitFailure
	}
	return exitOK
}

// runPlot startet das interaktive Dashboard, öffnet den Browser und blockiert bis Strg+C.
func runPlot(stderr io.Writer, values []float64, results []distribution.FitResult, fitDuration time.Duration, silverman *distribution.SilvermanTestResult) int {
	if len(results) == 0 {
		fmt.Fprintln(stderr, "Fehler: Kein Modell konnte angepasst werden.")
		return exitFailure
	}

	source := cli.BuildPlotSource(values, results, silverman)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	err := plotserver.Serve(ctx, source, func(url string) {
		fmt.Fprintf(stderr, "Dashboard: %s\nFit-Zeit gesamt: %s\nBeenden mit Strg+C.\n", url, fitDuration.Round(time.Millisecond))
		if err := cli.OpenBrowser(url); err != nil {
			fmt.Fprintf(stderr, "Warnung: Browser konnte nicht geöffnet werden: %v\n", err)
		}
	})
	if err != nil {
		fmt.Fprintf(stderr, "Fehler: Dashboard fehlgeschlagen: %v\n", err)
		return exitFailure
	}
	return exitOK
}

// runBest gibt nur das AIC-beste Modell aus. Mit -format=json erscheint es als
// einziger Eintrag im JSON-Bericht, mit -format=plot als einziges Dashboard-Modell.
// Bootstrap, CV, Risiko-Kennzahlen und Return Levels laufen immer nur für das
// beste Modell (scope "best"), unabhängig von den konfigurierten Scopes.
func runBest(stdout, stderr io.Writer, ds cli.Dataset, filePath string, cfg runConfig) int {
	start := time.Now()
	results, failures, err := distribution.SelectAllModelsFromFitters(ds.Values, cfg.fitters)
	if err != nil {
		fmt.Fprintf(stderr, "Fehler: Fitting fehlgeschlagen: %v\n", err)
		return exitFailure
	}
	if len(results) == 0 {
		fmt.Fprintln(stderr, "Fehler: kein geeignetes Modell gefunden")
		return exitFailure
	}
	best := 0
	for i := range results {
		if results[i].Metrics.AIC < results[best].Metrics.AIC {
			best = i
		}
	}
	applyBootstrap(results, cfg.fitters, ds.Values, cfg.bootstrap, "best", stderr)
	applyCV(results, cfg.fitters, ds.Values, cfg.cv, "best", stderr)
	applyRisk(results, ds.Values, cfg.risk, "best", stderr)
	applyReturnLevels(results, cfg.returnPeriods, "best", stderr)
	result := results[best]
	totalDuration := time.Since(start)

	if cfg.format == "plot" {
		return runPlot(stderr, ds.Values, []distribution.FitResult{result}, totalDuration, cfg.silvermanRes)
	}

	if cfg.format == "json" {
		desc := stats.Describe(ds.Values)
		report := cli.BuildFitReport([]distribution.FitResult{result}, failures, filePath, ds.Column, desc, len(ds.Discarded))
		report.Candidates = len(results) + len(failures)
		report.Dip = cfg.dip
		report.Silverman = cfg.silverman
		report.TimeSeries = cfg.timeSeries
		report.BlockBootstrap = cfg.blockBoot
		report.TotalDurationMs = float64(totalDuration) / float64(time.Millisecond)
		if err := cli.WriteJSONReport(stdout, report); err != nil {
			fmt.Fprintf(stderr, "Fehler: JSON-Ausgabe fehlgeschlagen: %v\n", err)
			return exitFailure
		}
		return exitOK
	}

	cli.WriteSummary(stdout, result.Dist, result.Metrics, ds.Column, stats.Describe(ds.Values), len(ds.Discarded), cli.SummaryOptions{
		Bootstrap:      result.Bootstrap,
		CV:             result.CV,
		Risk:           result.Risk,
		ReturnLevels:   result.ReturnLevels,
		Dip:            cfg.dip,
		Silverman:      cfg.silverman,
		TimeSeries:     cfg.timeSeries,
		BlockBootstrap: cfg.blockBoot,
	})
	return exitOK
}

func writeUsage(w io.Writer, fs *flag.FlagSet) {
	fmt.Fprintln(w, "Verwendung:")
	fmt.Fprintln(w, "  distfit -file=<datei> [optionen]")
	fmt.Fprintln(w, "  distfit fit <datei> [optionen]")
	fmt.Fprintln(w, "  distfit list distributions [-format=text|json]")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "Passt Verteilungen an Daten an und vergleicht sie nach AIC.")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "Optionen:")
	fs.PrintDefaults()
	fmt.Fprintln(w)
	fmt.Fprintln(w, "Beispiele:")
	fmt.Fprintln(w, "  distfit -file=werte.txt")
	fmt.Fprintln(w, "  distfit fit werte.txt -all")
	fmt.Fprintln(w, "  distfit fit werte.txt -distribution=weibull")
	fmt.Fprintln(w, "  distfit list distributions")
	fmt.Fprintln(w, "  distfit -file=daten.csv -column=density -all")
	fmt.Fprintln(w, "  distfit -file=daten.csv -column=2 -decimal=, -all -format=json")
	fmt.Fprintln(w, "  distfit -file=daten.csv -delimiter=tab -column=density -all")
	fmt.Fprintln(w, "  distfit -file=werte.txt -all -format=plot")
	fmt.Fprintln(w, "  distfit -file=daten.csv -column=citric -zero-inflated -all")
	fmt.Fprintln(w, "  distfit fit werte.txt -bootstrap=1000 -bootstrap-seed=42")
	fmt.Fprintln(w, "  distfit fit werte.txt -dip -dip-seed=42")
	fmt.Fprintln(w, "  distfit fit zeiten.txt -acf -block-bootstrap=500 -return-periods=10,50,100")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "Exit-Codes: 0 Erfolg, 1 Daten- oder Fitting-Fehler, 2 Aufruf-Fehler")
}
