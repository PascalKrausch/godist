package cli

import (
	"bufio"
	"bytes"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// ReadOptions steuert, wie eine Datendatei gelesen wird.
type ReadOptions struct {
	// Column ist eine Spaltenname, ein 0-basierter Index (nur CSV) oder ein
	// JSON-Pfad/Feldname (z. B. "hourly.wind_speed_10m" oder "data.temperatur").
	// Ist Column leer, wird die einzige numerische Spalte bzw. das einzige
	// Datenarray verwendet; gibt es mehrere, schlägt das Einlesen fehl.
	Column string
	// Delimiter ist das CSV-Feldtrennzeichen: "" oder "auto" erkennt es aus den
	// Daten (Standard); explizit: ";", ",", "tab" oder "|".
	Delimiter string
	// Decimal ist das Dezimaltrennzeichen: "" oder "auto" erkennt es aus den
	// Daten (Standard); explizit: "." oder ",".
	Decimal string
}

// Discard beschreibt einen Eingabewert, der nicht in den Datensatz übernommen wurde.
type Discard struct {
	Location string
	Value    string
	Reason   string
}

// Dataset ist das Ergebnis des Einlesens. Values enthält nur übernommene Werte.
type Dataset struct {
	Values    []float64
	Column    string
	Discarded []Discard
}

// ReadDataset liest eine .txt-, .json- oder .csv-Datei und liefert die gültigen Werte
// zusammen mit allen verworfenen Eingaben.
func ReadDataset(path string, opts ReadOptions) (Dataset, error) {
	if opts.Decimal == "" {
		opts.Decimal = "auto"
	}

	ext := strings.ToLower(filepath.Ext(path))
	if opts.Column != "" && ext != ".csv" && ext != ".json" {
		return Dataset{}, fmt.Errorf("-column wird nur für CSV- und JSON-Dateien unterstützt")
	}
	if opts.Delimiter != "" && opts.Delimiter != "auto" && ext != ".csv" {
		return Dataset{}, fmt.Errorf("-delimiter wird nur für CSV-Dateien unterstützt")
	}

	var ds Dataset
	var err error
	switch ext {
	case ".json":
		ds, err = readJSON(path, opts.Column)
	case ".txt":
		ds, err = readTXT(path, opts.Decimal)
	case ".csv":
		ds, err = readCSV(path, opts)
	default:
		return Dataset{}, fmt.Errorf("nicht unterstütztes Dateiformat: %q (erlaubt: .csv, .json, .txt)", ext)
	}
	if err != nil {
		return Dataset{}, err
	}

	if len(ds.Values) == 0 {
		return Dataset{}, fmt.Errorf("keine gültigen numerischen Werte gefunden (%d verworfen)", len(ds.Discarded))
	}
	return ds, nil
}

// WriteWarnings schreibt eine Zusammenfassung verworfener Werte, sofern vorhanden.
func (d Dataset) WriteWarnings(w io.Writer) {
	if len(d.Discarded) == 0 {
		return
	}

	const maxShown = 5
	total := len(d.Values) + len(d.Discarded)
	fmt.Fprintf(w, "Warnung: %d von %d Werten verworfen, %d verwendet\n", len(d.Discarded), total, len(d.Values))
	for i, discard := range d.Discarded {
		if i == maxShown {
			fmt.Fprintf(w, "  ... und %d weitere\n", len(d.Discarded)-maxShown)
			break
		}
		fmt.Fprintf(w, "  %s: %q (%s)\n", discard.Location, discard.Value, discard.Reason)
	}
}

func (d *Dataset) discard(location, value, reason string) {
	d.Discarded = append(d.Discarded, Discard{Location: location, Value: value, Reason: reason})
}

func readTXT(path, decimal string) (Dataset, error) {
	file, err := os.Open(path)
	if err != nil {
		return Dataset{}, err
	}
	defer file.Close()

	type textLine struct {
		line int
		text string
	}
	var lines []textLine
	scanner := bufio.NewScanner(file)
	line := 0
	for scanner.Scan() {
		line++
		text := strings.TrimSpace(scanner.Text())
		if text == "" {
			continue
		}
		lines = append(lines, textLine{line: line, text: text})
	}
	if err := scanner.Err(); err != nil {
		return Dataset{}, err
	}

	if decimal == "auto" {
		cells := make([]string, len(lines))
		for i, l := range lines {
			cells[i] = l.text
		}
		decimal = inferDecimal(cells)
	}

	var ds Dataset
	for _, l := range lines {
		location := fmt.Sprintf("Zeile %d", l.line)
		if v, reason := parseCell(l.text, decimal); reason != "" {
			ds.discard(location, l.text, reason)
		} else {
			ds.Values = append(ds.Values, v)
		}
	}
	return ds, nil
}

func readJSON(path string, column string) (Dataset, error) {
	file, err := os.Open(path)
	if err != nil {
		return Dataset{}, err
	}
	defer file.Close()

	decoder := json.NewDecoder(file)
	decoder.UseNumber()
	var raw any
	if err := decoder.Decode(&raw); err != nil {
		return Dataset{}, fmt.Errorf("ungültiges JSON: %w", err)
	}
	// Nach dem ersten Wert darf nichts mehr folgen.
	var extra any
	switch err := decoder.Decode(&extra); {
	case err == io.EOF:
	case err == nil:
		return Dataset{}, fmt.Errorf("zusätzliche Daten nach dem JSON-Wert")
	default:
		return Dataset{}, fmt.Errorf("ungültiges JSON: %w", err)
	}

	return datasetFromJSON(raw, column)
}

// datasetFromJSON erzeugt den Datensatz aus einem dekodierten JSON-Wert.
// Ein Top-Level-Array wird direkt verwendet, ein Objekt wird rekursiv nach
// Datenarrays durchsucht.
func datasetFromJSON(raw any, column string) (Dataset, error) {
	switch val := raw.(type) {
	case []any:
		return datasetFromJSONArray(val, column)
	case map[string]any:
		return datasetFromJSONObject(val, column)
	default:
		return Dataset{}, fmt.Errorf("JSON muss ein Array oder Objekt sein")
	}
}

// datasetFromJSONArray liest ein Top-Level-JSON-Array. Arrays von Objekten
// werden über das Feld column (oder per Auto-Detection) gelesen, alles andere
// Element für Element auf Zahlen geprüft.
func datasetFromJSONArray(items []any, column string) (Dataset, error) {
	flat := flattenJSONArray(items)
	if isArrayOfObjects(flat) {
		return readJSONArrayOfObjects(flat, column)
	}
	if column != "" {
		return Dataset{}, fmt.Errorf("-column wird nur für JSON-Arrays von Objekten unterstützt")
	}
	return readJSONNumbers(flat), nil
}

// readJSONNumbers übernimmt die numerischen Elemente eines JSON-Arrays und
// verwirft alle anderen Werte.
func readJSONNumbers(items []any) Dataset {
	var ds Dataset
	for i, item := range items {
		location := fmt.Sprintf("Element %d", i+1)
		if v, ok := item.(json.Number); ok {
			if value, reason := parseCell(v.String(), "."); reason != "" {
				ds.discard(location, v.String(), reason)
			} else {
				ds.Values = append(ds.Values, value)
			}
		} else {
			ds.discard(location, fmt.Sprint(item), "kein Zahlenwert")
		}
	}
	return ds
}

// datasetFromJSONObject sucht in einem JSON-Objekt rekursiv nach Datenarrays.
// Ohne column muss genau ein Kandidat existieren, sonst muss mit column ein
// Pfad gewählt werden.
func datasetFromJSONObject(obj map[string]any, column string) (Dataset, error) {
	candidates := findJSONCandidates(obj)

	if column != "" {
		cand, field, err := selectJSONCandidate(candidates, column)
		if err != nil {
			return Dataset{}, err
		}
		return datasetFromCandidate(cand, field)
	}

	if len(candidates) == 0 {
		return Dataset{}, fmt.Errorf("kein numerisches Array im JSON gefunden")
	}
	if len(candidates) > 1 {
		return Dataset{}, fmt.Errorf("mehrere Datenarrays gefunden (%s); bitte mit -column einen Pfad wählen", jsonCandidatePaths(candidates))
	}
	return datasetFromCandidate(candidates[0], "")
}

type jsonCandidateKind int

const (
	jsonCandidateNumbers jsonCandidateKind = iota
	jsonCandidateObjects
)

// jsonCandidate ist ein im JSON-Objekt gefundenes Datenarray samt Pfad.
type jsonCandidate struct {
	path  string
	items []any
	kind  jsonCandidateKind
}

// findJSONCandidates durchsucht ein JSON-Objekt rekursiv nach Zahlenarrays und
// Arrays von Objekten. Der Pfad nutzt "." als Trennzeichen (z. B.
// "hourly.wind_speed_10m").
func findJSONCandidates(obj map[string]any) []jsonCandidate {
	var out []jsonCandidate
	var walk func(v any, path string)
	walk = func(v any, path string) {
		switch val := v.(type) {
		case map[string]any:
			// Schlüssel sortiert durchsuchen, damit die Reihenfolge deterministisch ist
			keys := make([]string, 0, len(val))
			for key := range val {
				keys = append(keys, key)
			}
			sort.Strings(keys)
			for _, key := range keys {
				walk(val[key], joinJSONPath(path, key))
			}
		case []any:
			flat := flattenJSONArray(val)
			switch {
			case isNumericArray(flat):
				out = append(out, jsonCandidate{path: path, items: flat, kind: jsonCandidateNumbers})
			case isArrayOfObjects(flat):
				out = append(out, jsonCandidate{path: path, items: flat, kind: jsonCandidateObjects})
			default:
				for i, item := range flat {
					walk(item, fmt.Sprintf("%s[%d]", path, i))
				}
			}
		}
	}
	walk(obj, "")
	return out
}

// selectJSONCandidate wählt den Kandidaten, dessen Pfad zu column passt.
// Die Form "pfad.feld" wählt zusätzlich ein Feld innerhalb eines Arrays von
// Objekten.
func selectJSONCandidate(candidates []jsonCandidate, column string) (jsonCandidate, string, error) {
	for _, c := range candidates {
		if c.path == column {
			return c, "", nil
		}
	}
	if i := strings.LastIndexByte(column, '.'); i > 0 {
		path, field := column[:i], column[i+1:]
		for _, c := range candidates {
			if c.path == path {
				return c, field, nil
			}
		}
	}
	if len(candidates) == 0 {
		return jsonCandidate{}, "", fmt.Errorf("kein Datenarray im JSON gefunden")
	}
	return jsonCandidate{}, "", fmt.Errorf("Datenarray %q nicht gefunden. Verfügbare Pfade: %s", column, jsonCandidatePaths(candidates))
}

// datasetFromCandidate erzeugt den Datensatz aus einem gefundenen Kandidaten.
// field ist nur für Arrays von Objekten zulässig.
func datasetFromCandidate(c jsonCandidate, field string) (Dataset, error) {
	if c.kind == jsonCandidateObjects {
		return readJSONArrayOfObjects(c.items, field)
	}
	if field != "" {
		return Dataset{}, fmt.Errorf("Feld %q nur für JSON-Arrays von Objekten möglich", field)
	}
	ds := readJSONNumbers(c.items)
	if c.path != "" {
		ds.Column = c.path
	}
	return ds, nil
}

// joinJSONPath verbindet ein Basis-Pfadsegment mit einem Schlüssel.
func joinJSONPath(base, key string) string {
	if base == "" {
		return key
	}
	return base + "." + key
}

// jsonCandidatePaths listet die Pfade aller Kandidaten auf.
func jsonCandidatePaths(candidates []jsonCandidate) string {
	paths := make([]string, len(candidates))
	for i, c := range candidates {
		paths[i] = c.path
	}
	return strings.Join(paths, ", ")
}

// flattenJSONArray macht aus ineinander verschachtelten JSON-Arrays eine
// flache Liste. Objekte und andere Werte bleiben unverändert.
func flattenJSONArray(items []any) []any {
	var out []any
	for _, item := range items {
		if sub, ok := item.([]any); ok {
			out = append(out, flattenJSONArray(sub)...)
		} else {
			out = append(out, item)
		}
	}
	return out
}

// isNumericArray prüft, ob ein Array nur Zahlen enthält
func isNumericArray(arr []any) bool {
	if len(arr) == 0 {
		return false
	}
	for _, item := range arr {
		if _, ok := item.(json.Number); !ok {
			return false
		}
	}
	return true
}

// isArrayOfObjects prüft, ob ein Array nur Objekte (maps) enthält
func isArrayOfObjects(arr []any) bool {
	if len(arr) == 0 {
		return false
	}
	for _, item := range arr {
		if _, ok := item.(map[string]any); !ok {
			return false
		}
	}
	return true
}

// readJSONArrayOfObjects liest ein Array von Objekten und extrahiert Werte aus einem Feld
func readJSONArrayOfObjects(items []any, column string) (Dataset, error) {
	var ds Dataset

	// Wenn column angegeben ist, Werte aus diesem Feld extrahieren
	if column != "" {
		for i, item := range items {
			obj, ok := item.(map[string]any)
			if !ok {
				ds.discard(fmt.Sprintf("Element %d", i+1), fmt.Sprint(item), "kein Objekt")
				continue
			}
			value, ok := obj[column]
			if !ok {
				ds.discard(fmt.Sprintf("Element %d", i+1), fmt.Sprint(item), fmt.Sprintf("Feld %q nicht gefunden", column))
				continue
			}
			location := fmt.Sprintf("Element %d, Feld %q", i+1, column)
			switch v := value.(type) {
			case json.Number:
				if num, reason := parseCell(v.String(), "."); reason != "" {
					ds.discard(location, v.String(), reason)
				} else {
					ds.Values = append(ds.Values, num)
				}
			default:
				ds.discard(location, fmt.Sprint(v), "kein Zahlenwert")
			}
		}
		ds.Column = column
		return ds, nil
	}

	// Auto-Detection: Finde das erste numerische Feld
	numericFields := extractNumericFields(items)
	if len(numericFields) == 0 {
		return Dataset{}, fmt.Errorf("kein numerisches Feld im JSON-Array gefunden")
	}
	if len(numericFields) > 1 {
		names := make([]string, len(numericFields))
		for i, f := range numericFields {
			names[i] = f
		}
		return Dataset{}, fmt.Errorf("mehrere numerische Felder gefunden (%s); bitte mit -column ein Feld wählen", strings.Join(names, ", "))
	}

	// Verwende das einzige numerische Feld
	return readJSONArrayOfObjects(items, numericFields[0])
}

// extractNumericFields findet alle Felder, die in mindestens einem Objekt einen numerischen Wert haben
func extractNumericFields(items []any) []string {
	fields := make(map[string]bool)
	for _, item := range items {
		obj, ok := item.(map[string]any)
		if !ok {
			continue
		}
		for key, value := range obj {
			// Leere Feldnamen sind nicht adressierbar: column == "" bedeutet
			// Auto-Detection, nicht die Auswahl des leeren Feldes.
			if key == "" {
				continue
			}
			if isNumericValue(value) {
				fields[key] = true
			}
		}
	}
	if len(fields) == 0 {
		return nil
	}
	// Sortiere die Felder alphabetisch für deterministisches Verhalten
	result := make([]string, 0, len(fields))
	for key := range fields {
		result = append(result, key)
	}
	sort.Strings(result)
	return result
}

// isNumericValue prüft, ob ein Wert numerisch ist (json.Number)
func isNumericValue(v any) bool {
	_, ok := v.(json.Number)
	return ok
}

func readCSV(path string, opts ReadOptions) (Dataset, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Dataset{}, err
	}

	delim, err := resolveDelimiter(opts.Delimiter, data)
	if err != nil {
		return Dataset{}, err
	}

	reader := csv.NewReader(bytes.NewReader(data))
	reader.Comma = delim
	reader.TrimLeadingSpace = true
	reader.FieldsPerRecord = -1
	records, err := reader.ReadAll()
	if err != nil {
		return Dataset{}, fmt.Errorf("CSV-Datei konnte nicht gelesen werden: %w", err)
	}
	if len(records) == 0 {
		return Dataset{}, fmt.Errorf("CSV-Datei ist leer")
	}

	// Ein UTF-8-BOM (z. B. aus Excel) würde den ersten Spaltennamen verfälschen.
	records[0][0] = strings.TrimPrefix(records[0][0], "\ufeff")

	if opts.Decimal == "auto" {
		opts.Decimal = inferDecimal(allCells(records))
	}

	hasHeader := !rowHasNumber(records[0], opts.Decimal)
	start := 0
	var header []string
	if hasHeader {
		start = 1
		header = trimAll(records[0])
	}

	colIdx, colName, err := resolveColumn(records[start:], header, opts)
	if err != nil {
		return Dataset{}, err
	}

	var ds Dataset
	ds.Column = colName
	for i := start; i < len(records); i++ {
		row := records[i]
		location := fmt.Sprintf("Zeile %d", i+1)
		if colIdx >= len(row) {
			ds.discard(location, "", fmt.Sprintf("Spalte %d fehlt in dieser Zeile", colIdx))
			continue
		}
		cell := row[colIdx]
		if v, reason := parseCell(cell, opts.Decimal); reason != "" {
			ds.discard(location, strings.TrimSpace(cell), reason)
		} else {
			ds.Values = append(ds.Values, v)
		}
	}
	return ds, nil
}

// resolveColumn bestimmt den Index und Namen der zu lesenden CSV-Spalte.
func resolveColumn(rows [][]string, header []string, opts ReadOptions) (int, string, error) {
	if opts.Column != "" {
		if idx, err := strconv.Atoi(opts.Column); err == nil {
			if idx < 0 {
				return 0, "", fmt.Errorf("Spaltenindex darf nicht negativ sein: %d", idx)
			}
			if idx < len(header) {
				return idx, header[idx], nil
			}
			return idx, fmt.Sprintf("column_%d", idx), nil
		}

		if header == nil {
			return 0, "", fmt.Errorf("Spalte '%s' angegeben, aber die Datei hat keine Kopfzeile; bitte einen 0-basierten Index verwenden", opts.Column)
		}
		for i, name := range header {
			if name == opts.Column {
				return i, name, nil
			}
		}
		return 0, "", fmt.Errorf("Spalte '%s' nicht gefunden. Verfügbare Spalten: %s", opts.Column, strings.Join(header, ", "))
	}

	numeric := numericColumns(rows, opts.Decimal)
	switch len(numeric) {
	case 0:
		return 0, "", fmt.Errorf("keine numerische Spalte gefunden")
	case 1:
		idx := numeric[0]
		if idx < len(header) {
			return idx, header[idx], nil
		}
		return idx, fmt.Sprintf("column_%d", idx), nil
	default:
		names := make([]string, len(numeric))
		for i, idx := range numeric {
			if idx < len(header) {
				names[i] = header[idx]
			} else {
				names[i] = strconv.Itoa(idx)
			}
		}
		return 0, "", fmt.Errorf("mehrere numerische Spalten gefunden (%s); bitte mit -column eine Spalte wählen", strings.Join(names, ", "))
	}
}

// numericColumns liefert die Indizes aller Spalten, die mindestens einen gültigen Zahlenwert enthalten.
func numericColumns(rows [][]string, decimal string) []int {
	found := map[int]bool{}
	for _, row := range rows {
		for j, cell := range row {
			if _, reason := parseCell(cell, decimal); reason == "" {
				found[j] = true
			}
		}
	}

	var indices []int
	for j := range found {
		indices = append(indices, j)
	}
	sort.Ints(indices)
	return indices
}

func rowHasNumber(row []string, decimal string) bool {
	for _, cell := range row {
		if _, reason := parseCell(cell, decimal); reason == "" {
			return true
		}
	}
	return false
}

func trimAll(row []string) []string {
	out := make([]string, len(row))
	for i, cell := range row {
		out[i] = strings.TrimSpace(cell)
	}
	return out
}

// parseCell wandelt eine Eingabe in eine endliche Zahl um.
// Ist reason nicht leer, wurde der Wert nicht übernommen.
func parseCell(raw, decimal string) (value float64, reason string) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return 0, "leer"
	}
	if decimal == "," {
		s = stripThousandsSeparator(s, '.', ',')
		s = strings.ReplaceAll(s, ",", ".")
	} else if decimal == "." {
		s = stripThousandsSeparator(s, ',', '.')
	}

	v, err := strconv.ParseFloat(s, 64)
	switch {
	case errors.Is(err, strconv.ErrRange):
		return 0, "außerhalb des Zahlenbereichs"
	case err != nil:
		return 0, "nicht als Zahl lesbar"
	case math.IsNaN(v) || math.IsInf(v, 0):
		return 0, "NaN oder Unendlich"
	}
	return v, ""
}

// csvDelimiters sind die Kandidaten für Trennzeichen und Decimal-Werte,
// die resolveDelimiter akzeptiert.
var csvDelimiters = []struct {
	spec string
	r    rune
}{
	{";", ';'},
	{",", ','},
	{"tab", '\t'},
	{"|", '|'},
}

// ValidDelimiterSpec meldet, ob spec ein erlaubter Wert für -delimiter ist
// ("", "auto" oder einer der csvDelimiters, außerdem ein literales Tab).
func ValidDelimiterSpec(spec string) bool {
	if spec == "" || spec == "auto" || spec == "\t" {
		return true
	}
	for _, d := range csvDelimiters {
		if spec == d.spec {
			return true
		}
	}
	return false
}

// resolveDelimiter bestimmt das Feldtrennzeichen: bei "" oder "auto" wird es
// aus den Daten erkannt, sonst muss spec einer der csvDelimiters entsprechen.
func resolveDelimiter(spec string, data []byte) (rune, error) {
	if spec == "" || spec == "auto" {
		return sniffDelimiter(data), nil
	}
	for _, d := range csvDelimiters {
		if spec == d.spec || spec == string(d.r) {
			return d.r, nil
		}
	}
	return 0, fmt.Errorf("ungültiges Trennzeichen %q (erlaubt: auto, ;, ,, tab, |)", spec)
}

// sniffMaxRecords begrenzt die Stichprobe für die Trennzeichen-Erkennung.
const sniffMaxRecords = 200

// sniffDelimiter erkennt das Feldtrennzeichen, indem die ersten Zeilen
// versuchsweise mit jedem Kandidaten zerlegt werden. Der Score ist das
// Produkt aus der Anzahl der Zeilen mit der häufigsten Feldanzahl und dieser
// Feldanzahl; ein Kandidat, dessen erstes Record (meist die Kopfzeile) dieselbe
// Feldanzahl hat, bekommt den doppelten Score, weil echte CSVs dort gleich
// viele Spalten haben. Bei Gleichstand entscheidet die Reihenfolge der
// Kandidaten.
func sniffDelimiter(data []byte) rune {
	best := rune(';')
	bestScore := -1
	for _, d := range csvDelimiters {
		matches, fields, firstMatch, ok := countFieldConsistency(data, d.r)
		if !ok {
			continue
		}
		score := matches * fields
		if firstMatch {
			score *= 2
		}
		if score > bestScore {
			best, bestScore = d.r, score
		}
	}
	return best
}

// countFieldConsistency zerlegt eine Stichprobe von data mit delim und liefert
// die Anzahl der Zeilen mit der häufigsten Feldanzahl, diese Feldanzahl und ob
// das erste Record dieselbe Feldanzahl hat. ok ist false, wenn der Kandidat die
// Datei nicht fehlerfrei parsen kann oder keine Records liefert.
func countFieldConsistency(data []byte, delim rune) (matches, fields int, firstMatch, ok bool) {
	reader := csv.NewReader(bytes.NewReader(data))
	reader.Comma = delim
	reader.FieldsPerRecord = -1
	counts := make(map[int]int)
	total := 0
	var firstFields int
	for i := 0; i < sniffMaxRecords; i++ {
		rec, err := reader.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return 0, 0, false, false
		}
		if total == 0 {
			firstFields = len(rec)
		}
		counts[len(rec)]++
		total++
	}
	if total == 0 {
		return 0, 0, false, false
	}
	for n, c := range counts {
		if c > matches {
			matches, fields = c, n
		}
	}
	return matches, fields, firstFields == fields, true
}

// inferDecimal erkennt das Dezimaltrennzeichen aus den Zellen. Zellen mit
// beiden Zeichen ("1.234,56" bzw. "1,234.56") stimmen für das rechte
// Trennzeichen; Zellen mit genau einem Separator und ein bis zwei
// Nachkommastellen stimmen für dieses Zeichen. Bei Gleichstand oder ohne
// Hinweise gewinnt ".".
func inferDecimal(cells []string) string {
	var dotVotes, commaVotes int
	for _, raw := range cells {
		s := strings.TrimSpace(raw)
		if !numericLike(s) {
			continue
		}
		lastDot := strings.LastIndexByte(s, '.')
		lastComma := strings.LastIndexByte(s, ',')
		switch {
		case lastDot >= 0 && lastComma >= 0:
			if lastComma > lastDot {
				commaVotes++
			} else {
				dotVotes++
			}
		case lastComma >= 0:
			if singleDecimalSeparator(s, ',') {
				commaVotes++
			}
		case lastDot >= 0:
			if singleDecimalSeparator(s, '.') {
				dotVotes++
			}
		}
	}
	if commaVotes > dotVotes {
		return ","
	}
	return "."
}

// numericLike meldet, ob s nur aus Ziffern, Dezimal-/Tausenderzeichen, Vorzeichen
// und Exponenten bestehen könnte und mindestens eine Ziffer enthält.
func numericLike(s string) bool {
	if s == "" {
		return false
	}
	hasDigit := false
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= '0' && c <= '9':
			hasDigit = true
		case c == '.' || c == ',' || c == '+' || c == '-' || c == 'e' || c == 'E':
		default:
			return false
		}
	}
	return hasDigit
}

// singleDecimalSeparator meldet, ob sep in s genau einmal vorkommt und von
// ein bis zwei Ziffern (optional gefolgt von einem Exponenten) abgeschlossen
// wird, z. B. "1,5" oder "12.34".
func singleDecimalSeparator(s string, sep byte) bool {
	if strings.Count(s, string(sep)) != 1 {
		return false
	}
	rest := s[strings.IndexByte(s, sep)+1:]
	if i := strings.IndexAny(rest, "eE"); i >= 0 {
		rest = rest[:i]
	}
	if len(rest) < 1 || len(rest) > 2 {
		return false
	}
	for i := 0; i < len(rest); i++ {
		if rest[i] < '0' || rest[i] > '9' {
			return false
		}
	}
	return true
}

// allCells liefert alle Zellen aller Records in einem flachen Slice.
func allCells(records [][]string) []string {
	var cells []string
	for _, row := range records {
		cells = append(cells, row...)
	}
	return cells
}

// stripThousandsSeparator entfernt das Tausendertrennzeichen other aus
// Zellen, die auch das Dezimalzeichen decimal enthalten, z. B. "1.234,56"
// bei decimal="," oder "1,234.56" bei decimal=".". Zellen ohne
// Dezimalzeichen bleiben unverändert, damit z. B. "1.5" bei decimal=","
// weiter als 1.5 gelesen wird.
func stripThousandsSeparator(s string, other byte, decimal byte) string {
	if !strings.ContainsRune(s, rune(decimal)) {
		return s
	}
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		if s[i] == other && isThousandsGroup(s, i) {
			continue
		}
		b.WriteByte(s[i])
	}
	return b.String()
}

// isThousandsGroup meldet, ob das Zeichen an Position i (ein Separator) von
// genau drei Ziffern und danach einem weiteren Separator oder dem Ende der
// Zelle gefolgt wird.
func isThousandsGroup(s string, i int) bool {
	j := i + 1
	for k := 0; k < 3; k++ {
		if j+k >= len(s) || s[j+k] < '0' || s[j+k] > '9' {
			return false
		}
	}
	j += 3
	if j >= len(s) {
		return true
	}
	return s[j] == '.' || s[j] == ','
}
