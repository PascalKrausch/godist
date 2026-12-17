package cli

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func writeTempFile(t *testing.T, name, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestReadDatasetDecimalComma(t *testing.T) {
	path := writeTempFile(t, "d.txt", "1,5\n2,25\n")
	ds, err := ReadDataset(path, ReadOptions{Decimal: ","})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1.5, 2.25}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
}

func TestReadDatasetDiscardsInvalidTxtValues(t *testing.T) {
	path := writeTempFile(t, "d.txt", "1.5\nabc\nNaN\nInf\n\n2.5\n")
	ds, err := ReadDataset(path, ReadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1.5, 2.5}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
	if len(ds.Discarded) != 3 {
		t.Fatalf("Discarded = %d, want 3: %+v", len(ds.Discarded), ds.Discarded)
	}
	if ds.Discarded[0].Location != "Zeile 2" || ds.Discarded[0].Reason != "nicht als Zahl lesbar" {
		t.Errorf("first discard = %+v", ds.Discarded[0])
	}
}

func TestReadDatasetCSVSingleNumericColumnIsAutoSelected(t *testing.T) {
	path := writeTempFile(t, "d.csv", "name;value\na;1.5\nb;2.5\n")
	ds, err := ReadDataset(path, ReadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if ds.Column != "value" {
		t.Errorf("Column = %q, want value", ds.Column)
	}
	if want := []float64{1.5, 2.5}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
}

func TestReadDatasetCSVCommaDelimiterAutoDetected(t *testing.T) {
	path := writeTempFile(t, "d.csv", "name,value\na,1.5\nb,2.5\n")
	ds, err := ReadDataset(path, ReadOptions{Column: "value"})
	if err != nil {
		t.Fatal(err)
	}
	if ds.Column != "value" {
		t.Errorf("Column = %q, want value", ds.Column)
	}
	if want := []float64{1.5, 2.5}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
}

func TestReadDatasetCSVTabDelimiterAutoDetected(t *testing.T) {
	path := writeTempFile(t, "d.csv", "name\tvalue\na\t1.5\nb\t2.5\n")
	ds, err := ReadDataset(path, ReadOptions{Column: "value"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1.5, 2.5}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
}

func TestReadDatasetCSVDecimalCommaAutoDetected(t *testing.T) {
	path := writeTempFile(t, "d.csv", "name;value\na;1,5\nb;2,25\n")
	ds, err := ReadDataset(path, ReadOptions{Column: "value"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1.5, 2.25}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
}

func TestReadDatasetCSVExplicitDelimiterOverridesSniffing(t *testing.T) {
	// Ohne -delimiter würde das Komma als Trennzeichen gelesen und die
	// einspaltige Datei in zwei Spalten zerlegt.
	path := writeTempFile(t, "d.csv", "1,5\n2,25\n")
	ds, err := ReadDataset(path, ReadOptions{Delimiter: ";", Decimal: ","})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1.5, 2.25}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
}

func TestReadDatasetCSVInvalidDelimiterSpec(t *testing.T) {
	path := writeTempFile(t, "d.csv", "a;b\n1;2\n")
	if _, err := ReadDataset(path, ReadOptions{Delimiter: "x"}); err == nil {
		t.Fatal("expected error for unknown delimiter")
	}
}

func TestReadDatasetDelimiterOnlyForCSV(t *testing.T) {
	path := writeTempFile(t, "d.txt", "1\n2\n")
	if _, err := ReadDataset(path, ReadOptions{Delimiter: ";"}); err == nil {
		t.Fatal("expected error for -delimiter on txt file")
	}
}

func TestReadDatasetCSVGermanThousandsWithDecimalComma(t *testing.T) {
	path := writeTempFile(t, "d.csv", "wert\n1.234,56\n2.000,50\n")
	ds, err := ReadDataset(path, ReadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1234.56, 2000.5}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
}

func TestReadDatasetCSVEnglishThousandsWithDecimalPoint(t *testing.T) {
	// Komma ist hier Teil der Zahlen (Tausender), nicht Trennzeichen; die
	// Inkonsistenz lässt das Sniffing auf ";" (eine Spalte) zurückfallen.
	path := writeTempFile(t, "d.csv", "value\n1,234.56\n2,000.50\n")
	ds, err := ReadDataset(path, ReadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1234.56, 2000.5}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
}

func TestReadDatasetTXTDecimalCommaAutoDetected(t *testing.T) {
	path := writeTempFile(t, "d.txt", "1,5\n2,25\n")
	ds, err := ReadDataset(path, ReadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1.5, 2.25}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
}

func TestReadDatasetCSVMixedDecimalKeepsDotDefault(t *testing.T) {
	// Gleichstand der Hinweise: "." gewinnt, "1,5" wird verworfen.
	path := writeTempFile(t, "d.csv", "a;b\n1.5;x\n1,5;y\n")
	ds, err := ReadDataset(path, ReadOptions{Column: "a"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1.5}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
	if len(ds.Discarded) != 1 {
		t.Fatalf("Discarded = %+v, want 1 entry", ds.Discarded)
	}
}

func TestReadDatasetCSVMultipleNumericColumnsRequireColumn(t *testing.T) {
	path := writeTempFile(t, "d.csv", "a;b\n1;2\n3;4\n")
	_, err := ReadDataset(path, ReadOptions{})
	if err == nil || !strings.Contains(err.Error(), "-column") {
		t.Fatalf("err = %v, want hint to use -column", err)
	}
}

func TestReadDatasetCSVColumnByNameAndIndex(t *testing.T) {
	path := writeTempFile(t, "d.csv", "a;b\n1;10\n3;30\n")

	byName, err := ReadDataset(path, ReadOptions{Column: "b"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{10, 30}; !reflect.DeepEqual(byName.Values, want) {
		t.Errorf("by name Values = %v, want %v", byName.Values, want)
	}

	byIndex, err := ReadDataset(path, ReadOptions{Column: "0"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1, 3}; !reflect.DeepEqual(byIndex.Values, want) {
		t.Errorf("by index Values = %v, want %v", byIndex.Values, want)
	}
}

func TestReadDatasetCSVUnknownColumnListsAvailable(t *testing.T) {
	path := writeTempFile(t, "d.csv", "a;b\n1;10\n")
	_, err := ReadDataset(path, ReadOptions{Column: "zz"})
	if err == nil || !strings.Contains(err.Error(), "Verfügbare Spalten: a, b") {
		t.Fatalf("err = %v, want list of available columns", err)
	}
}

func TestReadDatasetHeaderlessCSVRejectsColumnName(t *testing.T) {
	path := writeTempFile(t, "d.csv", "1;10\n3;30\n")
	_, err := ReadDataset(path, ReadOptions{Column: "density"})
	if err == nil {
		t.Fatal("expected error for name on headerless CSV")
	}
}

func TestReadDatasetCSVRaggedRowDiscardsMissingCell(t *testing.T) {
	path := writeTempFile(t, "d.csv", "a;b\n1;10\n2\n3;30\n")
	ds, err := ReadDataset(path, ReadOptions{Column: "b"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{10, 30}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
	if len(ds.Discarded) != 1 {
		t.Fatalf("Discarded = %+v, want one entry", ds.Discarded)
	}
}

func TestReadDatasetStripsUTF8BOM(t *testing.T) {
	path := writeTempFile(t, "d.csv", "\ufeffvalue\n1.5\n2.5\n")
	ds, err := ReadDataset(path, ReadOptions{Column: "value"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1.5, 2.5}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
}

func TestReadDatasetJSONNullIsDiscarded(t *testing.T) {
	path := writeTempFile(t, "d.json", `[1.5, null, 2.5, "x"]`)
	ds, err := ReadDataset(path, ReadOptions{Column: ""})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1.5, 2.5}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
	if len(ds.Discarded) != 2 {
		t.Fatalf("Discarded = %+v, want 2 entries", ds.Discarded)
	}
}

func TestReadDatasetColumnOnlyForCSV(t *testing.T) {
	path := writeTempFile(t, "d.txt", "1\n2\n")
	if _, err := ReadDataset(path, ReadOptions{Column: "x"}); err == nil {
		t.Fatal("expected error for -column on txt file")
	}
	path2 := writeTempFile(t, "d2.txt", "1\n2\n")
	if _, err := ReadDataset(path2, ReadOptions{Column: "x"}); err == nil {
		t.Fatal("expected error for -column on txt file")
	}
}

func TestReadDatasetNoValidValuesIsError(t *testing.T) {
	path := writeTempFile(t, "d.txt", "abc\nNaN\n")
	if _, err := ReadDataset(path, ReadOptions{}); err == nil {
		t.Fatal("expected error when no valid values remain")
	}
}

func TestReadDatasetNestedJSON(t *testing.T) {
	// Test mit verschachtelter JSON-Struktur wie Open-Meteo
	path := writeTempFile(t, "d.json", `{"hourly":{"wind_speed_10m":[1.5,2.5,3.5]}}`)
	ds, err := ReadDataset(path, ReadOptions{Column: ""})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1.5, 2.5, 3.5}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
}

func TestReadDatasetNestedJSONMultipleArrays(t *testing.T) {
	// Mehrere Datenarrays ohne -column müssen fehlschlagen und die Pfade nennen.
	path := writeTempFile(t, "d.json", `{"a":[1,2],"b":[3,4]}`)
	_, err := ReadDataset(path, ReadOptions{Column: ""})
	if err == nil || !strings.Contains(err.Error(), "-column") {
		t.Fatalf("err = %v, want hint to use -column", err)
	}
	for _, want := range []string{"a", "b"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("err = %v, want path %q mentioned", err, want)
		}
	}
}

func TestReadDatasetNestedJSONSelectArrayByPath(t *testing.T) {
	path := writeTempFile(t, "d.json", `{"a":[1,2],"b":[3,4]}`)
	ds, err := ReadDataset(path, ReadOptions{Column: "b"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{3, 4}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
	if ds.Column != "b" {
		t.Errorf("Column = %q, want b", ds.Column)
	}
}

func TestReadDatasetNestedJSONSelectNestedPath(t *testing.T) {
	path := writeTempFile(t, "d.json", `{"outer":{"inner":{"vals":[5,6]}},"other":[9]}`)
	_, err := ReadDataset(path, ReadOptions{Column: ""})
	if err == nil {
		t.Fatal("expected error for multiple arrays")
	}
	ds, err := ReadDataset(path, ReadOptions{Column: "outer.inner.vals"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{5, 6}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
}

func TestReadDatasetJSONObjectArray(t *testing.T) {
	// Array von Objekten innerhalb eines Objekts wird gefunden.
	path := writeTempFile(t, "d.json", `{"data":[{"x":1},{"x":2},{"x":3}]}`)
	ds, err := ReadDataset(path, ReadOptions{Column: ""})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1, 2, 3}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
}

func TestReadDatasetJSONObjectArraySelectField(t *testing.T) {
	// "pfad.feld" wählt ein Feld innerhalb des Objekt-Arrays.
	path := writeTempFile(t, "d.json", `{"data":[{"temp":1,"druck":10},{"temp":2,"druck":20}]}`)
	ds, err := ReadDataset(path, ReadOptions{Column: "data.temp"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1, 2}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
	if ds.Column != "temp" {
		t.Errorf("Column = %q, want temp", ds.Column)
	}
}

func TestReadDatasetJSONArrayOfNestedArrays(t *testing.T) {
	// Verschachtelte Arrays werden eineflach gelesen.
	path := writeTempFile(t, "d.json", `[[1,2],[3,4]]`)
	ds, err := ReadDataset(path, ReadOptions{Column: ""})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1, 2, 3, 4}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
}

func TestReadDatasetJSONTrailingData(t *testing.T) {
	for _, content := range []string{"[1,2] garbage", "[1,2] [3,4]", `{"a":[1]} {"b":[2]}`} {
		path := writeTempFile(t, "d.json", content)
		if _, err := ReadDataset(path, ReadOptions{}); err == nil {
			t.Fatalf("expected error for trailing data in %q", content)
		}
	}
}

func TestReadDatasetJSONPrimitiveIsError(t *testing.T) {
	for _, content := range []string{"42", `"foo"`, "null", "true"} {
		path := writeTempFile(t, "d.json", content)
		if _, err := ReadDataset(path, ReadOptions{}); err == nil {
			t.Fatalf("expected error for JSON primitive %q", content)
		}
	}
}

func TestReadDatasetJSONColumnOnNumbersArray(t *testing.T) {
	path := writeTempFile(t, "d.json", `[1,2,3]`)
	if _, err := ReadDataset(path, ReadOptions{Column: "x"}); err == nil {
		t.Fatal("expected error for -column on JSON numbers array")
	}
}

func TestReadDatasetJSONUnknownPathListsCandidates(t *testing.T) {
	path := writeTempFile(t, "d.json", `{"data":[1,2]}`)
	_, err := ReadDataset(path, ReadOptions{Column: "zzz"})
	if err == nil || !strings.Contains(err.Error(), "data") {
		t.Fatalf("err = %v, want available path mentioned", err)
	}
}

func TestReadDatasetJSONArrayOfObjectsWithColumn(t *testing.T) {
	// Test mit Array von Objekten und -column
	path := writeTempFile(t, "d.json", `[{"value": 1.5}, {"value": 2.5}, {"value": 3.5}]`)
	ds, err := ReadDataset(path, ReadOptions{Column: "value"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1.5, 2.5, 3.5}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
	if ds.Column != "value" {
		t.Errorf("Column = %q, want value", ds.Column)
	}
}

func TestReadDatasetJSONArrayOfObjectsAutoDetect(t *testing.T) {
	// Test mit Array von Objekten und einem numerischen Feld (Auto-Detection)
	path := writeTempFile(t, "d.json", `[{"wind_speed": 1.5}, {"wind_speed": 2.5}]`)
	ds, err := ReadDataset(path, ReadOptions{Column: ""})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1.5, 2.5}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
	if ds.Column != "wind_speed" {
		t.Errorf("Column = %q, want wind_speed", ds.Column)
	}
}

func TestReadDatasetJSONArrayOfObjectsMultipleNumericFieldsRequireColumn(t *testing.T) {
	// Test mit Array von Objekten und mehreren numerischen Feldern ohne -column
	path := writeTempFile(t, "d.json", `[{"a": 1, "b": 2}, {"a": 3, "b": 4}]`)
	_, err := ReadDataset(path, ReadOptions{Column: ""})
	if err == nil || !strings.Contains(err.Error(), "-column") {
		t.Fatalf("err = %v, want hint to use -column", err)
	}
}

func TestReadDatasetJSONArrayOfObjectsUnknownField(t *testing.T) {
	// Test mit nicht existierendem Feld - sollte fehlschlagen, weil keine gültigen Werte
	path := writeTempFile(t, "d.json", `[{"value": 1.5}, {"value": 2.5}]`)
	_, err := ReadDataset(path, ReadOptions{Column: "unknown"})
	if err == nil {
		t.Fatal("expected error when no valid values found")
	}
}

func TestReadDatasetJSONArrayOfObjectsWithNonNumericValues(t *testing.T) {
	// Test mit gemischten Werten im Feld
	path := writeTempFile(t, "d.json", `[{"value": 1.5}, {"value": "x"}, {"value": 2.5}]`)
	ds, err := ReadDataset(path, ReadOptions{Column: "value"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1.5, 2.5}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
	if len(ds.Discarded) != 1 {
		t.Fatalf("Discarded = %+v, want 1 entry", ds.Discarded)
	}
}

func TestReadDatasetJSONArrayOfObjectsEmptyFieldName(t *testing.T) {
	// Ein numerisches Feld mit leerem Namen ist nicht adressierbar
	// (column == "" bedeutet Auto-Detection) und darf keine Endlosrekursion
	// in der Auto-Detection auslösen.
	path := writeTempFile(t, "d.json", `[{"":0},{"":0}]`)
	_, err := ReadDataset(path, ReadOptions{})
	if err == nil {
		t.Fatal("expected error for empty field name")
	}
}

func TestReadDatasetJSONArrayOfObjectsRealWorldExample(t *testing.T) {
	// Test mit dem echten Beispiel aus der Datei
	path := writeTempFile(t, "d.json", `[{"year": 1985, "max_wind_gust": 91.4}, {"year": 1986, "max_wind_gust": 108.4}]`)
	ds, err := ReadDataset(path, ReadOptions{Column: "max_wind_gust"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{91.4, 108.4}; !reflect.DeepEqual(ds.Values, want) {
		t.Fatalf("Values = %v, want %v", ds.Values, want)
	}
	if ds.Column != "max_wind_gust" {
		t.Errorf("Column = %q, want max_wind_gust", ds.Column)
	}
}

func TestDatasetWriteWarnings(t *testing.T) {
	t.Run("no discards writes nothing", func(t *testing.T) {
		var buf strings.Builder
		ds := Dataset{Values: []float64{1, 2}}
		ds.WriteWarnings(&buf)
		if buf.Len() != 0 {
			t.Errorf("WriteWarnings wrote %q, want empty output", buf.String())
		}
	})

	t.Run("discards are summarized", func(t *testing.T) {
		var buf strings.Builder
		ds := Dataset{
			Values: []float64{1, 2, 3},
			Discarded: []Discard{
				{Location: "Zeile 2", Value: "abc", Reason: "nicht als Zahl lesbar"},
				{Location: "Zeile 5", Value: "NaN", Reason: "nicht endlich"},
			},
		}
		ds.WriteWarnings(&buf)
		out := buf.String()
		for _, want := range []string{"Warnung: 2 von 5 Werten verworfen", "Zeile 2", "abc", "nicht als Zahl lesbar"} {
			if !strings.Contains(out, want) {
				t.Errorf("WriteWarnings output does not contain %q:\n%s", want, out)
			}
		}
	})

	t.Run("more than five discards are truncated", func(t *testing.T) {
		var buf strings.Builder
		ds := Dataset{Values: []float64{1}}
		for i := 0; i < 7; i++ {
			ds.Discarded = append(ds.Discarded, Discard{Location: "x", Value: "v", Reason: "r"})
		}
		ds.WriteWarnings(&buf)
		out := buf.String()
		if !strings.Contains(out, "... und 2 weitere") {
			t.Errorf("WriteWarnings output does not contain truncation notice:\n%s", out)
		}
	})
}
