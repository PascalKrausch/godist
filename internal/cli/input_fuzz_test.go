package cli

import (
	"bytes"
	"encoding/json"
	"math"
	"strings"
	"testing"
)

func requireFiniteDataset(t *testing.T, ds Dataset) {
	t.Helper()
	for i, v := range ds.Values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("Values[%d] = %v, want finite value", i, v)
		}
	}
	for i, d := range ds.Discarded {
		if d.Reason == "" {
			t.Fatalf("Discarded[%d].Reason is empty: %+v", i, d)
		}
	}
}

func FuzzReadDataset(f *testing.F) {
	f.Add("1.5\nabc\n2.5\n", uint8(0), "", "", "")
	f.Add(`{"a":[1,2]}`, uint8(1), "", "", "")
	f.Add("name;value\na;1,5\n", uint8(2), "value", ";", ",")
	f.Fuzz(func(t *testing.T, content string, ext uint8, column, delimiter, decimal string) {
		var name string
		switch ext % 3 {
		case 0:
			name = "data.txt"
		case 1:
			name = "data.json"
		default:
			name = "data.csv"
		}

		opts := ReadOptions{}
		switch ext % 3 {
		case 0:
			opts.Decimal = decimal
		case 1:
			opts.Column = column
		default:
			opts.Column = column
			opts.Delimiter = delimiter
			opts.Decimal = decimal
		}

		path := writeTempFile(t, name, content)
		ds, err := ReadDataset(path, opts)
		if err != nil {
			return
		}
		if len(ds.Values) == 0 {
			t.Fatal("ReadDataset returned empty Values without error")
		}
		requireFiniteDataset(t, ds)
	})
}

func FuzzParseCell(f *testing.F) {
	f.Add("1.5", ".")
	f.Add("1,5", ",")
	f.Add("NaN", ".")
	f.Add("1.234,56", ",")
	f.Fuzz(func(t *testing.T, raw, decimal string) {
		value, reason := parseCell(raw, decimal)
		if reason == "" {
			if math.IsNaN(value) || math.IsInf(value, 0) {
				t.Fatalf("parseCell(%q, %q) = %v, want finite value", raw, decimal, value)
			}
			return
		}
		if value != 0 {
			t.Fatalf("parseCell(%q, %q) returned value %v with reason %q", raw, decimal, value, reason)
		}
	})
}

func FuzzInferDecimal(f *testing.F) {
	f.Add("1,5\n2,25\n")
	f.Add("1.5\n2.25\n")
	f.Add("a;1,5\nb;2.5\n")
	f.Fuzz(func(t *testing.T, input string) {
		cells := strings.Split(input, "\n")
		got := inferDecimal(cells)
		if got != "." && got != "," {
			t.Fatalf("inferDecimal returned %q, want . or ,", got)
		}
	})
}

func FuzzSniffDelimiter(f *testing.F) {
	f.Add([]byte("a;b\n1;2\n"))
	f.Add([]byte("a,b\n1,2\n"))
	f.Add([]byte("a\tb\n1\t2\n"))
	f.Add([]byte("a|b\n1|2\n"))
	f.Fuzz(func(t *testing.T, data []byte) {
		got := sniffDelimiter(data)
		switch got {
		case ';', ',', '\t', '|':
		default:
			t.Fatalf("sniffDelimiter returned %q, want one of ; , TAB |", got)
		}
	})
}

func FuzzDatasetFromJSON(f *testing.F) {
	f.Add([]byte(`[1,2,3]`), "")
	f.Add([]byte(`{"a":[1,2],"b":[3]}`), "b")
	f.Add([]byte(`[[1,2],[3]]`), "")
	f.Add([]byte(`[{"x":1},{"x":2}]`), "x")
	f.Fuzz(func(t *testing.T, data []byte, column string) {
		dec := json.NewDecoder(bytes.NewReader(data))
		dec.UseNumber()
		var raw any
		if err := dec.Decode(&raw); err != nil {
			return
		}
		ds, err := datasetFromJSON(raw, column)
		if err != nil {
			return
		}
		requireFiniteDataset(t, ds)
	})
}
