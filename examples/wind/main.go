package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/PascalKrausch/godist/pkg/distribution"
)

// OpenMeteoResponse spiegelt die JSON-Struktur von Open-Meteo wider
type OpenMeteoResponse struct {
	Hourly struct {
		Time         []string  `json:"time"`
		WindSpeed10m []float64 `json:"wind_speed_10m"`
	} `json:"hourly"`
}

func main() {
	files, err := filepath.Glob("wind_*_2023_2025.json")
	if err != nil {
		fmt.Println("Fehler beim Suchen der Dateien:", err)
		return
	}
	if len(files) == 0 {
		fmt.Println("Keine JSON-Dateien gefunden.")
		return
	}

	// Tabellen-Header
	fmt.Println("\nWeibull-Parameter mit Zero-Inflation pro Standort:")
	fmt.Println("┌─────────────────────────────┬──────────┬──────────┬──────────┬──────────┐")
	fmt.Println("│ Standort                    │ Shape (k) │ Scale (λ) │ PZero    │ n        │")
	fmt.Println("├─────────────────────────────┼──────────┼──────────┼──────────┼──────────┤")

	fitter := distribution.ZeroInflatedFitter{Base: distribution.WeibullFitter{}}

	var shapes, scales []float64

	for _, file := range files {
		data, err := readFile(file)
		if err != nil {
			fmt.Printf("│ %-27s │ Fehler   │          │          │          │\n", extractLocation(file))
			continue
		}

		dist, err := fitter.Fit(data)
		if err != nil {
			fmt.Printf("│ %-27s │ Fit-Fehl │          │          │ %8d │\n", extractLocation(file), len(data))
			continue
		}

		zi, ok := dist.(distribution.ZeroInflated)
		if !ok {
			fmt.Printf("│ %-27s │ Typ-Fehl │          │          │ %8d │\n", extractLocation(file), len(data))
			continue
		}

		weibull, ok := zi.Base.(distribution.Weibull)
		if !ok {
			fmt.Printf("│ %-27s │ Typ-Fehl │          │          │ %8d │\n", extractLocation(file), len(data))
			continue
		}

		fmt.Printf("│ %-27s │ %8.4f │ %8.4f │ %8.4f │ %8d │\n",
			extractLocation(file), weibull.Shape, weibull.Scale, zi.PZero, len(data))

		shapes = append(shapes, weibull.Shape)
		scales = append(scales, weibull.Scale)
	}

	fmt.Println("└─────────────────────────────┴──────────┴──────────┴──────────┴──────────┘")

	if len(shapes) >= 2 {
		fmt.Printf("Korrelation Shape/Scale (Pearson, n=%d): %.4f\n", len(shapes), pearson(shapes, scales))
		plotScatter(shapes, scales, 60, 20)
	}
	fmt.Println()
}

// extractLocation extrahiert den Standortnamen aus dem Dateinamen
func extractLocation(filename string) string {
	// Entferne "wind_" und "_2023_2025.json"
	name := strings.TrimPrefix(filename, "wind_")
	name = strings.TrimSuffix(name, "_2023_2025.json")
	return name
}

func readFile(filename string) ([]float64, error) {
	file, err := os.Open(filename)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	var response OpenMeteoResponse
	if err := json.NewDecoder(file).Decode(&response); err != nil {
		return nil, err
	}

	return response.Hourly.WindSpeed10m, nil
}

// pearson berechnet den Pearson-Korrelationskoeffizienten zweier gleich langer Slices
func pearson(x, y []float64) float64 {
	n := float64(len(x))
	var sumX, sumY, sumXY, sumX2, sumY2 float64
	for i := range x {
		sumX += x[i]
		sumY += y[i]
		sumXY += x[i] * y[i]
		sumX2 += x[i] * x[i]
		sumY2 += y[i] * y[i]
	}
	num := n*sumXY - sumX*sumY
	den := math.Sqrt((n*sumX2 - sumX*sumX) * (n*sumY2 - sumY*sumY))
	if den == 0 {
		return math.NaN()
	}
	return num / den
}

// plotScatter zeichnet ein ASCII-Streudiagramm: x = Shape (k), y = Scale (λ)
func plotScatter(x, y []float64, width, height int) {
	minX, maxX := minMax(x)
	minY, maxY := minMax(y)

	grid := make([][]rune, height)
	for i := range grid {
		grid[i] = make([]rune, width)
		for j := range grid[i] {
			grid[i][j] = ' '
		}
	}

	for i := range x {
		col := scale(x[i], minX, maxX, width-1)
		row := height - 1 - scale(y[i], minY, maxY, height-1)
		grid[row][col] = '●'
	}

	fmt.Println("\nStreudiagramm Scale (λ, y) gegen Shape (k, x):")
	fmt.Printf("%8.2f ┤\n", maxY)
	for _, line := range grid {
		fmt.Printf("         │%s\n", string(line))
	}
	fmt.Printf("%8.2f └%s\n", minY, strings.Repeat("─", width))
	fmt.Printf("          %-8.2f%*s%8.2f\n", minX, width-16, "", maxX)
}

// minMax liefert das Minimum und Maximum eines Slices
func minMax(v []float64) (float64, float64) {
	lo, hi := v[0], v[0]
	for _, x := range v[1:] {
		lo = math.Min(lo, x)
		hi = math.Max(hi, x)
	}
	return lo, hi
}

// scale bildet einen Wert linear auf den Index 0..max ab
func scale(v, lo, hi float64, max int) int {
	if hi == lo {
		return 0
	}
	return int(math.Round((v - lo) / (hi - lo) * float64(max)))
}
