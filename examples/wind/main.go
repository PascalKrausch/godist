package main

import (
	"encoding/json"
	"fmt"
	"os"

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
	files := []string{
		"wind_brocken_2023_2025.json",
		"wind_husum_2023_2025.json",
		"wind_helgoland_2023_2025.json",
		"wind_schwäbische-alb_2023_2025.json",
		"wind_rostock_2023_2025.json",
		"wind_Münster_2023_2025.json",
		"wind_Kempten_2023_2025.json",
		"wind_Mannheim_2023_2025.json",
		"wind_Garmisch-Partenkirchen_2023_2025.json",
		"wind_Köln_2023_2025.json",
		"wind_Pforzheim_2023_2025.json",
	}

	// Tabellen-Header
	fmt.Println("\nWeibull-Parameter mit Zero-Inflation pro Standort:")
	fmt.Println("┌─────────────────────────────┬──────────┬──────────┬──────────┬──────────┐")
	fmt.Println("│ Standort                    │ Shape (k) │ Scale (λ) │ PZero    │ n        │")
	fmt.Println("├─────────────────────────────┼──────────┼──────────┼──────────┼──────────┤")

	fitter := distribution.ZeroInflatedFitter{Base: distribution.WeibullFitter{}}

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
	}

	fmt.Println("└─────────────────────────────┴──────────┴──────────┴──────────┴──────────┘")
	fmt.Println()
}

// extractLocation extrahiert den Standortnamen aus dem Dateinamen
func extractLocation(filename string) string {
	// Entferne "wind_" und "_2023_2025.json"
	name := filename
	if len(name) > 5 && name[:5] == "wind_" {
		name = name[5:]
	}
	if len(name) > 15 && name[len(name)-15:] == "_2023_2025.json" {
		name = name[:len(name)-15]
	}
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
