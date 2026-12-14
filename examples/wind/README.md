# Beispiel - Wind

Dieses Beispiel nutzt godist als statistische Bibliothek in einer domänenspezifischen Anwendung. Für 20 Wetterstandorte in Deutschland werden stündliche Windgeschwindigkeiten eingelesen und jeweils mit einem Zero-Inflated-Weibull-Modell angepasst. Anders als bei einer explorativen Modellselektion wird bewusst nur eine fachlich vorgegebene Verteilungsfamilie verwendet. Die geschätzten Parameter werden anschließend standortübergreifend verglichen.

Das Beispiel ist das Gegenstück zu [`examples/wind_extreme`](../wind_extreme/README.md), das dieselben Standorte anhand der jährlichen Windböen-Maxima (1985–2025) mit einer Gumbel-Verteilung untersucht.

## Dateien

| Datei | Inhalt |
|---|---|
| `download.py` | Lädt stündliche Windgeschwindigkeiten (`wind_speed_10m`) von Open-Meteo (Archiv-API) für 2023–2025 und speichert pro Standort eine `wind_<Standort>_2023_2025.json`. |
| `main.go` | Liest alle `wind_*_2023_2025.json`, passt je Standort ein Zero-Inflated-Weibull-Modell an und gibt Parameter, Korrelation und ein ASCII-Streudiagramm aus. |
| `wind_*_2023_2025.json` | Eingabedaten: Open-Meteo-Antwort mit `hourly.wind_speed_10m`, je Standort eine Datei. |

## Ausführung

Voraussetzungen: Go (für die Analyse) und Python 3 mit Internetzugang (nur für `download.py`).

```bash
# Daten herunterladen 
python3 examples/wind/download.py

# Analyse ausführen
cd examples/wind && go run .
```

## Methode

- **Modell:** Zero-Inflated Weibull. Mit Wahrscheinlichkeit `PZero` ist die Windgeschwindigkeit exakt 0, sonst folgt sie einer Weibull-Verteilung mit Shape `k` und Scale `λ`.
- **Anpassung:** `distribution.ZeroInflatedFitter` mit `distribution.WeibullFitter` als Basisverteilung. Die Familie ist fest vorgegeben, es findet keine Modellselektion statt.
- **Datengrundlage:** Stündliche Werte von 2023-01-01 bis 2025-12-31, daher `n = 26304` je Standort.
- **Korrelation:** Pearson-Korrelation zwischen `k` und `λ` über alle Standorte.

## Ausgabe

```text
Weibull-Parameter mit Zero-Inflation pro Standort:
┌─────────────────────────────┬──────────┬──────────┬──────────┬──────────┐
│ Standort                    │ Shape (k) │ Scale (λ) │ PZero    │ n        │
├─────────────────────────────┼──────────┼──────────┼──────────┼──────────┤
│ Erfurt                      │   1.7584 │  12.8627 │   0.0003 │    26304 │
│ Feldberg                    │   1.6665 │  11.2020 │   0.0005 │    26304 │
│ Garmisch-Partenkirchen      │   1.7882 │   7.3855 │   0.0014 │    26304 │
│ Kap Arkona                  │   2.1342 │  23.9713 │   0.0000 │    26304 │
│ Kempten                     │   1.6678 │  10.9686 │   0.0002 │    26304 │
│ Köln                        │   2.0104 │  13.0018 │   0.0001 │    26304 │
│ Lausitz                     │   2.1045 │  13.9283 │   0.0002 │    26304 │
│ Lindenberg                  │   2.1320 │  13.3413 │   0.0002 │    26304 │
│ Lüneburg                    │   2.2264 │  14.9941 │   0.0000 │    26304 │
│ Mannheim                    │   1.8207 │  10.8052 │   0.0006 │    26304 │
│ Münster                     │   2.1158 │  14.7108 │   0.0002 │    26304 │
│ Pforzheim                   │   1.7798 │  12.8456 │   0.0001 │    26304 │
│ Regensburg                  │   1.9133 │  10.6852 │   0.0006 │    26304 │
│ Wasserkuppe                 │   2.0832 │  14.2660 │   0.0001 │    26304 │
│ Zugspitze                   │   1.8781 │   5.0651 │   0.0010 │    26304 │
│ Brocken                     │   1.9380 │  15.6462 │   0.0001 │    26304 │
│ Helgoland                   │   2.4193 │  31.4166 │   0.0000 │    26304 │
│ Husum                       │   2.1173 │  20.6187 │   0.0000 │    26304 │
│ Rostock                     │   2.1534 │  16.6598 │   0.0001 │    26304 │
│ Schwäbische-alb             │   2.0458 │  13.6779 │   0.0003 │    26304 │
└─────────────────────────────┴──────────┴──────────┴──────────┴──────────┘
Korrelation Shape/Scale (Pearson, n=20): 0.7290
```

Einheit: km/h. Quelle: Open-Meteo.

## Interpretation

- Der Shape-Parameter `k` liegt zwischen 1.67 (Feldberg, Kempten) und 2.42 (Helgoland). Werte um 2 deuten auf eine vergleichsweise gleichmäßige Windverteilung hin, niedrigere Werte auf stärker schwankende Verhältnisse.
- Der Scale-Parameter `λ` ist an den Küsten und im Norden am höchsten (Helgoland 31.4, Kap Arkona 24.0, Husum 20.6) und in den Mittelgebirgs- und Alpenstandorten am niedrigsten (Zugspitze 5.1, Garmisch-Partenkirchen 7.4).
- `k` und `λ` sind deutlich positiv korreliert (r = 0.73): Standorte mit hohem `λ` haben tendenziell auch ein höheres `k`.
- `PZero` ist überall klein (höchstens 0.14 %). Der Zero-Inflation-Anteil spielt hier also kaum eine Rolle.

## Einschränkungen

- Die Daten sind Reanalyse-/Modellwerte von Open-Meteo, keine gemessenen Stationsdaten.
- Die Weibull-Anpassung beschreibt die Verteilung über den gesamten Zeitraum. Jahreszeitliche Effekte und Trends werden nicht modelliert.
- Die Verteilungsfamilie ist vorgegeben; ob sie für jeden Standort passt, wird nicht geprüft.

