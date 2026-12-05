# Beispiele - Wind

Dieses Beispiel demonstriert die Verwendung von godist als statistische Bibliothek innerhalb einer domänenspezifischen Anwendung. Für mehrere Wetterstandorte werden stündliche Windgeschwindigkeiten eingelesen und jeweils mit einem Zero-Inflated-Weibull-Modell angepasst. Im Gegensatz zur explorativen Modellselektion wird bewusst nur eine fachlich vorgegebene Verteilungsfamilie verwendet. Die geschätzten Parameter werden anschließend standortübergreifend verglichen.

## Ausgabe

┌─────────────────────────────┬──────────┬──────────┬──────────┬──────────┐
│ Standort                    │ Shape (k) │ Scale (λ) │ PZero    │ n        │
├─────────────────────────────┼──────────┼──────────┼──────────┼──────────┤
│ brocken                     │   1.9380 │  15.6462 │   0.0001 │    26304 │
│ husum                       │   2.1173 │  20.6187 │   0.0000 │    26304 │
│ helgoland                   │   2.4193 │  31.4166 │   0.0000 │    26304 │
│ schwäbische-alb             │   2.0458 │  13.6779 │   0.0003 │    26304 │
│ rostock                     │   2.1534 │  16.6598 │   0.0001 │    26304 │
│ Münster                     │   2.1158 │  14.7108 │   0.0002 │    26304 │
│ Kempten                     │   1.6678 │  10.9686 │   0.0002 │    26304 │
│ Mannheim                    │   1.8207 │  10.8052 │   0.0006 │    26304 │
│ Garmisch-Partenkirchen      │   1.7882 │   7.3855 │   0.0014 │    26304 │
│ Köln                        │   2.0104 │  13.0018 │   0.0001 │    26304 │
│ Pforzheim                   │   1.7798 │  12.8456 │   0.0001 │    26304 │
└─────────────────────────────┴──────────┴──────────┴──────────┴──────────┘



Quelle: Open Meteo
Einheit: km/h
