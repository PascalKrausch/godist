# Evaluation: Vergleich und Benchmarks mit SciPy

Zur Evaluation der Implementierungen wurde die Python-Bibliothek SciPy als Referenz hinzugezogen.

## Vergleich mit SciPy

`evaluation/compare.py` vergleicht alle implementierten Verteilungen mit SciPy. Das Skript muss aus dem Repository-Wurzelverzeichnis gestartet werden, da es `go run ./cmd/distfit` aufruft:

```bash
evaluation/.venv/bin/python evaluation/compare.py --path=testdata/winequality-red.csv --column=density
```

Pfad und Spalte lassen sich anpassen. Im Virtualenv werden `scipy` und `pandas` benötigt. Das Skript baut die CLI vorab einmal (`go build`), sodass die Build-Zeit nicht in den Vergleich einfließt.

## Referenztest: Hartigan-Dip-Test

SciPy enthält keine Dip-Test-Implementierung. Stattdessen dient das Paket `diptest` (Python-Port der R-Referenz, Algorithmus AS 217) als Referenz für `pkg/distribution.DipStatistic`/`DipTest`.

`evaluation/diptest_reference.py` erzeugt deterministische Fixtures (synthetische Verteilungen, bimodale und trimodale Mischungen, schwere Tails, Ties, kleine und große Stichproben sowie winequality-density als reale Daten) mit Dip-Statistik und per Bootstrap berechnetem p-Wert:

```bash
evaluation/.venv/bin/python evaluation/diptest_reference.py
```

Die Ausgabe `evaluation/diptest_fixtures.json` ist versioniert und wird vom Go-Test `TestDipStatisticAgainstReference` (`pkg/distribution/hartigans_dip_reference_test.go`) gelesen: Die Dip-Statistik muss auf 1e-9 genau übereinstimmen, der p-Wert innerhalb von 0.1 (beidseitig Monte-Carlo). Die Implementierung folgt der R-Referenz `src/dip.c` (AS 217 inkl. Mechler-Korrektur als Abbruch bei unverändertem modalem Intervall); die Fixtures decken u. a. n = 4–9 als Grenzfälle ab. Das Python-Paket wird nur zur Regenerierung der Fixtures benötigt, nicht für `go test`.

## Benchmarks: godist gegen SciPy

`evaluation/bench.py run` misst drei Dinge und speichert die Ergebnisse unter `evaluation/bench_results/<Zeitstempel>/` (Verzeichnis ist nicht versioniert):

```bash
evaluation/.venv/bin/python evaluation/bench.py run --repeat 10
```

- **Reine Algorithmuszeit:** `go test -bench` (`go-bench.txt`, Auswertung mit `benchstat`) und `timeit`-Messungen in Python (`python-algo.json`). Gemessen wird nur der Fit bzw. `SelectAllModels`/`AllModels`, ohne Einlesen und Prozessstart. Die Go-Benchmarks decken dabei mehrere synthetische Datenprofile ab (exponential, normal, klein- und großskaliert, schwere Ränder); die Laufzeit der robusten Fittern hängt messbar von den Dateneigenschaften ab, weswegen Profil-spezifische Werte nicht ungeprüft übertragbar sind.
- **Speicher:** `B/op` und `allocs/op` aus `-benchmem` für Go, `tracemalloc`-Peak für Python (`python-mem.json`). Beide Werte sind nicht direkt vergleichbar: Go gibt die insgesamt allokierte Menge pro Operation an, Python den Spitzenwert. `tracemalloc` erfasst keinen Speicher, den SciPy-C-Code außerhalb des Python-Allokators belegt.
- **Gesamtlaufzeit und Prozess-RSS:** Wandzeit und Peak-RSS der kompletten Prozesse (Einlesen, alle Modelle, Metriken) für Go-CLI und Python-Gegenstück (`e2e.json`). Der Python-Prozess enthält die Importkosten von numpy, pandas und scipy.

Die Messungen nutzen synthetische Daten aus SplitMix64 (Seed 42): Die Go-Benchmarks über die Größen 100, 10.000, 100.000 und 1.000.000 Werte und mehrere Datenprofile, die Python- und End-to-End-Messungen über 100, 10.000 und 1.000.000 Werte. `environment.json` hält Hardware, Versionen und Commit fest; `git_dirty` zeigt uncommittete Änderungen an. Vor einer Messung sollten Hintergrundlasten minimiert und das Gerät an der Steckdose betrieben werden.
