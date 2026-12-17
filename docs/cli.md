# CLI

`distfit` liest eine Datei mit Messwerten, passt Verteilungen an die Daten an und wählt das beste Modell nach AIC (Akaike-Informationskriterium, kleiner ist besser).
## Aufruf

Es gibt drei Formen:

```text
distfit fit <datei> [optionen]          Unterbefehl "fit" (Datei als Argument)
distfit -file=<datei> [optionen]        Flag-Form (Datei per -file)
distfit list distributions [-format=text|json]
```

`distfit fit datei.txt` und `distfit -file=datei.txt` sind gleichwertig. Die Flag-Form bleibt vollständig gültig.

### Regeln für Flags

- Werte werden mit `=` angegeben: `-distribution=gamma`. Die Schreibweise `-distribution gamma` ist **nicht** erlaubt und führt zu Exit-Code `2`, weil `gamma` dann als Positionsargument gelesen wird.
- Flags dürfen vor oder nach der Datei stehen: `distfit fit werte.txt -all` und `distfit fit -all werte.txt` funktionieren gleich.
- `--` beendet die Flags. Alles danach gilt als Positionsargument: `distfit fit -all -- werte.txt`. Flags nach `--` werden nicht ausgewertet.
- `--flag` ist gleichwertig zu `-flag`: `--distribution=gamma`.
- Die Datei nicht doppelt angeben: `distfit fit werte.txt -file=werte.txt` ist ein Fehler (Exit `2`).

## Eingabeformate

| Endung | Format |
|--------|--------|
| `.txt` | Ein Zahlenwert pro Zeile |
| `.json` | Array von Zahlen (z. B. `[1.5, 2.5, 3.5]`). Ein JSON-Objekt wird akzeptiert, wenn es ein numerisches Array auf oberster Ebene enthält; gibt es mehrere, wird das Array mit dem alphabetisch ersten Schlüssel verwendet. Array von Objekten wird ebenfalls unterstützt (z. B. `[{"value": 1.5}, {"value": 2.5}]`); dabei kann mit `-column` das Feld angegeben werden, aus dem die Werte extrahiert werden sollen. Ohne `-column` wird das einzige numerische Feld automatisch gewählt. |
| `.csv` | Trennzeichen wird automatisch erkannt (`;`, `,`, Tabulator, `|`); mit `-delimiter` überschreibbar. Die erste Zeile gilt als Header, wenn sie keine Zahlen enthält. |

Bei CSV-Dateien mit mehreren numerischen Spalten muss mit `-column` eine Spalte gewählt werden, sonst bricht die CLI mit Exit `1` ab:

```text
Fehler beim Einlesen von mehrdeutig.csv: mehrere numerische Spalten gefunden (wind, density, citric); bitte mit -column eine Spalte wählen
```

Verworfene Eingaben (leere Zellen, Text, `NaN`, `±Inf`, `null`) werden nicht stillschweigend übernommen. Die CLI zeigt sie als Warnung auf stderr mit Zeilennummer, die Zusammenfassung nennt die Anzahl (`Datenpunkte` bzw. `Observations`, im JSON das Feld `discarded`).

### Trennzeichen und Dezimalzeichen

Bei `-delimiter=auto` (Standard) wird das CSV-Trennzeichen aus den ersten Zeilen erkannt: Ein Kandidat (`;`, `,`, Tabulator, `|`) gewinnt, wenn die Feldanzahl über die Zeilen konsistent ist und die Kopfzeile genauso viele Felder hat wie die Daten. Das funktioniert auch für einfachere Dateien ohne Header. Mehrdeilige Fälle — z. B. eine einspaltige CSV mit Komma-Dezimalzahlen (`1,5`), die wie zwei Spalten aussieht — lassen sich mit `-delimiter` auflösen.

`-decimal=auto` (Standard) erkennt das Dezimaltrennzeichen aus den Zellen: Werte mit beiden Zeichen (`1.234,56` bzw. `1,234.56`) stimmen für das rechte Trennzeichen, Werte mit einem einzelnen Separator und ein bis zwei Nachkommastellen für dieses Zeichen. Bei Gleichstand oder ohne Hinweise gewinnt `.`. Enthält `,` das Feldtrennzeichen, kann es in unquotierten Zellen nicht zugleich Dezimalzeichen sein; `auto` landet dann bei `.`.

Tausendertrennzeichen werden mitgelesen, wenn die Zelle auch das Dezimalzeichen enthält: `1.234,56` wird bei erkannten/gesetzten `-decimal=,` zu `1234,56`, `1,234.56` bei `-decimal=.` zu `1234.56`. Zellen ohne Dezimalzeichen bleiben unverändert — `1.5` wird also auch bei `-decimal=,` als 1.5 gelesen. Der Preis der Toleranz: `1.234` ohne Komma wird als 1.234 interpretiert, nicht als 1234; für Tausender-Ganzzahlen ohne Dezimalstellen gibt es keine automatische Erkennung.

## Flags

| Flag | Wert | Bedeutung |
|------|------|-----------|
| `-file` | Pfad | Eingabedatei (`.txt`, `.json`, `.csv`). Bei `fit` alternativ als Positionsargument. |
| `-column` | Name oder 0-basierter Index | CSV/JSON. Ohne Angabe muss genau eine numerische Spalte/Feld vorhanden sein. Bei anderen Formaten Exit `2`. |
| `-delimiter` | `auto`, `;`, `,`, `tab`, `\|` | CSV-Feldtrennzeichen. `auto` (Standard) erkennt es aus den Daten; siehe Hinweis unten. Bei anderen Formaten Exit `2`. |
| `-decimal` | `auto`, `.` oder `,` | Dezimaltrennzeichen in CSV- und TXT-Dateien. `auto` (Standard) erkennt es aus den Daten; siehe Hinweis unten. |
| `-all` | – | Alle ausgewählten Kandidaten vergleichen und als Tabelle ausgeben, inklusive fehlgeschlagener Fits. |
| `-format` | `text`, `json`, `plot` | Ausgabeformat. Ohne `-all` erscheint nur das AIC-beste Modell. Standard: `text` |
| `-distribution` | Verteilungsname | Genau eine Verteilung fitten. Groß-/Kleinschreibung egal. Schließt `-include` und `-exclude` aus. |
| `-include` | Liste, kommasepariert | Nur diese Verteilungen verwenden. Schließt `-exclude` aus. |
| `-exclude` | Liste, kommasepariert | Diese Verteilungen aus dem Katalog auslassen. |
| `-zero-inflated` | – | Nullwerte als Zero-Inflated-Modell (Punktmasse bei 0) modellieren. Siehe unten. |
| `-bootstrap` | Ganzzahl ≥ 0 | Anzahl Bootstrap-Wiederholungen für Konfidenzintervalle. `0` = aus (Standard). |
| `-bootstrap-method` | `nonparametric` oder `parametric` | Stichproben-Erzeugung. Standard: `nonparametric`. Erfordert `-bootstrap`. |
| `-bootstrap-ci` | Zahl in (0, 1) | Konfidenzniveau der Intervalle. Standard: `0.95`. Erfordert `-bootstrap`. |
| `-bootstrap-seed` | Ganzzahl ≥ 0 | Fester Seed für reproduzierbare Läufe. `0` = zufällig; der wirksame Seed steht dann auf stderr. Erfordert `-bootstrap`. |
| `-bootstrap-model` | `best` oder `all` | Für welche Modelle Bootstrap läuft: nur das AIC-beste (`best`, Standard) oder alle erfolgreichen Fits (`all`). Erfordert `-bootstrap`. |
| `-dip` | – | Hartigan-Dip-Test auf die bereinigte Stichprobe (Unimodalität). Siehe unten. |
| `-dip-simulations` | Ganzzahl ≥ 1 | Monte-Carlo-Simulationen für den p-Wert. Standard: `2000` (2000 bis 10000 empfohlen). Erfordert `-dip`. |
| `-dip-seed` | Ganzzahl ≥ 0 | Fester Seed für reproduzierbare Läufe. Standard: `1`. Erfordert `-dip`. |
| `-silverman` | – | Silvermans Test der Nullhypothese „höchstens k Modi“ (Smoothed Bootstrap). |
| `-silverman-modes` | Ganzzahl ≥ 1 | Getestetes k in „höchstens k Modi“. Standard: `1`. Erfordert `-silverman`. |
| `-silverman-simulations` | Ganzzahl ≥ 1 | Smoothed-Bootstrap-Wiederholungen. Standard: `1000`. Erfordert `-silverman`. |
| `-silverman-seed` | Ganzzahl ≥ 0 | Fester Seed für reproduzierbare Läufe. Standard: `1`. Erfordert `-silverman`. |
| `-cv` | Ganzzahl ≥ 0 | Cross-Validation-Wiederholungen (wiederholte K-Folds, prädiktiver Log-Score). `0` = aus (Standard). |
| `-cv-folds` | Ganzzahl ≥ 2 | Folds pro Wiederholung. Standard: `5`. Erfordert `-cv`. |
| `-cv-seed` | Ganzzahl ≥ 0 | Fester Seed für reproduzierbare Läufe. `0` = zufällig; der wirksame Seed steht dann auf stderr. Erfordert `-cv`. |
| `-cv-model` | `best`, `all` oder Zahl ≥ 1 | Für welche Modelle CV läuft: nur das AIC-beste (`best`, Standard), alle erfolgreichen Fits (`all`) oder die Top-N nach AIC. Erfordert `-cv`. |
| `-risk` | – | Quantil-, VaR/ES- (obere Tail) und Überschreitungskennzahlen für die angepassten Verteilungen berechnen. Siehe unten. |
| `-risk-quantiles` | Liste, kommasepariert | Quantilniveaus p in (0, 1). Standard: `0.01,0.05,0.25,0.5,0.75,0.9,0.95,0.99,0.999`. Erfordert `-risk`. |
| `-risk-confidence` | Liste, kommasepariert | Konfidenzniveaus α in (0, 1) für VaR und Expected Shortfall. Standard: `0.95,0.99`. Erfordert `-risk`. |
| `-risk-thresholds` | Liste, kommasepariert | Schwellenwerte t für `P(X > t)`. Standard: leer (kein Block). Erfordert `-risk`. |
| `-risk-model` | `best` oder `all` | Für welche Modelle Risiko-Kennzahlen laufen: nur das AIC-beste (`best`) oder alle erfolgreichen Fits (`all`, Standard). Erfordert `-risk`. |
| `-risk-bootstrap` | – | Die `-risk`-Kennzahlen zusätzlich pro Bootstrap-Replicate auswerten (Quantile, VaR, ES, Überschreitungen) und als Perzentil-Konfidenzintervalle unter `bootstrap.risk_metrics` ausgeben. Erfordert `-risk` und `-bootstrap`. |
| `-risk-bootstrap-es` | `true` oder `false` | Expected Shortfall in die Bootstrap-Risikokennzahlen aufnehmen. Standard: `true`; `false` lässt die `es:`-Kennzahlen weg und spart die ES-Quadratur pro Replicate. Erfordert `-risk-bootstrap`. |
| `-acf` | – | Zeitreihendiagnose auf die Stichprobe in Eingabereihenfolge: ACF, PACF und Ljung-Box-Test. Siehe unten. |
| `-acf-maxlag` | Ganzzahl ≥ 1 | Maximaler Lag für `-acf`. Standard: `10`; wirksam ist höchstens `⌊(n−1)/2⌋`. Erfordert `-acf`. |
| `-block-bootstrap` | Ganzzahl ≥ 0 | Zirkuläre Block-Bootstrap-Wiederholungen für das Konfidenzintervall des Mittelwerts. `0` = aus (Standard). |
| `-block-length` | Ganzzahl ≥ 0 | Blocklänge L des Block-Bootstraps. `0` = automatisch (`⌈n^(1/3)⌉`). Erfordert `-block-bootstrap`. |
| `-block-ci` | Zahl in (0, 1) | Konfidenzniveau der Block-Bootstrap-Intervalle. Standard: `0.95`. Erfordert `-block-bootstrap`. |
| `-block-seed` | Ganzzahl ≥ 0 | Fester Seed für reproduzierbare Läufe. `0` = zufällig; der wirksame Seed steht dann auf stderr. Erfordert `-block-bootstrap`. |
| `-return-periods` | Liste, kommasepariert | Wiederkehrperioden T > 1 für modellbasierte Return Levels (z. B. `10,50,100`). Leer = aus. |
| `-return-model` | `best` oder `all` | Für welche Modelle Return Levels laufen: nur das AIC-beste (`best`) oder alle erfolgreichen Fits (`all`, Standard). Erfordert `-return-periods`. |

Im Hilfetext (`distfit -h`) stehen dieselben Flags mit Kurzbeschreibung.

## Verteilungen

`distfit list distributions` zeigt alle 20 Kandidaten mit Parametern, Träger und Hinweisen:

```text
$ distfit list distributions
Name         Parameter              Träger                      Beschreibung
Weibull      shape, scale           [0, ∞)                      Zwei-Parameter-Weibull, häufig für Lebensdauern und Windgeschwindigkeiten
LogNormal    mu, sigma              (0, ∞)                      Logarithmische Normalverteilung für positive, rechtsschiefe Daten
Gamma        alpha, scale           [0, ∞)                      Gammaverteilung für positive, rechtsschiefe Daten
LogLogistic  scale, shape           (0, ∞)                      Log-Logistische Verteilung für positive Daten mit schwerem rechten Rand
Normal       mu, sigma              ℝ                           Normalverteilung, symmetrisch um mu
SkewNormal   xi, omega, alpha       ℝ                           Schiefe Normalverteilung (Azzalini); alpha = 0 ergibt die Normalverteilung
Beta         alpha, beta, min, max  [min, max] (aus den Daten)  Beta-Verteilung auf einem endlichen Intervall
Exponential  rate                   [0, ∞)                      Exponentialverteilung, gedächtnislos, ein Parameter
Gumbel       mu, beta               ℝ                           Gumbel-Verteilung für Maxima, rechtsschief
GEV          mu, sigma, xi          ξ-abhängig                   Verallgemeinerte Extremwertverteilung (GEV); xi = 0 ergibt die Gumbel-Verteilung
...
```

Die vollständige Liste der Namen (Standardreihenfolge):
`Weibull`, `LogNormal`, `Gamma`, `Normal`, `SkewNormal`, `Beta`, `Exponential`, `Gumbel`, `GEV`, `Rayleigh`, `Laplace`, `Logistic`, `LogLogistic`, `BurrXII`, `Pareto`, `ChiSquare`, `Cauchy`, `StudentT`, `InverseGaussian`, `GeneralizedGamma`.

Mit `-format=json` liefert der Befehl ein Array; die Felder sind `name`, `description`, `params`, `support`, `fit_notes` und `zero_inflatable`:

```bash
distfit list distributions -format=json
```

```json
[
  {
    "name": "Weibull",
    "description": "Zwei-Parameter-Weibull, häufig für Lebensdauern und Windgeschwindigkeiten",
    "params": ["shape", "scale"],
    "support": "[0, ∞)",
    "fit_notes": "",
    "zero_inflatable": true
  },
  ...
]
```

Die Namen sind in allen Flags case-insensitive: `weibull`, `Weibull` und `WEIBULL` sind dasselbe.

## Modellauswahl

Ohne Auswahlflag werden alle 20 Kandidaten verwendet. Mit den folgenden Flags lässt sich die Menge einschränken:

| Kombination | Verhalten |
|-------------|-----------|
| `-distribution=weibull` | Nur Weibull wird gefittet. Ohne `-all` gibt es eine Zusammenfassung, mit `-all` eine Tabelle mit dieser einen Zeile. |
| `-include=normal,lognormal` | Nur Normal und Lognormal werden verglichen. Duplikate werden entfernt; die Reihenfolge von `-include` bleibt erhalten. |
| `-exclude=studentt,cauchy` | Alle Kandidaten außer Student t und Cauchy werden verglichen. |
| `-include` + `-exclude` | Fehler (Exit `2`): `include und exclude schließen sich aus` |
| `-distribution` + `-include`/`-exclude` | Fehler (Exit `2`): `-distribution schließt -include und -exclude aus` |
| unbekannter Name | Fehler (Exit `2`), mit der Liste der gültigen Namen |
| alle Kandidaten ausgeschlossen | Fehler (Exit `2`): `keine Verteilung übrig; include oder exclude prüfen` |

### Zero-Inflation mit `-zero-inflated`

`-zero-inflated` modelliert Nullwerte als Punktmasse bei 0 plus eine kontinuierliche Verteilung für die positiven Werte. Verglichen werden dann nur die ZI-fähigen Verteilungen, angezeigt als `ZI-<Name>`:

- ZI-fähig: Weibull, LogNormal, LogLogistic, BurrXII, Gamma, Exponential, Rayleigh, Pareto, ChiSquare
- Ohne Flag scheitern Kandidaten mit Träger (0, ∞) bei Nullwerten (Fast-Fail-Policy).
- Mit `-zero-inflated` und einer nicht ZI-fähigen Verteilung (`-distribution=normal`, `-include=weibull,normal`) gilt Exit `2`: `Normal unterstützt keine Zero-Inflation`.

Die AIC-Werte mit und ohne `-zero-inflated` sind nicht miteinander vergleichbar, weil die Modelle unterschiedlich viele Parameter und Datenpunkte verwenden.

## Bootstrap-Konfidenzintervalle

Mit `-bootstrap=B` werden pro Modell `B` Bootstrap-Wiederholungen ausgeführt: Der Fit wird auf resampelten Daten wiederholt und die Verteilung der geschätzten Parameter und Gütemetriken (AIC, BIC, KS, RMSE) wird als Perzentil-Konfidenzintervall zum Niveau `-bootstrap-ci` zusammengefasst. `B = 0` (Standard) schaltet das Feature ab; die bootstrap-Flags ohne `-bootstrap` sind ein Aufruffehler (Exit `2`).

```bash
# KI nur für das beste Modell (Standard)
distfit fit werte.txt -bootstrap=1000 -bootstrap-seed=42

# KI für alle Kandidaten, parametrisch, 90%-Niveau
distfit fit werte.txt -all -bootstrap=500 -bootstrap-model=all \
    -bootstrap-method=parametric -bootstrap-ci=0.9
```

Die Intervalle erscheinen im Textbericht als Abschnitt „Bootstrap confidence intervals“ (mit `-all`) bzw. als Block in der Einzelmodellausgabe, im JSON als optionales Feld `bootstrap` je Modell (siehe [JSON.md](JSON.md)). Auf stderr meldet die CLI die Parameter: Anzahl Wiederholungen, Methode, Niveau, Seed und Modellumfang; der Seed macht den Lauf mit `-bootstrap-seed` reproduzierbar.

### Methoden

- **`nonparametric`** (Standard): Jede Replicate zieht `n` Werte mit Zurücklegen aus den (bereinigten) Daten und fitet erneut. Keine Verteilungsannahme für die Stichprobe; robust, aber bei kleinen `n` und Schiefheit können die Intervalle asymmetrisch und breit sein.
- **`parametric`**: Jede Replicate zieht `n` Werte aus der *gefitteten* Verteilung (Inversion über `Quantile`) und fittet erneut. Engere Intervalle, aber nur sinnvoll, wenn das Modell die Daten wirklich beschreibt — die Aussagekraft hängt an der Modellgüte, nicht an den Daten. Zusätzlich liefern die `ks`-, `ad`- und `cvm`-Einträge der Metriken einen Bootstrap-p-Wert (`p_value` im JSON, `p=…` im Textbericht): der Anteil der Replicate-Statistiken, die den auf den Originaldaten beobachteten Wert erreichen oder übertreffen (mit +1-Korrektur). Er testet die Nullhypothese „das Modell passt“ — da die Replicates unter dem gefitteten Modell simuliert und jedes Mal neu gefittet werden, ist die Kalibrierung auch für geschätzte Parameter gültig (Lilliefors-Problem). Ein kleiner p-Wert spricht gegen die Modellannahme; die Auflösung ist durch `B` begrenzt (kleinste nichttriviale Auflösung ≈ 1/(B+1) ).

Replicates, deren Fit oder Metrikberechnung scheitert (z. B. Zero-Inflated-Modelle ohne Nullwerte in der Resample, Grenzfälle bei Beta/Pareto), werden gezählt (`failed`) und nicht stillschweigend aus dem Ergebnis entfernt; die Kennzahlen `replicates`/`requested` zeigen die Ausfallquote. Unter 2 erfolgreichen Replicates gibt es keine Intervalle.

### Aussagekraft und Grenzen

- Die Intervalle sind **Perzentil-Intervalle** (kein Bias-Corrected-and-Accelerated): einfach und robust, aber bei stark schiefen oder grenznahen Schätzungen (z. B. GEV-Formparameter) können sie die tatsächliche Überdeckungswahrscheinlichkeit verfehlen.
- Ein Überlappen zweier Modell-Intervalle ist **kein** formeller Modellvergleich — es ist ein Hinweis auf nicht unterscheidbare Parameter, nicht auf gleiche Modellgüte. Die Modellauswahl bleibt Sache des AIC.
- Parametrisches Bootstrap setzt ein korrekt spezifiziertes Modell voraus; es beantwortet „wie streuen die Schätzer, wenn das Modell stimmt“, nicht „stimmt das Modell“.
- Für sehr kleine Stichproben (`n` unter ~20) sind die Intervalle typischerweise so breit, dass sie wenig Information tragen; die CLI warnt in diesem Fall bereits separat.
- `-format=plot` zeigt die Bootstrap-Ergebnisse nicht an; die Daten stehen nur in Text- und JSON-Ausgabe.

### Performance

Jede Replicate ist ein vollständiger Fit plus Metrikberechnung; die Kosten skalieren etwa linear mit `B` und mit der Anzahl der Modelle (`-bootstrap-model=all` multipliziert den Aufwand mit der Kandidatenzahl). Die Replicates laufen parallel in einem Worker-Pool der Größe `GOMAXPROCS`.

Gemessen auf Apple M3 (`go test -bench=Bootstrap -benchtime=1s ./pkg/distribution`), `n = 1000`, `B = 100`:

| Methode | Zeit für B=100 |
|---------|----------------|
| `nonparametric` | ca. 4 ms |
| `parametric` | ca. 6 ms |

Das sind ~40–60 µs pro Replicate; `B = 1000` kostet also etwa 40–60 ms pro Modell. Diese Werte gelten für den relativ günstigen Weibull-Fit; die tatsächliche Replicate-Kosten hängen stark vom Fitter und den Daten ab. Der Flaschenhals sind die rechenintensiven L-BFGS-Fitter (SkewNormal, GEV, BurrXII, GeneralizedGamma) — dort sollte `B` kleiner gewählt oder `-bootstrap-model=best` verwendet werden. `duration_ms` im Bootstrap-Objekt bzw. die Runtime in der Textausgabe zeigt die tatsächlich verbrauchte Zeit.

Praxisbeispiel (Apple M3, `winequality-red.csv`, `density`, n = 1599, `B = 200`, `-bootstrap-model=all`, `-bootstrap-seed=42`): alle 19 erfolgreichen Modelle in **4,2 s** Wandzeit. Pro Modell für B = 200: die meisten unter 25 ms, aber die L-BFGS Fitter sind deutlich teurer — SkewNormal ca. 2,6 s, GEV ca. 1,0 s, BurrXII und GeneralizedGamma je ca. 0,2 s, StudentT ca. 27 ms. Gegenüber früheren Ständen ist der Gesamtaufwand durch die robustere Mulistart-Strategie spürbar gestiegen; die Zahlen sind Richtwerte, da die Laufzeit auch von den konkreten Daten abhängt. Ein Lauf mit `B = 1000` über alle Modelle sollte daher eher im zehn-Sekunden- als im Sekundenbereich liegen; bei großen `B` `-bootstrap-model=best` oder eine `-include`-Einschränkung wählen.

## Dip-Test (Unimodalität)

Mit `-dip` wird zusätzlich zu den Modellfits Hartigans Dip-Test auf die (bereinigte) Eingabestichprobe ausgeführt. Der Test prüft die Nullhypothese „die Daten stammen aus einer unimodalen Verteilung“: Die Dip-Statistik misst den maximalen Abstand zwischen empirischer Verteilungsfunktion und der bestmöglichen unimodalen Anpassung (0 bis 0.25); der p-Wert wird per Monte-Carlo-Simulation gegen die Gleichverteilung geschätzt — kleine p-Werte sprechen gegen Unimodalität (z. B. bimodale Daten). Der Test ist eine Eigenschaft der *Daten*, nicht des gewählten Modells: Er ersetzt keine Modellgütemetriken, kann aber vor der Modellwahl vor einer nicht-unimodalen Stichprobe warnen.

```bash
distfit fit werte.txt -dip

# Reproduzierbarer Lauf mit mehr Simulationen
distfit fit werte.txt -dip -dip-simulations=10000 -dip-seed=42
```

Im Textbericht erscheint ein Abschnitt „Dip test (Hartigan)“ (Dip und p-Wert samt Simulationszahl und Seed), in der JSON-Ausgabe das optionale Feld `dip_test` (siehe [JSON.md](JSON.md)). Die `-dip`-Unterflags ohne `-dip` sind ein Aufruffehler (Exit `2`), ebenso `-dip` mit `-format=plot`, weil das Dashboard das Ergebnis nicht anzeigt.

Der p-Wert ist Monte-Carlo: mit `-dip-seed` ist er pro Datenstand reproduzierbar, seine Auflösung liegt bei `1/(simulationen+1)` (Standard `2000` → kleinster unterscheidbarer Wert ≈ 0,0005). Für sehr große Stichproben (`n` im sechsstelligen Bereich) kann `-dip-simulations` reduziert werden; die Statistik selbst ist auch für kleine `n` (≥ 5) definiert, verliert aber an Trennschärfe.

**Nullwerte:** `-dip` läuft immer auf den rohen Werten einschließlich Nullen, unabhängig von `-zero-inflated`. Eine Punktmasse bei 0 wirkt wie eine eigene Mode und kann die Unimodalität-Hypothese allein schon verwerfen — bei Zero-inflated-Daten ist ein kleiner p-Wert daher erwartbar und kein Widerspruch zum ZI-Modell. Die Aussage „die positiven Werte sind unimodal" liefert der Test so nicht; dafür ist die Stichprobe vorher auf `> 0` zu filtern.

## Silverman-Test (kritische Bandbreite)

Mit `-silverman` wird Silvermans Test der Nullhypothese „die Dichte hat höchstens k Modi“ ausgeführt; standardmäßig ist `k=1`. Die kritische Bandbreite ist die kleinste Gauß-KDE-Bandbreite, bei der höchstens k lokale Maxima verbleiben. Der p-Wert wird mit Silvermans reskalierendem Smoothed Bootstrap geschätzt; ein kleiner p-Wert spricht gegen die Nullhypothese. `-silverman-modes` setzt k, `-silverman-simulations` die Zahl der Bootstrap-Wiederholungen (Standard: 1000) und `-silverman-seed` den reproduzierbaren Seed.

```bash
distfit fit werte.txt -silverman
distfit fit werte.txt -silverman -silverman-modes=2 -silverman-simulations=1000 -silverman-seed=42
```

Text- und JSON-Berichte enthalten kritische und Silverman-Referenzbandbreite, ihr Verhältnis sowie p-Wert, Simulationszahl und Seed. Im Dashboard zeigt die zusätzliche KDE-Kurve die kritische Bandbreite. Die Berechnung verwendet die endlichen Rohwerte einschließlich Nullen. Der klassische Silverman-Test wird ohne Hall–York-Korrektur ausgeführt und kann insbesondere für k=1 konservativ sein; p-Werte sind Monte-Carlo-Schätzungen und die Modenzahl ist keine Clusterzuordnung.

## Cross-Validation (Out-of-Sample-Log-Score)

Mit `-cv=R` wird zusätzlich zur AIC-Rangfolge eine wiederholte K-Fold-Cross-Validation ausgeführt: Pro Wiederholung werden die (bereinigten) Daten mit festem Seed in `-cv-folds` Teile zerlegt; das Modell wird auf den übrigen Daten geschätzt und der mittlere Logarithmus der Dichte auf den zurückgehaltenen Beobachtungen gebildet (prädiktiver Log-Score, höher ist besser). Der Score ist ein Out-of-Sample-Kriterium: Er zeigt, ob ein Modell auch ungesehene Beobachtungen beschreibt, während AIC nur die Anpassung an die vorliegenden Daten misst. Die CV ergänzt das AIC-Ranking, ersetzt es aber nicht — im Bericht erscheint sie als eigener Abschnitt bzw. JSON-Feld `cv`.

```bash
distfit fit werte.txt -cv=5                       # 5 Wiederholungen x 5 Folds, nur AIC-Bestes
distfit fit werte.txt -all -cv=5 -cv-model=all    # CV für alle Kandidaten
distfit fit werte.txt -all -cv=3 -cv-model=3      # CV für die 3 AIC-Besten
```

Alle Modelle werden bei gleichem `-cv-seed` und gleichen Daten anhand identischer Fold-Aufteilungen verglichen. Die Fold-Tasks laufen parallel in einem Worker-Pool der Größe `GOMAXPROCS`; `duration_ms` im Ergebnis bzw. die Runtime in der Textausgabe zeigt die verbrauchte Zeit.

**Kosten:** Jeder Fold ist ein vollständiger Fit. Die Gesamtkosten skalieren mit `R × folds × #Modelle`; `-cv-model=best` oder eine kleine Zahl begrenzen den Aufwand, analog zu `-bootstrap-model`. Die Unterflags ohne `-cv` sind ein Aufruffehler (Exit `2`).

**Grenzen des Trägers:** Liegt eine Holdout-Beobachtung außerhalb des Trägers des Modells (z. B. Daten mit per ML geschätzten `min`/`max` der Beta-Verteilung), schlägt die Dichte mit `-Inf` fehl. Solche Folds werden als `out_of_support` gezählt und gehen nicht in den Score ein — sie werden nicht numerisch kaschiert, die Zählung ist im Bericht sichtbar. Folds, deren Fit auf den Trainingsdaten scheitert, zählen als `failed`. `scored + failed + out_of_support = requested`.

## Quantil- und Risikomaße (`-risk`)

Mit `-risk` werden zusätzlich anwendungsorientierte Kennzahlen aus den angepassten Verteilungs- und Quantilfunktionen berechnet:

```bash
distfit fit werte.txt -risk                                        # Defaults: Quantile + 95%/99% VaR/ES
distfit fit werte.txt -risk -risk-confidence=0.99,0.999           # nur andere Konfidenzen
distfit fit werte.txt -all -risk -risk-thresholds=5,10 -risk-model=all
```

**Konventionen:**

- VaR und Expected Shortfall beziehen sich auf die **obere Tail**: `VaR_α = Q(α)` und `ES_α = (1/(1−α)) · ∫_α^1 Q(u) du` (erwarteter Wert der schwersten `(1−α)`-Masse). Für die untere Tail müssen die Daten vorher transformiert werden (z. B. negiert).
- Überschreitungswahrscheinlichkeiten sind `P(X > t) = 1 − F(t)` mit rechtsstetiger CDF. Bei Zero-Inflated-Modellen gilt damit `P(X > 0) = 1 − p_zero`.
- `ES = ∞` (`es_status: "infinite"` im JSON): Das erste Moment der rechten Tail existiert nicht — z. B. Cauchy, Student-t mit ν ≤ 1, Pareto mit Shape ≤ 1, LogLogistic mit Shape ≤ 1, BurrXII mit ShapeC·ShapeK ≤ 1, GEV mit ξ ≥ 1, GeneralizedGamma mit Shape + 1/Power ≤ 0. VaR bleibt in diesem Fall berechenbar.
- `es_status: "unavailable"`: Der Wert ist mathematisch endlich, aber numerisch nicht sicher bestimmbar — z. B. bei extrem schweren Tails nahe der Divergenzschwelle oder ungültigen Parametern.
- ES wird numerisch als Integral der Quantilfunktion berechnet (Tanh-Sinh-Quadratur mit Tail-Substitution); die Genauigkeit liegt bei etwa 1e-6 relativ, bei catastrophically schweren Tails kann `unavailable` die ehrliche Antwort sein.

Die Flags ohne `-risk` sind ein Aufruffehler (Exit `2`); die Niveau-Listen werden sortiert und dedupliziert. Im Textbericht erscheint eine VaR/ES-Tabelle pro Modell sowie Quantile und Überschreitungen für das AIC-beste Modell; im Einzelmodus ein kompakter Block. `-format=plot` zeigt die Kennzahlen nicht an; sie stehen in Text- und JSON-Ausgabe (`models[].risk`).

**Empirische Benchmarks (In-sample-Kalibrierung):** Zu jedem Modellwert liefert `-risk` den empirischen Gegenwert aus derselben Stichprobe: das Typ-7-Stichprobenquantil zu jedem Quantilniveau, den beobachteten Überschreitungsanteil `P̂(X > t)` zu jeder Schwelle und den Anteil der Beobachtungen über dem modellierten VaR (`empirical_exceedance` im JSON, `obs>VaR` im Text). Letzterer ist der In-sample-Backtest des VaR: für ein kalibriertes Modell sollte er nahe am Soll `1−α` liegen (z. B. 5 % bei α = 95 %). Die Werte sind deterministisch und in-sample — sie prüfen die Kalibrierung, keine Out-of-sample-Güte.

### Bootstrap-Konfidenzintervalle für Risikokennzahlen

Mit `-risk-bootstrap` werden die `-risk`-Kennzahlen nicht nur für das Basismodell, sondern in jeder Bootstrap-Replicate auf dem **erneut gefitteten** Modell berechnet; die Verteilung über die Replicates ergibt Perzentil-Intervalle zum Niveau `-bootstrap-ci`. So propagiert die Parameterschätzungunsicherheit in VaR, ES, Quantile und Überschreitungswahrscheinlichkeiten — die Punktwerte in `models[].risk` bleiben unverändert, die Intervalle stehen in `models[].bootstrap.risk_metrics` (JSON) bzw. als `risk <schlüssel>`-Zeilen im Bootstrap-Abschnitt (Text).

```bash
distfit fit werte.txt -risk -risk-confidence=0.95,0.99 -bootstrap=500 -risk-bootstrap
distfit fit werte.txt -all -risk -risk-bootstrap -bootstrap=200 -bootstrap-model=best -risk-bootstrap-es=false
```

Die Schlüssel benennen die Kennzahl und das Niveau: `q:<p>` (Quantil), `var:<α>` und `es:<α>` (obere Tail), `x:<t>` (`P(X > t)`); die Niveaus folgen `-risk-quantiles`, `-risk-confidence` und `-risk-thresholds`. Werte, die in einer Replicate nicht endlich sind (z. B. Quantile außerhalb des Trägers), gehen nicht in das Intervall ein.

**Kosten:** VaR, Quantile und Überschreitungen sind pro Replicate nur Quantil-/CDF-Auswertungen und damit günstig. Das Expected Shortfall ist dagegen eine Tanh-Sinh-Quadratur pro Konfidenzniveau und dominiert den Zusatzaufwand — `-risk-bootstrap-es=false` lässt die `es:`-Kennzahlen weg, falls nur VaR/Quantile/Überschreitungen gebraucht werden. Die Intervalle erben die bekannten Grenzen der Perzentil-Methode (siehe „Aussagekraft und Grenzen“ oben); bei α = 0.99/0.999 und schweren Tails sind sie entsprechend breit.

## Zeitreihendiagnose (`-acf`, `-block-bootstrap`)

Die Fit-Pipeline behandelt die Werte als **ungeordnete Stichprobe**. Für geordnete Reihen (Messreihen, Zeitreihen) stehen zwei Diagnosen auf die Eingabereihenfolge zur Verfügung — die Reihenfolge der Datei bleibt erhalten, alle Fits sortieren nur Kopien.

Mit `-acf` werden auf die bereinigte Reihe in Eingabereihenfolge berechnet:

- **ACF** (autocorrelation function): biased Sample-ACF ρ̂(k) = Σ(x_t−x̄)(x_{t+k}−x̄) / Σ(x_t−x̄)² für die Lags 0 bis `-acf-maxlag` (Standard `10`; wirksam höchstens `⌊(n−1)/2⌋`, damit das Yule-Walker-System stabil bleibt).
- **PACF** (partial autocorrelation): Yule-Walker-Schätzung über die Durbin-Levinson-Rekursion; analog statsmodels `pacf(method="ywm")`.
- **Ljung-Box-Test** auf den Lags bis `max_lag`: Q-Statistik mit p-Wert aus der Chi-Quadrat-Verteilung; ein kleiner p-Wert spricht gegen seriell unabhängige Beobachtungen.

```bash
distfit fit messreihe.txt -acf
distfit fit messreihe.txt -acf -acf-maxlag=20 -all -format=json
```

Mit `-block-bootstrap=B` wird zusätzlich ein zirkulärer Block-Bootstrap auf die Reihe angewendet: Blöcke der Länge L werden mit Zurücklegen neu angeordnet (L = 1 entspricht dem gewöhnlichen iid-Bootstrap). Pro Replikat wird der Stichprobenmittelwert berechnet und ein Perzentil-Konfidenzintervall zum Niveau `-block-ci` geschätzt. Die Blocklänge `-block-length` ist standardmäßig automatisch `⌈n^(1/3)⌉`; bei bekannter Abhängigkeitslänge sollte sie auf den Abklingbereich der ACF abgestimmt werden. Der Seed `-block-seed` macht den Lauf reproduzierbar.

```bash
distfit fit messreihe.txt -block-bootstrap=1000 -block-length=12 -block-seed=42
```

Beide Diagnosen setzen **äquidistante, lückenlose Beobachtungen** voraus. Verwarfene Eingaben (`discarded` > 0) erzeugen ungleiche Abstände — die CLI warnt in diesem Fall auf stderr. Konstante Reihen sind bereits durch die Mindeststichproben-Prüfung ausgeschlossen. `-acf` ist mit `-format=plot` nicht kombinierbar (Exit `2`), weil das Dashboard die Diagnose nicht anzeigt; die Unterflags ohne das jeweilige Hauptflag sind ebenfalls ein Aufruffehler.

Im Textbericht erscheinen ACF/PACF als Lag-Tabelle mit Ljung-Box-Zeile und das Block-Bootstrap-Intervall als eigener Block; im JSON stehen `time_series` und `block_bootstrap` als optionale Top-Level-Felder (siehe [JSON.md](JSON.md)).

## Return Levels (`-return-periods`)

Mit `-return-periods=T1,T2,...` werden modellbasierte Rückkehrstufen (Return Levels) berechnet: Die Wiederkehrperiode T ergibt die Überschreitungswahrscheinlichkeit `1/T` pro Zeiteinheit, der Return Level ist das Quantil `z_T = Q(1 − 1/T)` der angepassten Verteilung. `-return-model` steuert den Umfang wie bei `-risk-model` (`best` oder `all`, Standard `all`).

```bash
distfit fit extremwerte.txt -return-periods=10,50,100
distfit fit extremwerte.txt -all -return-periods=10,50,100,1000 -return-model=all
```

Perioden müssen endlich und größer als 1 sein; die Liste wird sortiert und dedupliziert. Return Levels sind eine Extrapolation des Modell-Tails: Sie setzen ein sinnvoll spezifiziertes Modell und näherungsweise **Stationarität** der Reihe voraus (die Zeitreihendiagnose oben gibt Hinweise auf Abhängigkeit oder Trends). Ein `null`-Level im JSON bedeutet, dass `Quantile` an der Stelle keinen endlichen Wert liefert.

Im Textbericht erscheint eine Tabelle `Model × T=…`; im Einzelmodus ein kompakter Block. Die Werte stehen in JSON als `models[].return_levels` (`period`, `level`).

## Ausgabeformate

### `text` (Standard)

Ohne `-all` gibt es eine Zusammenfassung des besten Modells. Mit `-distribution` ist das das gewählte Modell:

```text
$ distfit fit werte.txt -distribution=weibull
Warnung: hohe Parameterunsicherheit bei n=10 (ab n>20 sind die Schätzungen stabiler); Parameter und AIC-Ranking sind nur eingeschränkt belastbar
=== GODIST FITTER ERGEBNIS ===
Datenpunkte:    10
Beste Kurve:    Weibull
Parameter:      scale=2.6, shape=3.35
AIC / AICc / BIC: 26.69 / 28.40 / 27.29
GOF (KS/AD/CvM):  0.1153 / 0.2500 / 0.0382 (RMSE: 0.0332)

Descriptive statistics
----------------------
...
```

Mit `-all` gibt es Kopf, deskriptive Statistik, das beste Modell und eine Vergleichstabelle:

```text
$ distfit fit werte.txt -include=weibull,gamma -all
GODIST — Distribution Analysis

Input:        werte.txt
Observations: 10
Candidates:   2 (2 successful, 0 failed)
Criterion:    AIC (lower is better); Weight: Akaike weight, relative to the compared models
...
Best fit
--------
Distribution: Gamma
...
Model comparison
+------+--------------+---------------------------+-------+-------+-----------+--------+-------+--------+--------+--------+---------+----------+
| Rank | Distribution | Parameters                | AIC   | AICc  | Delta AIC | Weight | BIC   | KS     | AD     | CvM    | RMSE   | Runtime  |
+------+--------------+---------------------------+-------+-------+-----------+--------+-------+--------+--------+--------+---------+----------+
| 1    | Gamma        | alpha=9.21, scale=0.253   | 26.35 | 28.06 | 0.00      | 0.542  | 26.95 | 0.1147 | 0.1802 | 0.0288 | 0.0316 | 0.4 ms   |
| 2    | Weibull      | scale=2.6, shape=3.35     | 26.69 | 28.40 | 0.34      | 0.458  | 27.29 | 0.1153 | 0.2500 | 0.0382 | 0.0332 | 0.3 ms   |
+------+--------------+---------------------------+-------+-------+-----------+--------+-------+--------+--------+--------+---------+----------+
```

Die Spalte `Weight` zeigt das Akaike-Gewicht `exp(-ΔAIC/2) / Σ exp(-ΔAIC/2)` — die relative Modellunterstützung innerhalb der verglichenen Kandidaten. Sie hängt von der Kandidatenmenge ab: `-include`/`-exclude` verändern die Gewichte. Ein Modell mit ΔAIC > 10 hat praktisch kein Gewicht mehr.

Neben AIC/BIC werden pro Modell weitere Gütemaße ausgegeben:

- **AICc**: bias-korrigiertes AIC (`AIC + 2k(k+1)/(n−k−1)`), das die Parameterzahl bei kleinen Stichproben stärker bestraft. Es ist nur für `n > k+1` definiert; sonst erscheint `null` im JSON bzw. `–` im Text. Die Rangfolge bleibt AIC-basiert.
- **KS**: Kolmogorow-Smirnow-Statistik, maximaler Abstand zwischen empirischer und angepasster Verteilungsfunktion.
- **AD**: Anderson-Darling-Statistik A², gewichtet Abweichungen in den Verteilungsrändern stärker als KS.
- **CvM**: Cramér-von-Mises-Statistik W², ein glatter Omnibus-Abstandsmaß.

AD und CvM setzen wie KS eine (nahezu) stetige CDF voraus; bei Zero-Inflated-Modellen gehen die Sprungstellen über die rechtsstetige CDF ein. Verlässliche p-Werte für KS, AD und CvM liefert nur das parametrische Bootstrap (siehe „Bootstrap-Konfidenzintervalle“), weil die Parameter aus denselben Daten geschätzt werden (Lilliefors-Problem).

Fehlgeschlagene Fits stehen nach der Tabelle unter `Models that could not be fitted:`. Die Anzahl steht in `Candidates` (z. B. `14 (8 successful, 6 failed)`).

### `json`

Mit `-all` enthält `models` alle erfolgreichen Kandidaten. Ohne `-all` nur das AIC-beste Modell; `candidates` und `failures` beschreiben weiterhin den gesamten Kandidatensatz. Die Struktur ist in [JSON.md](JSON.md) beschrieben, das Schema in `docs/json.schema.json`. Das Feld `schema_version` ist aktuell `1`.

```bash
distfit -file=werte.txt -all -format=json   # alle Kandidaten
distfit fit werte.txt -format=json          # nur der AIC-Gewinner
```

### `plot`

Startet ein lokales Dashboard auf `127.0.0.1` mit freiem Port, öffnet es im Standardbrowser und läuft bis `Strg+C`. Mit `-all` werden alle Kandidaten angezeigt, ohne `-all` nur das AIC-beste Modell. Die URL steht auf stderr, stdout bleibt leer. Anfragen mit einem anderen Host-Header als `127.0.0.1` oder `localhost` werden abgelehnt.

Das Dashboard zeigt Histogramm, KDE, Dichte, empirische und theoretische CDF, Survival-Kurven P(X > x) auf logarithmischer Skala sowie Q-Q-Plots. Über Checkboxen lassen sich Modelle ein- und ausblenden. Das Feld „Klassen“ setzt die Histogrammklassen (1 bis 500); „Automatisch“ stellt die Freedman-Diaconis-Wahl wieder her. Das Feld „Glättung (× Silverman)“ setzt den KDE-Glättungsfaktor; ein leerer Wert bzw. „Automatisch“ stellt die Silverman-Bandbreite wieder her. Die Daten werden dafür über `GET /api/plot?bins=N&kde=F` neu berechnet.

## Beispiele

Die folgenden Beispiele verwenden zwei Testdateien. Sie lassen sich mit diesen Befehlen erzeugen:

```bash
printf "1.2\n2.3\n1.9\n3.1\n2.7\n1.5\n2.2\n3.8\n2.9\n1.7\n" > werte.txt

printf "wind;density;citric\n5.1;1.2;0\n6.3;1.4;0.5\n4.8;1.1;0\n7.2;1.6;1.2\n5.9;1.3;0.3\n6.1;1.5;0\n4.4;1.0;2.1\n5.5;1.2;0.8\n" > messwerte.csv
```

### Schnellstart

```bash
# Bestes Modell nach AIC (Standard)
distfit fit werte.txt

# Vergleich aller Kandidaten
distfit fit werte.txt -all

# Gleichwertig in der Flag-Form
distfit -file=werte.txt -all
```

### Eine Verteilung fitten

```bash
distfit fit werte.txt -distribution=weibull
distfit fit werte.txt --distribution=Weibull     # Doppelstrich und Großschreibung sind erlaubt
distfit fit werte.txt -distribution=weibull -all # Tabelle mit genau dieser Verteilung
```

### Kandidaten einschränken

```bash
# Nur zwei Verteilungen vergleichen
distfit fit werte.txt -include=weibull,gamma -all

# Duplikate werden entfernt: nur Gamma und Weibull
distfit fit werte.txt -include=gamma,gamma,WEIBULL -all

# Alles außer Cauchy und Laplace vergleichen
distfit fit werte.txt -exclude=cauchy,laplace -all
```

### CSV-Dateien

```bash
# Mehrere numerische Spalten: Spalte per Name wählen
distfit -file=messwerte.csv -column=density -all

# Spalte per 0-basiertem Index
distfit -file=messwerte.csv -column=1 -all

# Dezimalkomma statt Punkt
distfit -file=messwerte_de.csv -column=density -decimal=, -all
```

### JSON-Dateien

```bash
# Einfaches Array von Zahlen
printf '[1.5, 2.5, 3.5]' > werte.json
distfit -file=werte.json

# Array von Objekten mit -column
printf '[{"value": 1.5}, {"value": 2.5}, {"value": 3.5}]' > objekte.json
distfit -file=objekte.json -column=value

# Array von Objekten mit einem numerischen Feld (Auto-Detection)
printf '[{"wind_speed": 10.5}, {"wind_speed": 12.3}]' > wind.json
distfit -file=wind.json

# Array von Objekten mit mehreren numerischen Feldern erfordert -column
printf '[{"a": 1, "b": 2}, {"a": 3, "b": 4}]' > multi.json
distfit -file=multi.json -column=a
```

### Nullwerte mit Zero-Inflation

```bash
# Alle ZI-fähigen Kandidaten vergleichen
distfit -file=messwerte.csv -column=citric -zero-inflated -all

# Ein einzelnes ZI-Modell fitten
distfit fit messwerte.csv -column=citric -zero-inflated -distribution=gamma
```

Die Ausgabe enthält `Beste Kurve: ZI-Gamma` und den Parameter `p_zero`.

### JSON für andere Systeme

```bash
distfit -file=messwerte.csv -column=density -all -format=json > ergebnis.json
distfit fit werte.txt -distribution=gamma -all -format=json
distfit fit werte.txt -format=json   # nur der AIC-Gewinner
```

### Modellliste

```bash
distfit list distributions
distfit list distributions -format=json
```

### Plot-Dashboard

```bash
distfit -file=werte.txt -all -format=plot
```

## Fehler und Exit-Codes

| Exit | Bedeutung |
|------|-----------|
| `0` | Erfolg |
| `1` | Daten- oder Fitting-Fehler, z. B. Datei nicht lesbar, mehrdeutige CSV ohne `-column`, zu wenige Werte |
| `2` | Aufruffehler, z. B. ungültige oder fehlende Flags, unbekannte Verteilung |

Typische Fehlermeldungen mit Exit-Code:

| Aufruf | Meldung | Exit |
|--------|---------|------|
| `fit werte.txt -distribution=wibull` | `unbekannte Verteilung "wibull" (gültig: Weibull, LogNormal, …)` | `2` |
| `fit werte.txt -distribution=weibull -include=gamma` | `-distribution schließt -include und -exclude aus` | `2` |
| `fit werte.txt -include=weibull -exclude=gamma` | `include und exclude schließen sich aus` | `2` |
| `fit werte.txt -distribution=normal -zero-inflated` | `Normal unterstützt keine Zero-Inflation` | `2` |
| `fit werte.txt -file=werte.txt` | `Datei entweder als Argument oder mit -file angeben, nicht beides` | `2` |
| `fit` | `bitte eine Datei angeben: -file=daten.csv oder distfit fit daten.csv` | `2` |
| `list distributions -format=xml` | `ungültiges -format "xml" (erlaubt: text, json)` | `2` |
| `-file=werte.txt -column=0` | `-column wird nur für CSV-Dateien unterstützt` | `2` |
| `-file=mehrdeutig.csv` | `mehrere numerische Spalten gefunden (…); bitte mit -column eine Spalte wählen` | `1` |
| `-file=kurz.txt` mit 3 Werten | `zu wenige Werte: n=3, mindestens 5 erforderlich` | `1` |

Bei Aufruffehlern wird zusätzlich die Verwendung ausgegeben.

## Mindeststichprobe und Warnungen

| Bedingung | Verhalten |
|-----------|-----------|
| `n < 5` | Abbruch mit Fehlermeldung, Exit `1` |
| konstante Daten (alle Werte identisch) | Abbruch mit Fehlermeldung, Exit `1` |
| `5 ≤ n ≤ 20` | Fit läuft; Warnung auf stderr wegen hoher Parameterunsicherheit |
| `n > 20` | Fit läuft ohne Warnung |

Die Grenzen sind in `internal/cli/validate.go` als `MinSampleSize` (5) und `HighUncertaintySampleSize` (20) festgelegt. Sie sind eine vorläufige Entscheidung; die Warnung soll die Belastbarkeit der Parameter und des AIC-Rankings kennzeichnen.

## Geplant

Noch nicht umgesetzt:

- JSON-Schema für `list distributions -format=json` in `docs/json.md` und `docs/json.schema.json`.
- Python-Consumer-Test für `--distribution` und `-include`/`-exclude` in `consumers/python/`.
- Golden-Test für die Textausgabe von `list distributions`.
