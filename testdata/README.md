# Testdaten

## Wine Quality Dataset

Die Dateien `winequality-red.csv` und `winequality-white.csv` stammen aus dem *Wine Quality*-Datensatz der UCI Machine Learning Repository.

- **Autoren:** Paulo Cortez, António Cerdeira, Fernando Almeida, Telmo Matos und José Reis
- **Jahr:** 2009
- **Quelle:** https://archive.ics.uci.edu/dataset/186/wine+quality
- **DOI:** https://doi.org/10.24432/C56S3T
- **Lizenz:** Creative Commons Attribution 4.0 International (CC BY 4.0)

Die Daten enthalten physikalisch-chemische Messwerte roter und weißer Vinho-Verde-Weine sowie Qualitätsbewertungen. Sie werden in `godist` für reproduzierbare Beispiele, Regressionstests und die Untersuchung numerischer Randfälle bei der Parameterschätzung verwendet.

**Zitierempfehlung:**

Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). *Wine Quality* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T

Die Daten werden unter CC BY 4.0 bereitgestellt. Bei Weitergabe oder Bearbeitung sind die Lizenzbedingungen und die erforderliche Namensnennung einzuhalten.

## Palmer Penguins Dataset

Der Datensatz `penguins.csv` stammt aus dem *Palmer Archipelago (Antarctica) Penguin Dataset*, das im R-Paket `palmerpenguins` bereitgestellt wird.

- **Autoren:** Allison Marie Horst, Alison Presmanes Hill und Kristen B. Gorman
- **Jahr:** 2020 (Veröffentlichung des R-Pakets; ursprüngliche Datenerhebung 2007–2009)
- **Datenquelle:** Dr. Kristen Gorman und Palmer Station, Antarctica Long Term Ecological Research (LTER)
- **Quelle:** https://allisonhorst.github.io/palmerpenguins/
- **Repository:** https://github.com/allisonhorst/palmerpenguins
- **DOI:** https://doi.org/10.5281/zenodo.3960218
- **Lizenz:** Creative Commons Zero (CC0)

Der Datensatz enthält Messwerte von 344 Pinguinen aus den drei Arten Adélie, Chinstrap und Gentoo, die auf drei Inseln des Palmer-Archipels in der Antarktis erfasst wurden.

Die vereinfachte Datensatzversion umfasst folgende Merkmale:

- `species`: Pinguinart
- `island`: Herkunftsinsel
- `bill_length_mm`: Schnabellänge in Millimetern
- `bill_depth_mm`: Schnabeltiefe in Millimetern
- `flipper_length_mm`: Flossenlänge in Millimetern
- `body_mass_g`: Körpergewicht in Gramm
- `sex`: Geschlecht
- `year`: Erhebungsjahr

Die Datei liegt als kommaseparierte CSV-Datei mit Header vor. In einzelnen Messvariablen und bei der Geschlechtsangabe sind fehlende Werte enthalten, die bei der Analyse entsprechend berücksichtigt werden müssen.

Der Datensatz wird in `godist` insbesondere zur Untersuchung heterogener Populationen, überlappender Verteilungsstrukturen und der Leistungsfähigkeit der Multimodalitätsdiagnostik verwendet. Durch den Vergleich der Gesamtpopulation mit den einzelnen Pinguinarten lassen sich die Auswirkungen überlagerter Teilpopulationen auf die Anpassung einzelner parametrischer Verteilungen untersuchen.

**Zitierempfehlung:**

Horst, A. M., Hill, A. P., & Gorman, K. B. (2020). *palmerpenguins: Palmer Archipelago (Antarctica) penguin data* [R package, Version 0.1.0]. https://doi.org/10.5281/zenodo.3960218

Die zugrunde liegenden ökologischen Daten wurden unter anderem in folgender Arbeit beschrieben:

Gorman, K. B., Williams, T. D., & Fraser, W. R. (2014). Ecological Sexual Dimorphism and Environmental Variability Within a Community of Antarctic Penguins (Genus *Pygoscelis*). *PLOS ONE, 9*(3), e90081. https://doi.org/10.1371/journal.pone.0090081

Die Daten werden unter CC0 bereitgestellt. Eine wissenschaftliche Quellenangabe wird dennoch empfohlen. Die Lizenzierung eventuell separat verwendeter Grafiken oder Illustrationen ist davon unabhängig zu betrachten.

---

## Abalone Dataset

Die Datei `abalone.csv` stammt aus dem *Abalone*-Datensatz des UCI Machine Learning Repository.

- **Autoren:** Warwick Nash, Tracy Sellers, Simon Talbot, Andrew Cawthorn und Wes Ford
- **Jahr:** 1994
- **Quelle:** https://archive.ics.uci.edu/dataset/1/abalone
- **DOI:** https://doi.org/10.24432/C55C7W
- **Lizenz:** Creative Commons Attribution 4.0 International (CC BY 4.0)

Der Datensatz enthält 4.177 Beobachtungen von Abalonen und wurde ursprünglich zur Altersbestimmung anhand physischer Messmerkmale zusammengestellt. Das Alter wird durch die Anzahl der Wachstumsringe bestimmt. Die übrigen Messwerte dienen als leichter zugängliche physische Indikatoren.

Der Datensatz umfasst neun Variablen:

- `Sex`: Geschlecht (M, F, I)
- `Length`: Schalenlänge
- `Diameter`: Schalendurchmesser
- `Height`: Schalenhöhe
- `Whole_weight`: Gesamtgewicht
- `Shucked_weight`: Gewicht des ausgelösten Fleisches
- `Viscera_weight`: Gewicht der Eingeweide
- `Shell_weight`: Gewicht der getrockneten Schale
- `Rings`: Anzahl der Wachstumsringe

Die Datei liegt ursprünglich als kommaseparierte Textdatei `abalone.data` ohne Header vor. Für die Verwendung in `godist` wird eine CSV-Version mit ergänzter Kopfzeile verwendet.

Die sieben kontinuierlichen Messvariablen sind in der ursprünglichen UCI-Version für die Verwendung in neuronalen Netzen durch Division durch 200 skaliert. Die physikalischen Einheiten der ursprünglichen Messungen sind Millimeter beziehungsweise Gramm. Die Variable `Rings` ist ganzzahlig und dient als Indikator für das Alter; näherungsweise gilt:

\[
Age \approx Rings + 1.5
\]

Die veröffentlichte UCI-Datensatzversion enthält keine fehlenden Werte.

Der Datensatz wird in `godist` zur Untersuchung rechtsschiefer Gewichts- und Längenverteilungen, überlappender Teilpopulationen sowie der Stabilität von Parameterschätzungen verwendet. Besonders interessant ist der Vergleich zwischen der aggregierten Gesamtpopulation und den nach Geschlecht getrennten Teilpopulationen. Darüber hinaus eignet sich der Datensatz zur Untersuchung numerischer Randfälle, kleiner Werte und der Grenzen kontinuierlicher Verteilungsmodelle bei ganzzahligen Merkmalen.

**Zitierempfehlung:**

Nash, W., Sellers, T., Talbot, S., Cawthorn, A., & Ford, W. (1994). *Abalone* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55C7W

Die Daten werden unter CC BY 4.0 bereitgestellt. Bei Weitergabe oder Bearbeitung sind die Lizenzbedingungen und die erforderliche Namensnennung einzuhalten.