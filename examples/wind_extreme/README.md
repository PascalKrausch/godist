# Beispiel - Wind-Extremwerte

Dieses Beispiel untersucht die jährlichen Windböen-Maxima an 21 Wetterstandorten in Deutschland. Für jeden Standort wird eine Gumbel-Verteilung an die Jahresmaxima angepasst und daraus die **Return Levels** für 10, 50 und 100 Jahre berechnet. Die Berechnung läuft über die distfit-CLI (`-return-periods`), das Python-Skript dient nur als Aufrufer und Ausgabeformatierer.

Das Beispiel ist das Extremwert-Gegenstück zu [`examples/wind`](../wind/README.md), das Tageswerte bzw. stündliche Geschwindigkeiten mit einem Zero-Inflated-Weibull-Modell beschreibt.

## Dateien

| Datei | Inhalt |
|---|---|
| `download.py` | Lädt stündliche Böenwerte (`wind_gusts_10m`) von Open-Meteo (Archiv-API) für 1985–2025 und speichert pro Standort den Jahresmaximum in `<Standort>_maxima.json`. |
| `analyze_gumbel.py` | Ruft `distfit` je Standort mit `-include=gumbel -return-periods=10,50,100` auf und gibt Parameter und Return Levels als Tabelle aus. |
| `*_maxima.json` | Eingabedaten: Liste aus `{"year": …, "max_wind_gust": …}`, je Standort eine Datei. |

## Ausführung

Voraussetzungen: Go (für die CLI) und Python 3 mit Internetzugang (nur für `download.py`).

```bash
# Daten herunterladen
python3 examples/wind_extreme/download.py

# Analyse ausführen; ohne DISTFIT_BIN wird distfit aus dem Repo gebaut
python3 examples/wind_extreme/analyze_gumbel.py

# Vorgebaute Binary verwenden
DISTFIT_BIN=./distfit python3 examples/wind_extreme/analyze_gumbel.py
```

Das Skript ruft im Hintergrund u. a. folgenden CLI-Aufruf auf:

```bash
distfit -file=Brocken_maxima.json -column=max_wind_gust -include=gumbel -return-periods=10,50,100 -format=json
```

## Methode

- **Modell:** Gumbel-Verteilung mit Lage μ und Skala β, angepasst an die Jahresmaxima. Die Familie ist fest vorgegeben, es findet keine Modellselektion statt.
- **Return Level:** Für eine Wiederkehrperiode T (in Jahren) ist `z_T = Q(1 − 1/T)` das Quantil der angepassten Verteilung. Es ist die Windböe, die im Mittel einmal in T Jahren erreicht oder überschritten wird.
- **Datengrundlage:** Pro Jahr das Maximum der stündlichen Böen, daher `n = 41` je Standort (1985–2025).

Die CLI liefert die Return Levels im JSON unter `models[].return_levels` (`period`, `level`); das Python-Skript liest sie über `consumers/python/distfit_client.py`.

## Ausgabe

```text
Gumbel-Parameter und Return Levels der Jahresmaxima pro Standort (Windböen, km/h):
┌────────────────────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────┐
│ Standort               │ Lage (μ) │ Skala β  │ RL T=10  │ RL T=50  │ RL T=100 │ n    │
├────────────────────────┼──────────┼──────────┼──────────┼──────────┼──────────┼──────┤
│ Brocken                │  98.7369 │  13.4332 │   128.97 │   151.15 │   160.53 │   41 │
│ Erfurt                 │  89.1183 │   9.9531 │   111.52 │   127.95 │   134.90 │   41 │
│ Feldberg               │ 103.0476 │  12.6666 │   131.55 │   152.47 │   161.32 │   41 │
│ Garmisch-Partenkirchen │  92.8092 │  11.9900 │   119.79 │   139.59 │   147.97 │   41 │
│ Helgoland              │ 107.8208 │   9.0512 │   128.19 │   143.14 │   149.46 │   41 │
│ Husum                  │  99.3147 │  10.7270 │   123.45 │   141.17 │   148.66 │   41 │
│ Kap Arkona             │ 100.9694 │   8.9388 │   121.09 │   135.85 │   142.09 │   41 │
│ Kempten                │  92.9968 │  13.0353 │   122.33 │   143.86 │   152.96 │   41 │
│ Köln                   │  88.4314 │   8.9615 │   108.60 │   123.40 │   129.66 │   41 │
│ Lausitz                │  84.8644 │  10.7719 │   109.11 │   126.90 │   134.42 │   41 │
│ Lindenberg             │  85.3759 │   8.7941 │   105.17 │   119.69 │   125.83 │   41 │
│ Lüneburg               │  89.5900 │   9.5428 │   111.06 │   126.83 │   133.49 │   41 │
│ Mannheim               │  84.1709 │  11.0424 │   109.02 │   127.26 │   134.97 │   41 │
│ Münster                │  92.6864 │  10.5404 │   116.41 │   133.81 │   141.17 │   41 │
│ Pforzheim              │  90.6965 │  12.0430 │   117.80 │   137.69 │   146.10 │   41 │
│ Regensburg             │  85.0696 │  11.9807 │   112.03 │   131.82 │   140.18 │   41 │
│ Rostock                │  90.8858 │   8.8268 │   110.75 │   125.33 │   131.49 │   41 │
│ Schwäbische-alb        │  91.5540 │  11.3651 │   117.13 │   135.90 │   143.84 │   41 │
│ Wasserkuppe            │  96.8048 │  11.4969 │   122.68 │   141.67 │   149.69 │   41 │
│ Zugspitze              │  94.1701 │  11.4912 │   120.03 │   139.01 │   147.03 │   41 │
└────────────────────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────┘
```

Einheit: km/h. Quelle: Open-Meteo.

## Interpretation

- Die Return Levels steigen mit T erwartungsgemäß monoton; bei T = 100 liegen die Standorte etwa zwischen 125 km/h (Lindenberg) und 161 km/h (Feldberg).
- Die höchste Lage μ haben Helgoland (107.8), Feldberg (103.0) und Kap Arkona (101.0); die höchsten Return Levels für T = 100 Feldberg (161.3) und Brocken (160.5). Die Küstenstandorte liegen damit überwiegend im oberen Bereich, die Stationen im Süddeutschen Binnenland (z. B. Garmisch-Partenkirchen, Zugspitze) eher in der Mitte.
- Die Werte sind **Extrapolationen** aus 41 Jahren. Für T = 100 ist die Unsicherheit deutlich größer als für T = 10; Konfidenzintervalle sind in diesem Beispiel nicht berechnet.

## Einschränkungen

- Return Levels setzen ein passend spezifiziertes Modell und näherungsweise **Stationarität** voraus. Klimatrends werden nicht berücksichtigt.
- Die Daten sind Reanalyse-/Modellwerte von Open-Meteo, keine gemessenen Stationsdaten.
- Ein fehlendes Jahr (z. B. unvollständige Daten) verringert `n`; die Anpassung läuft dann auf weniger Maxima.
- Das Skript zeigt bei fehlgeschlagenen Anpassungen eine Fehlerzeile und fährt mit dem nächsten Standort fort.
