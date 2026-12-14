package stats

import "math"

// diskretheit enthält die Diagnose der diskreten Struktur einer aufsteigend
// sortierten Stichprobe. Alle Angaben sind nur dann endlich, wenn ein
// Messgitter detektiert wurde.
type diskretheit struct {
	// resolution ist die geschätzte Gitterweite; NaN ohne detektiertes Gitter.
	resolution float64
	// levels ist die Anzahl belegter Gitterpositionen (verschiedene Werte).
	levels int
	// expectedTies ist die erwartete Tie-Zahl unter dem Besetzungsmodell der
	// beobachteten Level-Verteilung; NaN, wenn keine reliable Schätzung möglich ist.
	expectedTies float64
	// heapRatio ist der größte Quotient aus beobachteter und geglätteter
	// Level-Besetzung; NaN ohne Gitter. Werte >= HeapWarnRatio deuten auf
	// Punktmassen jenseits der reinen Rundung hin (Heaping).
	heapRatio float64
	// heapValue ist die Gitterposition mit dem höchsten heapRatio.
	heapValue float64
}

const (
	// minGapFactor: Der kleinste Abstand aufeinanderfolgender Werte muss um
	// diesen Faktor über der für stetige Daten erwarteten Größenordnung
	// range/n² liegen, sonst gilt die Stichprobe als nicht gitterförmig.
	// Für n iid-stetige Werte liegt der Min-Abstand typischerweise bei
	// ~range/n²; ein Faktor 20 macht eine Verwechslung sehr unwahrscheinlich.
	minGapFactor = 20

	// maxGridRefine: Gitterkandidaten sind minGap/m für m = 1..maxGridRefine.
	// Die Verfeinerung fängt Fälle ab, in denen die kleinste beobachtete Lücke
	// ein Vielfaches der wahren Auflösung ist (weil Zwischenlevel unbesetzt
	// blieben); der erste passende Kandidat ist das grobste konsistente Gitter.
	maxGridRefine = 10

	// minObsPerLevel: Die Occupancy-Schätzung der erwarteten Ties wird nur
	// berechnet, wenn im Mittel mindestens so viele Beobachtungen auf ein
	// Level kommen; bei K ~ n ist die Plug-in-Schätzung unbrauchbar.
	minObsPerLevel = 2

	// HeapWarnRatio ist der Schwellenwert, ab dem eine Level-Besetzung als
	// Häufung (Punktmasse) über die Rundung hinaus gilt.
	HeapWarnRatio = 2.0
)

// estimateDiscreteness analysiert die diskrete Struktur einer sortierten
// Stichprobe: Gitterweite, Anzahl belegter Level, erwartete Ties und
// die ausgeprägteste Häufung.
func estimateDiscreteness(sorted []float64) diskretheit {
	d := diskretheit{
		resolution:   math.NaN(),
		expectedTies: math.NaN(),
		heapRatio:    math.NaN(),
		heapValue:    math.NaN(),
	}
	n := len(sorted)
	if n == 0 {
		return d
	}

	// Eindeutige Werte samt Besetzungszahlen.
	uniq := make([]float64, 0, n)
	counts := make([]int, 0, n)
	for _, v := range sorted {
		if len(uniq) == 0 || v != uniq[len(uniq)-1] {
			uniq = append(uniq, v)
			counts = append(counts, 1)
		} else {
			counts[len(counts)-1]++
		}
	}
	d.levels = len(uniq)
	if len(uniq) < 2 {
		return d // konstante Daten: kein Gitter-Begriff sinnvoll
	}

	span := uniq[len(uniq)-1] - uniq[0]
	minGap := math.Inf(1)
	for i := 1; i < len(uniq); i++ {
		if gap := uniq[i] - uniq[i-1]; gap < minGap {
			minGap = gap
		}
	}
	// Stetige Erwartung für den kleinsten Abstand liegt bei ~span/n².
	if !(minGap > minGapFactor*span/(float64(n)*float64(n))) {
		return d
	}

	// Gröbsten konsistenten Gitterkandidaten suchen.
	var res float64
	found := false
	for m := 1; m <= maxGridRefine && !found; m++ {
		r := minGap / float64(m)
		if latticeFit(uniq, r) {
			res = r
			found = true
		}
	}
	if !found {
		return d
	}
	d.resolution = res

	// Erwartete Ties per Plug-in-Occupancy: Die Level-Verteilung wird als
	// unbekannte diskrete Verteilung behandelt; die Wahrscheinlichkeit, dass
	// Level j in n Ziehungen mindestens einmal belegt wird, ist
	// 1 − (1 − c_j/n)^n. Die Summe liefert die erwartete Anzahl belegter
	// Level; n minus diese Zahl sind die erwarteten Ties. Nur belastbar, wenn
	// die Level ausreichend besetzt sind (sonst dominiert das Rauschen der
	// Besetzungszahlen die Schätzung).
	if float64(len(uniq))*minObsPerLevel <= float64(n) {
		var expectedDistinct float64
		for _, c := range counts {
			p := float64(c) / float64(n)
			expectedDistinct += 1 - math.Pow(1-p, float64(n))
		}
		d.expectedTies = float64(n) - expectedDistinct
	}

	d.heapRatio, d.heapValue = heapRatio(uniq, counts)
	return d
}

// latticeFit prüft, ob alle Werte annähernd ganzzahlige Vielfache von r sind.
// Die Toleranz deckt float-Rauschen bei großen Werten ab, bleibt aber weit
// unter einer halben Gitterzelle, sodass echte Abweichungen verworfen werden.
func latticeFit(uniq []float64, r float64) bool {
	maxAbs := 0.0
	for _, u := range uniq {
		if a := math.Abs(u); a > maxAbs {
			maxAbs = a
		}
	}
	tol := 1e-6 + (maxAbs/r)*1e-13
	if tol > 0.01 {
		tol = 0.01
	}
	// Ein kleiner Bruchteil Ausreißer (z. B. einzelne Messfehler) wird toleriert:
	// bei weniger als 1000 Leveln muss die Anpassung exakt sein.
	allowed := len(uniq) / 1000
	bad := 0
	for _, u := range uniq {
		v := u / r
		if math.Abs(v-math.Round(v)) > tol {
			bad++
			if bad > allowed {
				return false
			}
		}
	}
	return true
}

// heapRatio bestimmt das Verhältnis von beobachteter zu lokal geglätteter
// Level-Besetzung. Als Glätter dient der Binomial-Kernel [1,2,3,2,1]/9 über
// die Level-Nachbarschaft; eine Punktmasse bleibt im Quotienten sichtbar,
// weil die Glättung ihre Masse auf die Nachbarlevel verteilt. Der zurückgegebene Wert ist das Maximum über alle Level;
// heapValue ist die zugehörige Position.
func heapRatio(uniq []float64, counts []int) (ratio, value float64) {
	k := len(counts)
	smooth := make([]float64, k)
	kernel := [5]float64{1, 2, 3, 2, 1}
	for j := range counts {
		var sum, wsum float64
		for o := -2; o <= 2; o++ {
			idx := j + o
			if idx < 0 || idx >= k {
				continue
			}
			sum += kernel[o+2] * float64(counts[idx])
			wsum += kernel[o+2]
		}
		smooth[j] = sum / wsum
	}
	best := 0.0
	bestIdx := -1
	for j, c := range counts {
		if smooth[j] <= 0 {
			continue
		}
		if r := float64(c) / smooth[j]; r > best {
			best = r
			bestIdx = j
		}
	}
	if bestIdx < 0 {
		return math.NaN(), math.NaN()
	}
	return best, uniq[bestIdx]
}
