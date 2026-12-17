// Package plot bereitet Fit-Ergebnisse als Datenpunkte für Diagramme auf.
// Es enthält keine Darstellung; Rendering übernimmt das eingebettete Frontend.
package plot

import (
	"math"
	"slices"
	"sort"
	"strings"
	"sync"

	"github.com/PascalKrausch/godist/internal/stats"
	"github.com/PascalKrausch/godist/pkg/distribution"
)

// maxPoints begrenzt die Anzahl der Punkte für ECDF und Q-Q, damit große Datensätze handhabbar bleiben.
const maxPoints = 2000

// gridPoints ist die Auflösung des gleichmäßigen Rasters für PDF und CDF.
const gridPoints = 300

// maxBins begrenzt die Klassenanzahl des Histogramms.
const maxBins = 500

// Model ist ein angepasstes Modell mit Anzeigename und Gütemetriken.
type Model struct {
	Name    string
	Dist    distribution.ContinuousDistribution
	Metrics distribution.FitMetrics
	// AkaikeWeight ist die relative Modellunterstützung innerhalb der verglichenen Kandidaten.
	// nil, wenn das Modell allein bewertet wurde (z. B. -best) oder keine Gewichte vorliegen.
	AkaikeWeight *float64
}

// Param ist ein geschätzter Verteilungsparameter. Value ist null, wenn der Wert nicht endlich ist.
type Param struct {
	Name  string   `json:"name"`
	Value *float64 `json:"value"`
}

// Metrics enthält die Gütemaße eines Modells. Ungültige Werte sind null.
type Metrics struct {
	AIC          *float64 `json:"aic"`
	AICc         *float64 `json:"aicc"`
	AkaikeWeight *float64 `json:"akaike_weight"`
	BIC          *float64 `json:"bic"`
	KS           *float64 `json:"ks"`
	AD           *float64 `json:"ad"`
	CvM          *float64 `json:"cvm"`
	RMSE         *float64 `json:"rmse"`
	DurationMs   *float64 `json:"duration_ms"`
}

// Series ist eine Folge von (x, y)-Punkten.
type Series struct {
	X []float64 `json:"x"`
	Y []float64 `json:"y"`
}

// Histogram enthält gleich breite Klassen. Density ist so normiert, dass die Fläche 1 ergibt.
// GridDensity ist dieselbe Dichte, ausgewertet auf dem gemeinsamen Raster der Payload.
type Histogram struct {
	Edges       []float64 `json:"edges"`
	Counts      []int     `json:"counts"`
	Density     []float64 `json:"density"`
	GridDensity []float64 `json:"grid_density"`
}

// KDE enthält die kernelbasierte Dichteschätzung auf demselben Raster wie Grid.
// nil, wenn keine positive Bandbreite berechenbar ist (z. B. konstante Daten).
type KDE struct {
	// Density ist parallel zu Payload.Grid.
	Density []float64 `json:"density"`
	// CriticalDensity ist die KDE bei der Silverman-kritischen Bandbreite, falls getestet.
	CriticalDensity []float64 `json:"critical_density,omitempty"`
	// Bandwidth ist die verwendete Bandbreite h.
	Bandwidth *float64 `json:"bandwidth"`
	// Silverman ist die Silverman-Referenzbandbreite; Bandwidth = Faktor × Silverman.
	Silverman *float64 `json:"silverman"`
}

// ModelPlot enthält die Kurven eines Modells auf dem gemeinsamen Raster.
// Ungültige Werte (NaN, Inf) sind null, damit die Ausgabe gültiges JSON bleibt.
type ModelPlot struct {
	Name    string     `json:"name"`
	Params  []Param    `json:"params"`
	Metrics Metrics    `json:"metrics"`
	PDF     []*float64 `json:"pdf"`
	CDF     []*float64 `json:"cdf"`
	// Survival ist P(X > x) auf dem Raster; nil für Werte <= 0, die sich auf logarithmischer Skala nicht darstellen lassen.
	Survival []*float64 `json:"survival"`
	// QQ: X = theoretisches Quantil, Y = empirisches Quantil.
	QQ Series `json:"qq"`
	// ZeroMass ist die modellierte Punktmasse P(X = 0); nil für Modelle ohne Nullmasse.
	ZeroMass *float64 `json:"zero_mass"`
}

// CFShapePlot ist eine Familienkurve, Fläche oder ein Punkt im Cullen-Frey-Diagramm.
// Kind ist "line", "region" oder "point". Parent nennt die Familie, deren Kurve diese Form enthält (sonst leer).
// Curve: X = Schiefe², Y = Pearson-Kurtosis.
type CFShapePlot struct {
	Family string `json:"family"`
	Kind   string `json:"kind"`
	Parent string `json:"parent"`
	Curve  Series `json:"curve"`
}

// CFEmpirical ist der Stichprobenpunkt mit seiner Bootstrap-Wolke. Cloud: X = Schiefe², Y = Kurtosis.
type CFEmpirical struct {
	SkewSq   float64 `json:"skew_sq"`
	Kurtosis float64 `json:"kurtosis"`
	Cloud    Series  `json:"cloud"`
}

// CullenFrey enthält alle Daten des Cullen-Frey-Diagramms. Empirical ist null, wenn der Punkt nicht definiert ist.
type CullenFrey struct {
	Shapes    []CFShapePlot `json:"shapes"`
	Empirical *CFEmpirical  `json:"empirical"`
}

// Payload ist alle Daten, die das Dashboard benötigt.
// Grid ist das gemeinsame X-Gitter; Histogram.GridDensity, ECDF und die Modellkurven haben dieselbe Länge.
type Payload struct {
	SampleSize    int                               `json:"sample_size"`
	Descriptive   stats.Summary                     `json:"descriptive"`
	Grid          []float64                         `json:"grid"`
	Histogram     Histogram                         `json:"histogram"`
	KDE           KDE                               `json:"kde"`
	SilvermanTest *distribution.SilvermanTestResult `json:"silverman_test,omitempty"`
	ECDF          []float64                         `json:"ecdf"`
	// EmpiricalSurvival ist der Anteil der Werte > x auf dem Raster; nil, wenn kein Wert darüber liegt.
	EmpiricalSurvival []*float64 `json:"empirical_survival"`
	// EmpiricalZeroShare ist der Anteil der exakten Nullen in den Daten.
	EmpiricalZeroShare float64     `json:"empirical_zero_share"`
	Models             []ModelPlot `json:"models"`
	CullenFrey         *CullenFrey `json:"cullen_frey,omitempty"`
}

// MaxBins ist die größte zulässige Klassenanzahl des Histogramms.
const MaxBins = maxBins

// BuildPayload erstellt alle Diagrammdaten mit automatischer Klassenanzahl und Silverman-Bandbreite.
// Die Werte müssen bereits bereinigt sein (endlich, im Träger der Modelle).
func BuildPayload(values []float64, models []Model) Payload {
	return BuildPayloadWithBins(values, models, 0, 0, nil)
}

// BuildPayloadWithBins wie BuildPayload, mit fester Klassenanzahl und KDE-Glättungsfaktor.
// bins <= 0 wählt die Anzahl automatisch, größere Werte als MaxBins werden begrenzt.
// kdeFactor <= 0 oder nicht endlich bedeutet Silverman-Standard (Faktor 1), sonst h = kdeFactor × Silverman.
// silverman ist optional; bei nicht-nil werden Testergebnis und kritische KDE aufgenommen.
func BuildPayloadWithBins(values []float64, models []Model, bins int, kdeFactor float64, silverman *distribution.SilvermanTestResult) Payload {
	sorted := append([]float64(nil), values...)
	sort.Float64s(sorted)

	payload := Payload{
		SampleSize:  len(sorted),
		Descriptive: stats.Describe(sorted),
		Models:      make([]ModelPlot, 0, len(models)),
	}
	if len(sorted) == 0 {
		return payload
	}
	payload.EmpiricalZeroShare = zeroShare(sorted)
	if bins <= 0 {
		bins = FreedmanDiaconisBins(sorted)
	}
	payload.Histogram = NewHistogram(sorted, min(bins, maxBins))
	payload.Grid = buildGrid(sorted, payload.Histogram.Edges)
	payload.ECDF = ecdfOnGrid(sorted, payload.Grid)
	payload.EmpiricalSurvival = empiricalSurvivalOnGrid(sorted, payload.Grid)
	payload.Histogram.GridDensity = histogramOnGrid(payload.Histogram, payload.Grid)
	payload.KDE = newKDE(sorted, payload.Grid, payload.Descriptive.StdDev, kdeFactor)
	if silverman != nil {
		payload.SilvermanTest = silverman
		if silverman.CriticalBandwidth > 0 {
			payload.KDE.CriticalDensity = kdeOnGrid(sorted, payload.Grid, silverman.CriticalBandwidth)
		}
	}

	for _, m := range models {
		metrics := newMetrics(m.Metrics)
		metrics.AkaikeWeight = m.AkaikeWeight
		payload.Models = append(payload.Models, ModelPlot{
			Name:     m.Name,
			Params:   modelParams(m.Dist),
			Metrics:  metrics,
			PDF:      evalOnGrid(payload.Grid, m.Dist.PDF),
			CDF:      evalOnGrid(payload.Grid, m.Dist.CDF),
			Survival: positiveOnGrid(payload.Grid, modelSurvival(m.Dist)),
			QQ:       NewQQ(sorted, m.Dist),
			ZeroMass: zeroMass(m.Dist),
		})
	}
	if !hasZeroInflatedModel(models) {
		cf := buildCullenFrey(sorted)
		payload.CullenFrey = &cf
	}
	return payload
}

// zeroShare liefert den Anteil exakter Nullen an den (sortierten) Werten.
func zeroShare(sorted []float64) float64 {
	first := sort.SearchFloat64s(sorted, 0)
	past := sort.Search(len(sorted), func(i int) bool { return sorted[i] > 0 })
	return float64(past-first) / float64(len(sorted))
}

// zeroMass liefert P(X = 0) für Zero-Inflated-Verteilungen, sonst nil.
func zeroMass(d distribution.ContinuousDistribution) *float64 {
	zi, ok := d.(distribution.ZeroInflated)
	if !ok {
		return nil
	}
	p := zi.PZero
	return &p
}

// hasZeroInflatedModel erkennt Zero-Inflated-Kandidaten am Präfix "ZI-" (vgl. ZeroInflatedFitter.Name).
func hasZeroInflatedModel(models []Model) bool {
	for _, m := range models {
		if strings.HasPrefix(m.Name, "ZI-") {
			return true
		}
	}
	return false
}

// cullenFreySeed hält die Bootstrap-Wolke zwischen Anfragen reproduzierbar.
const cullenFreySeed = 1

// cullenFreyShapeCache enthält die Familienkurven. Sie hängen nicht von den Daten ab und sind teuer
// (Quadratur), daher werden sie einmal berechnet.
var cullenFreyShapeCache = sync.OnceValue(func() []CFShapePlot {
	shapes := distribution.CullenFreyShapes()
	out := make([]CFShapePlot, 0, len(shapes))
	for _, s := range shapes {
		curve := Series{X: make([]float64, 0, len(s.Points)), Y: make([]float64, 0, len(s.Points))}
		for _, p := range s.Points {
			curve.X = append(curve.X, p.SkewSq)
			curve.Y = append(curve.Y, p.Kurtosis)
		}
		out = append(out, CFShapePlot{Family: s.Family, Kind: cfKindName(s.Kind), Parent: s.Parent, Curve: curve})
	}
	return out
})

// cfBaseShapes liefert die Basisfamilien ohne Zero-Inflated-Formen.
func cfBaseShapes() []CFShapePlot {
	all := cullenFreyShapeCache()
	out := make([]CFShapePlot, 0, len(all))
	for _, s := range all {
		if !strings.HasPrefix(s.Family, "ZI-") {
			out = append(out, s)
		}
	}
	return out
}

func cfKindName(k distribution.CFKind) string {
	switch k {
	case distribution.CFKindLine:
		return "line"
	case distribution.CFKindRegion:
		return "region"
	default:
		return "point"
	}
}

// buildCullenFrey liefert Familienkurven und den empirischen Punkt mit Bootstrap-Wolke für die bereinigten Werte.
func buildCullenFrey(values []float64) CullenFrey {
	cf := CullenFrey{Shapes: cfBaseShapes()}
	emp, ok := stats.CullenFreyWithCloud(values, stats.DefaultMomentBootstrapReps, cullenFreySeed)
	if !ok {
		return cf
	}
	cloud := Series{X: make([]float64, 0, len(emp.Cloud)), Y: make([]float64, 0, len(emp.Cloud))}
	for _, p := range emp.Cloud {
		cloud.X = append(cloud.X, p.SkewSq)
		cloud.Y = append(cloud.Y, p.Kurtosis)
	}
	cf.Empirical = &CFEmpirical{SkewSq: emp.Point.SkewSq, Kurtosis: emp.Point.Kurtosis, Cloud: cloud}
	return cf
}

// FreedmanDiaconisBins wählt die Klassenanzahl nach der Freedman-Diaconis-Regel.
// Bei IQR null wird auf die Sturges-Regel zurückgegriffen. Das Ergebnis liegt in [1, maxBins].
func FreedmanDiaconisBins(sorted []float64) int {
	n := len(sorted)
	if n < 2 || sorted[0] == sorted[n-1] {
		return 1
	}
	iqr := quantileSorted(sorted, 0.75) - quantileSorted(sorted, 0.25)
	var bins int
	if iqr > 0 {
		width := 2 * iqr / math.Cbrt(float64(n))
		bins = int(math.Ceil((sorted[n-1] - sorted[0]) / width))
	} else {
		bins = int(math.Ceil(math.Log2(float64(n)) + 1))
	}
	return min(max(bins, 1), maxBins)
}

// NewHistogram erstellt ein Histogramm mit bins gleich breiten Klassen über den Datenbereich.
func NewHistogram(sorted []float64, bins int) Histogram {
	if bins < 1 {
		bins = 1
	}
	lo, hi := histogramRange(sorted)
	width := (hi - lo) / float64(bins)

	h := Histogram{
		Edges:   make([]float64, bins+1),
		Counts:  make([]int, bins),
		Density: make([]float64, bins),
	}
	for i := range h.Edges {
		h.Edges[i] = lo + float64(i)*width
	}
	// Die letzte Grenze exakt setzen, damit der Maximalwert nicht durch Rundung aus dem Histogramm fällt.
	h.Edges[bins] = hi
	for _, v := range sorted {
		idx := min(max(int((v-lo)/width), 0), bins-1)
		h.Counts[idx]++
	}
	n := float64(len(sorted))
	for i, c := range h.Counts {
		h.Density[i] = float64(c) / (n * width)
	}
	return h
}

// buildGrid vereint das gleichmäßige Raster mit den Klassengrenzen und den ECDF-Sprungstellen.
// So liegen alle Serien auf demselben X-Gitter, und Stufen fallen exakt auf Punkte.
func buildGrid(sorted, edges []float64) []float64 {
	lo, hi := gridRange(sorted)
	step := (hi - lo) / float64(gridPoints-1)

	grid := make([]float64, 0, gridPoints+len(edges)+maxPoints)
	for k := 0; k < gridPoints; k++ {
		grid = append(grid, lo+float64(k)*step)
	}
	grid = append(grid, edges...)
	for _, i := range sampleIndices(len(sorted)) {
		grid = append(grid, sorted[i])
	}
	sort.Float64s(grid)
	return slices.Compact(grid)
}

// ecdfOnGrid wertet die empirische Verteilungsfunktion rechtsstetig auf dem Raster aus.
// Bei mehr als maxPoints Werten approximiert das Raster die Sprünge zwischen den gewählten Stützstellen.
func ecdfOnGrid(sorted, grid []float64) []float64 {
	n := float64(len(sorted))
	out := make([]float64, len(grid))
	for i, x := range grid {
		out[i] = float64(sort.Search(len(sorted), func(k int) bool { return sorted[k] > x })) / n
	}
	return out
}

// empiricalSurvivalOnGrid wertet die empirische Überschreitungswahrscheinlichkeit P(X > x) auf dem Raster aus.
// Werte ohne Überschreitung (z. B. am Maximum) sind nil, da sie auf logarithmischer Skala nicht darstellbar sind.
func empiricalSurvivalOnGrid(sorted, grid []float64) []*float64 {
	n := len(sorted)
	out := make([]*float64, len(grid))
	for i, x := range grid {
		above := n - sort.Search(n, func(k int) bool { return sorted[k] > x })
		if above > 0 {
			v := float64(above) / float64(n)
			out[i] = &v
		}
	}
	return out
}

// modelSurvival wählt die Überschreitungsfunktion eines Modells: die eigene Survival-Funktion, falls vorhanden,
// sonst 1 − CDF. Letzteres verliert in den Tails an Genauigkeit.
func modelSurvival(dist distribution.ContinuousDistribution) func(float64) float64 {
	if s, ok := dist.(distribution.SurvivalDistribution); ok {
		return s.Survival
	}
	return func(x float64) float64 { return 1 - dist.CDF(x) }
}

// positiveOnGrid wertet f auf dem Raster aus. Nicht endliche Werte und Werte <= 0 werden zu null.
func positiveOnGrid(grid []float64, f func(float64) float64) []*float64 {
	out := make([]*float64, len(grid))
	for i, x := range grid {
		if v := f(x); v > 0 && !math.IsInf(v, 0) {
			out[i] = &v
		}
	}
	return out
}

// histogramOnGrid wertet die Klassendichte als Treppenfunktion auf dem Raster aus. Außerhalb der Klassen ist sie null.
func histogramOnGrid(h Histogram, grid []float64) []float64 {
	edges := h.Edges
	bins := len(h.Density)
	out := make([]float64, len(grid))
	for i, x := range grid {
		if x < edges[0] || x > edges[len(edges)-1] {
			continue
		}
		k := sort.Search(len(edges), func(j int) bool { return edges[j] > x }) - 1
		out[i] = h.Density[min(k, bins-1)]
	}
	return out
}

// NewQQ vergleicht die empirischen Quantile mit den Quantilen des Modells.
// Plotting-Positionen sind (i + 0.5) / n. Nicht endliche Modellquantile werden übersprungen.
func NewQQ(sorted []float64, dist distribution.ContinuousDistribution) Series {
	n := len(sorted)
	s := Series{}
	for _, i := range sampleIndices(n) {
		p := (float64(i) + 0.5) / float64(n)
		theo := dist.Quantile(p)
		if math.IsNaN(theo) || math.IsInf(theo, 0) {
			continue
		}
		s.X = append(s.X, theo)
		s.Y = append(s.Y, sorted[i])
	}
	return s
}

// sampleIndices liefert höchstens maxPoints gleichmäßig verteilte Indizes in [0, n).
func sampleIndices(n int) []int {
	if n <= maxPoints {
		idx := make([]int, n)
		for i := range idx {
			idx[i] = i
		}
		return idx
	}
	idx := make([]int, maxPoints)
	for k := range idx {
		idx[k] = k * (n - 1) / (maxPoints - 1)
	}
	return idx
}

// evalOnGrid wertet f auf dem Raster aus. Nicht endliche Werte werden zu null.
func evalOnGrid(grid []float64, f func(float64) float64) []*float64 {
	out := make([]*float64, len(grid))
	for i, x := range grid {
		out[i] = finiteOrNil(f(x))
	}
	return out
}

// finiteOrNil liefert einen Zeiger auf v, oder nil für NaN und Inf.
func finiteOrNil(v float64) *float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return nil
	}
	return &v
}

// modelParams liefert die geschätzten Parameter in der Reihenfolge von ParamNames.
func modelParams(dist distribution.ContinuousDistribution) []Param {
	names := dist.ParamNames()
	values := dist.Params()
	params := make([]Param, 0, min(len(names), len(values)))
	for i := range min(len(names), len(values)) {
		params = append(params, Param{Name: names[i], Value: finiteOrNil(values[i])})
	}
	return params
}

// newMetrics übernimmt die Gütemaße des Fits.
func newMetrics(m distribution.FitMetrics) Metrics {
	var durationMs *float64
	if m.Duration > 0 {
		ms := m.Duration.Seconds() * 1000
		durationMs = &ms
	}
	return Metrics{
		AIC:        finiteOrNil(m.AIC),
		AICc:       finiteOrNil(m.AICc),
		BIC:        finiteOrNil(m.BIC),
		KS:         finiteOrNil(m.KSStatistic),
		AD:         finiteOrNil(m.ADStatistic),
		CvM:        finiteOrNil(m.CVMStatistic),
		RMSE:       finiteOrNil(m.RMSE),
		DurationMs: durationMs,
	}
}

// newKDE schätzt die empirische Dichte mit einem Gauss-Kernel auf dem Raster.
// Die Bandbreite ist faktor × Silverman-Bandbreite; faktor <= 0 oder nicht endlich bedeutet Faktor 1.
// Ohne positive Bandbreite (z. B. konstante Daten) ist das Ergebnis leer.
func newKDE(sorted, grid []float64, stdDev, factor float64) KDE {
	silverman := distribution.SilvermanBandwidth(sorted, stdDev)
	if silverman <= 0 {
		return KDE{}
	}
	if factor <= 0 || math.IsNaN(factor) || math.IsInf(factor, 0) {
		factor = 1
	}
	bandwidth := factor * silverman
	density := kdeOnGrid(sorted, grid, bandwidth)
	if density == nil {
		return KDE{}
	}
	return KDE{
		Density:   density,
		Bandwidth: &bandwidth,
		Silverman: &silverman,
	}
}

// kdeOnGrid wertet die Gauss-Kernel-Dichteschätzung auf dem Raster aus.
// Sortierte Daten erlauben ein Fenster von ±3h um jeden Gitterpunkt; der verworfene
// Kernel-Anteil liegt unter 0,3 %. h <= 0 ergibt nil.
func kdeOnGrid(sorted, grid []float64, h float64) []float64 {
	if h <= 0 || len(sorted) == 0 {
		return nil
	}
	n := float64(len(sorted))
	out := make([]float64, len(grid))
	norm := 1 / (n * h * math.Sqrt(2*math.Pi))
	reach := 3 * h
	for i, x := range grid {
		lo := sort.Search(len(sorted), func(k int) bool { return sorted[k] >= x-reach })
		hi := sort.Search(len(sorted), func(k int) bool { return sorted[k] > x+reach })
		sum := 0.0
		for k := lo; k < hi; k++ {
			d := (x - sorted[k]) / h
			sum += math.Exp(-0.5 * d * d)
		}
		out[i] = norm * sum
	}
	return out
}

// histogramRange liefert den Datenbereich; bei konstanten Daten wird er künstlich um ±0.5 erweitert.
func histogramRange(sorted []float64) (float64, float64) {
	lo, hi := sorted[0], sorted[len(sorted)-1]
	if lo == hi {
		return lo - 0.5, hi + 0.5
	}
	return lo, hi
}

// gridRange erweitert den Datenbereich um 10 % auf beiden Seiten für die Kurvenauswertung.
func gridRange(sorted []float64) (float64, float64) {
	lo, hi := histogramRange(sorted)
	pad := 0.1 * (hi - lo)
	return lo - pad, hi + pad
}

// quantileSorted berechnet ein lineares Quantil (Typ 7) aus bereits sortierten Daten.
func quantileSorted(sorted []float64, p float64) float64 {
	pos := p * float64(len(sorted)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	frac := pos - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}
