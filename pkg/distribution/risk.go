package distribution

import (
	"fmt"
	"math"
	"sort"
)

// Statuswerte für das Expected Shortfall in TailRiskPoint.ESStatus.
const (
	// ESStatusOK: Expected Shortfall ist endlich und wurde berechnet.
	ESStatusOK = "ok"
	// ESStatusInfinite: Das erste Moment der rechten Tail existiert nicht; der Erwartungswert
	// der schwersten (1−α)-Masse divergiert gegen +∞ (z. B. Cauchy, Pareto mit Shape ≤ 1).
	ESStatusInfinite = "infinite"
	// ESStatusUnavailable: Der Wert konnte nicht berechnet werden (ungültige Parameter,
	// nicht endlicher Quantil oder nicht-konvergente Quadratur).
	ESStatusUnavailable = "unavailable"
)

// RiskConfig steuert die Berechnung anwendungsorientierter Kennzahlen für ein
// gefittetes Modell. Alle Wahrscheinlichkeiten liegen in (0, 1); die Werte werden
// vor der Berechnung sortiert und dedupliziert.
type RiskConfig struct {
	// QuantileLevels sind die Quantilniveaus p für QuantilePoint (z. B. 0.5, 0.95, 0.99).
	QuantileLevels []float64
	// ConfidenceLevels sind die Konfidenzniveaus α für VaR und Expected Shortfall
	// der oberen Tail (z. B. 0.95, 0.99).
	ConfidenceLevels []float64
	// Thresholds sind die Schwellenwerte für Überschreitungswahrscheinlichkeiten P(X > t).
	Thresholds []float64
}

// DefaultRiskConfig liefert die standardmäßigen Niveaus und keine Schwellenwerte.
func DefaultRiskConfig() RiskConfig {
	return RiskConfig{
		QuantileLevels:   []float64{0.01, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999},
		ConfidenceLevels: []float64{0.95, 0.99},
	}
}

// QuantilePoint ist ein einzelnes Quantil der angepassten Verteilung.
// Value ist nil, wenn Quantile(p) keinen endlichen Wert liefert.
// Empirical ist das empirische p-Quantil der zugrunde liegenden Stichprobe
// (Typ-7-Interpolation); nil, wenn die Kennzahlen ohne Daten berechnet wurden.
type QuantilePoint struct {
	P         float64  `json:"p"`
	Value     *float64 `json:"value"`
	Empirical *float64 `json:"empirical"`
}

// TailRiskPoint enthält VaR und Expected Shortfall für ein Konfidenzniveau α der
// oberen Tail: VaR_α = Q(α), ES_α = (1/(1−α)) · ∫_α^1 Q(u) du (Acerbi–Tasche).
// ExpectedShortfall ist nil, wenn ESStatus nicht "ok" ist.
// EmpiricalExceedance ist der Anteil der Beobachtungen strikt über VaR_α
// (In-sample-Backtest; das Soll ist 1−α); nil ohne Daten oder wenn VaR nil ist.
type TailRiskPoint struct {
	Confidence          float64  `json:"confidence"`
	VaR                 *float64 `json:"var"`
	ExpectedShortfall   *float64 `json:"expected_shortfall"`
	ESStatus            string   `json:"es_status"`
	EmpiricalExceedance *float64 `json:"empirical_exceedance"`
}

// ExceedancePoint ist die Wahrscheinlichkeit P(X > Threshold) unter dem Modell.
// Probability ist nil, wenn die CDF an der Schwelle kein endliches Ergebnis liefert.
// Empirical ist der empirische Anteil der Beobachtungen über der Schwelle
// (P̂(X > t)); nil, wenn die Kennzahlen ohne Daten berechnet wurden.
type ExceedancePoint struct {
	Threshold   float64  `json:"threshold"`
	Probability *float64 `json:"probability"`
	Empirical   *float64 `json:"empirical"`
}

// RiskResult bündelt die anwendungsorientierten Kennzahlen eines Modells.
type RiskResult struct {
	Quantiles   []QuantilePoint   `json:"quantiles,omitempty"`
	TailRisk    []TailRiskPoint   `json:"var_es,omitempty"`
	Exceedances []ExceedancePoint `json:"exceedances,omitempty"`
}

// ComputeRisk berechnet Quantile, VaR/Expected Shortfall und Überschreitungs-
// wahrscheinlichkeiten für dist gemäß cfg. Ungültige Niveaus (außerhalb (0,1),
// NaN) oder Schwellen (NaN/Inf) liefern einen Fehler; die Reihenfolge der Eingabe
// wird nicht übernommen (Aufstieg, dedupliziert).
func ComputeRisk(dist ContinuousDistribution, cfg RiskConfig) (RiskResult, error) {
	if dist == nil {
		return RiskResult{}, fmt.Errorf("nil-Verteilung")
	}
	qLevels, err := normalizeProbabilityLevels(cfg.QuantileLevels)
	if err != nil {
		return RiskResult{}, fmt.Errorf("QuantileLevels: %w", err)
	}
	cLevels, err := normalizeProbabilityLevels(cfg.ConfidenceLevels)
	if err != nil {
		return RiskResult{}, fmt.Errorf("ConfidenceLevels: %w", err)
	}
	thresholds, err := normalizeThresholds(cfg.Thresholds)
	if err != nil {
		return RiskResult{}, fmt.Errorf("Thresholds: %w", err)
	}

	res := RiskResult{
		Quantiles:   make([]QuantilePoint, 0, len(qLevels)),
		TailRisk:    make([]TailRiskPoint, 0, len(cLevels)),
		Exceedances: make([]ExceedancePoint, 0, len(thresholds)),
	}

	for _, p := range qLevels {
		res.Quantiles = append(res.Quantiles, QuantilePoint{P: p, Value: finitePtr(dist.Quantile(p))})
	}
	for _, alpha := range cLevels {
		res.TailRisk = append(res.TailRisk, tailRiskPoint(dist, alpha))
	}
	for _, t := range thresholds {
		res.Exceedances = append(res.Exceedances, exceedancePoint(dist, t))
	}
	return res, nil
}

// ComputeRiskWithEmpirical berechnet wie ComputeRisk die Modellkennzahlen und
// ergänzt die empirischen Gegenstücke aus data: das Typ-7-Stichprobenquantil zu
// jedem Quantilniveau, den beobachteten Überschreitungsanteil P̂(X > t) zu jeder
// Schwelle und den Anteil der Beobachtungen über VaR_α (In-sample-Backtest des
// VaR; das Soll ist 1−α). data sind die Beobachtungen, auf denen dist geschätzt
// wurde; NaN und Inf werden wie beim Fit verworfen.
func ComputeRiskWithEmpirical(dist ContinuousDistribution, data []float64, cfg RiskConfig) (RiskResult, error) {
	res, err := ComputeRisk(dist, cfg)
	if err != nil {
		return RiskResult{}, err
	}
	cleaned := CleanDataWithZero(data)
	if len(cleaned) == 0 {
		return RiskResult{}, ErrEmptyData
	}
	sorted := SortedCopy(cleaned)

	for i := range res.Quantiles {
		res.Quantiles[i].Empirical = finitePtr(quantileSortedF(sorted, res.Quantiles[i].P))
	}
	for i := range res.TailRisk {
		if res.TailRisk[i].VaR != nil {
			res.TailRisk[i].EmpiricalExceedance = finitePtr(empiricalExceedance(sorted, *res.TailRisk[i].VaR))
		}
	}
	for i := range res.Exceedances {
		res.Exceedances[i].Empirical = finitePtr(empiricalExceedance(sorted, res.Exceedances[i].Threshold))
	}
	return res, nil
}

// empiricalExceedance liefert den Anteil der sortierten Werte strikt über x
// (entsprechend P(X > x)); sorted muss aufsteigend sortiert sein.
func empiricalExceedance(sorted []float64, x float64) float64 {
	idx := sort.Search(len(sorted), func(i int) bool { return sorted[i] > x })
	return float64(len(sorted)-idx) / float64(len(sorted))
}

// tailRiskPoint berechnet VaR und Expected Shortfall für ein Konfidenzniveau α.
func tailRiskPoint(dist ContinuousDistribution, alpha float64) TailRiskPoint {
	point := TailRiskPoint{Confidence: alpha, ESStatus: ESStatusOK}
	point.VaR = finitePtr(dist.Quantile(alpha))

	es, status := expectedShortfall(dist, alpha)
	point.ESStatus = status
	if status == ESStatusOK {
		point.ExpectedShortfall = finitePtr(es)
		if point.ExpectedShortfall == nil {
			point.ESStatus = ESStatusUnavailable
		}
	}
	return point
}

// exceedancePoint berechnet P(X > t) und klemmt das Ergebnis auf [0, 1].
// Die Survival-Funktion vermeidet im Tail die Auslöschung von 1 − F(t).
func exceedancePoint(dist ContinuousDistribution, threshold float64) ExceedancePoint {
	p := survival(dist, threshold)
	if !IsFinite(p) {
		return ExceedancePoint{Threshold: threshold, Probability: nil}
	}
	if p < 0 {
		p = 0
	}
	if p > 1 {
		p = 1
	}
	return ExceedancePoint{Threshold: threshold, Probability: &p}
}

// expectedShortfall berechnet ES_α = (1/(1−α)) · ∫_α^1 Q(u) du. Der Status ist
// "infinite", wenn das erste Moment der rechten Tail nicht existiert, „unavailable",
// wenn die numerische Integration scheitert, sonst "ok". ZeroInflated-Verteilungen
// werden auf das Integral der Basisverteilung zurückgeführt.
func expectedShortfall(dist ContinuousDistribution, alpha float64) (float64, string) {
	if z, ok := dist.(ZeroInflated); ok {
		return ziExpectedShortfall(z, alpha)
	}
	return continuousExpectedShortfall(dist, alpha)
}

// continuousExpectedShortfall ist der Numerikpfad für Verteilungen ohne
// Atomarität: Endlichkeitsprüfung, dann Quadratur des Quantil-Integrals.
func continuousExpectedShortfall(dist ContinuousDistribution, alpha float64) (float64, string) {
	finite, valid := esFinite(dist)
	switch {
	case !valid:
		return math.NaN(), ESStatusUnavailable
	case !finite:
		return math.NaN(), ESStatusInfinite
	}

	integral, ok := quantileTailIntegral(dist, alpha)
	if !ok {
		return math.NaN(), ESStatusUnavailable
	}
	es := integral / (1 - alpha)
	if !IsFinite(es) {
		return math.NaN(), ESStatusUnavailable
	}
	return es, ESStatusOK
}

// ziExpectedShortfall berechnet das ES einer ZeroInflated-Verteilung aus dem
// Integral der Basisverteilung: mit v = (u − PZero)/(1 − PZero) gilt
// ∫_α^1 Q_ZI(u)du = (1−PZero)·∫_{v0}^1 Q_Base(v)dv, wobei v0 = (α−PZero)/(1−PZero)
// für α > PZero und v0 = 0 sonst ist. Damit bleibt der Integrand frei von dem
// Knick bei u = PZero, der die Konvergenz der Quadratur sonst deutlich verlangsamt.
func ziExpectedShortfall(z ZeroInflated, alpha float64) (float64, string) {
	if !z.valid() {
		return math.NaN(), ESStatusUnavailable
	}
	finite, valid := esFinite(z.Base)
	switch {
	case !valid:
		return math.NaN(), ESStatusUnavailable
	case !finite:
		return math.NaN(), ESStatusInfinite
	}

	v0 := 0.0
	if alpha > z.PZero {
		v0 = (alpha - z.PZero) / (1 - z.PZero)
	}
	integral, ok := quantileTailIntegral(z.Base, v0)
	if !ok {
		return math.NaN(), ESStatusUnavailable
	}
	es := (1 - z.PZero) * integral / (1 - alpha)
	if !IsFinite(es) {
		return math.NaN(), ESStatusUnavailable
	}
	return es, ESStatusOK
}

// esFinite entscheidet anhand des konkreten Verteilungstyps, ob das Expected Shortfall
// endlich sein kann. Die Bedingungen entsprechen der Existenz des ersten Moments der
// rechten Tail (rawMoment(1) endlich), nicht der aus TheoreticalMoments, die bis
// zum vierten Moment verlangt. Unbekannte Implementierungen werden numerisch versucht.
func esFinite(dist ContinuousDistribution) (finite, valid bool) {
	switch d := dist.(type) {
	case ZeroInflated:
		if !d.valid() {
			return false, false
		}
		return esFinite(d.Base)
	case Cauchy:
		return false, d.Valid()
	case StudentT:
		return d.Valid() && d.Nu > 1, d.Valid()
	case Pareto:
		return d.Valid() && d.Shape > 1, d.Valid()
	case LogLogistic:
		return d.Valid() && d.Shape > 1, d.Valid()
	case BurrXII:
		return d.Valid() && d.ShapeK*d.ShapeC > 1, d.Valid()
	case GeneralizedGamma:
		return d.valid() && d.Shape+1/d.Power > 0, d.valid()
	case GEV:
		return d.valid() && d.Xi < 1, d.valid()
	case Normal:
		return finiteIfValid(normalParamsValid(d))
	case Weibull:
		return finiteIfValid(weibullParamsValid(d))
	case Gamma:
		return finiteIfValid(gammaParamsValid(d))
	case LogNormal:
		return finiteIfValid(logNormalParamsValid(d))
	case Gumbel:
		return finiteIfValid(gumbelParamsValid(d))
	case Exponential:
		return finiteIfValid(exponentialParamsValid(d))
	case Rayleigh:
		return finiteIfValid(rayleighParamsValid(d))
	case ChiSquare, InverseGaussian, SkewNormal, Beta, Laplace, Logistic:
		// Alle Momente endlich; nur die Parameter-Gültigkeit prüfen.
		return true, paramsValid(dist)
	default:
		// Unbekannter Typ: numerisch versuchen; die Quadratur-Konvergenz ist der Guard.
		return true, true
	}
}

// paramsValid nutzt die Valid-Methode, falls die Verteilung eine bereitstellt.
func paramsValid(dist ContinuousDistribution) bool {
	switch d := dist.(type) {
	case ChiSquare:
		return d.Valid()
	case InverseGaussian:
		return d.Valid()
	case SkewNormal:
		return d.Valid()
	case Beta:
		return d.Valid()
	case Laplace:
		return d.Valid()
	case Logistic:
		return d.Valid()
	}
	return true
}

// finiteIfValid bildet eine reine Parameterprüfung auf das (finite, valid)-Paar ab:
// bei gültigen Parametern ist das Expected Shortfall endlich, sonst nicht berechenbar.
func finiteIfValid(valid bool) (finite, ok bool) {
	return valid, valid
}

func normalParamsValid(n Normal) bool {
	return IsFinite(n.Mu) && IsFinite(n.Sigma) && n.Sigma > 0
}

func weibullParamsValid(w Weibull) bool {
	return IsFinite(w.Shape) && IsFinite(w.Scale) && w.Shape > 0 && w.Scale > 0
}

func gammaParamsValid(g Gamma) bool {
	return IsFinite(g.Alpha) && IsFinite(g.Beta) && g.Alpha > 0 && g.Beta > 0
}

func logNormalParamsValid(l LogNormal) bool {
	return IsFinite(l.Mu) && IsFinite(l.Sigma) && l.Sigma > 0
}

func gumbelParamsValid(g Gumbel) bool {
	return IsFinite(g.Mu) && IsFinite(g.Beta) && g.Beta > 0
}

func exponentialParamsValid(e Exponential) bool {
	return IsFinite(e.Lambda) && e.Lambda > 0
}

func rayleighParamsValid(r Rayleigh) bool {
	return IsFinite(r.Scale) && r.Scale > 0
}

// quantileTailIntegral berechnet ∫_alpha^1 Q(u) du.
//
// Zuerst wird die Integration auf r = 1 − u ∈ [0, 1−α] umgestellt. Schwere Tails
// erzeugen dort eine algebraische Singularität Q(1−r) ~ C·r^(−β) mit β < 1
// (β = 1/Shape für Pareto, β = ξ für die GEV, β = 1/ν für die Student-t-Verteilung;
// β < 1 ist genau die Bedingung für ein endliches Expected Shortfall). Die
// Substitution r = w^m mit m = 1/(1−β) entfernt die Singularität: der Integrand
// m·w^(m−1)·Q(1−w^m) bleibt bei w → 0 endlich.
//
// Bei exakt bekanntem β wird das Teilintervall r < tailCutoff analytisch über
// ∫_0^c (C·r^(−β) + D) dr = m·C·c^(1/m) + D·c integriert: u = 1 − r verliert in
// float64 unterhalb von ~1e-10 jede Genauigkeit, und dort liegt der Großteil der
// Singularität. Der Term D modelling ein additives Level der Quantilfunktion
// (z. B. Mu einer verschobenen Student-t), das nicht mit r^(−β) divergiert.
func quantileTailIntegral(dist ContinuousDistribution, alpha float64) (float64, bool) {
	m, cTail, dTail := tailParameters(dist)
	rTail := 1 - alpha
	if _, exact := dist.(TailIndexer); !exact || m == 1 {
		return integrateQuantileTail(dist, m, cTail, 0, rTail)
	}
	cut := math.Min(rTail, tailCutoff)
	analytic := m*cTail*math.Pow(cut, 1/m) + dTail*cut
	if cut >= rTail {
		return analytic, true
	}
	rest, ok := integrateQuantileTail(dist, m, cTail, cut, rTail)
	return analytic + rest, ok
}

// tailCutoff ist die Grenze, unterhalb derer das Quantil-Integral analytisch genähert wird.
const tailCutoff = 1e-8

// integrateQuantileTail berechnet ∫_{rLo}^{rHi} Q(1−r) dr in der Substitution r = w^m.
func integrateQuantileTail(dist ContinuousDistribution, m, cTail, rLo, rHi float64) (float64, bool) {
	integrand := func(w float64) float64 {
		r := math.Pow(w, m)
		u := 1 - r
		if u >= 1 {
			// w^m ist unter die Auflösung von 1−u unterlaufen. Dort gilt
			// Q(1−r) ≈ C·r^(−β) und der Integrand strebt gegen m·C.
			return m * cTail
		}
		if u < 0 {
			return math.NaN()
		}
		q := dist.Quantile(u)
		if !IsFinite(q) {
			return math.NaN()
		}
		return m * math.Pow(w, m-1) * q
	}
	return deIntegrate(integrand, math.Pow(rLo, 1/m), math.Pow(rHi, 1/m))
}

// tailParameters liefert die Substitutionspotenz m = 1/(1−β), die Tail-Konstante C
// und das additive Level D des Modells Q(1−r) ≈ C·r^(−β) + D für den unterlaufenden
// Randbereich. β ist exakt, falls die Verteilung TailIndexer implementiert; sonst
// wird es aus Q(1−10⁻³) und Q(1−10⁻⁶) geschätzt. C und D werden aus denselben zwei
// Stützstellen exakt gelöst: die Differenz q2 − q1 eliminiert D und isoliert den
// divergenten Anteil, sodass C auch bei verschobenen Verteilungen unverzerrt bleibt.
// Ohne erkennbaren Tail (β ≈ 0, z. B. endlicher Träger oder Normalverteilung)
// ist m = 1 und C = Q(1−10⁻⁶). β ist auf 1 − 10⁻³ begrenzt: darüber ist m > 10³,
// und die Substitution löst den Integranden nicht mehr auf.
func tailParameters(dist ContinuousDistribution) (m, cTail, dTail float64) {
	const (
		u1      = 1 - 1e-3
		u2      = 1 - 1e-6
		betaMax = 1 - 1e-3
	)
	q1 := dist.Quantile(u1)
	q2 := dist.Quantile(u2)
	var beta float64
	if ti, ok := dist.(TailIndexer); ok {
		if !IsFinite(q2) {
			return 1, math.Max(q2, 0), 0
		}
		beta = ti.TailIndex()
	} else {
		if !(q1 > 0) || !IsFinite(q2) || !(q2 > q1) {
			return 1, math.Max(q2, 0), 0
		}
		beta = math.Log(q2/q1) / math.Log((1-u1)/(1-u2))
	}
	if beta <= 0 {
		return 1, q2, 0
	}
	if beta > betaMax {
		beta = betaMax
	}
	m = 1 / (1 - beta)
	if !IsFinite(q1) || q2 == q1 {
		// Nur eine Stützstelle nutzbar: altes Verhalten, D = 0.
		return m, q2 * math.Pow(1-u2, beta), 0
	}
	// Exakte Lösung von q_i = C·r_i^(−β) + D an r1 = 10⁻³, r2 = 10⁻⁶.
	r1, r2 := 1-u1, 1-u2
	cTail = (q2 - q1) / (math.Pow(r2, -beta) - math.Pow(r1, -beta))
	dTail = q1 - cTail*math.Pow(r1, -beta)
	return m, cTail, dTail
}

// deIntegrate wertet ∫_a^b f(x) dx mit Tanh-Sinh-Quadratur aus und verfeinert
// die Schrittweite h, bis das Ergebnis konvergiert oder die Iterationsgrenze
// erreicht ist. NaN/Inf im Integranden oder nicht-konvergente Summen liefern ok = false.
func deIntegrate(f func(float64) float64, a, b float64) (float64, bool) {
	const (
		initialStep    = 0.4
		stepFactor     = 0.5
		maxRefinements = 14
		// 1e-9 relativ: der Term m·w^(m−1) im Integranden ist nur eine
		// Potenz, wird aber mit derselben Quadratur wie Q approximiert; ihre
		// Restungenauigkeit geht nach Division durch (1−α) und Multiplikation
		// mit |shift| in ES ein. Affine Äquivarianz verlangt daher eine deutlich
		// engere Toleranz als die Genauigkeit von Q(1−r) allein. Bei 1e-11
		// konvergiert die Tanh-Sinh-Quadratur für verlangsamt abfallende Tails
		// (z. B. LogNormal) nicht mehr zuverlässig innerhalb des Iterationslimits.
		relTol = 1e-9
	)
	half := (b - a) / 2

	step := initialStep
	var prev float64
	for i := 0; i < maxRefinements; i++ {
		sum, ok := deSum(f, a, b, step)
		if !ok {
			return 0, false
		}
		cur := half * sum
		if i > 0 && math.Abs(cur-prev) <= relTol*math.Max(1, math.Abs(cur)) {
			return cur, true
		}
		prev = cur
		step *= stepFactor
	}
	return prev, false
}

// deSum ist eine einzelne Tanh-Sinh-Summe über [a, b]. Stützstellen mit
// verschwindendem Gewicht werden übersprungen, bevor f aufgerufen wird; auf die
// Intervallgrenzen gerundete Positionen werden ebenfalls übersprungen, weil ihr
// Gewicht vernachlässigbar ist.
func deSum(f func(float64) float64, a, b, step float64) (float64, bool) {
	const piHalf = math.Pi / 2
	mid := (a + b) / 2
	half := (b - a) / 2
	kMax := int(math.Ceil(4 / step))
	sum := 0.0
	for k := -kMax; k <= kMax; k++ {
		kh := float64(k) * step
		arg := piHalf * math.Sinh(kh)
		// Gewicht: step · d/dk[tanh(arg)] = step · (π/2)·cosh(kh) / cosh²(arg)
		ch := math.Cosh(arg)
		w := step * piHalf * math.Cosh(kh) / (ch * ch)
		if w == 0 {
			continue
		}
		t := math.Tanh(arg)
		x := mid + half*t
		if x <= a || x >= b {
			continue
		}
		v := f(x)
		if !IsFinite(v) {
			return 0, false
		}
		sum += w * v
	}
	if !IsFinite(sum) {
		return 0, false
	}
	return sum, true
}

// normalizeProbabilityLevels sortiert und dedupliziert Niveaus und verlangt (0, 1).
func normalizeProbabilityLevels(levels []float64) ([]float64, error) {
	out := make([]float64, 0, len(levels))
	for _, p := range levels {
		if math.IsNaN(p) || p <= 0 || p >= 1 {
			return nil, fmt.Errorf("ungültiges Niveau %v (erlaubt: Werte in (0, 1))", p)
		}
		out = append(out, p)
	}
	sort.Float64s(out)
	return dedupeSorted(out), nil
}

// normalizeThresholds sortiert und dedupliziert Schwellenwerte; nur endliche Werte sind erlaubt.
func normalizeThresholds(thresholds []float64) ([]float64, error) {
	out := make([]float64, 0, len(thresholds))
	for _, t := range thresholds {
		if !IsFinite(t) {
			return nil, fmt.Errorf("ungültige Schwelle %v (erlaubt: endliche Werte)", t)
		}
		out = append(out, t)
	}
	sort.Float64s(out)
	return dedupeSorted(out), nil
}

// dedupeSorted entfernt benachbarte Duplikate aus einem aufsteigend sortierten Slice.
func dedupeSorted(sorted []float64) []float64 {
	if len(sorted) == 0 {
		return sorted
	}
	out := sorted[:1]
	for _, v := range sorted[1:] {
		if v != out[len(out)-1] {
			out = append(out, v)
		}
	}
	return out
}

// finitePtr liefert einen Zeiger auf v, wenn v endlich ist, sonst nil.
func finitePtr(v float64) *float64 {
	if !IsFinite(v) {
		return nil
	}
	return &v
}
