package distribution

import (
	"fmt"
	"math"

	"gonum.org/v1/gonum/optimize"
)

// SkewNormal repräsentiert eine schiefe Normalverteilung (Azzalini) mit Lageparameter Xi,
// Skalierungsparameter Omega (ω > 0) und Schiefeparameter Alpha (α ∈ ℝ). Die Dichte ist
// f(x) = 2/ω · φ(z) · Φ(αz) mit z = (x − ξ)/ω. Für α = 0 ergibt sich die Normalverteilung,
// für α → ±∞ eine halbseitige Normalverteilung.
type SkewNormal struct {
	Xi    float64 // Lageparameter ξ
	Omega float64 // Skalierungsparameter ω > 0
	Alpha float64 // Schiefeparameter α
}

func (s SkewNormal) Valid() bool {
	return s.Omega > 0 && IsFinite(s.Xi) && IsFinite(s.Omega) && IsFinite(s.Alpha)
}

func (s SkewNormal) Params() []float64 {
	return []float64{s.Xi, s.Omega, s.Alpha}
}

func (s SkewNormal) ParamNames() []string {
	return []string{"xi", "omega", "alpha"}
}

func (s SkewNormal) PDF(x float64) float64 {
	if !s.Valid() {
		return 0
	}
	return math.Exp(s.LogPDF(x))
}

func (s SkewNormal) LogPDF(x float64) float64 {
	if !s.Valid() {
		return math.Inf(-1)
	}
	z := (x - s.Xi) / s.Omega
	return math.Log(2) - math.Log(s.Omega) - 0.5*z*z - 0.5*math.Log(2*math.Pi) + logPhi(s.Alpha*z)
}

// CDF nutzt die Darstellung F(z) = Φ(z) − 2·T(z, α) mit Owen's T-Funktion T.
func (s SkewNormal) CDF(x float64) float64 {
	if !s.Valid() {
		return 0
	}
	return stdSkewNormalCDF((x-s.Xi)/s.Omega, s.Alpha)
}

// stdSkewNormalCDF ist die CDF der standardisierten Schiefnormalverteilung (ξ = 0, ω = 1).
func stdSkewNormalCDF(z, alpha float64) float64 {
	cdf := 0.5*math.Erfc(-z/math.Sqrt2) - 2*owenT(z, alpha)
	if cdf < 0 {
		return 0
	}
	if cdf > 1 {
		return 1
	}
	return cdf
}

// Quantile invertiert die CDF per Bisektion auf z; es gibt keine geschlossene Form.
func (s SkewNormal) Quantile(p float64) float64 {
	if !s.Valid() || !validProbability(p) {
		return math.NaN()
	}
	switch p {
	case 0:
		return math.Inf(-1)
	case 1:
		return math.Inf(1)
	}
	cdf := func(z float64) float64 { return stdSkewNormalCDF(z, s.Alpha) }
	lo, hi := -1.0, 1.0
	for cdf(lo) > p {
		lo *= 2
	}
	for cdf(hi) < p {
		hi *= 2
	}
	for i := 0; i < 200 && hi-lo > 1e-13*math.Max(1, math.Abs(lo)); i++ {
		mid := 0.5 * (lo + hi)
		if cdf(mid) < p {
			lo = mid
		} else {
			hi = mid
		}
	}
	return s.Xi + s.Omega*0.5*(lo+hi)
}

// millsRatio ist λ(t) = φ(t)/Φ(t), der Quotient aus Standarddichte und -verteilung.
// Für t → −∞ wächst λ wie −t; der Logarithmus wird daher nie als Differenz großer Terme
// mit entgegengesetzten Vorzeichen benötigt.
func millsRatio(t float64) float64 {
	logPDF := -0.5*t*t - 0.5*math.Log(2*math.Pi)
	return math.Exp(logPDF - logPhi(t))
}

// owenT berechnet Owen's T-Funktion
//
//	T(h, a) = 1/(2π) ∫₀^a exp(−h²(1+x²)/2) / (1+x²) dx.
//
// Für a > 1 nutzt die Implementierung Owens Symmetrie-Identität auf (a·h, 1/a), sodass
// das Integral stets auf [0, min(a, 12/|h|)] mit a ≤ 1 per 20-Punkt-Gauss-Legendre-Quadratur
// ausgewertet wird.
func owenT(h, a float64) float64 {
	if a == 0 || math.IsNaN(a) || math.IsNaN(h) {
		return 0
	}
	if a < 0 {
		return -owenT(h, -a)
	}
	h = math.Abs(h)
	if math.IsInf(a, 1) || a > 1e15 {
		return 0.25 * math.Erfc(h/math.Sqrt2)
	}
	if h == 0 {
		return math.Atan(a) / (2 * math.Pi)
	}
	if a > 1 {
		ah := a * h
		phiH := 0.5 * math.Erfc(-h/math.Sqrt2)
		phiNegH := 0.5 * math.Erfc(h/math.Sqrt2)
		phiAH := 0.5 * math.Erfc(-ah/math.Sqrt2)
		phiNegAH := 0.5 * math.Erfc(ah/math.Sqrt2)
		return 0.5*(phiH*phiNegAH+phiAH*phiNegH) - owenTSmallA(ah, 1.0/a)
	}
	return owenTSmallA(h, a)
}

// gl20NodesWeights enthält die positiven Knoten x_i > 0 und Gewichte w_i der
// symmetrischen 20-Punkt-Gauss-Legendre-Quadratur auf [-1, 1].
var gl20NodesWeights = [10][2]float64{
	{0.076526521133497338, 0.15275338713072581},
	{0.22778585114164507, 0.14917298647260369},
	{0.37370608871541955, 0.14209610931838187},
	{0.51086700195082713, 0.13168863844917655},
	{0.63605368072651502, 0.11819453196151831},
	{0.7463319064601508, 0.1019301198172403},
	{0.83911697182221878, 0.083276741576704935},
	{0.91223442825132595, 0.062672048334109234},
	{0.96397192727791381, 0.040601429800386092},
	{0.99312859918509488, 0.017614007139153266},
}

// owenTSmallA berechnet T(h, a) für h > 0 und 0 < a <= 1.
func owenTSmallA(h, a float64) float64 {
	upper := a
	if lim := 12 / h; lim < upper {
		upper = lim
	}
	half := 0.5 * upper
	halfH2 := 0.5 * h * h
	sum := 0.0
	for _, nw := range gl20NodesWeights {
		x1 := half * (1 + nw[0])
		x2 := half * (1 - nw[0])
		x1sq := 1 + x1*x1
		x2sq := 1 + x2*x2
		f1 := math.Exp(-halfH2*x1sq) / x1sq
		f2 := math.Exp(-halfH2*x2sq) / x2sq
		sum += nw[1] * (f1 + f2)
	}
	return (half * sum) / (2 * math.Pi)
}

// SkewNormalFitter schätzt Xi, Omega und Alpha per Maximum-Likelihood. Die Startwerte
// stammen aus den Momenten (Delta-Methode); die Optimierung läuft per L-BFGS auf
// (ξ, log ω, α) mit analytischem Gradienten der Log-Likelihood.
type SkewNormalFitter struct{}

func (f SkewNormalFitter) Name() string {
	return "SkewNormal"
}

const (
	// skewNormalAlphaBound begrenzt α in der Optimierung; darüber ist die Verteilung
	// praktisch halbseitig normal und die Likelihood profiling‐flach.
	skewNormalAlphaBound = 1e6
	skewNormalMaxIter    = 500
)

// skewNormalLogLikGrad liefert die Log-Likelihood und deren Summen-Gradienten
// bezüglich (ξ, log ω, α). ok ist false, wenn die Parameter ungültig sind oder
// die Rechnung nicht endlich bleibt.
func skewNormalLogLikGrad(data []float64, xi, omega, alpha float64) (ll, gXi, gTheta, gAlpha float64, ok bool) {
	if !(omega > 0) || !IsFinite(xi) || !IsFinite(omega) || !IsFinite(alpha) {
		return 0, 0, 0, 0, false
	}
	halfLog2Pi := 0.5 * math.Log(2*math.Pi)
	constPerObs := math.Log(2) - math.Log(omega) - halfLog2Pi

	type chunk struct {
		ll, gXi, gTheta, gAlpha float64
		ok                      bool
	}
	res := parallelReduce(len(data), func(start, end int) chunk {
		var c chunk
		for _, x := range data[start:end] {
			z := (x - xi) / omega
			t := alpha * z
			// logΦ(t) wird einmal gebraucht: für den ll-Term und für die Mills-Ratio
			// λ(t) = φ(t)/Φ(t) = exp(−t²/2 − ½ln(2π) − logΦ(t)).
			logPhiT := logPhi(t)
			lam := math.Exp(-0.5*t*t - halfLog2Pi - logPhiT)
			if math.IsNaN(lam) || math.IsInf(lam, 0) {
				return chunk{}
			}
			c.ll += constPerObs - 0.5*z*z + logPhiT
			c.gXi += (z - alpha*lam) / omega
			c.gTheta += z*z - z*alpha*lam - 1
			c.gAlpha += z * lam
		}
		c.ok = true
		return c
	}, func(parts []chunk) chunk {
		var tot chunk
		for _, p := range parts {
			if !p.ok {
				return chunk{}
			}
			tot.ll += p.ll
			tot.gXi += p.gXi
			tot.gTheta += p.gTheta
			tot.gAlpha += p.gAlpha
		}
		tot.ok = true
		return tot
	})
	if !res.ok {
		return 0, 0, 0, 0, false
	}
	return res.ll, res.gXi, res.gTheta, res.gAlpha, IsFinite(res.ll) && IsFinite(res.gXi) && IsFinite(res.gTheta) && IsFinite(res.gAlpha)
}

// skewNormalProfile cached das letzte Ergebnis von skewNormalLogLikGrad: Func und
// Grad fragen im L-BFGS am selben Punkt (ξ, log ω, α) ab, sodass der O(n)-Pass pro
// Optimierungsschritt nur einmal läuft. Einträge sind bitgenau gekennzeichnet;
// abweichende Punkte sind schlicht Cache-Misses.
type skewNormalProfile struct {
	data []float64

	cacheXi, cacheTheta, cacheAlpha             float64
	cacheLL, cacheGXi, cacheGTheta, cacheGAlpha float64
	cacheOK, cacheValid                         bool
}

func (p *skewNormalProfile) eval(xi, theta, alpha float64) (ll, gXi, gTheta, gAlpha float64, ok bool) {
	if p.cacheValid && p.cacheXi == xi && p.cacheTheta == theta && p.cacheAlpha == alpha {
		return p.cacheLL, p.cacheGXi, p.cacheGTheta, p.cacheGAlpha, p.cacheOK
	}
	ll, gXi, gTheta, gAlpha, ok = skewNormalLogLikGrad(p.data, xi, math.Exp(theta), alpha)
	p.cacheXi, p.cacheTheta, p.cacheAlpha = xi, theta, alpha
	p.cacheLL, p.cacheGXi, p.cacheGTheta, p.cacheGAlpha, p.cacheOK, p.cacheValid =
		ll, gXi, gTheta, gAlpha, ok, true
	return ll, gXi, gTheta, gAlpha, ok
}

func (f SkewNormalFitter) Fit(data []float64) (ContinuousDistribution, error) {
	cleaned := CleanDataWithZero(data)
	if len(cleaned) == 0 {
		return nil, ErrEmptyData
	}
	if len(cleaned) < 3 {
		return nil, fmt.Errorf("SkewNormal benötigt mindestens drei Beobachtungen: %w", ErrFitFailed)
	}

	lo, hi := cleaned[0], cleaned[0]
	var sum float64
	for _, x := range cleaned {
		lo = math.Min(lo, x)
		hi = math.Max(hi, x)
		sum += x
	}
	if hi == lo {
		return nil, fmt.Errorf("SkewNormal-Parameter konnten nicht geschätzt werden: %w", ErrFitFailed)
	}
	mean := sum / float64(len(cleaned))

	// Momenten-Startwerte: Var = ω²(1 − 2δ²/π), E[X] = ξ + ωδ√(2/π), δ = α/√(1+α²).
	// Die Schiefe bestimmt δ; u = (δ√(2/π))² muss unter 2/π bleiben, damit δ < 1 gilt.
	var m2, m3 float64
	for _, x := range cleaned {
		d := x - mean
		m2 += d * d
		m3 += d * d * d
	}
	n := float64(len(cleaned))
	m2 /= n
	m3 /= n
	sd := math.Sqrt(m2)
	if !(sd > 0) || !IsFinite(sd) {
		return nil, fmt.Errorf("SkewNormal-Startwerte ungültig: %w", ErrFitFailed)
	}
	g1 := m3 / (m2 * sd)

	// Daten für die Optimierung standardisieren (Mittelwert 0, Standardabweichung 1),
	// damit L-BFGS unabhängig von Lage und Skala der Rohdaten gut konditioniert bleibt.
	invSD := 1.0 / sd
	zData := make([]float64, len(cleaned))
	for i, x := range cleaned {
		zData[i] = (x - mean) * invSD
	}

	b := math.Sqrt(2 / math.Pi)
	q := math.Pow(math.Abs(g1)*2/(4-math.Pi), 2.0/3.0)
	u := q / (1 + q)
	if u > 0.636 {
		u = 0.636 // flankiert die theoretisch maximale Schiefe der Familie
	}
	deltaB := math.Copysign(math.Sqrt(u), g1) // = δ·√(2/π)
	delta2 := u / (b * b)
	alpha0 := math.Copysign(math.Sqrt(delta2/(1-delta2)), g1)
	omega0 := 1.0 / math.Sqrt(1-u)
	xi0 := -omega0 * deltaB
	if !IsFinite(xi0) || !IsFinite(omega0) || !IsFinite(alpha0) || omega0 <= 0 {
		return nil, fmt.Errorf("SkewNormal-Startwerte ungültig: %w", ErrFitFailed)
	}

	settings := &optimize.Settings{
		GradientThreshold: 1e-10,
		MajorIterations:   skewNormalMaxIter,
		FuncEvaluations:   20000,
		GradEvaluations:   20000,
	}
	polishSettings := &optimize.Settings{
		GradientThreshold: 1e-7,
		MajorIterations:   skewNormalMaxIter,
		FuncEvaluations:   20000,
		GradEvaluations:   20000,
	}
	// Die Likelihood hat neben dem globalen Maximum stationäre Punkte (u. a. nahe
	// α = 0, wo der Score für die Momentenstartwerte verschwinden kann); ein
	// einzelner Lauf kann dort konvergieren. Deshalb mehrere Startwerte in α,
	// ausgewählt wird das größte φ unter den Läufen mit verschwindendem Score.
	startFor := func(alpha float64) []float64 {
		delta := alpha / math.Sqrt(1+alpha*alpha)
		om := 1.0 / math.Sqrt(1-2*delta*delta/math.Pi)
		return []float64{-om * delta * b, math.Log(om), alpha}
	}
	starts := [][]float64{{xi0, math.Log(omega0), alpha0}, startFor(-3), startFor(3), startFor(-0.7), startFor(0.7)}

	type snCandidate struct {
		dist SkewNormal
		vec  []float64
		ll   float64
		err  error
	}

	runStarts := func(target []float64, startPoints [][]float64, checkEscape bool, optSettings *optimize.Settings) []snCandidate {
		tNorm := 1 / float64(len(target))
		return runParallel(startPoints, func(_ int, initial []float64) snCandidate {
			prof := &skewNormalProfile{data: target}
			prob := optimize.Problem{
				Func: func(v []float64) float64 {
					if math.Abs(v[2]) > skewNormalAlphaBound {
						return math.Inf(1)
					}
					ll, _, _, _, ok := prof.eval(v[0], v[1], v[2])
					if !ok {
						return math.Inf(1)
					}
					return -ll * tNorm
				},
				Grad: func(grad, v []float64) {
					_, gXi, gTheta, gAlpha, ok := prof.eval(v[0], v[1], v[2])
					if !ok {
						grad[0], grad[1], grad[2] = math.Inf(1), math.Inf(1), math.Inf(1)
						return
					}
					grad[0] = -gXi * tNorm
					grad[1] = -gTheta * tNorm
					grad[2] = -gAlpha * tNorm
				},
			}
			minimize := func(init []float64) ([]float64, error) {
				result, err := optimize.Minimize(prob, init, optSettings, &optimize.LBFGS{})
				if err != nil && !isBenignOptimizeErr(err) {
					return nil, fmt.Errorf("SkewNormal-MLE-Optimierung fehlgeschlagen: %w: %v", ErrFitFailed, err)
				}
				return result.Location.X, nil
			}
			escape := func(v []float64) ([]float64, bool) {
				base, _, _, _, ok := prof.eval(v[0], v[1], v[2])
				if !ok {
					return nil, false
				}
				var bestV []float64
				bestLL := base + 1e-9*(1+math.Abs(base))
				for _, a := range []float64{v[2] - 0.5 - 0.3*math.Abs(v[2]), v[2] + 0.5 + 0.3*math.Abs(v[2])} {
					if math.Abs(a) > skewNormalAlphaBound {
						continue
					}
					pinned := optimize.Problem{
						Func: func(w []float64) float64 {
							ll, _, _, _, ok := prof.eval(w[0], w[1], a)
							if !ok {
								return math.Inf(1)
							}
							return -ll * tNorm
						},
						Grad: func(grad, w []float64) {
							_, gXi, gTheta, _, ok := prof.eval(w[0], w[1], a)
							if !ok {
								grad[0], grad[1] = math.Inf(1), math.Inf(1)
								return
							}
							grad[0], grad[1] = -gXi*tNorm, -gTheta*tNorm
						},
					}
					res, err := optimize.Minimize(pinned, []float64{v[0], v[1]}, optSettings, &optimize.LBFGS{})
					if err != nil && !isBenignOptimizeErr(err) {
						continue
					}
					if ll, _, _, _, ok := prof.eval(res.Location.X[0], res.Location.X[1], a); ok && ll > bestLL {
						bestLL, bestV = ll, []float64{res.Location.X[0], res.Location.X[1], a}
					}
				}
				return bestV, bestV != nil
			}

			v, err := minimize(initial)
			if checkEscape {
				for round := 0; err == nil && round < 3; round++ {
					next, improved := escape(v)
					if !improved {
						break
					}
					v, err = minimize(next)
				}
			}
			if err != nil {
				return snCandidate{err: err}
			}
			dist := SkewNormal{Xi: v[0], Omega: math.Exp(v[1]), Alpha: v[2]}
			if !dist.Valid() || math.Abs(dist.Alpha) > skewNormalAlphaBound {
				return snCandidate{err: fmt.Errorf("SkewNormal-Schätzung ungültig: %w", ErrFitFailed)}
			}
			ll, gXi, gTheta, gAlpha, ok := prof.eval(v[0], v[1], v[2])
			if !ok || math.Max(math.Abs(gXi), math.Max(math.Abs(gTheta), math.Abs(gAlpha)))*tNorm > 1e-4 {
				return snCandidate{err: fmt.Errorf("SkewNormal-MLE nicht konvergiert: %w", ErrFitFailed)}
			}
			if checkEscape {
				if _, escapes := escape(v); escapes {
					return snCandidate{err: fmt.Errorf("SkewNormal-MLE nur stationärer Punkt, kein Maximum: %w", ErrFitFailed)}
				}
			}
			return snCandidate{dist: dist, vec: v, ll: ll}
		})
	}

	var cands []snCandidate
	if len(zData) > subsampleThreshold {
		sub := subsampleDeterministic(zData, subsampleThreshold)
		subCands := runStarts(sub, starts, true, settings)
		order := rankIndices(subCands,
			func(c snCandidate) bool { return c.err == nil },
			func(c snCandidate) float64 { return c.ll })
		for i := 0; i < len(order) && i < 2; i++ {
			cands = runStarts(zData, [][]float64{subCands[order[i]].vec}, false, polishSettings)
			if cands[0].err == nil {
				break
			}
		}
	}

	hasValid := false
	for _, c := range cands {
		if c.err == nil {
			hasValid = true
			break
		}
	}
	if !hasValid {
		cands = runStarts(zData, starts, true, settings)
	}

	var best SkewNormal
	bestLL := math.Inf(-1)
	var lastErr error
	for _, c := range cands {
		if c.err != nil {
			lastErr = c.err
			continue
		}
		if math.IsInf(bestLL, -1) || c.ll > bestLL+1e-12*(1+math.Abs(bestLL)) {
			best, bestLL = c.dist, c.ll
		}
	}
	if math.IsInf(bestLL, -1) {
		return nil, lastErr
	}
	res := SkewNormal{
		Xi:    mean + sd*best.Xi,
		Omega: sd * best.Omega,
		Alpha: best.Alpha,
	}
	if !res.Valid() {
		return nil, fmt.Errorf("SkewNormal-Schätzung ungültig: %w", ErrFitFailed)
	}
	return res, nil
}
