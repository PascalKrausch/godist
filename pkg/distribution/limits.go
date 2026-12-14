package distribution

// Obere Grenzen für die Anzahl der Replikate und Monte-Carlo-Simulationen.
// Sie verhindern, dass Aufrufe über die CLI oder die Bibliothek unkontrolliert
// Speicher allokieren oder praktisch endlos laufen.
const (
	// MaxBootstrapReplicates begrenzt BootstrapConfig.B in BootstrapFit.
	MaxBootstrapReplicates = 100_000
	// MaxBlockBootstrapReplicates begrenzt BlockBootstrapConfig.B in
	// BlockBootstrapCI. Pro Replicate fällt nur O(n) Speicher an, daher ist
	// die Grenze großzügiger als beim parameterischen Bootstrap.
	MaxBlockBootstrapReplicates = 1_000_000
	// MaxCVTasks begrenzt das Produkt Folds*Repeats in CrossValidate; jeder
	// Task ist ein vollständiger Fit.
	MaxCVTasks = 100_000
	// MaxMonteCarloSimulations begrenzt die Simulationszahlen in DipTest und
	// SilvermanTest (die Flags -dip-simulations und -silverman-simulations).
	MaxMonteCarloSimulations = 100_000
)
