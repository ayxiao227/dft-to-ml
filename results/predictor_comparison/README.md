# Direct prediction and xTB corrections

[All results](../README.md) · [Summary CSV](summary.csv) · [Run instructions](../../docs/comparisons.md#qm9-predictor-comparison) · [Protocol](../../docs/specs/M03.md)

![Six approaches at 1,200 training molecules](overview.svg)

Learning the residual reduced MAE from 0.965 to 0.812 eV compared with a constant offset. Even the baseline direct random forest reached 0.381 eV.

The [archived experiment log](../../docs/archive/project_status.md) reports these six full-cohort scores on one development validation split. The xTB methods include the protocol's fallback predictions when calculations fail. A single unoptimized RDKit conformer and the optimized QM9 reference can differ in geometry, so the residual combines geometry and electronic method effects.
