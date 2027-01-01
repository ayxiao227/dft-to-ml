# Chemical classification and kernel ridge regression

[All results](../README.md) · [Summary CSV](summary.csv) · [Run instructions](../../docs/comparisons.md#selectedml-predictor-comparison) · [Protocol](../../docs/specs/M03b.md)

![Global and class-specific mean absolute error](overview.svg)

Class-specific kernel ridge models improved on the global model in all nine paired comparisons. The relative gain decreased as training data increased. The same classification gave mixed results for random forests.

The [original project summary](https://github.com/ayxiao227/dft-to-ml/blob/efc549639bc6583110d3500037ca5514a84d7f47/README.md) reports rounded means across three overlapping training starts per budget. All share 863 validation molecules from 336 groups. The [archived experiment log](../../docs/archive/project_status.md) records paired differences. These starts measure training-set sensitivity on one split. They cannot establish generalization to other splits.

The partition changes both the target mean and which training molecules influence a prediction. This experiment cannot separate those effects.
