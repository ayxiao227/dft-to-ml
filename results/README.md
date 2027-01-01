# Results

[Project](../README.md) · [Redraw figures or rerun comparisons](../docs/comparisons.md)

<a id="predictor-comparisons"></a>
<a id="qm9-active-learning-benchmark"></a>

**Compare errors within each experiment.** The predictor studies share a development validation set. The historical benchmark uses a different cohort and reserved final-test groups within each repeat. Its endpoint error cannot rank its models against the validation studies.

| Research question | Evaluation set | Comparison | What you can check here |
|---|---|---|---|
| [Does chemistry help?](selected_ml/README.md) | 863 validation molecules, three training starts | One shared model vs. one per class at 200, 600 and 1,200 labels | [Kernel ridge means and reductions](selected_ml/summary.csv), forest control and [M03b protocol](../docs/specs/M03b.md) |
| [Does choosing the next molecule help?](qm9_active_learning/README.md) | Five final-test splits | Three selection rules vs. full-pool random, 200–1,200 labels | [Paired errors](qm9_active_learning/paired_repeats.csv), [curves](qm9_active_learning/learning_curves.csv) and [endpoints](qm9_active_learning/endpoint_summary.csv) |
| [Does correcting xTB help?](predictor_comparison/README.md) | Same 863 validation molecules, one training order | Direct forests vs. raw and corrected xTB | [Six full-cohort errors at 1,200 labels](predictor_comparison/summary.csv) and [M03 protocol](../docs/specs/M03.md) |
| [Does diversity help within a shortlist?](#diversity-pilot) | 863 validation molecules, one draw | Greedy vs. uniform selection within the same shortlist | [Recorded contrasts](../docs/archive/project_status.md#19--m02-real-evidence-to-reviewer) and [M02 protocol](../docs/specs/M02.md) |

## Diversity pilot

Starting with 200 known gaps, two strategies each selected 100 of the same 2,000 high-disagreement candidates. Greedy diversity selection produced a more diverse batch, yet the five-forest average prediction had **0.0158 eV higher validation mean absolute error** at 300 labels than a uniform draw from that shortlist (D − C = +0.015779 eV). This was **one split, one draw**. The five-repeat benchmark instead compared hybrid sampling with random selection from the entire eligible pool.

[Run the pilot](../docs/comparisons.md#qm9-diversity-pilot) after the [M01 selection example](../docs/specs/M01.md).

## Historical results

The [exploratory archive](historical/README.md) preserves early plots and tables. Missing datasets and Gaussian logs limit reproduction.
