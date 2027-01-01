# Tanks and Temples evaluation

This directory contains the [Tanks and Temples training-set evaluator](https://github.com/isl-org/TanksAndTemples)
distributed with PGSR. See the [MIT license](../../LICENSES/TanksAndTemples-Evaluation-MIT.txt)
and [source and adaptations](../../THIRD_PARTY_NOTICES.md#tanks-and-temples-evaluation-toolbox).

Use the [project environment](../../docs/installation.md) and follow the
[mesh evaluation example](../../docs/benchmarks.md#evaluating-a-filtered-mesh).
The project setup already installs the evaluator dependencies.

The evaluator samples 12.8 million points uniformly on the input triangle
mesh and uses the official per-scene distance thresholds. It writes precision,
recall and F-score to `result.csv`.
