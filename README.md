# Class-Level Mastery Report Stability - Reproducibility Protocol

Code and derived aggregate results for the manuscript "How Many Students, How Many
Answers? Certifying the Stability of Class-Level Mastery Reports in a Large Adaptive
Mathematics Platform" (under review; author identity withheld for double-anonymous review).

## What this repository certifies

Split-half reliability of class-level dashboard report elements versus evidence volume,
with cluster-bootstrap CIs, a class-label permutation null (student-block shuffle within
topic), a full-k disjoint flag convention, an item-family transfer arm, and pre-registered
confirmatory tests (frozen analysis_plan.md with dated addenda).

Headline (primary arm, 5,162 classes, 15.9M answers): topic tile r >= .70 needs 23-30
answers per cell (44-56 for .80; transfer arm 30-50 / 54-87); the weakest-topic flag flips
in 84% of classes at median evidence, statistically unresolvable from arbitrary
regroupings (kappa = .008); class-mean tiles are composition-robust (r = .92 with 6
students per half) but evidence-hungry like every other tile.

## Data

The Eedi NeurIPS 2020 Education Challenge data are NOT redistributed here. Obtain
data.zip from the challenge organizers (see Wang et al., 2020, arXiv:2007.12061) and
place it at data/raw/eedi/data.zip, then adjust ZIP_PATH in scripts/common.py.
All JSON files under results/ are derived aggregates (class-level statistics only).

## Reproduce

1. python scripts/prep_cells.py
2. python scripts/split_engine.py 12 solid ; python scripts/split_engine.py 34 solid
3. python scripts/boot_minn.py 12 solid ; python scripts/boot_minn.py 34 solid
4. python scripts/flags.py 12 solid ; python scripts/flags.py 34 solid
5. python scripts/nulls.py 12 ; python scripts/nulls.py 34
6. python scripts/variants.py ; python scripts/round1_analyses.py ; python scripts/round2_analyses.py
7. python scripts/confirmatory.py 12 solid ; python scripts/results_gate.py ; python scripts/figures.py

Master seed 42; every number in the manuscript regenerates into results/RESULTS_GATE.md.
Python 3.12, numpy/pandas/scipy/matplotlib.

## License

MIT (code). Derived aggregates CC BY 4.0.
