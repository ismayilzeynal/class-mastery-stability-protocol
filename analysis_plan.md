# Analysis Plan - Class-Level Mastery Report Stability (Paper 10)

STATUS: FROZEN 2026-07-09 (novelty gate PASS-WITH-CAUTIONS, see research/novelty_gate.md). Changes after this point go ONLY to Addenda.

## 1. Data and sample
- Eedi NeurIPS 2020, tasks 1&2 primary (15,867,850 answers, 100% with GroupId); tasks 3&4 internal replication (1,382,727 answers, disjoint students per challenge design - verify and report).
- Class = GroupId. Topic = level-3 subject (primary); level-2 sensitivity.
- PRIMARY SAMPLE: "solid" classes with >= 10 unique students AND >= 500 answers: N = 5,162 (t12), N = 232 (t34). Sensitivity 1: >= 5 students. Sensitivity 2 (GroupId-as-classroom plausibility): restrict to 10-40 students (implausibly large groups may be year cohorts, not classes); headline conclusions must survive this restriction.
- Status-quo evidence constants (measured 2026-07-09, before freeze): median answers per (class, topic) cell among solid classes = 26 (p25 = 11, p75 = 65); median solid class size = 21 students.
- Selection documentation: report distribution of dropped classes/answers at each filter.

## 2. Report elements under study (the measurement objects)
E1. Class mean accuracy (overall mastery tile).
E2. Per-topic class mastery (accuracy per level-3 subject tile).
E3. Weakest-topic identification (bottom-1 and bottom-3 topics within class).
E4. Within-class topic ranking (full ordering).

## 3. Reliability machinery
- PRIMARY split: random ITEM split-half within (class, topic): questions split into two disjoint half-sets, mastery computed per half, Pearson r across classes at fixed evidence k, Spearman-Brown corrected: rSB = 2r/(1+r). R = 50 Monte Carlo splits, mean reported.
- Evidence subsampling designs (mirroring paper 9):
  - Design A (population-constant): cells with >= 200 answers; subsample exactly k answers per cell, k in {5, 10, 20, 26, 30, 50, 100}.
  - Design B (ecological): for each k, ALL cells with >= 2k answers; same k grid.
- TEMPORAL split variant (conservative upper bound on instability): earlier vs later answers by DateAnswered within cell; labeled as including true within-year learning change, NOT pure noise. Secondary.
- STUDENT split variant (composition stability of E1): random half-students vs half-students, SB-corrected, as function of class size m in {6, 10, 16, 20, 30} (subsampled from classes with >= 2m students). Secondary surface.
- E3/E4 stability: two independent halves at evidence k -> bottom-1 flip share, bottom-3 Jaccard, Kendall tau of full ranking; classes with >= 5 topics having >= 2k answers.
- E2 aggregation rule: reliability computed WITHIN topic ACROSS classes (Pearson between half-mastery vectors over classes, SB-corrected), for topics with >= 30 eligible cells at that k; pooled estimate = Fisher-z weighted mean over topics (weights = eligible-class counts); per-topic distribution also reported.
- PERMUTATION NULL CERTIFICATION (exported from paper 9): shuffle class labels among STUDENTS within topic (students move as blocks, preserving within-student correlation and answer counts) -> null distributions for every headline metric (split-half r, flip share, Jaccard, tau); P = 200 replicates. Any metric whose null deviates from its nominal chance level is reported against the EMPIRICAL null, not the nominal one.
- Undefined-value protocol: halves with zero variance across classes -> NaN pairwise; report undefined share per (design, k).
- Minimum-evidence estimation: log-linear interpolation of threshold crossings r >= .70 and r >= .80 (paper 9 min_n_cross pattern) + SB prophecy cross-check; percentile bootstrap over classes, B = 1000, joint draws across the k grid; 95% CI.

## 4. Confirmatory hypotheses (one-sided, Holm-corrected family {H1, H2, H3}, alpha = .05)
- H1 (status-quo insufficiency): at the platform's median cell evidence (k = 26), Design A SB reliability of E2 (per-topic mastery) is BELOW .70. Test: bootstrap CI on r(26); p one-sided.
- H2 (flag instability): at k = 26, the bottom-1 weakest-topic flag flips between independent halves in MORE than 1/3 of eligible classes. Test: bootstrap CI on flip share vs 1/3.
- H3 (aggregate-vs-detail gap): evidence for E1 at r >= .80 (total answers per class, budget grid {25, 50, 100, 200, 400, 800}) is at most HALF the per-cell evidence for E2 at r >= .80. Test: bootstrap over classes of ratio E80(E2)/E80(E1) > 2.
- All three reported regardless of direction; informative refutations are publishable outcomes (paper 9 precedent).
- Replication (tasks 3&4): criteria (a) same sign of each confirmatory contrast, (b) overlapping 95% CIs for minN70/minN80 of E2, (c) headline decision-table rows within one grid step. Report per criterion.

## 5. Deliverable
Page-one practical decision table: for each report element, minimum evidence for r >= .70 / .80 (+ CI), flip-rate at common evidence levels, and dashboard design rules (when to display, gray out, or withhold a tile).

## 6. Reproducibility conventions
- Master seed 42; child seeds via numpy SeedSequence spawn keyed [42, design, k, replicate] so grid composition cannot shift other points.
- B = 1000 bootstrap, R = 50 splits, p granularity 1/1000, "Recompute, never retype" (results gate regenerates all reported numbers).
- All scripts relative-path; caches gitignored; no machine paths in deliverables.

## Addenda (post-freeze changes logged here, never edited above)
- A1 (2026-07-09, before any confirmatory run): bootstrap CIs computed on the first 10 of the 50 split replicates for computational tractability; point estimates use all 50. Decision unchanged otherwise (B = 1000, joint over grid, percentile).
- A2 (2026-07-10, review round 1, BEFORE reruns): exact permutation p-values (granularity 1/201) reported for r/flip/Jaccard at k=26; chance-corrected flag kappa added as decision-consistency statistic.
- A3 (round 1): secondary FULL-k disjoint flag convention (draw 2k per cell, two disjoint k-answer determinations) at per-determination k = 26 and 100, both arms; pre-registered half-based convention relabeled "per-determination ~k/2" and retained as primary.
- A4 (round 1): replication-arm permutation null (t34, P=200, k=26) + t12/t34 student-ID overlap check (frozen plan section 1 promise).
- A5 (round 1): balanced within-cell alternating-question split sensitivity at k=26 (R=10) to bound hash-split imbalance; SB prophecy cross-check reported from the curve.
- A6 (round 1): difficulty-residualized sensitivity (answer minus item global p-value), E2 A/B at k={26,50,100}, E1A budgets, E80 ratio, and residualized permutation null (P=100) - bounds the class-coordinated item-diet confound.
- A7 (round 1): per-topic reliability distribution at k={26,50} (plan section 3 promise); selection cascade + undefined-share table + group-size distribution (plan sections 1, 3 promises).
- A8 (round 1): between-class SD and empirical SEM (half-difference SD / sqrt(2)) per (arm, k); H3 ratio also under Design B (from stored joint bootstrap draws).
- A9 (round 1, exploratory): EB beta-binomial shrinkage (prior strength M=20 toward topic mean) flip/Jaccard vs a MATCHING shrunk permutation null; cutoff (mastery < .60) two-half agreement p0/kappa per k. Labeled exploratory in the manuscript.
- A10 (2026-07-10, review round 2): (i) manuscript-wide range rule fixed = union of pooled Design A+B 95% CIs per arm, rounded outward; (ii) "replication arm" relabeled "item-family transfer arm" in reader-facing text (100% student overlap found by the A4 check; pre-registered label retained only in the Method explanation); (iii) permutation p convention pinned: p=(b+1)/(P+1), P=200, upper tail for r/jac3, lower tail for flip, exceedance counts reported; (iv) pooling-order sensitivity (SB-then-pool vs pool-then-SB) computed - paper's order conservative by .001-.004; (v) E1 SEM/SD by budget + parity-mechanism prediction (k80_pred 43.2 vs observed [43.6, 49.6]); (vi) Kendall-tau permutation null NOT computed (omission recorded; tau read against its own low observed values; TAU_REPS=10 convention disclosed); (vii) Figure 1 split into two panels (per-cell vs per-class axes); Figure 3 replaced by the coverage chart (composition result reported in text).
