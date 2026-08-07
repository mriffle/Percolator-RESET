# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Percolator RESET (REScoring via Estimating and Training) is a post-processor for MS/MS proteomics database searches. It re-scores peptide-spectrum matches (PSMs) with a machine-learning classifier to increase confident peptide discoveries while maintaining strict false discovery rate (FDR) control. The core idea: rather than reusing all decoy wins for both training and FDR estimation (as classic Percolator does), RESET randomly splits the decoys into a *training* subset and a disjoint *estimating* subset, which restores provable FDR control. See README.md and the [wiki](https://github.com/freejstone/Percolator-RESET/wiki); the method is published in J. Proteome Res. (10.1021/acs.jproteome.4c00742).

The installable package is `percolator_RESET/`. `code_for_paper/` is R+bash reproduction scripts for the manuscript — not part of the package.

## Commands

The tool is run as a module from the repo root without installing (`-m` puts the checkout on the path). Use a project-local virtualenv:

```bash
python3 -m venv .venv
.venv/bin/pip install pandas 'numpy==1.26.4' 'scikit-learn>=1.4' xgboost pytest

# run the full test suite
.venv/bin/python -m pytest ./percolator_RESET/tests/

# run one test
.venv/bin/python -m pytest percolator_RESET/tests/test_models.py::test_train_cv_rbfsvm_synthetic

# run the tool (single-decoy example)
.venv/bin/python -m percolator_RESET --initial_dir TailorScore <search_file.pin> <tide-index.peptides.txt>

# install as a package (xgboost is an optional extra)
pip install .            # or: pip install '.[xgboost]'
```

Dependencies are tightly pinned on purpose: `numpy<=1.26.4` (the code still uses `np.Inf`, removed in NumPy 2.0) and `python_requires='>=3.9, <3.13'`. xgboost is optional; the other four models need only scikit-learn.

## Testing reality

The committed fixtures in `percolator_RESET/tests/` are tiny (4–10 PSMs) and only exercise the parsing / pairing / competition helpers and the model abstraction on synthetic data — they do **not** exercise the full iterative training path (`do_svm`). Real end-to-end coverage lives in `.github/workflows/test-with-data.yml`, which downloads a ~300 MB dataset from Dropbox and runs the CLI across many configurations plus pytest. To reproduce a full run locally you must fetch that dataset (URL is in the workflow file).

## Architecture

Four modules under `percolator_RESET/`:

- `__main__.py` — hand-rolled CLI argv parsing (each option must consume its own argument) plus the end-to-end orchestration.
- `percolator_functions.py` — target-decoy competition (`PSM_level`, `peptide_level`) and the iterative training loop (`do_svm`, `_fit_round`, `train_cv`, `custom_accuracy`).
- `utility_functions.py` — PIN I/O (`read_pin`, a custom parser for the ragged trailing protein column), the FDR estimator `TDC_flex_c`, target-decoy pairing (`comet_pairing`, `reverse_sequence`), and result reporting/clustering.
- `models.py` — the classifier abstraction (see below).

**Pipeline** (`main` in `__main__.py`): read PIN file(s) → target-decoy competition (PSM-level for two-database mode, then peptide-level) → scale features (`do_scale`) → split decoys into training vs estimating subsets via `np.random.choice` with probability `p_init` (default 0.5) → iterative classifier training (`do_svm`) → FDR estimation with `TDC_flex_c` → write `.peptides.txt` (+ optional `.psms.txt`, `.all_psms.txt`, `.decoy_peptides.txt`, always a `.log.txt`).

**FDR math and the ±1 convention.** Labels are `+1` (target) / `-1` (decoy) throughout. `TDC_flex_c` (`utility_functions.py`) computes q-values; the RESET decoy split is encoded in its `c`/`lam` arguments (functions of `p_init` and `mult`, the number of decoy databases). `custom_accuracy` is the cross-validation scorer — it maximizes the *number of discoveries at the FDR threshold*, not classification accuracy (this is the Percolator trick). Both consume only a *ranking*, so any model just needs to produce a monotone score.

### The model abstraction (`models.py`)

`--model` selects the classifier: `svm` (default, linear), `xgboost`, `rbfsvm`, `extratrees`, `mlp`. Everything model-specific lives in `models.py`; the rest of the pipeline only ever calls `decision_function`. Adding a model should require changes there and nowhere else. Key pieces:

- Adapter classes give every model a `decision_function` and the ±1 label convention. xgboost additionally needs its labels remapped to `[0,1]` at fit time (`XGBMarginClassifier`); the scikit-learn models accept ±1 natively and only need `decision_function` exposed (`_ProbaMarginMixin`, `ExtraTreesMargin`, `MLPMarginClassifier`).
- `build_search` builds the per-model hyperparameter search; `describe_model` produces the per-model log summary.
- `SEARCH_ONCE` lists the models that tune hyperparameters on the first Percolator iteration and then freeze them (all the non-linear ones — their search is expensive). The linear SVM re-runs its cheap class-weight search every iteration. This freeze/refit split is implemented in `_fit_round`.

### Two invariants you must respect

1. **The SVM path is frozen for reproducibility — with one deliberate break, 2026-08-05, merged to `main` 2026-08-07.** The linear-SVM output must stay byte-identical *across changes*. After any change touching `percolator_functions.py` or `models.py`, verify: run the SVM path at a fixed seed before and after and `diff` the `.peptides.txt` / `.psms.txt` / `.all_psms.txt` outputs — they must be identical.

   **The diff test above works for `svm`, `xgboost`, `rbfsvm` and `mlp`. It does not work for `extratrees`, which is not byte-reproducible against itself.** Two runs at a fixed seed in the same image differ on 386 of 107,982 rows, by at most **4.44e-16** — two ULP on a 0–1 probability. `ExtraTreesMargin` is seeded, but it runs with `n_jobs > 1`, so the forest is identical and only the order in which per-tree probabilities are summed varies between threads. Accepted-set Jaccard is 1.0000, Spearman 1.000000 and **no q-value changes**, so it is deterministic in its decisions and not in its bytes. For that model compare q-values or the accepted set; a byte comparison will report a difference that means nothing. Measured 2026-08-07 while verifying the primal-solver change — see `ms-denovo-db` `experiments/mouse-holdout/PRIMAL_SOLVER_VERIFICATION.md` §3.

   The one intentional exception is `build_search`'s switch from `dual=True` to `dual=False` for the linear kernel (see the comment there). That is a solver change, not a model change — the primal and dual formulations share an optimum — but it is not bit-identical, so **output from this revision onward does not byte-match published results**. It bought a 254x speedup (2282 s → 9 s on the metaproteomics benchmark) and moved the answer by far less than the seed does: Spearman 0.999895 over 107,982 rows, 6401 → 6423 discoveries at 1% FDR, against a seed-to-seed spread of 6222–6935 over four seeds.

   Re-run across the full benchmark on 2026-08-05 — four seeds on the clean benchmark and four seeds on each of three entrapment draws, 16 runs — it holds up on both axes:
   - **Discoveries.** Mean over four seeds 6510 → 6531 (+21). Per-seed deltas −57 to +124, inside a seed-to-seed spread of 713 (stock) / 894 (primal). Lineage quality is flat to marginally better (LES_matched +0.000 to +0.006).
   - **FDP.** Pooled over all 12 entrapment runs the combined bound moves 1.067% → 1.057% (−0.011 pp) against a 1% claim; per-run deltas span −0.086 to +0.084 pp and accepted-entrapment counts move by at most 3.

   Verified again before merging, 2026-08-07, on 62 runs across four feature matrices. What that added over the above: the two solvers **select the same hyperparameters and reach the same model** on the tool's own iteration-0 training matrix (same `class_weight`, same CV score, coefficient cosine 0.99999980, objective relative gap 7.8e-06, induced-ranking Spearman 0.99999995), so this really is a solver change and the end-to-end difference is the iterative loop amplifying a tolerance-level disagreement. The other four models were confirmed unaffected, and 20 primal seeds put the paired change at 0.07–0.09 of one seed standard deviation. The full record is `ms-denovo-db` `experiments/mouse-holdout/PRIMAL_SOLVER_VERIFICATION.md`.

   One thing this still does **not** establish, and it should not be assumed: the **published benchmark has not been re-run**. If agreement with the published numbers matters for a given piece of work, that is the test to run, and it has not been done.

   The baseline for the diff test above is therefore this revision's output, not the paper's. Treat any *further* perturbation of the SVM path as needing the same scrutiny this one got.

2. **No model may be able to memorize its training data.** The iterative loop derives each iteration's positive training set from *the model's own ranking of the training data*. A model that can fit its training set exactly returns a near-binary self-ranking, which collapses the positive set to zero after the first iteration (silent: it shows up as a sudden drop to ~0 discoveries, most often on hard "open" searches). This is why `extratrees` floors `min_samples_leaf` and bounds `max_depth`, and `rbfsvm` caps its `gamma`. Any new non-linear model needs an equivalent guard, and its hyperparameter search space must not include memorizing configurations.

### Operating modes

- **Single decoy database (RESET)**: one search file + one tide-index peptide list.
- **Two decoy databases (RESET+)**: four search files (two target, two decoy) + two peptide lists; scores are averaged across databases (`--score`).
- **No pairing / external competition**: `--pair F` skips head-to-head target-decoy pairing; `--dynamic_competition F` assumes competition was already done externally. `--reverse T` infers pairing for Comet reversed decoys without a peptide list.

## Gotchas

- SVM training runs under `warnings.filterwarnings("error")`, so any scikit-learn warning becomes a hard `sys.exit`. This is scoped to the SVM path only in `_fit_round`; keep it that way when adding models, since other estimators are chattier.
- GPU: only xgboost can use it (`device='cuda'`), and on the small training sets here (6k–25k PSMs) GPU xgboost is typically *slower* than CPU due to launch overhead — reserve it for large searches or scaled-up data.
