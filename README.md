# When Does Multi-Task Learning Help Symbolic Music Tagging?

> **About this copy.** This is the public copy of our working repository: code, result files and this
> README. The absolute paths and the host and user names of our training server are replaced by
> placeholders (`/path/to/...`, `user@gpu-server`), so a script that names such a path needs it set to
> your own. The poster in `poster/` is the one we presented; the repository address printed on it is
> that of the working repository, which is private. The report draft, the earlier poster drafts and
> our internal notes are not included.

ECE661 Fall 2026 course project, Group 34. We predict **instrument families** and
**genre** from symbolic scores (PDMX) and compare how much of the model the two tasks
share. The submitted proposal is in [`proposal_v3/`](proposal_v3/).

| Model | What is shared |
|---|---|
| B0 | nothing learned: 68 musical statistics + gradient-boosted trees / logistic regression |
| B1 | nothing: two independent Transformers |
| B2 | one encoder and one attention pooling, two heads |
| B3 | one encoder, one attention pooling per task, two heads |
| B4 | one encoder; notes pooled per part for instruments and per bar for genre (added after the proposal, exploratory) |

Every neural model is trained from random weights ("no pretraining", v2) and from one
self-supervised checkpoint ("pretrained", v3). All neural
results are over 5 training seeds unless a table says otherwise.

## Layout

```
scripts/      all code (copied to code/ on the training server)
results/      small logs, metrics and summary tables copied back from the server
poster/       the poster as presented, its figures, an earlier draft, talk script and Q&A notes
proposal_v*/  proposal drafts; v3 is the submitted one
```

Data, checkpoints and full run folders are **not** in git (see `.gitignore`).

## Pipeline

Run from the project root on a machine with the PDMX metadata table (`PDMX.csv`) and
the extracted MIDI archive (`mid.tar.gz`), both from Zenodo record 15571083.
Requirements: Python 3.11, `torch`, `numpy`, `scikit-learn`, `symusic`, `tqdm`.

```bash
# 1. label audit of the metadata table (standard library only)
python scripts/audit_pdmx.py data/pdmx_metadata/PDMX.csv

# 2. dataset: subset, labels, work-grouped split, B0 features
python scripts/build_b0_dataset.py data/pdmx_metadata/PDMX.csv data/pdmx_mid data/processed \
    --workers 16 --drop-doubtful-piano --min-bars 8 --merge-titles

# 3. note sequences and score-level fields (tempo, time signature, key) for the neural models
python scripts/build_tokens.py data/processed data/pdmx_mid --workers 16

# 4. B0; the optional third argument drops features by name prefix (here: velocity)
python scripts/train_b0.py data/processed runs/b0
python scripts/train_b0.py data/processed runs/b0_novel vel_

# 5. one neural run (model: b1_inst | b1_genre | b2 | b3 | b4 | b4_inst | b4_genre; b4* also need scripts/build_bars.py)
CUDA_VISIBLE_DEVICES=0 python scripts/train_neural.py --model b3 --seed 0 --out runs/b3_s0

# 6. sweeps and their summary tables (seeds 0-2; seeds 3-4 were added with run_extra_seeds.sh)
bash scripts/run_sweep.sh "0:2000"          # main comparison
bash scripts/run_labeleff.sh "0:2000"       # genre labels kept: 3% / 10% / 30% (1% is in followup_runs.txt)
python scripts/summarize_sweep.py runs/sweep_main
python scripts/summarize_labeleff.py runs/sweep_labeleff runs/sweep_main

# 7. v3: masked-note pretraining on unlabelled scores, then the same sweeps from that encoder
python scripts/build_pretrain_corpus.py data/pdmx_metadata/PDMX.csv data/pdmx_mid data/processed \
    data/pretrain --workers 16
CUDA_VISIBLE_DEVICES=0 python scripts/pretrain_mlm.py --data data/pretrain --out runs/v3_pretrain --epochs 40
CUDA_VISIBLE_DEVICES=0 python scripts/train_neural.py --model b3 --seed 0 \
    --init runs/v3_pretrain/pretrain.pt --out runs/b3_s0_pretrained
bash scripts/run_v3_chain.sh                # pretraining, learning-rate pilot and both sweeps in one go

# 8. the tables below, from the result files copied into results/ (standard library only)
python scripts/make_report_tables.py

# 9. diagnostics on the server (CPU): label counts, paired tests, per-tag effects, pooling attention
python scripts/label_availability.py data/processed > runs/diagnostics/label_availability.md
python scripts/paired_tests.py data/processed runs/diagnostics/paired_tests
python scripts/per_tag_effects.py data/processed runs/diagnostics/per_tag_effects
python scripts/b4_genre_check.py results results/diagnostics/b4genre/b4_genre          # local, reads metrics.json only
python scripts/b4_genre_tags.py data/processed runs/diagnostics/b4genre/b4_genre_tags
python scripts/compare_runs.py data/processed runs/diagnostics/b4/b4_vs_b3     --a runs/v4_sweep_main/b4 --b runs/v3_sweep_main/b3
python scripts/eval_checkpoint.py runs/diagnostics/single_checkpoint     "B3, pretrained=runs/v3_sweep_main/b3" "B4, pretrained=runs/v4_sweep_main/b4"   # needs a GPU
python scripts/followup_tests.py data/processed runs/diagnostics/followup_tests
python scripts/case_analysis.py data/processed data/pdmx_metadata/PDMX.csv runs/diagnostics/cases
python scripts/attention_analysis.py data/processed runs/diagnostics/attention     --runs "pretrained (v3)=runs/v3_sweep_main" "no pretraining (v2)=runs/v2_sweep_main"

# 10. later runs: one line per run in a list file, started by a queue that waits for a free GPU
#     followup_runs.txt (1% genre labels, mirror experiment), control_runs.txt (B4 shuffled groups),
#     optional_runs.txt / remaining_runs.txt / capacity_pretrained_runs.txt (controls),
#     final_runs.txt / capacity_d180_pretrained_runs.txt (mirror seeds 3-4, mirror repetition control,
#     width-180 size control, B4 without pretraining), b4_nopre_control_runs.txt (its shuffled control)
bash scripts/run_queue.sh scripts/remaining_runs.txt "0:2000"
bash scripts/run_optional_analysis.sh && bash scripts/run_remaining_analysis.sh   # paired tests of the controls
bash scripts/run_final_analysis.sh                                                # same for the final batch
bash scripts/run_b4_nopre_control_analysis.sh                                     # same for the last control
python scripts/controls_holm.py                                                   # Holm correction per family of controls (local)
python scripts/subset_tests.py data/processed runs/diagnostics/nonclassical       # genre on non-classical scores
bash scripts/run_single_checkpoint_tests.sh                                       # paired tests on best.pt

# 11. post-hoc mechanism analyses (the launchers name the code folders of our server, code_v10/ to code_v16/)
CUDA_VISIBLE_DEVICES=0 bash scripts/run_mechanism_frozen.sh                       # input ablation, CKA and probes on saved checkpoints
bash scripts/run_queue.sh scripts/mechanism_runs.txt "0:2000"                     # gradient recording, B4 branches alone, parts / bars shuffled separately
bash scripts/run_queue.sh scripts/branch_runs.txt "0:2000"                        # B3 with only the lower K layers shared (--shared-layers)
bash scripts/run_mechanism_analysis.sh && bash scripts/run_branch_analysis.sh     # gradient summary, paired tests and contrasts (CPU), then controls_holm.py
bash scripts/run_queue.sh scripts/attribution_runs.txt "0:1000"                   # genre gradient kept out of encoder blocks, inputs removed in training, frozen encoders with new read-outs
bash scripts/run_attribution_analysis.sh                                          # their paired tests and contrasts (CPU), then controls_holm.py; its header names the input ablation of the routed models
bash scripts/run_queue.sh scripts/report_runs.txt "0:1000"                        # round for the report: new seeds, genre loss training one encoder block only, frozen B4 encoders with new read-outs
bash scripts/run_report_analysis.sh                                               # their paired tests and contrasts (CPU), then controls_holm.py
bash scripts/run_queue.sh scripts/dose_runs.txt "0:1000"                          # second round for the report: genre gradient on the encoder times 0.1 / 0.3 / 3 (--genre-grad-scale), PCGrad (--pcgrad)
bash scripts/run_dose_analysis.sh                                                 # their paired tests and the slope over the factor (trend_runs.py; CPU), then controls_holm.py
bash scripts/run_queue.sh scripts/b2route_runs.txt "0:1000"                       # third round for the report: genre gradient kept out of the encoder / of encoder and shared pooling of B2 (--genre-grad-groups enc / all), without and with pretraining
bash scripts/run_b2route_analysis.sh                                              # their paired tests (CPU), then controls_holm.py
bash scripts/run_queue.sh scripts/view_runs.txt "0:1000"                          # fourth round for the report: read-outs per task (--model b5, --inst-view, --genre-view, --shared-views), 140 runs
bash scripts/run_view_analysis.sh                                                 # their paired tests and contrasts (CPU), then controls_holm.py
bash scripts/run_queue.sh scripts/seq_runs.txt "0:1000"                           # fifth round for the report: sequential transfer (--init <best.pt of a single-task run>, --freeze-encoder), 60 runs
bash scripts/run_seq_analysis.sh                                                  # their paired tests (CPU), then controls_holm.py
python scripts/piece_analysis.py data/processed runs/diagnostics/mechanism/tests/piece_overlap --pairs ...   # per-score loss against the register overlap of the parts (pairs: see its docstring)

# 12. cross-fitted check on six new test folds (train_neural.py --fold R; code_v18/ to code_v26/ on our server)
python scripts/check_folds.py data/processed                                      # CPU: rotation 0 is the stored split, no work group in two folds, positives for every tag
bash scripts/run_queue.sh scripts/xfit_runs.txt "0:1000"                          # seventh round: B1, B3, B4, B3 with the genre gradient x 0.3, the pair with 3% of the genre labels; 77 runs
bash scripts/run_queue.sh scripts/xfit_b4s_runs.txt "0:1000"                      # supplement 7b: the two branches of B4 trained alone; 24 runs
bash scripts/run_hold2.sh                                                         # optional, next to the queues: starts the next run on a GPU before our run there ends (run_hold.sh: first version); its 12 GB threshold is too low for B1 at width 180
bash scripts/run_queue.sh scripts/xfit_more_runs.txt "0:1000"                     # supplements 7c and 7d: the 3% pair with seeds 1 and 2; B2, B1 at width 180, B4 with shuffled parts / bars, B3 with the genre gradient kept out of the encoder; 60 runs
bash scripts/run_rerun.sh scripts/xfit_more_rerun.txt oom_1207                    # second attempt of three runs of 7d that ran out of memory at start-up, each alone on an empty GPU (B1 at width 180 needs about 21 GB)
bash scripts/run_xfit_analysis.sh && bash scripts/run_xfit_b4s_analysis.sh        # paired t-tests over the folds (crossfit_tests.py, crossfit_b4s_tests.py; CPU)
bash scripts/run_xfit_more_analysis.sh                                            # the same for 7c and 7d (crossfit_more_tests.py; CPU)
bash scripts/run_queue.sh scripts/attr8_runs.txt "0:1000"                         # eighth round: controls for the attribution on the new folds, and the genre gradient x 0.3 with pretraining; 58 runs
bash scripts/run_attr8_analysis.sh                                                # its tests (crossfit_attr8_tests.py, compare_runs.py; CPU)
python scripts/crossfit_sensitivity.py results results/diagnostics/attr8/crossfit_sensitivity   # 8a: the stored tests with a correction for the overlap of the folds
python scripts/crossfit_per_tag.py results results/diagnostics/attr8/crossfit_per_tag           # 8b: the differences tag by tag
bash scripts/run_note_probe.sh                                                    # ninth round, 9a: note-level measurements on existing encoders (note_probe.py; CPU)
bash scripts/run_attr9_chain.sh                                                   # 9b, 9c: a short trial of each configuration, then the queue of attr9_runs.txt; 72 runs (never got a GPU; replaced by the chain of 9h below)
bash scripts/run_attr9_analysis.sh                                                # their tests (crossfit_attr9_tests.py) and the measurements of 9a on the new encoders
python scripts/find_curves.py results results/diagnostics/attr9/find/9d.json      # 9d: instrument training curves of existing runs (metrics.json only)
python scripts/part_families.py data/processed data/pdmx_mid runs/diagnostics/attr9/part_families.npz --workers 16   # instrument family of every stored part
bash scripts/run_find.sh                                                          # 9e, 9g: instrument probes at window, part and note level, genre directions removed (find_probe.py; CPU)
python scripts/find_predictions.py data/processed runs/diagnostics/attr9/part_families.npz runs runs/diagnostics/attr9/find/9f.json   # 9f: which test predictions get worse
python scripts/find_pull.py data/processed runs/diagnostics/attr9/part_families.npz runs runs/diagnostics/attr9/find/9f2.json         # 9f2: the pull towards the genre taken out of the logits
python scripts/find_report.py results/diagnostics/attr9/find results/diagnostics/attr9/find/find                         # 9d-9g: criteria, fold tests, tables
bash scripts/run_attr9h_chain.sh                                                  # 9h: short trials, then the 36 runs of attr9h_runs.txt, then 9b and 9c; waits for empty GPUs
LIMIT=8500 bash scripts/run_attr9h_chain_shared.sh                                # the same chain on GPUs shared with another job (the one we ran): run_queue_shared.sh, one run per GPU, each through capped_train.py with a memory limit
bash scripts/run_attr9h_analysis.sh                                               # the tests of 9h (crossfit_attr9h_tests.py; CPU)
python scripts/attr9b_posthoc.py results results/diagnostics/attr9/crossfit_attr9_posthoc   # 9b: unplanned comparisons (against B4, tag by tag); post hoc
python scripts/check_attr9i.py                                                    # 9i: CPU check of --genre-keep / --genre-drop on the real labels
OTHERS_OK="<user>" bash scripts/run_attr9i_chain.sh                               # 9i: two trials, the 24 runs of attr9i_runs.txt (shared GPUs, only next to the named user's job), then run_attr9i_analysis.sh (crossfit_attr9i_tests.py; CPU)

# 13. demo: tag a MIDI file with one saved joint model (CPU is enough)
python scripts/demo.py --run runs/v3_sweep_main/b3_s0 --midi some_score.mid
```

The two `run_*.sh` launchers contain the Python path of our server environment
(`PY=`); edit it for another machine. They read the code from `code/` and write to
`runs/sweep_main` / `runs/sweep_labeleff` unless the environment variables `CODE` and
`OUT` say otherwise. Each argument is one worker, `"<GPU indices>:<MiB threshold>"`;
a worker waits until one of its GPUs has less memory in use than the threshold before
starting a run. `run_v3_chain.sh` reads the code from `code_v3/` by default, takes its
GPUs from the `GPUS` variable in the same format, and skips steps that already finished.

## Model versions

- **v1** (commit `6b68798`): the Transformer sees one token per note (onset, pitch,
  duration, track index) and is evaluated on the first 1024 notes of a score.
- **v2** (commit `34f28be`): adds one leading score-level token (tempo, time
  signature, key signature) and averages predictions over up to 4 evenly spaced
  1024-note windows at evaluation. `--no-globals --eval-windows 1` gives the v1 setting.
- **v3**: the v2 model, but every encoder starts from one
  self-supervised checkpoint instead of random weights (`--init`). Pretraining hides
  about 20% of the notes in spans of 1–5 and predicts their five fields, on 196,340
  PDMX scores (`no_license_conflict` ∧ `all_valid`, no labels used). Validation and
  test scores are left out of that corpus, together with every score that shares a
  `best_path` or a normalised title with one of them. Fine-tuning settings are those of
  v2; the learning rate (3e-4 over 1e-4) was picked on validation with one B3 run.
  Architecture and size are unchanged, so v2 is the no-pretraining control.
- **B4** (`--model b4`, run folders `v4_*`): the v3 setting with two-step pooling, see
  the B4 subsection. The current `scripts/` train all of these.
- **Variants for the mechanism subsection** (run folders `v5_mech_*`): `b4_inst` /
  `b4_genre` are the two branches of B4 as single-task models; `--model b3
  --shared-layers K` shares only the lower K encoder layers. Run folder `v6_attr_nopre`:
  `--genre-grad-groups` keeps the gradient of the genre loss out of chosen encoder
  blocks, `--drop-input` trains and evaluates without one kind of information, `--init
  <best.pt> --freeze-encoder` trains a new read-out on the frozen encoder of a saved run.
  Run folder `v7_report_nopre` uses the same switches on seeds 5–9, on complementary
  blocks and on the encoders of B4; no new code path.

v2 exists because B0 beat every v1 Transformer on instruments. The ablation in
[`results/diagnostics/`](results/diagnostics/) shows the gap comes mostly from inputs
the v1 Transformer never saw (velocity, tempo, time signature, key), not from
truncation. We do not give velocity to the Transformer; the fair B0 comparison for
v2 is B0 without velocity (`results/b0_novel/`).

## Dataset decisions

- Subset: PDMX `no_license_conflict` ∧ `all_valid` ∧ `deduplicated`.
- Dropped: scores under 8 bars, and scores whose piano label cannot be trusted
  (MIDI program 0 is also the default for an unset instrument; we keep a score only
  if it has no program-0 track or a track actually named piano). 49,850 scores remain.
- Labels: 12 instrument families from MIDI programs plus the percussion flag;
  10 genres with at least 200 scores. Scores without a genre annotation are
  *missing*, not negative (36% of the data).
- Inputs never include programs, percussion flags, track names or titles.
- Split 39,869 / 4,993 / 4,988 by work group: PDMX `best_path` merged with identical
  normalised song names. One merged group of 9,231 scores is kept in train.

## Label availability and fallback

The full count of every tag in every split is in
[`results/diagnostics/label_availability.md`](results/diagnostics/label_availability.md).

- **Instrument families:** every one of the 49,850 scores is labelled. The rarest
  family (`chromatic_perc`) has 1,267 train and 148 test positives.
- **Genre:** 32,038 scores (64%) carry a genre tag: 25,582 train, 3,250 validation,
  3,206 test. 76% of the labelled train scores are classical (19,437). The next four
  genres have 963–2,124 train positives; the last five have 198–363 train and 13–42
  test positives.
- **Overlap:** every genre-labelled score also has instrument labels, so the shared
  models and the single-task genre model see exactly the same genre supervision.
- **Missing genre labels** are masked out of the genre loss and of genre evaluation
  (never treated as negatives), identically for B1, B2 and B3.
- **Imbalance** is handled the same way in all models: per-tag positive weights
  (square root of the negative/positive ratio, capped at 10), threshold-free macro-AP
  with the chance level reported next to it, and the five well-populated genres as the
  genre headline.
- **Fallback considered:** Lakh MIDI with Million Song Dataset genre tags. We stayed on
  PDMX because the audit showed both tasks have enough labels for the comparison; the
  weak point is the five rare genres, which we keep in a secondary 10-genre average
  rather than drop silently.

## Results (test set)

All tables, including per-seed spread, per-tag numbers for every model and the
10-genre label-efficiency table, are generated into
[`results/report_tables.md`](results/report_tables.md). Neural models: mean ± std over
5 seeds at the best validation epoch. B0 is a single run; its 95% group-bootstrap
intervals are 0.719–0.749 (instruments) and 0.262–0.310 (genre, all 10).

How to read the numbers:

- **Macro-AP** is the mean over tags of average precision. It is not an accuracy:
  a scorer that knows nothing gets the mean tag prevalence, shown as *chance*.
- **Genre headline = the five genres with at least 94 test examples.** The other five
  have 13–42 test positives each; their AP is unstable, yet they are half of the
  10-genre average.
- **Genre micro-F1 is not informative here.** 78% of the genre-labelled test scores are
  classical, and answering "classical" for every score already gives 0.764, which no
  model beats. It is listed only to make that visible.

### Main comparison

| Model | Instrument macro-AP | Instrument micro-F1 | Genre macro-AP (top 5) | Genre macro-AP (all 10) | Genre micro-F1 |
|---|---|---|---|---|---|
| Chance (tag prevalence) | 0.132 | – | 0.199 | 0.104 | – |
| Trivial: most frequent tag only | – | 0.458 | – | – | 0.764 |
| B0 features, no velocity | 0.735 | 0.773 | 0.445 | 0.278 | 0.745 |
| B1, no pretraining | 0.729 ± 0.002 | 0.768 ± 0.002 | 0.434 ± 0.006 | 0.280 ± 0.009 | 0.720 ± 0.010 |
| B2, no pretraining | 0.709 ± 0.002 | 0.758 ± 0.002 | 0.440 ± 0.009 | 0.295 ± 0.006 | 0.721 ± 0.017 |
| B3, no pretraining | 0.712 ± 0.004 | 0.756 ± 0.003 | 0.440 ± 0.006 | 0.295 ± 0.009 | 0.725 ± 0.014 |
| B1, pretrained | 0.760 ± 0.001 | 0.793 ± 0.002 | 0.455 ± 0.004 | 0.296 ± 0.006 | 0.734 ± 0.009 |
| B2, pretrained | 0.750 ± 0.002 | 0.782 ± 0.002 | 0.469 ± 0.010 | 0.307 ± 0.010 | 0.734 ± 0.010 |
| B3, pretrained | 0.755 ± 0.003 | 0.787 ± 0.004 | 0.470 ± 0.013 | 0.307 ± 0.009 | 0.728 ± 0.011 |

| Difference of means | Instrument macro-AP | Genre macro-AP (top 5) | Genre macro-AP (all 10) |
|---|---|---|---|
| B2 − B1, no pretraining | −0.020 | +0.006 | +0.015 |
| B3 − B1, no pretraining | −0.017 | +0.006 | +0.015 |
| B2 − B1, pretrained | −0.011 | +0.014 | +0.011 |
| B3 − B1, pretrained | −0.006 | +0.015 | +0.011 |
| pretrained − not, B1 | +0.032 | +0.021 | +0.016 |
| pretrained − not, B2 | +0.041 | +0.029 | +0.012 |
| pretrained − not, B3 | +0.043 | +0.030 | +0.012 |

### Per tag (pretrained models, test AP)

| Instrument family | Test positives | Chance | B0 | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| piano | 2,950 | 0.591 | 0.982 | 0.988 | 0.987 | 0.988 |
| ensemble_voice | 887 | 0.178 | 0.753 | 0.782 | 0.776 | 0.776 |
| pipe | 611 | 0.122 | 0.764 | 0.815 | 0.808 | 0.809 |
| brass | 572 | 0.115 | 0.739 | 0.756 | 0.744 | 0.747 |
| reed | 572 | 0.115 | 0.683 | 0.709 | 0.689 | 0.693 |
| strings | 534 | 0.107 | 0.593 | 0.600 | 0.586 | 0.589 |
| drums | 511 | 0.102 | 0.964 | 0.952 | 0.955 | 0.953 |
| synth_pad | 366 | 0.073 | 0.957 | 0.966 | 0.964 | 0.967 |
| guitar | 306 | 0.061 | 0.598 | 0.656 | 0.647 | 0.659 |
| bass | 287 | 0.058 | 0.739 | 0.783 | 0.770 | 0.777 |
| organ | 163 | 0.033 | 0.435 | 0.489 | 0.464 | 0.484 |
| chromatic_perc | 148 | 0.030 | 0.605 | 0.626 | 0.605 | 0.613 |

| Genre | Test positives | Chance | B0 | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| classical | 2,503 | 0.781 | 0.974 | 0.976 | 0.977 | 0.976 |
| soundtrack | 247 | 0.077 | 0.478 | 0.457 | 0.479 | 0.484 |
| folk | 198 | 0.062 | 0.194 | 0.241 | 0.248 | 0.262 |
| rock | 150 | 0.047 | 0.382 | 0.360 | 0.362 | 0.356 |
| pop | 94 | 0.029 | 0.196 | 0.243 | 0.280 | 0.273 |
| electronic * | 33 | 0.010 | 0.085 | 0.071 | 0.101 | 0.096 |
| jazz * | 38 | 0.012 | 0.183 | 0.164 | 0.162 | 0.162 |
| rbfunksoul * | 42 | 0.013 | 0.104 | 0.176 | 0.206 | 0.203 |
| worldmusic * | 28 | 0.009 | 0.177 | 0.253 | 0.237 | 0.231 |
| religiousmusic * | 13 | 0.004 | 0.006 | 0.018 | 0.019 | 0.024 |

\* fewer than 50 test positives; not in the top-5 set.

### Label efficiency

Genre labels are kept for a fraction of the train scores; instrument labels stay
complete and the number of genre-supervised examples per epoch is held constant.
Genre macro-AP over the top 5 genres (chance 0.199):

| Genre labels kept | 1% (256) | 3% (767) | 10% (2,558) | 30% (7,675) | 100% (25,582) |
|---|---|---|---|---|---|
| B1 genre only, no pretraining | 0.305 ± 0.015 | 0.320 ± 0.016 | 0.362 ± 0.011 | 0.402 ± 0.015 | 0.434 ± 0.006 |
| B2, no pretraining | 0.316 ± 0.007 | 0.339 ± 0.008 | 0.373 ± 0.010 | 0.407 ± 0.011 | 0.440 ± 0.009 |
| B3, no pretraining | 0.318 ± 0.006 | 0.341 ± 0.008 | 0.371 ± 0.008 | 0.411 ± 0.017 | 0.440 ± 0.006 |
| B2 − B1, no pretraining | +0.011 | +0.019 | +0.011 | +0.006 | +0.006 |
| B3 − B1, no pretraining | +0.013 | +0.021 | +0.009 | +0.009 | +0.006 |
| B1 genre only, pretrained | 0.326 ± 0.004 | 0.357 ± 0.005 | 0.389 ± 0.008 | 0.419 ± 0.012 | 0.455 ± 0.004 |
| B2, pretrained | 0.330 ± 0.004 | 0.351 ± 0.007 | 0.397 ± 0.012 | 0.418 ± 0.007 | 0.469 ± 0.010 |
| B3, pretrained | 0.332 ± 0.008 | 0.352 ± 0.014 | 0.392 ± 0.014 | 0.411 ± 0.012 | 0.470 ± 0.013 |
| B2 − B1, pretrained | +0.005 | −0.006 | +0.008 | −0.001 | +0.014 |
| B3 − B1, pretrained | +0.006 | −0.005 | +0.002 | −0.009 | +0.015 |

### Which differences hold up

[`results/diagnostics/paired_tests.md`](results/diagnostics/paired_tests.md) resamples
the 2,737 test work groups 10,000 times and scores every model on the same resample
(paired bootstrap, 5 training seeds per model). The stricter of its two 95% intervals
also redraws the training seeds; the table uses that one. Its two-sided p-values are
Holm-corrected over the 46 headline comparisons of that file (instrument macro-AP and
genre top-5 macro-AP). "Holds" = corrected p below 0.05; "uncorrected only" = the
interval excludes zero but the corrected p does not pass.

| Claim | Difference | 95% interval (test + seed) | Holm p | Verdict |
|---|---|---|---|---|
| Sharing lowers instrument macro-AP, no pretraining (B2 / B3 − B1) | −0.020 / −0.017 | [−0.026, −0.013] / [−0.024, −0.009] | 0.009 / 0.009 | holds |
| Sharing lowers instrument macro-AP, pretrained, B2 − B1 | −0.011 | [−0.017, −0.005] | 0.032 | holds |
| Sharing lowers instrument macro-AP, pretrained, B3 − B1 | −0.006 | [−0.012, +0.000] | 1.0 | no |
| Sharing raises genre top-5 macro-AP, all labels (any of the four cases) | +0.006 to +0.015 | every interval includes zero | 1.0 | no |
| Sharing raises genre top-5 macro-AP at 3% of labels, no pretraining (B2 / B3 − B1) | +0.019 / +0.021 | [+0.000, +0.039] / [+0.003, +0.041] | 1.0 / 0.88 | uncorrected only |
| Same at 1% of labels, no pretraining | +0.011 / +0.013 | [−0.007, +0.029] / [−0.005, +0.030] | 1.0 | no |
| Same at 10% and 30% of labels, no pretraining | +0.006 to +0.011 | every interval includes zero | 1.0 | no |
| Sharing raises genre top-5 macro-AP at 1%–30% of labels, pretrained | −0.009 to +0.008 | every interval includes zero | 1.0 | no |
| Pretraining raises instrument macro-AP (B1 / B2 / B3) | +0.032 / +0.041 / +0.043 | lower bounds +0.023 / +0.033 / +0.034 | 0.009 each | holds |
| Pretraining raises genre top-5 macro-AP, all labels (B1 / B2 / B3) | +0.021 / +0.029 / +0.030 | lower bounds +0.001 / +0.008 / +0.009 | 1.0 / 0.24 / 0.17 | uncorrected only |
| Pretraining raises genre top-5 macro-AP at 3% of labels, B1 | +0.037 | [+0.019, +0.057] | 0.009 | holds |
| Same for B2 / B3 | +0.012 / +0.011 | both intervals include zero | 1.0 | no |
| Pretraining raises genre top-5 macro-AP at 10% of labels (B1 / B2 / B3) | +0.027 / +0.024 / +0.021 | lower bounds +0.009 / +0.005 / +0.001 | 0.13 / 0.69 / 1.0 | uncorrected only |
| Pretraining raises genre top-5 macro-AP at 1% of labels (B1 / B2 / B3) | +0.021 / +0.014 / +0.014 | lower bounds +0.002 / +0.000 / −0.000 | 0.88 / 1.0 / 1.0 | uncorrected only (B1) |
| B3 differs from B2 (either task, either version) | 0.000 to +0.005 | every interval includes zero | 1.0 | no |

0.009 is the smallest corrected p this test can give (10,000 resamples, 46 comparisons;
the family grew from 39 to 46 when the 1% runs were added, which is why the corrected
values differ slightly from earlier versions of this table).
The same tests on the first 3 seeds only are kept in
[`results/diagnostics/holm_3seeds/`](results/diagnostics/holm_3seeds/); the verdicts are
the same except that the pretrained B2 instrument cost did not pass there (Holm p 0.099).

### Interactions: does pretraining, or label scarcity, change what sharing gives?

The table above tests each difference on its own. Whether the sharing effect itself
differs between two conditions is a difference of differences, tested in
[`followup_tests.md`](results/diagnostics/followup_tests.md) (same bootstrap, 5 seeds;
Holm within each family; B2 / B3):

| Question | Contrast | Value | Holds after correction |
|---|---|---|---|
| Is the instrument cost of sharing smaller with pretraining? | (X − B1, no pretraining) − (X − B1, pretrained), instruments | −0.009 / −0.011 | no (uncorrected p 0.036 / 0.025, Holm 0.36 / 0.30) |
| Is the genre gain of sharing at 3% of labels larger without pretraining? | same contrast, genre top 5 at 3% | +0.025 / +0.026 | no (uncorrected p 0.032 / 0.049, Holm 0.35 / 0.44) |
| Same at 1%, 10%, 30% and all labels | same contrast | −0.009 to +0.018 | no (every interval includes zero) |
| Does sharing give more with fewer genre labels, no pretraining? | (X − B1 at 1% or 3%) − (X − B1 at 100%) | +0.005 to +0.015 | no (every interval includes zero) |
| Same, pretrained | same contrast | −0.020 to −0.009 | no (every interval includes zero) |

So the label-efficiency hypothesis of the proposal (sharing helps more when labels are
scarce) is not supported in either setting, and the gain does not grow from 3% to 1%.
The two statements "pretraining halves the instrument cost of sharing" and "pretraining
removes the low-label genre gain of sharing" have the expected sign and exclude zero one
at a time, but neither survives correction over the 12 interaction tests.

### Mirror experiment: instrument labels scarce instead

The same design with the roles swapped: instrument labels are kept for 3% or 10% of the
train scores, genre labels stay complete, the number of instrument-supervised examples
per epoch is held constant. 5 seeds per cell. Instrument macro-AP (chance 0.132):

| Instrument labels kept | 3% (1,196) | 10% (3,987) | 100% (39,869) |
|---|---|---|---|
| B1 instruments only, no pretraining | 0.518 ± 0.006 | 0.593 ± 0.004 | 0.729 ± 0.002 |
| B2, no pretraining | 0.515 ± 0.010 | 0.585 ± 0.009 | 0.709 ± 0.002 |
| B3, no pretraining | 0.517 ± 0.009 | 0.587 ± 0.010 | 0.712 ± 0.004 |
| B2 − B1, no pretraining | −0.003 | −0.008 | −0.020 |
| B3 − B1, no pretraining | −0.001 | −0.006 | −0.017 |
| B1 instruments only, pretrained | 0.576 ± 0.010 | 0.648 ± 0.005 | 0.760 ± 0.001 |
| B2, pretrained | 0.575 ± 0.010 | 0.652 ± 0.007 | 0.750 ± 0.002 |
| B3, pretrained | 0.578 ± 0.012 | 0.648 ± 0.006 | 0.755 ± 0.003 |
| B2 − B1, pretrained | −0.001 | +0.005 | −0.011 |
| B3 − B1, pretrained | +0.002 | 0.000 | −0.006 |

Tests in families C and D of [`followup_tests.md`](results/diagnostics/followup_tests.md)
(18 tests each, Holm within the family; the version with 3 seeds is kept as
`followup_tests_mirror3seeds.md`):

- **No reliable gain or loss from sharing is detected on instruments when instrument
  labels are scarce.** All eight B2 / B3 − B1 differences lie between −0.008 and +0.005
  and every test + seed interval includes zero. The intervals reach about 0.010 to
  0.015 to either side (down to −0.019 at 10% without pretraining), so a cost or gain
  of 0.01 would not be detected.
- **Pretraining raises instrument macro-AP at both fractions**: +0.054 to +0.067 for all
  three models (Holm p 0.004 each).
- **The pretraining gain on instruments is larger with scarce labels than with all
  labels** (family D, a difference of differences): +0.017 to +0.026. All six intervals
  exclude zero; after correction this holds for B1 at 3% and 10% and for B2 at 10% (Holm
  p 0.004–0.006), not for the other three (Holm p 0.19–0.52).
- **The same is not found for genre.** With 1–30% of the genre labels the pretraining
  gain on genre top 5 is not larger than with all labels: +0.016 at most for B1, and
  negative for B2 / B3 (−0.004 to −0.030); 11 of 12 intervals include zero and none
  passes the correction.
- The genre score of the shared models drops when instrument labels are thinned (top 5:
  0.440 → 0.408–0.413 without pretraining, 0.470 → 0.444–0.454 with), although the genre
  labels are untouched. A genre-only B1 trained on the same repeated set of scores drops
  as much (see Controls), so this is not an effect of the scarce instrument labels.

So in neither direction did we detect a reliable benefit of sharing when the labels of
one task are scarce; a benefit of pretraining is detected in both, and on instruments it
grows when labels are scarce.

### Controls: model size, number of updates, repeated scores

Objections to the comparisons above, each checked with 5 seeds
([`results/diagnostics/controls/`](results/diagnostics/controls/); the p in this table are
not corrected, the corrected ones follow below):

| Objection | Control | Result |
|---|---|---|
| B1 is two models, so it has twice the parameters of B2 / B3 (10.4M against 5.2M). | B1 with 3 instead of 6 layers: 2.8M each, 5.6M for the pair. No pretraining. | Instruments: 0.720 ± 0.001, still above B2 (0.709, +0.011, [+0.005, +0.018], p 0.0006) and B3 (0.712, +0.008, [+0.001, +0.015], p 0.019), and 0.009 below the full B1. Genre top 5: 0.428, below B2 / B3 by 0.012 (intervals include zero). |
| At 3% of the genre labels B1 makes 400 updates per epoch, B2 / B3 1,011. | Genre-only B1 with batch size 25: 1,024 updates per epoch, same genre-supervised examples. | No pretraining: B1 unchanged (0.320), B2 / B3 − B1 still +0.019 / +0.021 ([+0.001, +0.038] / [+0.004, +0.040], p 0.036 / 0.020). Pretrained: B1 0.347 (was 0.357), B2 / B3 − B1 +0.004 / +0.005 (intervals include zero). |
| Same objection as the first row, with pretraining. | A 3-layer encoder pretrained with the same recipe (40 epochs), then the 3-layer B1 pair fine-tuned from it. | Instruments: 0.751 ± 0.003, level with B2 (0.750, +0.001, [−0.006, +0.008], p 0.78) and B3 (0.755, −0.004, [−0.011, +0.003], p 0.25), and 0.010 below the full B1 ([−0.017, −0.003], p 0.008). Genre top 5: 0.461, below B2 / B3 by 0.008 / 0.009 (intervals include zero). |
| Same objection as the second row, at the other label fractions. | Genre-only B1 with batch size 25 / 26 / 28 at 1% / 10% / 30% of the genre labels. | The matched B1 stays within 0.010 of the original B1 everywhere (all intervals include zero). B2 / B3 − matched B1, no pretraining: +0.016 / +0.018 at 1% ([+0.001, +0.032] / [+0.002, +0.033], p 0.045 / 0.027), +0.015 / +0.013 at 10%, +0.011 / +0.014 at 30% (intervals include zero). Pretrained: +0.006 / +0.007, +0.016 / +0.011, −0.011 / −0.018 (all intervals include zero). |
| With thinned genre labels the instrument score of B2 / B3 drops (no pretraining, B2: 0.709 → 0.697 at 3%, 0.684 at 10%). Is that sharing, or the repeated scores? | Instrument-only B1 trained on exactly the repeated set of scores a joint model sees at 3% / 10% (`--mimic-genre-frac`); no genre labels involved. | The repetition alone costs B1 0.024 / 0.025 without pretraining (0.705 / 0.704 against 0.729, p 0.0002) and 0.012 / 0.006 with (0.748 / 0.755 against 0.760; the 10% interval includes zero). B2 / B3 against this B1: no pretraining −0.008 / −0.006 at 3% (intervals include zero), −0.020 / −0.011 at 10%; pretrained −0.003 / −0.002 at 3% (include zero), −0.016 / −0.011 at 10%. |
| The 3-layer B1 of the first and third rows is also shallower than the shared encoder. | B1 with all 6 layers and width 180 instead of 256: 2.64M each, 5.29M for the pair (B2 5.18M). With pretraining: a width-180 encoder pretrained with the same recipe. | No pretraining, instruments: 0.721 ± 0.004, above B2 (+0.012, [+0.005, +0.019], p 0.002) and B3 (+0.009, [+0.001, +0.017], p 0.019), 0.008 below the full B1 ([−0.014, −0.001], p 0.023), level with the 3-layer pair (+0.001). Pretrained, instruments: 0.757 ± 0.002, above B2 (+0.008, [+0.002, +0.014], p 0.018), level with B3 (+0.003, [−0.004, +0.010]) and with the full B1 (−0.003, [−0.009, +0.003]), 0.007 above the 3-layer pair ([−0.001, +0.014], p 0.067). Genre top 5: 0.430 / 0.460, below B2 / B3 by 0.009–0.010 (intervals include zero). |
| In the mirror experiment the genre score of B2 / B3 drops although genre labels are complete. Is that the scarce instrument labels, or the repeated scores? | Genre-only B1 trained on exactly the repeated set of scores a joint model sees at 3% / 10% of the instrument labels (`--mimic-inst-frac`); no instrument labels involved. | The repetition alone costs B1 0.025 / 0.032 on genre top 5 without pretraining (0.409 / 0.402 against 0.434, p 0.009 / 0.002) and 0.015 / 0.007 with (0.440 / 0.448 against 0.455; both intervals include zero). B2 / B3 against this B1: no pretraining +0.003 / −0.001 at 3%, +0.011 / +0.008 at 10%; pretrained +0.014 / +0.004 at 3%, −0.004 / −0.004 at 10% (all intervals include zero). |

What the controls change in the reading:

- **Model size.** Two smaller B1 pairs with about the parameter count of B2 were run: one
  half as deep (3 layers), one as deep as the shared encoder but narrower (width 180).
  Without pretraining both still beat B2 / B3 on instruments (+0.008 to +0.012), so the
  larger size of the full B1 pair does not account for all of its advantage. With
  pretraining the two controls differ: the 3-layer pair is level with B2 and B3, the
  full-depth narrow pair is above B2 (+0.008) and level with B3 and with the full B1. So
  with pretraining the instrument cost of B2 is still there against a size-matched pair
  of the same depth, while the cost of B3 (−0.006, not established in the main tests)
  cannot be told apart from an effect of model size. The controls do not split the cost
  into shares: the parameter counts match only approximately, each pair got its own
  pretraining run.
- **Number of updates.** Matching it changes none of the low-label readings. The gain at
  1% without pretraining now excludes zero like the one at 3%, uncorrected only; the gain
  still does not grow as labels get scarcer, and nothing appears with pretraining.
- **Repeated scores.** The training recipe with repeated scores is enough to produce the
  drop of the shared models' instrument score in the label-efficiency runs: without
  pretraining an instrument-only model, which never sees a genre label, loses as much on
  the same training set. So the drop cannot be read as an effect of scarce genre labels.
  The control does not say which part of the recipe is responsible: repeating scores also
  means more updates per epoch, a longer learning-rate schedule and different per-tag
  loss weights (they are computed on the repeated set). Measured
  against that model the cost of sharing without pretraining is no larger than with all
  labels (−0.020 / −0.017). With pretraining it is at 3% but not at 10% (−0.016 / −0.011
  against −0.011 / −0.006 with all labels), where the repetition explains only a small
  part of the drop. The mirror experiment gives the same picture for genre: a genre-only
  model on the repeated set loses as much as the shared models do, and against it no
  difference from sharing is detected (−0.004 to +0.014).

After a Holm correction inside each objection
([`controls_holm.md`](results/diagnostics/controls_holm.md); every metric of every
comparison counts as one test; the families were fixed after the comparisons had been
run):

| Family | Tests | Exclude zero uncorrected | Hold after correction |
|---|---|---|---|
| Model size | 42 | 10 | 1: the 3-layer B1 pair above B2 on instruments, no pretraining (Holm p 0.025). The width-180 pair above B2 misses (0.066); every comparison with B3 and every pretrained one fails (0.32–1.0). |
| Number of updates | 48 | 6 | 0. The low-label genre gains of sharing without pretraining (+0.016 to +0.021 at 1% and 3%) do not hold (Holm p 0.92–1.0). |
| Repeated scores | 36 | 12 | 6: the repetition lowers the instrument score of B1 without pretraining at 3% and 10% (0.007) and with pretraining at 3% (0.045); it lowers the genre score of B1 without pretraining at 10% of the instrument labels (0.050); B2 stays below the repeated B1 on instruments at 10%, in both versions (0.007 / 0.013). |

So the corrected evidence is this. That the repeated-score recipe lowers the score of a
single-task model is established without pretraining. That a B1 pair of the size of B2
still beats B2 on instruments without pretraining is established for one of the two
smaller pairs and narrowly missed by the other; for B3, and for everything with
pretraining, the size controls decide nothing. The update-matched controls leave the
low-label gain of sharing where the main tests left it: not established.

### Where the errors are

[`cases/cases.md`](results/diagnostics/cases/cases.md) (descriptive, seed-averaged
predictions, per-score ranking quality LRAP; no tests):

- For scores labelled only "classical" every model usually ranks classical first (LRAP
  0.96–0.97, 2,438 of 3,206 labelled test scores); for the 669 non-classical scores the
  ranking is poor (0.56–0.60). The first number does not show that classical is recognised
  well: a model that puts classical first for every score would get 1.0 on that subset.
  It shows that the genre errors sit in the non-classical quarter of the test set. The
  models differ far less from each other than these two groups do.
- On the 703 genre-labelled test scores without the classical label
  ([`nonclassical.md`](results/diagnostics/nonclassical.md); macro-AP over soundtrack,
  folk, rock and pop inside that subset, chance 0.226, 5 seeds, paired tests, Holm over 9
  comparisons) all models score 0.42–0.44 and none of the sharing, B4 or pretraining
  comparisons excludes zero (differences −0.005 to +0.020). So the models do not differ
  detectably where genre is hard either. The subset was chosen after seeing the error
  analysis, and its numbers are not comparable with the full-test macro-AP.
- Genre gets worse with score length: 0.93–0.94 for 201–500 notes, 0.78 for 1,025–4,095
  notes, 0.69–0.72 for the scores truncated at 4,096 notes. Instruments show no such trend.
- Instruments are hardest for scores with 3–4 families (0.81–0.85). B4 is above B3 only
  for scores with three or more families (+0.011 to +0.012; equal or lower below that).
- The same file lists the scores on which B1 and B2 disagree most, in both directions.

Whether the genre ceiling comes from the labels has not been measured for the dataset.
[`cases/genre_audit.xlsx`](results/diagnostics/cases/genre_audit.xlsx) holds 70 genre errors
of the pretrained genre-only model (per top-5 genre the 8 most confident false positives
and the 6 least confident labelled positives) with the PDMX metadata, a link to each score
and an empty verdict column; its second sheet has the judging rules. It is a formatted
copy of the `genre_audit.csv` that `scripts/case_analysis.py` writes.

Two team members judged all 70 rows independently
([`genre_audit_minxian.xlsx`](results/diagnostics/cases/genre_audit_minxian.xlsx),
[`genre_audit_rater2.csv`](results/diagnostics/cases/genre_audit_rater2.csv); agreement
in [`audit_agreement.md`](results/diagnostics/cases/audit_agreement.md)). They did not
work the same way. Rater 1 listened to the scores and used an AI assistant (Gemini) to
look up the background of each piece and how it is usually classified, and to draft the
reasons (whose facts were not all checked), and answered whether the score belongs to the
genre asked. Rater 2 listened and judged by ear, as far as we know without such a
lookup, judged whether the existing labels and the model were right, and wrote down
the genres heard, from which the answer to the same question can be derived.

| Genre asked | Rater 1: label / model at fault / ambiguous | Rater 2, from that genre list: label / model at fault |
|---|---|---|
| classical | 12 / 2 / 0 | 5 / 9 |
| soundtrack | 6 / 8 / 0 | 6 / 8 |
| folk | 5 / 2 / 7 | 8 / 6 |
| rock | 2 / 12 / 0 | 6 / 8 |
| pop | 7 / 7 / 0 | 5 / 9 |
| all 70 | 32 / 31 / 7 | 30 / 40 |

"Label at fault" means the genre is missing from the labels or should not be there.

| Comparison of the two raters | Rows | Agree | Cohen's kappa |
|---|---|---|---|
| Verdicts as written, three classes | 70 | 34 (49%) | 0.24 |
| Rater 1 against rater 2's genre list, rows rater 1 decided | 63 | 40 (63%) | 0.27 |
| Same without the 7 hymn rows of the classical block | 56 | 40 (71%) | 0.43 |

How to read this:

- **Two people who each judged all 70 rows agree only moderately on whether the label or
  the model is wrong. So the genre of a score is not well defined here; the problem is
  not only careless labelling.** The agreement would be higher with a shared rulebook,
  but no such rulebook comes with the dataset, and the uploaders who assigned the labels
  had none either.
- The disagreement has three sources. Hymns in four-part harmony: rater 1 counts them as
  classical, rater 2 as religious music, which reverses all 7 such rows of the classical
  block (in PDMX they are labelled folk only, and none carries the dataset's own
  `religiousmusic` label). Arrangements: a piano version of a film or game song judged
  by its origin or by how it sounds. And the border between rock and pop.
- Both raters put 14 to 18 of the 70 rows down to the label (14 by their verdicts as
  written, 18 by rater 2's genre list). That is the part that does not depend on the
  rater. The per-genre split does: "the classical errors are label problems, the rock
  errors real model errors" holds for rater 1 only.
- The rows are the most extreme errors of one model, so none of this is a rate for the
  dataset, and it does not show that the labels set the genre ceiling. The two raters
  also differed in procedure (with and without lookup), so the disagreement mixes
  different definitions with different amounts of information.
- The model can output several genres at once; what it cannot learn from labels of this
  kind is which of them a hymn or an arrangement should get.

### Track- and bar-level pooling (B4)

B4 keeps the shared pretrained encoder of B3 but pools in two steps: notes are first
pooled inside groups (parts for the instrument head, bars for the genre head), one
Transformer layer runs over the group vectors, and the groups are pooled again
(6.96M parameters, B3 5.25M). A control (`--shuffle-groups`) is the same model with the
same number and sizes of groups, but with the notes assigned to groups at random. All
pretrained, 5 seeds, same paired bootstrap. B4 was added after the main study, so its
tests are exploratory: Holm p below is over the 12 tests of this subsection (4 comparisons
× 3 metrics, files in [`results/diagnostics/b4/`](results/diagnostics/b4/)), separate from
the 46 above.

| Model | Instrument macro-AP | Genre macro-AP (top 5) | Genre macro-AP (all 10) |
|---|---|---|---|
| B1, pretrained (two models) | 0.760 ± 0.001 | 0.455 ± 0.004 | 0.296 ± 0.006 |
| B3, pretrained | 0.755 ± 0.003 | 0.470 ± 0.013 | 0.307 ± 0.009 |
| B4, shuffled groups | 0.758 ± 0.002 | 0.462 ± 0.008 | 0.304 ± 0.004 |
| B4 | 0.765 ± 0.003 | 0.459 ± 0.013 | 0.301 ± 0.005 |

| Instrument macro-AP | Difference | 95% interval (test + seed) | p | Holm p (12) |
|---|---|---|---|---|
| B4 − B3 | +0.011 | [+0.004, +0.017] | 0.004 | 0.048 |
| B4 − B1 | +0.005 | [−0.002, +0.012] | 0.15 | 1.0 |
| B4 shuffled − B4 | −0.007 | [−0.013, −0.001] | 0.035 | 0.39 |
| B4 shuffled − B3 | +0.004 | [−0.003, +0.010] | 0.26 | 1.0 |

What this supports:

- B4 is above B3 on instruments at the per-task best epoch (all five seeds; passes the
  correction narrowly, Holm p 0.048). Read from one checkpoint the difference is +0.010
  and does not pass the correction of that block (Holm p 0.24; see below).
- B4 is not distinguishable from the independent B1 on either task. This is not a proof
  of equivalence: the interval allows anything from −0.002 to +0.012.
- With real groups the instrument score is higher than with shuffled groups in all five
  seeds, but the difference does not pass the correction. It points to the real grouping of the notes
  rather than the extra layer and parameters; it does not establish it, and it does not
  give the share of the gain due to either. The control shuffles parts and bars together.
- No genre difference is detected in any of the four comparisons (|difference| ≤ 0.011,
  every interval includes zero). That is absence of evidence, not evidence that bar
  structure is useless: differences below about 0.02 cannot be detected on this test set.
- **Is the genre score of B4 below that of B2 and B3?** The largest of these differences is B4
  against B3 with pretraining, −0.011 on the top 5 ([−0.031, +0.009], p 0.28; against B2
  −0.010). A check of the existing runs, added after the report rounds
  ([`b4_genre.md`](results/diagnostics/b4genre/b4_genre.md),
  [`b4_genre_tags.md`](results/diagnostics/b4genre/b4_genre_tags.md); the reading was written
  down before the first file was computed, the per-tag bootstrap is post hoc), does not
  support a deficit:
  - On the validation set, by which the epoch is chosen, the three models are equal (genre
    macro-AP over all 10: B2 0.306, B3 0.303, B4 0.304).
  - Read from the single saved checkpoint of the same runs the difference is −0.002
    ([−0.022, +0.019]). The genre validation curve is flat from about epoch 5 to 10, so the
    chosen epoch (4 to 11 over the five B4 seeds) is close to arbitrary.
  - Most of the −0.011 is one tag: pop (94 test scores), −0.037 against B3 ([−0.084, +0.004],
    Holm p 0.81 over the 10 genres) and −0.044 against B2 (uncorrected p 0.048, Holm 0.48).
    Without pop the top-5 difference is −0.004 and −0.001.
  - Without pretraining the sign is the other way (+0.012 against both, stored split), and
    on the six new test folds B4 − B3 is +0.006 ([−0.006, +0.018]) and B4 − B2 +0.004.
  - Among the ten joint models with different read-outs (mechanism part 16) B4 is the lowest
    on genre with pretraining, but the ten means span 0.014, and ten models with the same
    true score would span 0.013 from the seeds alone (95th percentile 0.020).
  - B4 fits the genre training labels further (last-epoch genre loss 0.073 against 0.084
    with pretraining, 0.096 against 0.135 without; so does B4 with shuffled groups), but its
    best validation score is not lower, so the larger read-out is not shown to cost.
  So there is no established genre deficit of B4 to explain; the stored-split number with
  pretraining is within what the seeds, 94 pop scores and the choice of epoch give. With
  pretraining it was not repeated on new folds (that needs a new pretraining per fold).

B4 without pretraining (5 seeds, same training as the other models without pretraining;
[`controls/b4nopre_*`, `b4shufflenopre_*`](results/diagnostics/controls/); added last, so
exploratory; Holm p over the 21 tests of this block, in
[`controls_holm.md`](results/diagnostics/controls_holm.md)):

| Model, no pretraining | Instrument macro-AP | Genre macro-AP (top 5) | Genre macro-AP (all 10) |
|---|---|---|---|
| B1 (two models) | 0.729 ± 0.002 | 0.434 ± 0.006 | 0.280 ± 0.009 |
| B2 | 0.709 ± 0.002 | 0.440 ± 0.009 | 0.295 ± 0.006 |
| B3 | 0.712 ± 0.004 | 0.440 ± 0.006 | 0.295 ± 0.009 |
| B4, shuffled groups | 0.718 ± 0.004 | 0.451 ± 0.009 | 0.295 ± 0.007 |
| B4 | 0.735 ± 0.003 | 0.452 ± 0.011 | 0.295 ± 0.007 |

| Instrument macro-AP, no pretraining | Difference | 95% interval (test + seed) | p | Holm p (21) |
|---|---|---|---|---|
| B4 − B3 | +0.023 | [+0.015, +0.031] | 0.0002 | 0.004 |
| B4 − B2 | +0.026 | [+0.019, +0.033] | 0.0002 | 0.004 |
| B4 − B1 | +0.006 | [−0.001, +0.013] | 0.08 | 0.96 |
| B4 shuffled − B4 | −0.017 | [−0.025, −0.010] | 0.0002 | 0.004 |
| B4 shuffled − B3 | +0.006 | [−0.002, +0.013] | 0.14 | 1.0 |
| B4 shuffled − B1 | −0.011 | [−0.018, −0.004] | 0.005 | 0.082 |

- On instruments B4 is above B3 and B2, a larger step than with pretraining (+0.011), and
  not distinguishable from B1. So the grouped pooling removes the detectable instrument
  cost of sharing without pretraining as well.
- **Here the gain comes from the real groups.** With the notes assigned to groups at
  random the same model is 0.017 lower (all five seeds, holds after correction), is not
  distinguishable from B3, and is below B1 (uncorrected only). The extra layer and
  parameters alone give at most a small part of the step. This control shuffles parts
  and bars together, so by itself it ties the gain to the real grouping of the notes;
  shuffled separately (mechanism subsection, part 4), it is the parts that carry it.
  With pretraining the joint control pointed the same way but did not pass the
  correction (−0.007).
- On genre the shuffled model equals B4 (−0.001), so whatever B4 changes on genre does
  not come from the bar structure. B4 is 0.018 above B1 on the top 5 ([+0.000, +0.036],
  p 0.047, Holm 0.76) and 0.012 above B2 / B3 (intervals include zero); we do not count
  it as a gain.
- Pretraining gives B4 +0.031 on instruments ([+0.022, +0.039], Holm p 0.004), like the
  other models, and no detectable change on genre (+0.007).

### One checkpoint for both tasks

Every table above takes each task at its own best validation epoch (as planned in the
proposal). For a joint model the two numbers can therefore come from two different
epochs: instruments peak late (epoch 9–19), genre early (epoch 4–12). The table below
reads both tasks from the one saved checkpoint of each run (best mean validation
macro-AP), which is what a deployed joint model would deliver
([`single_checkpoint.md`](results/diagnostics/single_checkpoint.md), 5 seeds; in brackets
the change against the per-task-best number):

| Model | Instrument macro-AP | Genre macro-AP (top 5) | Genre macro-AP (all 10) |
|---|---|---|---|
| B2, no pretraining | 0.707 ± 0.002 (−0.002) | 0.442 ± 0.007 (+0.001) | 0.292 ± 0.007 (−0.003) |
| B3, no pretraining | 0.706 ± 0.008 (−0.006) | 0.442 ± 0.005 (+0.002) | 0.294 ± 0.010 (−0.001) |
| B2, pretrained | 0.745 ± 0.005 (−0.005) | 0.471 ± 0.008 (+0.002) | 0.310 ± 0.006 (+0.003) |
| B3, pretrained | 0.753 ± 0.005 (−0.002) | 0.464 ± 0.012 (−0.006) | 0.301 ± 0.006 (−0.006) |
| B4 | 0.763 ± 0.004 (−0.003) | 0.462 ± 0.013 (+0.003) | 0.303 ± 0.004 (+0.002) |
| B4, shuffled groups | 0.756 ± 0.004 (−0.002) | 0.462 ± 0.009 (+0.001) | 0.302 ± 0.005 (−0.001) |

A single checkpoint costs the joint models 0.002–0.006 on instruments and changes genre
by at most 0.006 in either direction. The picture is the same: pretrained above not
pretrained, B4 above B3 on instruments; the instrument cost of sharing against B1
(0.729 / 0.760, single-task, unaffected) becomes slightly larger. The pooling-weight analysis below uses these same checkpoints.

The paired tests repeated on these scores
([`single_checkpoint_tests/`](results/diagnostics/single_checkpoint_tests/), 5 seeds,
test + seed intervals, p not corrected) give the same picture, with a larger instrument
cost of sharing:

| Instrument macro-AP | Per-task best epoch | One checkpoint | 95% interval | p |
|---|---|---|---|---|
| B2 − B1, no pretraining | −0.020 | −0.022 | [−0.028, −0.015] | 0.0002 |
| B3 − B1, no pretraining | −0.017 | −0.022 | [−0.031, −0.014] | 0.0002 |
| B2 − B1, pretrained | −0.011 | −0.016 | [−0.023, −0.008] | 0.0002 |
| B3 − B1, pretrained | −0.006 | −0.008 | [−0.015, −0.001] | 0.027 |
| B4 − B3 | +0.011 | +0.010 | [+0.002, +0.018] | 0.011 |
| B4 − B1 | +0.005 | +0.002 | [−0.005, +0.009] | 0.54 |
| B4 shuffled − B4 | −0.007 | −0.006 | [−0.013, +0.001] | 0.076 |

On genre (top 5) no sharing or B4 comparison excludes zero here either (+0.008 to +0.015
for B2 / B3 − B1; −0.002 to +0.007 for the B4 rows). So a deployed joint model pays a
little more on instruments than the per-task tables show; for the pretrained B3 the cost
(−0.008) now excludes zero when taken alone, and the gap between real and shuffled groups
in B4 no longer does. Corrected over the 27 tests of this block
([`controls_holm.md`](results/diagnostics/controls_holm.md)), the instrument cost of
sharing holds for B2 and B3 without pretraining and for B2 with pretraining (Holm p
0.005 each), as does the instrument gain of pretraining; the pretrained B3 cost (0.54)
and B4 − B3 (0.24) do not.

### Why: where sharing costs, and what the two tasks look at

Per-tag paired tests ([`per_tag_effects.md`](results/diagnostics/per_tag_effects.md)):

- The instrument cost of sharing sits in the ensemble families that are told apart by
  fine per-track cues. Without pretraining (B2 / B3, 5 seeds): brass −0.034 / −0.027,
  reed −0.029 / −0.024, strings −0.025 / −0.035, pipe −0.017 / −0.014. After Holm
  correction over the 22 tags only brass and reed under B2 (and piano, −0.002) pass; the
  others exclude zero uncorrected only. Drums and synth pad move by at most 0.006.
- With pretraining nothing passes the correction; reed (−0.021 / −0.016) excludes zero
  uncorrected.
- No single genre gains or loses detectably from sharing, in either version.
- Pretraining helps most where B1 was weakest: chromatic percussion +0.099, pipe +0.035,
  ensemble voice +0.026 (these pass the correction); guitar +0.048, strings +0.043,
  bass +0.040 (uncorrected only).

Pooling weights on the test set
([`attention.md`](results/diagnostics/attention.md); 5 seeds, first window of each score,
descriptive):

- Inside one B3 model the instrument pooling and the genre pooling put their weight on
  almost disjoint notes: overlap 0.08 (pretrained) and 0.11 (not), where 1 means
  identical.
- Without pretraining this separation belongs to the tasks: across seeds the same task
  agrees with itself (0.38–0.39) far more than the two tasks agree with each other
  (0.12). With pretraining it shows only weakly: the same task across seeds (0.26–0.27)
  is a little above the two tasks across seeds (0.20, with a spread of 0.07), so there
  the disjoint weights are mostly a property of each trained model rather than of the
  tasks.
- Without pretraining the preference is stable across seeds: the instrument pooling
  favours the highest track (lift 2.13) over the lowest (0.53); the genre pooling does
  the opposite (0.75 / 1.39). B2's single pooling resembles B3's genre pooling (overlap
  0.41) more than its instrument pooling (0.18).
- With pretraining the register preference is not stable across seeds (the spread is as
  large as the effect); what remains is that the instrument pooling favours long notes
  (weighted duration 1.27 times the mean) and the genre pooling short ones (0.83), while
  B2's pooling is diffuse.
- The score-level token receives almost no pooling weight in the pretrained models
  (0.002): its content reaches the output through the encoder, not through pooling.
  Without pretraining this varies by seed for the instrument pooling (0.07 ± 0.12).

Limits of this evidence: giving each task its own pooling did not detectably reduce the
instrument cost without pretraining (B3 −0.017, B2 −0.020, 5 seeds; B3 against B2 not
distinguishable), which does not show where the conflict sits (the next subsection
takes that up); pooling weights say
where a model reads from, not what the 6-layer encoder already mixed into those
positions; first window only and no tests, so this part is descriptive.

### Mechanism of the instrument cost (post hoc)

Everything in this subsection was run after all results above were in, B4 included: B4
was designed first, and these analyses ask afterwards why sharing costs on instruments
and why B4 does not show the cost. Three explanations were considered: **(a)** the two
losses ask for opposite changes of the shared weights (gradient conflict); **(b)** the
two tasks need different representations from the same layers; **(c)** a shared encoder
ends up using less of what the instrument task needs, in particular which part a note
belongs to. Parts 1–3 observe trained models or training runs: they can speak against an
explanation or fit it, they cannot prove one. Parts 4–6 change one thing in training and
use the paired bootstrap of the other sections; they are exploratory, with Holm inside
their own three families ([`controls_holm.md`](results/diagnostics/controls_holm.md)).
Parts 7–10 are a second round that follows up on what parts 1–6 left open: without
pretraining, instrument macro-AP only, 5 seeds. Their tests and decision rules were
written down before the runs; they are exploratory all the same, with Holm inside four
further families.
Parts 11–12 are a third round under the same conditions, run for the final report after
the content of our poster had been fixed: the poster covers parts 1–10 and is not changed
by them. They follow up on the two points parts 7 and 9 left open, again with questions,
predictions and rules written down before the runs, and add three families.
Parts 13–14 are a second round for the report, on the same model and seeds and again
written down beforehand: the strength of the genre gradient on the shared encoder, and
PCGrad. They read both tasks and add two families. The poster does not cover them.
Part 15 is a third round for the report, written down beforehand as well: the test of
part 7 on B2, without and with pretraining. It reads both tasks and adds one family. The
poster does not cover it.
Part 16 is a fourth round for the report, written down beforehand too: a grid over the
read-outs of the two tasks (flat, parts, bars, both fused by a learned gate), following a
proposal in the group. It reads both tasks and adds five families. The poster does not
cover it.
Part 17 is a fifth round for the report, written down beforehand too: one task trained
after the other (the encoder handed over), in both directions, with controls. It adds
four families. The poster does not cover it.
Files: [`results/diagnostics/mechanism/`](results/diagnostics/mechanism/); metrics and
logs of the new runs in `results/v5_mech_nopre/`, `results/v5_mech_pre/`,
`results/v6_attr_nopre/`, `results/v7_report_nopre/`, `results/v8_dose_nopre/`,
`results/v9_b2route_nopre/` and `results/v9_b2route_pre/`; part 16 in
[`results/diagnostics/views/`](results/diagnostics/views/), `results/v10_view_nopre/` and
`results/v10_view_pre/`; part 17 in [`results/diagnostics/seq/`](results/diagnostics/seq/),
`results/v11_seq_nopre/` and `results/v11_seq_pre/`
(summary tables of the later rounds:
[`attribution_summary.md`](results/diagnostics/mechanism/attribution_summary.md),
[`report_summary.md`](results/diagnostics/mechanism/report_summary.md),
[`dose_summary.md`](results/diagnostics/mechanism/dose_summary.md),
[`b2route_summary.md`](results/diagnostics/mechanism/b2route_summary.md)).

**1. What each task uses**
([`input_ablation.md`](results/diagnostics/mechanism/input_ablation.md)). The saved
checkpoints (5 seeds) score the test set again with one kind of information taken out of
the notes; nothing is trained. Change in macro-AP of the single-task models:

| Change to the test scores | Instruments, no pretraining | Genre (top 5), no pretraining | Instruments, pretrained | Genre (top 5), pretrained |
|---|---|---|---|---|
| Intact score | 0.729 | 0.434 | 0.760 | 0.455 |
| All notes in one part | −0.067 | +0.002 | −0.011 | −0.003 |
| Register removed (pitches folded into one octave) | −0.202 | −0.023 | −0.271 | −0.050 |
| All durations equal | −0.118 | −0.070 | −0.105 | −0.065 |
| Pitches shuffled inside each part | −0.020 | −0.004 | −0.028 | −0.009 |
| Durations shuffled inside each part | −0.008 | −0.048 | −0.016 | −0.029 |
| Note order shuffled | −0.002 | −0.001 | −0.123 | −0.024 |

- The two tasks rely on different information. Instruments: register first, then
  durations and the part a note belongs to. Genre: durations, including which note carries
  which duration (shuffling the durations inside a part costs genre 0.048 / 0.029 and
  instruments 0.008 / 0.016), some register, nothing from the parts.
- Without pretraining neither task is sensitive to the order in which the notes are fed
  in (−0.002 / −0.001); with pretraining both are, instruments (−0.123) more than genre
  (−0.024). This is a statement about the input sequence only: every note keeps its own
  fields in this ablation, including its onset difference to the preceding note and its
  position in the beat, so it does not show that rhythm or metre go unused.
- Link to the cost of sharing, without pretraining: merging the parts costs the
  instrument-only model 0.067, B2 0.027 and B3 0.015 (seed spread 0.013–0.015); with the
  parts merged, B1 (0.661) is below B2 (0.679) and B3 (0.691). The joint models rely less
  on part membership, by an amount of the size of the sharing cost, and less on register
  (−0.202 against −0.170 / −0.160); on durations they rely as much as B1 (−0.118 against
  −0.126 / −0.120). With pretraining all three lose about 0.01 without the parts and no
  such difference shows.
- Limits: the changed scores are unlike the training data, so a drop shows what a trained
  model relies on, not what a model trained without that information would lose. No
  tests; the link to the cost is an association.

**2. Representations**
([`representation.md`](results/diagnostics/mechanism/representation.md); 5 seeds, first
window, descriptive). A logistic regression on the mean last-layer state of each encoder
(a linear probe; test macro-AP), and linear CKA between encoders trained with different
seeds (1 = the same representation up to rotation and scale):

| Encoder | Instruments, no pretraining | Genre (top 5), no pretraining | Instruments, pretrained | Genre (top 5), pretrained |
|---|---|---|---|---|
| Starting point (random weights / pretrained, not fine-tuned) | 0.567 | 0.367 | 0.631 | 0.411 |
| Instrument-only B1 | 0.706 | 0.388 | 0.751 | 0.397 |
| Genre-only B1 | 0.575 | 0.424 | 0.613 | 0.453 |
| B2 | 0.692 | 0.429 | 0.737 | 0.464 |
| B3 | 0.676 | 0.432 | 0.730 | 0.451 |

| CKA, instrument-only against genre-only encoder | Layer 1 | Layer 2 | Layer 3 | Layer 4 | Layer 5 | Layer 6 | Output |
|---|---|---|---|---|---|---|---|
| No pretraining | 0.777 | 0.626 | 0.515 | 0.354 | 0.294 | 0.318 | 0.226 |
| Pretrained | 0.873 | 0.822 | 0.792 | 0.612 | 0.358 | 0.321 | 0.218 |

- Read this way (mean state of the first window, linear classifier), an encoder trained
  on one task shows almost nothing more of the other task than its starting point. The
  genre-only encoder gives 0.575 on instruments where random weights give 0.567
  (pretrained: 0.613, below its starting point 0.631); the instrument-only encoder gives
  0.388 on genre (random weights 0.367; pretrained 0.397, below 0.411). A readout that is
  not linear, or not a mean over positions, may find more.
- The joint encoders carry both, but less of the instrument information than the
  instrument-only encoder: −0.014 / −0.030 for B2 / B3 without pretraining, −0.014 /
  −0.021 with, the size of the sharing cost. Genre is level with or above the genre-only
  encoder (−0.002 to +0.011).
- The encoders of the two tasks are similar in the lower layers and different in the
  upper ones; the gap opens from layer 3–4 without pretraining and from layer 4–5 with.
  For reference, two seeds of the same single-task model agree at 0.77 or more in every
  layer. States of single notes give the same order.
- Limits: the probe reads every encoder by a mean and a linear layer, not by the model's
  own pooling and head (B4, whose heads read groups of notes, is in the file but not
  comparable); CKA values depend on how the features are taken. That the tasks end up
  with different upper layers does not show that a shared upper layer must cost; part 6
  tests that.

**3. Gradients of the two losses**
([`gradients.md`](results/diagnostics/mechanism/gradients.md)). B2, B3 and B4 were trained
again with the same arguments (3 seeds each, both versions; per seed their test scores
are within 0.005 on instruments and 0.012 on genre of the original runs). Every 25 steps
the gradient of each loss with respect to the shared encoder was taken on the two halves
of the batch. Cosine between the instrument and the genre gradient, B2 / B3 / B4:

| | Step by step | Steps with a negative cosine | Expected gradients (sampling noise removed) |
|---|---|---|---|
| No pretraining | +0.026 / +0.024 / +0.017 | 40% / 38% / 39% | +0.18 / +0.20 / +0.12 |
| Pretrained | +0.018 / +0.017 / +0.013 | 42% / 38% / 42% | +0.29 / +0.22 / +0.16 |

- No opposing gradients are detected. Step by step the two gradients are close to
  orthogonal, and about 40% of negative cosines is what two nearly orthogonal noisy
  vectors give. Estimated from disjoint halves of the batch, so that the sampling noise
  cancels, the cosine between the expected gradients is positive in every model (seed
  spread 0.04–0.07).
- By depth it falls from the embeddings (+0.20 to +0.48) to layer 6 (−0.03 to +0.13):
  the losses agree most where the two single-task encoders are similar (part 2) and are
  nearly orthogonal where they differ.
- B4 does not stand out here (its cosines are a little lower, not higher), so fewer
  conflicting gradients is not what distinguishes it from B3.
- Limits: 3 seeds, no tests. The noise-removed estimate rests on the first ten epochs;
  later a half-batch gradient is almost all sampling noise (cosine between the two halves
  of one task 0.003–0.014) and the estimate is not defined for some seeds. A cosine near
  zero speaks against explanation (a) in its usual form, opposite directions of the kind
  gradient-surgery methods repair. It does not rule out that the tasks compete for the
  same weights: the genre gradient is 1.2–1.5 times the instrument gradient in norm.

**4. Parts or bars?** B4 without pretraining with only the parts, or only the bars,
replaced by random groups of the same sizes (5 seeds; the two mixed rows are new runs):

| Parts | Bars | Instrument macro-AP | Genre macro-AP (top 5) |
|---|---|---|---|
| real | real | 0.735 ± 0.003 | 0.452 ± 0.011 |
| real | shuffled | 0.733 ± 0.004 | 0.456 ± 0.014 |
| shuffled | real | 0.719 ± 0.005 | 0.451 ± 0.005 |
| shuffled | shuffled | 0.718 ± 0.004 | 0.451 ± 0.009 |

Shuffling the parts lowers the instrument score by 0.016, with real bars ([−0.023,
−0.008]) and with shuffled bars ([−0.024, −0.008]); both hold after correction (Holm p
0.002 over the 12 tests of this family). Shuffling the bars changes nothing detectable:
instruments −0.001 ([−0.008, +0.005]), genre +0.004 ([−0.016, +0.022]). So the instrument
gain of B4 comes from the real parts, which settles the open point of the B4 subsection.
For the bar pooling no effect of the real bars on genre is detected (differences below
about 0.02 cannot be detected here). Not run with pretraining, where the joint shuffle
was not established (−0.007).

**5. Is the cost gone under part-level pooling?** The B4 subsection compares B4 with B1,
which differs from it in two ways, sharing and pooling. Each branch of B4 was therefore
also trained alone (`b4_inst`: part pooling, instruments only; `b4_genre`: bar pooling,
genre only; 5 seeds, both versions), which gives all four combinations:

| Pooling | Shared | Instruments, no pretraining | Genre (top 5), no pretraining | Instruments, pretrained | Genre (top 5), pretrained |
|---|---|---|---|---|---|
| flat | no (B1 pair) | 0.729 ± 0.002 | 0.434 ± 0.006 | 0.760 ± 0.001 | 0.455 ± 0.004 |
| flat | yes (B3) | 0.712 ± 0.004 | 0.440 ± 0.006 | 0.755 ± 0.003 | 0.470 ± 0.013 |
| grouped | no (branches of B4 alone) | 0.738 ± 0.003 | 0.433 ± 0.009 | 0.766 ± 0.004 | 0.458 ± 0.013 |
| grouped | yes (B4) | 0.735 ± 0.003 | 0.452 ± 0.011 | 0.765 ± 0.003 | 0.459 ± 0.013 |

| Instrument macro-AP (difference, test + seed interval) | No pretraining | Pretrained |
|---|---|---|
| Sharing under flat pooling: B3 − B1 (main tests) | −0.017, [−0.024, −0.009] | −0.006, [−0.012, +0.000] |
| Sharing under grouped pooling: B4 − branches alone | −0.004, [−0.010, +0.003], p 0.30 | −0.001, [−0.007, +0.006], p 0.84 |
| Difference between these two effects | +0.013, [+0.004, +0.022], p 0.007, Holm 0.13 | +0.005, [−0.003, +0.013], p 0.24 |
| Grouped pooling without sharing: branches alone − B1 | +0.010, [+0.003, +0.017], p 0.008, Holm 0.13 | +0.006, [−0.001, +0.012], p 0.09 |

Holm p over the 18 tests of this family: the 12 planned comparisons, and the 6 tests of
the third row, which were added after the others had been read. Where no Holm p is
given it is 1.

- Under grouped pooling no instrument cost of sharing is detected, in either version.
  Without pretraining the interval allows a cost of at most 0.010, against 0.017 under
  flat pooling. The difference between the two sharing effects (+0.013) excludes zero
  taken alone and does not pass the correction, so "part-level pooling removes most of
  the instrument cost of sharing" is supported, not established.
- Part-level pooling also helps a model that shares nothing (+0.010 without pretraining,
  uncorrected only; +0.006 with, not established). On the point estimates the step of B4
  over B3 without pretraining (+0.023, established in the B4 subsection) is the sum of
  this +0.010 and the +0.013 above; neither part passes the correction by itself.
- Genre: without pretraining B4 is 0.019 above its genre branch trained alone ([+0.001,
  +0.038], p 0.034, Holm 0.54), the largest genre effect of sharing we see with all
  labels; like the others it is uncorrected only. With pretraining it is +0.001.

**6. Where does the cost arise?** B3 without pretraining with only the lower K encoder
layers shared; the upper 6 − K layers, the final norm, the pooling and the head exist once
per task (`--shared-layers K`, 5 seeds; K = 6 is B3, nothing shared is the B1 pair).
Written down before the runs: if the cost arises where the upper layers have to serve
both tasks, which is explanation (b) and what parts 2 and 3 suggest, then giving each
task its own top two layers (K = 4) recovers most of what B3 loses on instruments. The
explanation counts as consistent if K = 4 − B3 is more than half the gap (+0.009) with an
interval that excludes zero, and as failed if that interval includes zero while
K = 4 − B1 excludes it.

| Shared layers | Parameters | Instrument macro-AP | Genre macro-AP (top 5) |
|---|---|---|---|
| 6 (B3) | 5.25M | 0.712 ± 0.004 | 0.440 ± 0.006 |
| 5 | 6.04M | 0.718 ± 0.004 | 0.447 ± 0.007 |
| 4 | 6.83M | 0.717 ± 0.003 | 0.439 ± 0.013 |
| 2 | 8.41M | 0.719 ± 0.002 | 0.436 ± 0.008 |
| none (B1 pair) | 10.36M | 0.729 ± 0.002 | 0.434 ± 0.006 |

| Instrument macro-AP (test + seed interval) | Against B3 | Against B1 |
|---|---|---|
| K = 5 | +0.006, [−0.001, +0.013], p 0.10 | −0.011, [−0.017, −0.004], p 0.002, Holm 0.041 |
| K = 4 | +0.005, [−0.002, +0.012], p 0.13 | −0.012, [−0.018, −0.005], p 0.002, Holm 0.032 |
| K = 2 | +0.007, [+0.001, +0.014], p 0.033, Holm 0.50 | −0.009, [−0.015, −0.003], p 0.008, Holm 0.12 |

Holm p over the 18 tests of this family; where none is given it is 1.

- By the rule fixed beforehand the explanation fails. With its own top two layers per
  task the model recovers +0.005 of the 0.017 (the interval includes zero) and stays 0.012
  below B1 (holds after correction).
- Untying more layers does not recover more: K = 5, 4 and 2 are within 0.002 of each
  other. With only the embeddings and the two lowest layers shared the model is still
  0.009 below B1 (uncorrected only), with 8.4M parameters against the 5.25M of B3.
- What this shows: in this training setup, own upper layers per task are not enough to
  remove the cost, so the conflict is not confined to the upper layers. That the
  single-task encoders are similar in the lower layers (part 2) does not make sharing
  those layers free.
- What it does not show: where the cost arises. A recovery that is not detected is not a
  recovery of zero (+0.005 to +0.007 of the 0.017; with only the test set resampled all
  three intervals against B3 exclude zero), so a contribution of the upper layers is not
  excluded. And the steps of the table differ in more than the number of shared layers:
  the parameter count grows from 5.25M to 8.41M, and the B1 pair differs from K = 2 also
  in its separate embeddings and in being trained in two separate runs (a joint run sums
  the two losses and clips the norm of the summed gradient). Part 7 keeps all of these
  fixed.
- Genre: no difference is detected at any K.
- Limits: without pretraining only; K = 2, 4, 5 only.

**7. Does the cost come from the genre loss training the encoder, and through which
layers?** B3 without pretraining, unchanged in architecture and parameter count; the
gradient of the genre loss is not applied to a chosen group of encoder weights
(`--genre-grad-groups`, 5 seeds). Those weights are then trained by the instrument loss
alone. The genre gradient still passes through them to the layers below, the genre
pooling and head train as usual, and the run still sums the two losses and clips their
gradients together. Written down before the runs: keeping the genre gradient out of the
whole encoder is a control that should bring the model back to B1. It passes if the
model is more than half the gap (+0.009) above B3 with an interval that excludes zero
while its interval against B1 includes zero; if it fails, the blocks are not read. A
block counts as needed for the cost if keeping the genre gradient out of it recovers more
than +0.009 with an interval that excludes zero, and as showing no evidence if that
interval includes zero while the one against B1 excludes it.

| Genre gradient kept out of | Instrument macro-AP | Genre macro-AP (top 5) | Instruments, against B3 | Instruments, against B1 |
|---|---|---|---|---|
| nothing (B3) | 0.712 ± 0.004 | 0.440 ± 0.006 | | −0.017, [−0.024, −0.009] |
| the whole encoder (control) | 0.724 ± 0.005 | 0.361 ± 0.007 | +0.013, [+0.005, +0.021], p 0.002, Holm 0.012 | −0.004, [−0.011, +0.003], p 0.26 |
| bottom: embeddings, layers 1–2 | 0.721 ± 0.003 | 0.433 ± 0.014 | +0.009, [+0.002, +0.016], p 0.012, Holm 0.058 | −0.008, [−0.014, −0.001], p 0.018, Holm 0.073 |
| middle: layers 3–4 | 0.713 ± 0.003 | 0.439 ± 0.008 | +0.001, [−0.006, +0.008], p 0.76 | −0.016, [−0.022, −0.009], p 0.0002, Holm 0.002 |
| top: layers 5–6, final norm | 0.716 ± 0.004 | 0.444 ± 0.010 | +0.004, [−0.003, +0.011], p 0.26 | −0.012, [−0.019, −0.006], p 0.001, Holm 0.007 |

Test + seed intervals; Holm p over the 8 tests of this family, where none is given it is
0.77. The first row is the main test. The genre column is not tested.

- The control passes. With the genre loss kept out of the encoder the model recovers
  +0.013 (holds after correction), and no cost against B1 is detected (−0.004; the
  interval allows a cost of up to 0.011). The joint run, the summed loss and the common
  clipping are all still there, so the cost comes with the genre loss training the
  encoder weights, not with joint training as such, the point part 6 had to leave open.
  Part 15 repeats this test on B2.
- Middle and top: no evidence that the genre loss has to train these blocks for the cost
  to appear. Protected alone, each leaves the model where B3 is (+0.001 and +0.004,
  intervals include zero) and below B1 (holds after correction).
- Bottom: the one block whose protection gives a detectable recovery, +0.009 of the
  0.017 (the interval excludes zero uncorrected; Holm p 0.058), with 0.008 still missing
  to B1 (uncorrected only). The rule asks for more than +0.009 and the unrounded value is
  +0.0088, so by its letter this block stays undecided: about half the cost goes when the
  genre loss does not train the embeddings and the two lowest layers, and that is not
  established.
- This agrees with part 6, where sharing only the embeddings and the two lowest layers
  keeps about half the cost. It does not locate the cost in that block: the three blocks
  were not compared with each other, a protected block still passes the genre gradient
  on to the blocks below it, and only these three ways of cutting the encoder were tried.
- Genre (not tested): an encoder trained by the instrument loss alone leaves genre at
  0.361, against 0.434 for the genre-only model. With one block protected, genre stays
  within 0.008 of B3.
- Use of the parts (input ablation of part 1 on the saved checkpoints of these runs,
  descriptive,
  [`input_ablation_route.md`](results/diagnostics/mechanism/input_ablation_route.md)):
  merging the parts at test time costs B1 0.067 and B3 0.015. With the genre gradient
  kept out of the whole encoder it costs 0.046, out of the bottom 0.028, the middle 0.013,
  the top 0.007. The reliance on part membership comes back together with the instrument
  score.

**8. Is the cost carried by one kind of information?** Part 1 takes information away at
test time only, from models trained on intact scores. Here B1 (instruments only) and B3
are trained and evaluated without it (`--drop-input`, 5 seeds each): all notes in one
part, pitches folded into one octave, or every duration replaced by the most frequent
one of the window. If the cost is carried by part membership, as explanation (c) has it,
two models that never see the parts should differ by less. Written down before the runs:
supported if the cost shrinks by more than half (+0.009) with an interval that excludes
zero, while it does not for durations, the negative control (in part 1 all models rely
on durations equally); not supported if the change includes zero while the cost that is
left excludes it. Register is a second candidate under the same rule.

| Removed in training and at test time | B1, instruments | B3, instruments | Cost left: B3 − B1 | Change of the cost |
|---|---|---|---|---|
| nothing | 0.729 ± 0.002 | 0.712 ± 0.004 | −0.017, [−0.024, −0.009] | |
| part membership | 0.717 ± 0.005 | 0.706 ± 0.003 | −0.011, [−0.019, −0.003], p 0.010, Holm 0.058 | +0.006, [−0.004, +0.015], p 0.26 |
| register | 0.656 ± 0.003 | 0.647 ± 0.003 | −0.010, [−0.017, −0.002], p 0.012, Holm 0.060 | +0.007, [−0.002, +0.016], p 0.16 |
| durations (negative control) | 0.696 ± 0.004 | 0.686 ± 0.007 | −0.010, [−0.018, −0.002], p 0.022, Holm 0.087 | +0.007, [−0.004, +0.017], p 0.21 |

Test + seed intervals; Holm p over the 6 tests of this family, 0.48 for the three
changes. The first row is the main test.

- By the rule: not supported. Without part membership a cost of 0.011 is left (the
  interval excludes zero uncorrected; none of the six tests passes the correction) and
  its change, +0.006, includes zero.
- Nothing here is specific to the parts. Taking away the register or the durations leaves
  the same cost (0.010) and the same undetected change (+0.007); the negative control
  behaves as expected. The cost of sharing does not need any one of the three kinds of
  information to be in the input.
- This does not show that the parts play no role. The interval of the change reaches
  +0.015, more than half the cost. Trained without part membership, B1 loses 0.012 and B3
  0.006, the same order as in part 1; that difference is the change of the cost, and it
  is not detected.
- What a model loses when it is trained without the information (descriptive, B1 / B3):
  register 0.072 / 0.065, durations 0.032 / 0.026, parts 0.012 / 0.006. This is far less
  than removing it at test time only (0.202, 0.118 and 0.067 for B1 in part 1), as the
  limits of part 1 say.

**9. Read-out or representation?** B4 differs from B3 in how the instrument head reads
the notes. Is what B3 loses still in its note states, where a part-level read-out can
get at it, or is it missing from them? The encoder of the saved checkpoint of every B1
(instruments) and B3 run without pretraining is frozen (no gradient, no dropout; checked
to be unchanged after training) and three instrument read-outs are trained on it
(`--init <best.pt> --freeze-encoder`, 5 seeds): flat attention pooling as in B1 and B3
(0.07M parameters), the part-level read-out of B4 (0.93M), and the same with the parts
shuffled. Written down before the runs: the comparison is read only if the encoder of B3
is behind under the flat read-out. The read-out account holds if the part-level read-out
helps the encoder of B3 more than that of B1, by over half of that gap and with an
interval that excludes zero, and no gap is left under it. The representation account
holds if a gap is left under the part-level read-out and that difference includes zero.
Anything else is partial.

| Read-out (instrument macro-AP) | Frozen encoder of B1 | Frozen encoder of B3 | Encoder of B3 − encoder of B1 |
|---|---|---|---|
| flat | 0.730 ± 0.001 | 0.708 ± 0.005 | −0.022, [−0.029, −0.015], p 0.0002, Holm 0.002 |
| real parts | 0.722 ± 0.005 | 0.712 ± 0.004 | −0.010, [−0.018, −0.001], p 0.023, Holm 0.12 |
| shuffled parts | 0.720 ± 0.004 | 0.710 ± 0.004 | −0.010, [−0.018, −0.003], p 0.007, Holm 0.053 |
| real parts − flat | −0.009, [−0.015, −0.002], p 0.010, Holm 0.067 | +0.003, [−0.004, +0.010], p 0.33 | +0.012, [+0.003, +0.021], p 0.010, Holm 0.067 |
| real − shuffled parts | +0.001, [−0.006, +0.008], p 0.67 | +0.002, [−0.004, +0.009], p 0.49 | +0.001, [−0.008, +0.010], p 0.83 |

Test + seed intervals; Holm p over the 9 tests of this family, where none is given it is
1.

- The precondition holds (after correction). By the rule the outcome is partial: the
  part-level read-out narrows the gap by +0.012, more than half of 0.022 (the interval
  excludes zero uncorrected, Holm p 0.067), and a gap of 0.010 is left under it
  (uncorrected only as well).
- The narrowing is not what the read-out account describes. It comes mostly from the
  part-level read-out doing worse than the flat one on the encoder of B1 (−0.009), not
  better on the encoder of B3 (+0.003, interval includes zero), and the gap is the same
  with shuffled parts.
- On a finished encoder the real parts add nothing detectable over shuffled ones (+0.001
  and +0.002). In B4, trained end to end, shuffling the parts loses 0.016 (part 4). So
  the gain of B4 is not reproduced by changing how a finished encoder is read; it appears
  when the encoder is trained together with the part-level read-out.
- Under each of the three read-outs the frozen encoder of B3 gives less for instruments
  than that of B1; after correction this holds for the flat read-out only.
- Limits: the saved checkpoint of B3 is the epoch with the best mean of the two
  validation scores, not its best instrument epoch, hence a gap of 0.022 instead of
  0.017. The part-level read-out has 0.86M more parameters than the flat one, so real
  against shuffled parts is the comparison that isolates the part structure. Three
  read-outs do not exhaust what can be read from an encoder: that none of them recovers
  the gap does not show that the information is absent.

**10. Which scores lose?**
([`piece_overlap.md`](results/diagnostics/mechanism/tests/piece_overlap.md); existing
predictions, nothing trained.) If the cost has to do with telling parts apart, scores
whose parts lie in the same register should lose more under sharing and gain more from
the real parts. For every test score we take the log loss of its instrument labels
(mean over 5 seeds) and the register overlap of its parts: the pitch range of a part is
its 10th to 90th percentile, the overlap of two parts is the shared range divided by the
shorter one (0: disjoint, 1: one inside the other), and a score gets the mean over its
pairs of parts (4,269 of the 4,988 test scores have two or more parts of at least 8
notes; mean overlap 0.24). The loss difference of two models is regressed on the overlap,
with the number of parts, the number of notes and the 12 labels as covariates; intervals
from resampled test work groups and seeds. Written down before it was run: supported if
both coefficients are positive with intervals that exclude zero.

| Loss difference per score | Coefficient of the overlap (from 0 to 1) | Test + seed |
|---|---|---|
| Sharing: B3 − B1 | +0.007 | [−0.008, +0.022], p 0.33 |
| Real parts: B4 with shuffled parts − B4 | +0.002 | [−0.013, +0.018], p 0.78 |

- Not supported. Both coefficients have the predicted sign, are small, and their
  intervals include zero. Register overlap, as measured here, does not predict which
  scores lose under sharing or gain from the real parts. The intervals are wide, so this
  is not evidence that there is no relation.
- Descriptive, same file: by number of parts the loss difference of sharing is +0.003 (1
  part), −0.000 (2 parts, 2,043 scores), +0.005 (3–4) and +0.010 (5 or more); the gain
  from the real parts is −0.001, +0.002, +0.009 and +0.011. Both sit in the scores with
  three or more parts. Those scores also have the higher loss to begin with (0.36 with 5
  or more parts, 0.06 with 2), so this is a hint, not a result.

**11. The bottom block again (round for the report).** Part 7 left the bottom block
undecided: protecting it recovered +0.0088 where the rule asked for more than +0.009.
Two follow-ups, without pretraining and on instrument macro-AP only. Their questions,
predictions and rules were written down before any of these runs existed, and the
thresholds are the unrounded ones: half the gap between B1 and B3 is 0.0083.

*(a) New seeds.* B1 (instruments), B3 and B3 with the genre gradient kept out of the
bottom block are trained on seeds 5–9, which no earlier analysis used. One test was named
as the main one: the protected model against B3 on these seeds, read by its own interval.
Replicated if that interval excludes zero and is positive, not replicated if it includes
zero. If B3 − B1 includes zero on the new seeds, the replication says nothing. Predicted:
replicated, +0.005 to +0.012.

| Seeds 5–9 | Instrument macro-AP | Genre macro-AP (top 5) | Instruments, against B3 | Instruments, against B1 |
|---|---|---|---|---|
| B1 (instruments) | 0.730 ± 0.004 | | | |
| B3 | 0.713 ± 0.005 | 0.440 ± 0.003 | | −0.017, [−0.026, −0.009], p 0.0004, Holm 0.001 |
| B3, genre gradient kept out of the bottom | 0.718 ± 0.005 | 0.435 ± 0.008 | +0.006, [−0.002, +0.014], p 0.13 | −0.011, [−0.019, −0.004], p 0.005, Holm 0.010 |

Test + seed intervals; Holm p over the 3 tests of this family. The genre column is not
tested.

- The cost of sharing is there on the new seeds, as large as on the old ones (−0.017,
  holds after correction), so the replication is informative.
- Not replicated. Protecting the bottom block gives +0.006 on the new seeds; the estimate
  lies in the predicted range, its interval includes zero. The recovery of part 7 is not
  confirmed. The interval reaches +0.014, so a recovery of the size seen in part 7 is not
  excluded either.
- The protected model stays 0.011 below B1 (holds after correction).
- Descriptive, not a test: over all 10 seeds the protected model is +0.007 above B3
  ([+0.002, +0.013]) and 0.010 below B1 ([−0.015, −0.004]); B3 is 0.017 below B1
  ([−0.023, −0.011]). Five of the ten seeds are the ones the recovery was first seen on,
  so these are estimates of size only (`pooled_*`, in no Holm family).

*(b) The complement.* Part 7 protected one block at a time. Here the genre loss trains
one block only and is kept out of the other two (seeds 0–4, against the B1 and B3 of the
main table). Rules: training this block alone is enough for a cost if the interval of the
model against B1 excludes zero. There is no evidence that it is enough if that interval
includes zero while the model is more than 0.0083 above B3 with an interval that excludes
zero. Anything else is undecided. "The bottom block is special" if it alone is enough,
"no block is special" if all three are, anything else is mixed. Predicted, by adding up
the recoveries of part 7: the bottom alone leaves the model about 0.005 above B3 and well
below B1, the middle or the top alone leave it near B1; with little confidence.

| Genre loss trains only | Instrument macro-AP | Genre macro-AP (top 5) | Instruments, against B3 | Instruments, against B1 |
|---|---|---|---|---|
| the bottom: embeddings, layers 1–2 | 0.716 ± 0.003 | 0.433 ± 0.010 | +0.004, [−0.003, +0.011], p 0.24 | −0.013, [−0.019, −0.006], p 0.001, Holm 0.005 |
| the middle: layers 3–4 | 0.726 ± 0.004 | 0.422 ± 0.014 | +0.014, [+0.007, +0.021], p 0.0002, Holm 0.001 | −0.002, [−0.009, +0.004], p 0.50 |
| the top: layers 5–6, final norm | 0.721 ± 0.003 | 0.410 ± 0.012 | +0.009, [+0.002, +0.016], p 0.012, Holm 0.046 | −0.008, [−0.014, −0.002], p 0.014, Holm 0.046 |
| every block (B3) | 0.712 ± 0.004 | 0.440 ± 0.006 | | −0.017, [−0.024, −0.009] |
| no block (control of part 7) | 0.724 ± 0.005 | 0.361 ± 0.007 | +0.013, [+0.005, +0.021] | −0.004, [−0.011, +0.003] |

Test + seed intervals; Holm p over the 6 tests of this family (first three rows), where
none is given it is 0.48 or more. The genre column is not tested.

- Bottom: enough for a cost. With the genre loss training only the embeddings and the
  two lowest layers the model is 0.013 below B1 (holds after correction) and not
  distinguishable from B3 (+0.004, interval includes zero).
- Middle: no evidence that it is enough. No cost against B1 is detected (−0.002; the
  interval allows up to 0.009) and the model is +0.014 above B3 (holds).
- Top: enough for a cost by the rule, and a smaller one than that of B3: 0.008 below B1
  and +0.009 above B3, both at Holm p 0.046.
- The outcome is mixed: neither "the bottom block is special" nor "no block is special".
  The prediction held for the bottom and the middle block, not for the top one.
- What this adds: the genre loss does not have to train the whole encoder for the cost to
  appear. Training the bottom block alone gives a cost that cannot be told from the full
  one, and training the top block alone gives a smaller one. More than one block can
  produce it.
- What it does not show: the three models were not tested against each other (0.716,
  0.726 and 0.721 are descriptive), so the blocks are not ranked. The costs of the three
  models add up to more than the cost of B3 (0.013 + 0.002 + 0.008 against 0.017) and the
  recoveries of part 7 to less (+0.009 + 0.001 + 0.004), so the cost is not split into
  shares per block. With (a) not replicated, the bottom block is shown to be enough, not
  to be needed.
- Genre (not tested): 0.433, 0.422 and 0.410 with only the bottom, the middle or the top
  block trained by the genre loss, against 0.440 for B3.

**12. The encoder of B4 (round for the report; not interpreted).** Part 9 argues by
elimination that what B4 gains sits in its encoder; the encoder of B4 itself had not been
looked at. Here the encoders of the joint B4 and of its instrument branch trained alone
(`b4_inst` of part 5) are frozen and the three instrument read-outs of part 9 are trained
on each (5 seeds). With part 9 this gives encoders trained under flat or under part-level
pooling, each alone or shared. Written down before the runs: first a check of the
procedure. The frozen encoder of the instrument branch with a newly trained part-level
read-out has to come back to the score of that model, 0.738, within 0.005; if it does
not, frozen read-outs do not reproduce the part-level models and the question is not
read. The main test would have been, under the same new flat read-out, (encoder of B4 −
encoder of its branch alone) − (encoder of B3 − encoder of B1): supported above +0.0109
with an interval that excludes zero while the first gap includes zero, not supported if
the difference includes zero while the first gap excludes it.

| Read-out (instrument macro-AP) | Frozen encoder of the B4 branch alone | Frozen encoder of B4 | Encoder of B4 − encoder of the branch | Against the same gap of B3 and B1 (part 9) |
|---|---|---|---|---|
| flat | 0.678 ± 0.019 | 0.654 ± 0.011 | −0.024, [−0.042, −0.005], p 0.015, Holm 0.077 | −0.003, [−0.022, +0.018], p 0.77 |
| real parts | 0.727 ± 0.005 | 0.722 ± 0.001 | −0.005, [−0.012, +0.002], p 0.16 | +0.004, [−0.006, +0.015], p 0.40 |
| shuffled parts | 0.712 ± 0.005 | 0.706 ± 0.002 | −0.007, [−0.014, +0.001], p 0.085 | |
| real parts − flat | +0.049, [+0.033, +0.067], p 0.0002, Holm 0.002 | +0.068, [+0.057, +0.081], p 0.0002, Holm 0.002 | | |
| real − shuffled parts | +0.015, [+0.007, +0.023], p 0.001, Holm 0.007 | +0.016, [+0.010, +0.023], p 0.0002, Holm 0.002 | | |
| trained end to end (for the check) | 0.738 ± 0.003 | 0.735 ± 0.003 | | |

Test + seed intervals; Holm p over the 11 tests of this family, where none is given it is
0.34 or more. Two tests are not in the table: under the flat read-out the encoder of B4
is 0.055 below that of B3 ([−0.067, −0.043]) and the encoder of the branch 0.052 below
that of B1 ([−0.070, −0.037]), both at Holm p 0.002.

- The check fails. The newly trained part-level read-out reaches 0.727 on the frozen
  encoder of the branch, 0.011 below the 0.738 of the model it comes from; the limit was
  0.005. More training would not close it: the best validation epoch of these read-outs
  is between 2 and 14 of 20. By the rule fixed beforehand this part is not interpreted,
  and it gives no verdict on whether sharing leaves the encoder of B4 intact.
- For the record, the main test as it came out: the difference of the two gaps is −0.003
  (interval includes zero) and under the flat read-out the encoder of B4 is 0.024 behind
  that of its branch (excludes zero uncorrected, Holm p 0.077). By the letter of the rule
  that would have read "not supported". We draw neither conclusion from a procedure that
  failed its check.
- What the failed check shows about the procedure (descriptive): for the flat models a
  newly trained read-out returns the score of the model (0.730 on the encoder of B1, 0.729
  for B1), for the part-level models it does not, and a flat read-out gets about 0.05
  less from their encoders than from flat-trained ones. An encoder trained under
  part-level pooling and its read-out are fitted to each other in a way that a read-out
  trained afterwards does not recover.
- Also descriptive, for the same reason: on both frozen B4 encoders the real parts are
  above shuffled parts (+0.015 and +0.016, as predicted), where on the encoders of B1 and
  B3 they were not (+0.001 and +0.002, part 9).
- Limits as in part 9. In addition, the saved checkpoint of the joint B4 is its epoch
  with the best mean of the two validation scores, so its 0.722 and 0.735 are not like
  for like.

**13. How strong may the genre gradient be? (second round for the report).** Part 7 has
two points: the genre gradient reaches the shared encoder in full (B3) or not at all.
Here it is multiplied by a factor before it is added to the instrument gradient, on all
5,110,016 encoder weights (`--genre-grad-groups all --genre-grad-scale`; factors 0.1, 0.3
and 3, 5 seeds each, B3 without pretraining; factor 1 is B3, factor 0 the control of
part 7). The genre pooling and head train as usual; architecture, parameter count and the
common clipping are those of B3. Unlike parts 7–12, both tasks are read. Written down
before the runs. Main test: the least-squares slope of the instrument score over log10
of the factor on the four levels 0.1 to 3, a dose relation if its interval excludes zero
and is negative. For the factors below 1: no cost is detected on instruments if the
interval against B1 includes zero while the model is more than 0.0083 (half the gap
between B1 and B3) above B3 with an interval that excludes zero; genre is not below the
single-task model if its point estimate against B1 is zero or more, below it if that
interval excludes zero and is negative, undecided otherwise. A factor that meets both is
a setting that shares without a detected cost; if each of the two has a cost on
instruments or a genre score below B1, it is a trade-off. Factor 3 only answers what a
stronger genre gradient does. Predicted: a slope of −0.006 to −0.012 per tenfold, and a
trade-off or an undecided outcome, with little confidence.

| Genre gradient on the encoder | Instrument macro-AP | Genre macro-AP (top 5) | Instruments, against B3 | Instruments, against B1 | Genre (top 5), against B1 |
|---|---|---|---|---|---|
| × 0 (control of part 7) | 0.724 ± 0.005 | 0.361 ± 0.007 | +0.013, [+0.005, +0.021] | −0.004, [−0.011, +0.003] | −0.074, [−0.098, −0.051] |
| × 0.1 | 0.725 ± 0.002 | 0.427 ± 0.003 | +0.013, [+0.006, +0.020], p 0.001, Holm 0.020 | −0.004, [−0.009, +0.003], p 0.28 | −0.008, [−0.027, +0.011], p 0.40 |
| × 0.3 | 0.726 ± 0.004 | 0.443 ± 0.005 | +0.014, [+0.007, +0.021], p 0.0006, Holm 0.011 | −0.003, [−0.009, +0.004], p 0.45 | +0.009, [−0.008, +0.026], p 0.28 |
| × 1 (B3) | 0.712 ± 0.004 | 0.440 ± 0.006 | | −0.017, [−0.024, −0.009] | +0.006, [−0.010, +0.022] |
| × 3 | 0.682 ± 0.006 | 0.424 ± 0.007 | −0.030, [−0.039, −0.021], p 0.0002, Holm 0.004 | −0.047, [−0.055, −0.037], p 0.0002, Holm 0.004 | −0.011, [−0.027, +0.005], p 0.19 |
| slope per tenfold, × 0.1 to × 3 | −0.029, [−0.035, −0.023], p 0.0002, Holm 0.004 | −0.002, [−0.014, +0.010], p 0.71 | | | |

Test + seed intervals; Holm p over the 21 tests of this family (7 comparisons, three
metrics each), where none is given it is 0.43 or more. The rows × 0 and × 1 are not tests
of this family: they come from part 7 and the main comparison (× 0 with the genre
metrics: `dosedesc_*`, in no family).

- A dose relation, by the rule: −0.029 per tenfold increase of the factor (holds after
  correction). It is steeper than predicted, and it is not a straight line: the four
  level means are 0.725, 0.726, 0.712 and 0.682, so nothing is lost between × 0.1 and
  × 0.3 and the drop sits at × 1 and × 3 (neighbouring levels were not tested against
  each other).
- Instruments at × 0.1 and × 0.3: no cost is detected at either. Both are above B3 by
  more than half the gap (+0.013 and +0.014, both hold after correction) and not
  distinguishable from B1 (−0.004 and −0.003; the intervals allow a cost of up to 0.009).
- Genre: at × 0.3 not below the single-task model (+0.009 against B1) and level with B3
  (+0.003, [−0.011, +0.017]). At × 0.1 undecided: 0.008 below B1 and 0.014 below B3, both
  intervals include zero.
- So × 0.3 is a setting that shares the encoder under flat pooling without a detected
  cost: none is detected on instruments, and the genre point estimate is not lower. This
  is not "neither task is harmed". The instrument interval allows a cost of 0.009, the
  genre interval a loss of 0.008, and a genre gain over B1 is not established either. The
  prediction leaned towards a trade-off and named this outcome as possible.
- × 3: a stronger genre gradient costs instruments a further 0.030 (holds) and gains
  nothing on genre, which is 0.017 below B3 (interval excludes zero uncorrected, Holm p
  0.43).
- Genre over the levels (descriptive): 0.361, 0.427, 0.443, 0.440 and 0.424 for × 0, 0.1,
  0.3, 1 and 3. Genre reaches the score of B3 at × 0.3, where the instrument score has
  not yet moved.
- What the factor is: it rescales the genre gradient relative to the instrument gradient
  before the two are added. AdamW rescales the update of every weight and the sum is
  clipped as one vector (more often at × 3), so the factor is not the genre's share of
  the encoder update. Only the whole encoder was rescaled; the usual loss weight, which
  also rescales the gradient of the genre head, was not tried. One model (B3), no
  pretraining, three new levels.

**14. Opposing gradients taken out (second round for the report).** Part 3 measures the
cosine between the two task gradients and no more; explanation (a) had not been tested by
changing the training. Here B3 without pretraining is trained with PCGrad (Yu et al.,
2020) on the shared encoder (`--pcgrad`, 5 seeds): at every step the two gradients on the
5,110,016 encoder weights are taken as one vector each, and when their inner product is
negative each loses its component along the other before they are added. Otherwise the
step is that of B3. Pooling layers and heads are untouched; clipping and AdamW follow as
usual. Written down before the runs: a check of the procedure, at least 20% of the steps
projected on average, or the part is not read. PCGrad recovers the cost if the model is
more than 0.0083 above B3 with an interval that excludes zero; it is not seen to help if
that interval includes zero while the one against B1 excludes it. Predicted: not seen to
help, within 0.005 of B3 and 0.012–0.020 below B1, 35–45% of the steps projected, less
than 10% of the gradient removed.

| | Instrument macro-AP | Genre macro-AP (top 5) | Instruments, against B3 | Instruments, against B1 | Genre (top 5), against B3 |
|---|---|---|---|---|---|
| B3 | 0.712 ± 0.004 | 0.440 ± 0.006 | | −0.017, [−0.024, −0.009] | |
| B3 with PCGrad | 0.711 ± 0.005 | 0.442 ± 0.011 | −0.001, [−0.008, +0.006], p 0.78 | −0.018, [−0.025, −0.010], p 0.0002, Holm 0.001 | +0.001, [−0.015, +0.016], p 0.90 |

Test + seed intervals; Holm p over the 6 tests of this family, where none is given it is
1.0.

- The check passes: 39% of the steps are projected (37–40% per seed; 46% in the first
  epoch, 31–35% in epochs 2–9, rising to 48% in the last one). In those steps the removed part is
  4.1% of the norm of the summed gradient (10% in the first epoch, 3% from epoch 10 on).
  The mean cosine of the two gradients is +0.023.
- Not seen to help. With PCGrad the model is where B3 is (−0.001) and 0.018 below B1
  (holds after correction). Genre does not move either. All five predictions held.
- What this adds: explanation (a) now fails an intervention, not only a measurement.
  Taking out, at every step, the part of each task gradient that points against the
  other does not bring the instrument score back, and that part is small to begin with.
- What it does not show: this rules out one form of conflict, the opposing component of
  the two gradients taken per step over the whole encoder. Projections per layer or per
  weight were not tried, and two tasks can compete for the same weights without their
  gradients pointing against each other. Next to part 13: with the genre gradient on the
  encoder made smaller no cost is detected; with its opposing component removed the cost
  stays.

**15. Is it the same in B2? (third round for the report).** Part 7 ties the cost to the
genre loss training the shared encoder, for B3 without pretraining only. B2 pays a cost
that holds without and with pretraining (−0.020 and −0.011), and it shares one thing more
than B3, the pooling layer. So "the genre loss trains nothing the instrument branch uses"
takes two steps in B2, and both were run (`--genre-grad-groups` on `--model b2`, the
gradient of the genre loss times 0; 5 seeds each, without pretraining and with it, recipe
of the main table, 20 runs):

- `enc`, the main condition: the genre loss does not train the encoder (the 5,110,016
  weights of part 7). The shared pooling layer is still trained by both losses.
- `all`, a control of the procedure: it does not train the shared pooling layer either
  (5,176,064 weights), only its own linear head. Nothing the instrument branch uses is
  then trained by the genre loss, so the score of B1 is expected by construction; what is
  left is the joint run itself, with its summed loss and common clipping.

Written down before the runs, for each setting, on instrument macro-AP: the control
passes if the model is more than half the gap above B2 (+0.0100 without pretraining,
+0.0053 with it) with an interval that excludes zero while its interval against B1
includes zero; if the interval against B1 excludes zero it fails, and the main condition
is not read. Under the same two conditions the main condition shows *no cost without the
genre loss training the encoder*; it is *not seen to help* if its interval against B2
includes zero while the one against B1 excludes it, and recovers *part* if both exclude
zero. The shared pooling layer costs if the control is above the main condition with an
interval that excludes zero. Predicted: the control passes without pretraining and passes
or stays undecided with it; the main condition gives the first verdict without
pretraining (held more likely than "part") and "undecided or part" with it; no difference
between the two conditions is detected.

| | Instrument macro-AP | Genre macro-AP (top 5) | Instruments, against B2 | Instruments, against B1 | Genre (top 5), against B1 |
|---|---|---|---|---|---|
| **No pretraining** | | | | | |
| B2 | 0.709 ± 0.002 | 0.440 ± 0.009 | | −0.020, [−0.026, −0.013] | |
| genre loss does not train the encoder | 0.728 ± 0.004 | 0.354 ± 0.007 | +0.020, [+0.013, +0.027], p 0.0002, Holm 0.006 | 0.000, [−0.006, +0.006], p 0.99 | −0.080, [−0.106, −0.056], Holm 0.006 |
| nor the shared pooling layer (control) | 0.728 ± 0.002 | 0.352 ± 0.007 | +0.020, [+0.013, +0.026], p 0.0002, Holm 0.006 | 0.000, [−0.006, +0.005], p 0.92 | −0.082, [−0.108, −0.057], Holm 0.006 |
| B1 pair | 0.729 ± 0.002 | 0.434 ± 0.006 | | | |
| **Pretrained** | | | | | |
| B2 | 0.750 ± 0.002 | 0.469 ± 0.010 | | −0.011, [−0.017, −0.005] | |
| genre loss does not train the encoder | 0.760 ± 0.002 | 0.370 ± 0.010 | +0.010, [+0.004, +0.017], p 0.001, Holm 0.017 | 0.000, [−0.005, +0.005], p 0.93 | −0.086, [−0.114, −0.059], Holm 0.006 |
| nor the shared pooling layer (control) | 0.759 ± 0.004 | 0.359 ± 0.005 | +0.009, [+0.003, +0.016], p 0.005, Holm 0.053 | −0.001, [−0.007, +0.004], p 0.66 | −0.097, [−0.125, −0.070], Holm 0.006 |
| B1 pair | 0.760 ± 0.001 | 0.455 ± 0.004 | | | |

Test + seed intervals; Holm p over the 30 tests of this family (two settings, five
comparisons, three metrics each), where none is given it is 1.0. The two B2 rows repeat
the main comparison. Control against main condition on instruments (in the family as
well): 0.000, [−0.006, +0.006] without pretraining and −0.001, [−0.007, +0.005] with it.

- The control passes in both settings. With the genre loss training its own head only,
  the model is +0.020 above B2 without pretraining (holds after correction) and +0.009
  with it (the interval excludes zero; Holm p 0.053), and it is not distinguishable from
  B1 (0.000 and −0.001; the intervals allow a cost of up to 0.006 and 0.007). That return
  is expected by construction. What it rules out is the joint run as such: the summed
  loss and the common clipping are not what costs in B2 either.
- The main condition, in both settings: no cost is detected when the genre loss does not
  train the encoder. The model is +0.020 above B2 without pretraining and +0.010 with it
  (both hold after correction) and not distinguishable from B1 (0.000 in both; the
  intervals allow a cost of up to 0.006 and 0.005). So the finding of part 7 is not one
  about B3 alone: in B2 too, without and with pretraining, the cost comes with the genre
  loss training the shared encoder.
- The shared pooling layer: no cost is detected from the genre loss training it. The two
  conditions differ by 0.000 and 0.001 on instruments (intervals include zero; a cost of
  up to 0.006 and 0.005 is not excluded). In the main condition the pooling layer is
  shared and trained by both losses while the encoder is trained by the instrument loss
  alone, and that model shows no detected cost.
- The price is on genre, as in part 7. An encoder trained by the instrument loss alone
  leaves genre at 0.354 without pretraining and 0.370 with it, 0.080 and 0.086 below the
  single-task model (both hold after correction). The block shows where the cost comes
  from; it is not a way to train. Whether the genre loss trains the shared pooling layer
  or only its own head matters little for genre: the main condition is 0.002 above the
  control without pretraining ([−0.010, +0.014]) and 0.011 above with it
  ([−0.000, +0.023]; all 10 genres: 0.012, the interval excludes zero uncorrected, Holm p
  0.45).
- Against the predictions: the control and the pooling step came out as predicted. The
  main condition without pretraining gave the verdict held more likely, with a fuller
  return than predicted (0.728 where 0.718–0.727 was expected); the small remaining cost
  from the shared pooling layer that the prediction allowed for is not seen. With
  pretraining the prediction, "undecided or part", was wrong: the recovery passes the
  threshold with an interval that excludes zero.
- Limits: five seeds per setting, those of the main table, and no replication on new
  ones. The block multiplies a gradient by zero during training; the architecture is that
  of B2. "No cost detected" leaves room for a cost of 0.006 (0.005 with pretraining).
  Only the whole encoder was blocked in B2: no single blocks, no strengths, no PCGrad.
  The pretrained B3, whose cost does not hold after correction, and B4 were not tried.

**16. Do two views of the score help? (fourth round for the report).** B4 gives each task
one grouped read-out: parts for instruments, bars for genre. A proposal in the group was
to give each task both views, a part representation and a bar representation, mixed by a
learned weight per task. This round tests that on the whole grid (`--model b5`,
`--inst-view`, `--genre-view`; 5 seeds, without pretraining and with it, recipe of the
main table, 140 new runs). A read-out is `flat` (attention pooling, as in B1 and B3),
`part`, `bar`, or `part+bar`: two read-outs with a head each, mixed per tag and per score
by a gate, g = sigmoid(u·[z_part; z_bar] + b), logit = g·head(z_part) + (1 − g)·head(z_bar),
the gate starting at 0.5. Two controls separate "two views" from "two read-outs and a
gate": `part+part` and `bar+bar`. `dual` gives both tasks `part+bar` with read-outs of
their own; `dual_shared` is the figure of the proposal, one part and one bar read-out
used by both tasks, each with its own gate and heads (the same size as B4, 6.97 M against
6.96 M weights). Without fusion `b5` is the existing models exactly (same initial
weights and outputs, [`check_b5.py`](scripts/check_b5.py)), so the runs of B1, B4 and the
two branches of B4 are the corners of the grid.

Written down before the runs: five families (genre read-out alone; instrument read-out
alone; joint minus alone under each read-out; whether the read-out changes that
difference; dual against B4, B1 and B3), with both settings in each family. "The views
complement each other" was to be said only if `part+bar` holds above `part`, `bar`,
`part+part` and `bar+bar` on genre top 5 in one setting; "dual is better than B4" only if
it holds above B4 on one headline metric without holding below on the other. The gates
are described, not tested: "first view" if the mean gate is above 0.55 in all five seeds,
"second view" if below 0.45 in all.

Test macro-AP, mean ± std over seeds 0–4 ([`summary.md`](results/diagnostics/views/summary.md);
rows marked * existed before this round):

| Read-out | Genre alone, top 5 (no pretraining / pretrained) | Instruments alone (no pretraining / pretrained) |
|---|---|---|
| flat* | 0.434 ± 0.006 / 0.455 ± 0.004 | 0.729 ± 0.002 / 0.760 ± 0.001 |
| part | 0.434 ± 0.010 / 0.462 ± 0.006 | 0.738 ± 0.003* / 0.766 ± 0.004* |
| bar | 0.433 ± 0.009* / 0.458 ± 0.013* | 0.726 ± 0.002 / 0.762 ± 0.002 |
| part+bar | 0.435 ± 0.005 / 0.465 ± 0.015 | 0.740 ± 0.003 / 0.768 ± 0.002 |
| part+part (control) | 0.435 ± 0.011 / 0.469 ± 0.008 | – |
| bar+bar (control) | 0.430 ± 0.008 / 0.468 ± 0.015 | – |

| Joint model | Instruments (no pretraining / pretrained) | Genre top 5 (no pretraining / pretrained) |
|---|---|---|
| B3* (flat, flat) | 0.712 ± 0.005 / 0.755 ± 0.003 | 0.440 ± 0.006 / 0.470 ± 0.013 |
| instruments flat, genre bar | 0.716 ± 0.004 / 0.755 ± 0.004 | 0.439 ± 0.005 / 0.466 ± 0.012 |
| instruments bar, genre bar | 0.720 ± 0.001 / 0.753 ± 0.006 | 0.452 ± 0.012 / 0.467 ± 0.003 |
| B4* (instruments part, genre bar) | 0.735 ± 0.004 / 0.765 ± 0.003 | 0.452 ± 0.011 / 0.459 ± 0.013 |
| instruments part+bar, genre bar | 0.735 ± 0.003 / 0.765 ± 0.003 | 0.453 ± 0.005 / 0.466 ± 0.008 |
| instruments part, genre flat | 0.734 ± 0.003 / 0.764 ± 0.002 | 0.446 ± 0.006 / 0.463 ± 0.010 |
| instruments part, genre part | 0.734 ± 0.005 / 0.762 ± 0.004 | 0.443 ± 0.011 / 0.474 ± 0.008 |
| instruments part, genre part+bar | 0.733 ± 0.003 / 0.765 ± 0.002 | 0.447 ± 0.013 / 0.470 ± 0.011 |
| dual | 0.734 ± 0.002 / 0.763 ± 0.003 | 0.453 ± 0.011 / 0.463 ± 0.012 |
| dual_shared | 0.731 ± 0.003 / 0.759 ± 0.003 | 0.453 ± 0.007 / 0.471 ± 0.003 |

Tests in [`results/diagnostics/views/tests/`](results/diagnostics/views/tests/) (`vg_`,
`vi_`, `vs_`, `vx_`, `vd_`), corrected in
[`controls_holm.md`](results/diagnostics/controls_holm.md): 108 tests in five families, 12
intervals exclude zero uncorrected, 3 hold after correction.

- Genre read-out, genre alone (28 tests): nothing is detected, in either setting. No
  interval excludes zero; the largest difference is `part+bar` − flat with pretraining,
  +0.010 ([−0.010, +0.029]). `part+bar` is not above `part`, `bar` or the two controls
  (−0.003 to +0.007), so by the rule the two views are not shown to complement each
  other for genre. The test set does not resolve genre differences below about 0.02, so
  this is "not detected", not "equal".
- Instrument read-out, instruments alone (8 tests): what helps is the part view.
  Without pretraining `part+bar` − flat is +0.012 (holds after correction), `part` − flat
  +0.010 (the interval excludes zero; Holm p 0.055), `bar` − flat −0.003 (not detected).
  With pretraining: +0.008 (uncorrected only), +0.006 and +0.002 (not detected). Adding
  the bar view to the part view gives +0.002 and +0.003 (intervals include zero).
- The sharing effect under each read-out (24 tests): on instruments, joint minus alone is
  −0.013 under flat without pretraining (holds), −0.006 under `bar` (uncorrected only),
  −0.004 under `part` and −0.005 under `part+bar` (not detected); with pretraining −0.005,
  −0.009 (uncorrected only), −0.001 and −0.003. A cost that holds or shows uncorrected is
  found only where the instrument head has no part view. On genre every joint model is
  above its single-task counterpart in the point estimate (+0.001 to +0.019); only the
  bar read-out without pretraining excludes zero, uncorrected (+0.019, Holm p 0.74).
- Does the read-out change the sharing effect (18 tests): not established. The largest
  contrast is instruments, `part` against flat, without pretraining: +0.009
  ([−0.000, +0.018], p 0.056).
- Dual view (30 tests): not better than B4. `dual` − B4 is −0.001 and −0.002 on
  instruments, +0.001 and +0.004 on genre top 5 (all intervals include zero). Against B3
  it is +0.022 on instruments without pretraining (holds) and +0.009 with it
  (uncorrected only), which B4 has as well. Against the B1 pair without pretraining:
  instruments +0.005 (not detected), genre top 5 +0.019 and all 10 +0.022 (uncorrected
  only). The shared read-outs of the proposal are not detected to differ from `dual`
  (instruments −0.002 and −0.005) or from B4 at the same size, apart from instruments
  with pretraining, −0.006 against B4 (uncorrected only, Holm p 0.88).
- Gates (descriptive): the instrument gate leans to the part view in all six fused
  configurations and both settings (mean weight of the part view 0.62–0.88 in every
  seed). The genre gate has no consistent preference in 9 of 10 cases; in `dual_shared`
  without pretraining it leans to the bar view (0.28–0.42 in every seed), without a
  detectable difference in the genre score.
- Against the predictions: the genre family, the instrument family (direction and sizes),
  dual against B4 and B3, the small non-detected cost of shared read-outs, and the
  instrument gate came out as predicted. Not as predicted: the contrast "part against
  flat" on instruments was expected to hold without pretraining and does not (+0.009
  where +0.013 was expected); the cost under flat without pretraining is −0.013 where
  −0.015 to −0.020 was expected; dual against B1 on genre excludes zero uncorrected
  where an interval including zero was expected; one genre gate has a consistent
  preference where none was expected.
- Limits: five seeds per cell. The grid varies one task's read-out with the other fixed
  (instruments `part` or genre `bar`), not all pairs. One form of fusion was tried, a
  per-tag gate on the logits; other forms (mixing the representations, attention over
  both sets of groups) were not. For genre the conclusion is bounded by the test set: a
  gain below about 0.02 would not have been seen.

**17. One task after the other (fifth round for the report).** A second proposal in the
group: train the encoder on instruments, hand its weights over, fine-tune on genre, so
that the two tasks never update the same weights at the same time but knowledge can
still pass. Tested in both directions with flat pooling (the single-task models of B1;
`--init <best.pt of the single-task run of the same seed and setting>`, only the encoder
is read, pooling and head are new; recipe of the main table; 5 seeds, without
pretraining and with it, 60 runs; no change to the training code):

- instruments → genre and genre → instruments, fine-tuned;
- two controls for "a second round of training as such": genre → genre and
  instruments → instruments, the task's own encoder with a new read-out, trained again;
- the other task's encoder frozen, only pooling and head trained.

Written down before the runs: four families (both settings in each). "Sequential transfer
helps genre" was to be said only if instruments → genre holds above B1 on genre top 5
and is above the genre → genre control with an interval that excludes zero. For
instruments: an interval of genre → instruments − B1 that includes zero reads "no cost
detected"; a difference that holds below zero reads "a cost is left even when genre is
trained first".

Test macro-AP, mean ± std over seeds 0–4 ([`summary.md`](results/diagnostics/seq/summary.md);
rows marked * existed before this round):

| Genre model | Genre top 5 (no pretraining / pretrained) | Genre all 10 |
|---|---|---|
| B1 genre* | 0.434 ± 0.006 / 0.455 ± 0.004 | 0.280 ± 0.009 / 0.296 ± 0.006 |
| B3* (joint) | 0.440 ± 0.006 / 0.470 ± 0.013 | 0.295 ± 0.009 / 0.307 ± 0.009 |
| instruments → genre, fine-tuned | 0.437 ± 0.012 / 0.452 ± 0.005 | 0.287 ± 0.010 / 0.297 ± 0.002 |
| genre → genre (control) | 0.423 ± 0.010 / 0.462 ± 0.010 | 0.276 ± 0.013 / 0.300 ± 0.009 |
| instruments → genre, encoder frozen | 0.383 ± 0.008 / 0.382 ± 0.007 | 0.245 ± 0.010 / 0.244 ± 0.008 |

| Instrument model | Instruments (no pretraining / pretrained) |
|---|---|
| B1 instruments* | 0.729 ± 0.002 / 0.760 ± 0.001 |
| B3* (joint) | 0.712 ± 0.005 / 0.755 ± 0.003 |
| genre → instruments, fine-tuned | 0.715 ± 0.002 / 0.756 ± 0.001 |
| instruments → instruments (control) | 0.720 ± 0.004 / 0.753 ± 0.005 |
| genre → instruments, encoder frozen | 0.523 ± 0.013 / 0.582 ± 0.004 |

Tests in [`results/diagnostics/seq/tests/`](results/diagnostics/seq/tests/) (`sg_`, `si_`,
`sf_`, `sb_`), corrected in [`controls_holm.md`](results/diagnostics/controls_holm.md): 30
tests in four families, 9 intervals exclude zero uncorrected, 7 hold after correction.

- Instruments → genre (12 tests): nothing is detected. Against B1 it is +0.002 without
  pretraining ([−0.017, +0.019]) and −0.004 with it ([−0.021, +0.014]); against B3 −0.004
  and −0.018 ([−0.037, +0.000], p 0.055); against the genre → genre control +0.013 and
  −0.010 (intervals include zero). By the rule, sequential transfer is not shown to help
  genre, nor to be better than joint training. Differences below about 0.02 are not
  resolved on this test set.
- Genre → instruments (6 tests): without pretraining the model is 0.014 below B1
  ([−0.020, −0.007], holds after correction) and not distinguishable from B3 (+0.003).
  By the rule: a cost is left when genre is trained first, so the two losses updating
  the weights at the same time is not needed for it. With pretraining the difference is
  −0.005 ([−0.010, +0.001], not detected; +0.001 against B3).
- What limits that reading: the control. A second round on the instrument encoder
  itself is also below B1, by 0.009 without pretraining and 0.007 with it (intervals
  exclude zero; Holm p 0.053 and 0.095), and genre → instruments is not distinguishable
  from that control (−0.005, [−0.012, +0.003], and +0.003). So part of the 0.014, and
  possibly all of it, comes with starting again from a trained encoder under this
  recipe; that the genre training in particular leaves the cost is not shown. For genre
  the second round is −0.011 and +0.006 against B1 (not detected).
- Frozen encoders (6 tests, all hold): an encoder trained on instruments alone gives
  genre 0.383 and 0.382, 0.052 and 0.074 below B1; one trained on genre alone gives
  instruments 0.523 and 0.582, 0.206 and 0.178 below B1. Each encoder carries part of
  what the other task needs, the genre encoder far less of the instrument information.
  The first agrees with part 15, where an encoder kept from the genre loss left genre
  0.080 and 0.086 below B1.
- Against the predictions: the genre family and the frozen encoders came out as
  predicted. Wrong: genre → instruments was expected to be at B1 and, without
  pretraining, above B3 (it is at B3 and below B1); a second round on the same task was
  expected to change nothing on instruments (it is lower, uncorrected).
- Limits: five seeds per cell; one recipe for the second stage (learning rate 3e-4 with
  warm-up, 20 epochs, new read-out), no lower learning rate, no gradual unfreezing, no
  kept read-out. The second-round controls show that this recipe is itself not neutral,
  which is why the instrument result is not attributed.

**What this adds up to.**

- What produces the cost: the genre loss training the shared encoder. A joint run in
  which the genre gradient is kept out of the encoder recovers +0.013 (holds after
  correction) and shows no detectable cost against B1 (part 7). Joint training as such,
  with its summed loss and common clipping, is not what costs. Part 7 shows this for B3
  without pretraining. The same test on B2 gives the same answer without and with
  pretraining (part 15, for the report): +0.020 and +0.010 (both hold), no detectable
  cost against B1, and none detected from the genre loss training the pooling layer
  that B2 shares as well. For the pretrained B3 and for B4 it was not tried.
- The cost follows the strength of that gradient (part 13, for the report). Over the
  factors 0.1 to 3 on the genre gradient of the encoder the instrument score falls by
  0.029 per tenfold (holds after correction), not evenly: nothing is lost up to × 0.3,
  and at × 3 the model is 0.047 below B1. At × 0.3 no cost is detected on instruments
  (−0.003 against B1; the interval allows 0.009) while the genre point estimate is not
  below B1 (+0.009, [−0.008, +0.026]) or B3. That is one shared model with flat pooling
  and no detected cost, found for B3 without pretraining only; it is not shown that
  neither task loses.
- Explanation (a), opposing gradients, is not supported: the estimated cosine between
  the two expected gradients is positive in every model and falls to about zero in the
  top layers. It also fails an intervention (part 14, for the report): trained with
  PCGrad, which removes the opposing component of the two gradients at every step, B3
  stays where it is (−0.001, interval includes zero) and 0.018 below B1 (holds). This
  rules out that one form of conflict, not every way two tasks can compete for the same
  weights.
- Explanation (b) in its simple form, a conflict confined to the upper layers, fails the
  test fixed beforehand (part 6), and keeping the genre loss from training the middle or
  the top third of the encoder recovers nothing detectable (part 7). The one block with a
  detectable recovery is the bottom one (embeddings and layers 1–2: +0.009, about half,
  uncorrected only), in line with part 6, where sharing only that block keeps about half
  the cost. Neither experiment locates the cost there.
- The follow-up for the report (part 11) does not sharpen this into a location. On five
  new seeds the cost of sharing is there again (−0.017, holds), the recovery from
  protecting the bottom block is not replicated (+0.006, interval includes zero). When
  the genre loss trains one block only, the bottom block alone is enough for a cost that
  cannot be told from the full one (−0.013 against B1, holds), the top block alone for a
  smaller one (−0.008, holds), and for the middle block alone none is detected. More than
  one block can produce the cost; the bottom block is shown to be enough, not to be
  needed.
- Explanation (c), less use of part membership, describes the joint models but is not
  supported as what carries the cost. The observations stand: a shared encoder read by
  flat pooling carries less of the instrument information (probes) and uses part
  membership less (ablation), and that use comes back together with the instrument score
  when the genre loss is kept out of the encoder (part 7, descriptive). But two models
  that never see part membership still differ by 0.011, as much as two models without
  register or without durations (part 8), and the cost is not detected to grow with the
  register overlap of the parts (part 10).
- How B4 avoids the cost: with the instrument head reading the real parts the score
  returns (established, and tied to the parts; part 4), and under that pooling no cost of
  sharing is detected (part 5; that the cost itself shrinks: uncorrected only). This is
  not a better read-out of the same representation. On the frozen encoder of B3 a
  part-level read-out recovers nothing detectable, and real parts do no better than
  shuffled ones (part 9); the gain needs the encoder to be trained with that read-out.
  A direct look at the frozen encoders of B4 failed the check of its procedure and is
  not interpreted (part 12); it adds nothing to this point.
- Not explained: what the genre loss changes in the lower layers of the shared encoder,
  and why training under a part-level read-out keeps the instrument score from it.

### Cross-fitted check on new test folds (for the report)

Every table above tests on the one stored test set, and the later comparisons were
chosen after that set had been looked at many times. This round asks the main questions
again on scores no model had been evaluated on. For each chain the question, the tests,
the decision rules and predictions were written down before its runs. The file headers
call it the seventh round and its supplements 7b–7d (the sixth round, a second
pretraining objective, is not part of this README). 7b separates the read-out of B4
from its sharing, 7c repeats the pair with 3% of the genre labels with three seeds per
fold, and 7d repeats other statements of the sections above (B2, the size-matched B1, B4
with shuffled parts or bars, B3 with the genre gradient kept out of the encoder).

**Folds.** `train_neural.py --fold R` rotates the split. Fold 0 is the stored test set
and fold 1 the stored validation set. One work group of 9,231 scores stays in every
training set; the other 30,638 training scores are cut by work group into six new folds
of about 5,106 scores each (20,100 genre-labelled scores together, against 3,206 in the
stored test set). Rotation R tests on fold R, validates on fold R+1 and trains on the
rest (39,635 to 39,756 scores; the stored split has 39,869). `check_folds.py` confirmed
before the runs that rotation 0 is the stored split score by score, that no work group is
in two folds, and that every tag has positives in every fold.

**Runs and test.** No pretraining (the pretraining corpus leaves out the validation and
test works of the stored split only), the recipe of the main table, seeds 0 and 1 in
every rotation; one or three seeds where the tables say so. For a fold, a model's score is its
test macro-AP at its own best validation epoch, averaged over the fold's seeds. A
comparison is formed inside every fold and tested over the six new folds with a paired
two-sided t-test (5 degrees of freedom). The interval covers test-set sampling and
training seeds, for this corpus. All 161 runs finished; three runs of 7d did so at their
second attempt (see there).

**Seventh round (77 runs): B1, B3, B4, B3 with the genre gradient on the encoder × 0.3,
and the pair with 3% of the genre labels.** One primary test, alone at α = 0.05; twelve
secondary tests with Holm's correction among them
([`crossfit.md`](results/diagnostics/xfit/crossfit.md)). Mean scores over the six folds
(instruments / genre top 5 / all 10): B1 0.729 / 0.441 / 0.278, B3 0.716 / 0.450 / 0.290,
B4 0.739 / 0.456 / 0.290, B3 × 0.3 0.731 / 0.453 / 0.285; with 3% of the genre labels
B1 0.325 / 0.191 and B3 0.345 / 0.205 on genre.

| Comparison | Metric | Seeds a / b | a − b | 95% interval | p | Holm p | By the rule |
|---|---|---|---|---|---|---|---|
| **B3 − B1 (primary)** | genre, top 5 | 2 / 2 | +0.0083 | [−0.0000, +0.0167] | 0.0504 | alone | not detected; gain at most 0.017 |
| B3 − B1 | instruments | 2 / 2 | −0.0126 | [−0.0154, −0.0098] | 0.0001 | 0.0009 | holds |
| B3 − B1 | genre, all 10 | 2 / 2 | +0.0113 | [+0.0014, +0.0213] | 0.033 | 0.11 | uncorrected only |
| B4 − B1 | instruments | 2 / 2 | +0.0104 | [+0.0075, +0.0133] | 0.0003 | 0.0023 | holds |
| B4 − B1 | genre, top 5 | 2 / 2 | +0.0144 | [+0.0028, +0.0260] | 0.024 | 0.11 | uncorrected only |
| B4 − B1 | genre, all 10 | 2 / 2 | +0.0122 | [+0.0062, +0.0182] | 0.0034 | 0.027 | holds |
| B3 × 0.3 − B1 | instruments | 1 / 2 | +0.0023 | [+0.0005, +0.0041] | 0.020 | 0.11 | uncorrected only |
| B3 × 0.3 − B1 | genre, top 5 | 1 / 2 | +0.0112 | [−0.0029, +0.0252] | 0.096 | 0.19 | not detected |
| B3 × 0.3 − B1 | genre, all 10 | 1 / 2 | +0.0069 | [−0.0061, +0.0198] | 0.23 | 0.23 | not detected |
| B4 − B3 | instruments | 2 / 2 | +0.0230 | [+0.0209, +0.0250] | < 0.0001 | < 0.0001 | holds |
| B3 × 0.3 − B3 | instruments | 1 / 2 | +0.0149 | [+0.0121, +0.0178] | < 0.0001 | 0.0004 | holds |
| B3 − B1, 3% of the genre labels | genre, top 5 | 1 / 1 | +0.0196 | [+0.0096, +0.0297] | 0.0040 | 0.028 | holds |
| B3 − B1, 3% of the genre labels | genre, all 10 | 1 / 1 | +0.0136 | [+0.0036, +0.0236] | 0.018 | 0.11 | uncorrected only |

- Primary test: with all labels, a genre gain from sharing is not detected. The estimate
  is +0.008 and positive in four of the six folds; the interval runs from −0.00002 to
  +0.017 (p = 0.0504). The rule written beforehand reads an interval that includes zero
  as "not detected, gain at most 0.017". The result sits on that line; it does not show
  that there is no gain.
- The instrument cost of B3 is there again on new scores: −0.013, in all six folds
  (holds). It is smaller than on the stored test set (−0.017), and the new interval does
  not reach that value.
- B4 is 0.010 above B1 on instruments (holds; +0.006 and not established on the stored
  test set) and 0.012 above on the 10-genre average (holds); on the top 5 genres +0.014,
  uncorrected only.
- B3 × 0.3 (one seed): no cost against B1 on instruments; the estimate is +0.002, above
  zero uncorrected only. Against B3 it is +0.015 (holds). Its genre difference to B1 is
  not detected (+0.011).
- With 3% of the genre labels sharing raises the top-5 genre score by 0.020, in all six
  folds (holds, Holm p 0.028; one seed per fold). On the stored test set the same
  comparison was +0.021 and uncorrected only. Whether the gain is larger than with all
  labels is not a test of this round; supplement 7c below asks it, with three seeds, and
  finds a smaller gain (+0.011).
- Listed only, not confirmatory: over all eight folds, with the stored test set and
  the stored validation set added (both had been looked at), B3 − B1 is +0.006
  ([−0.002, +0.014]) on the top 5 genres and −0.013 on instruments, B4 − B1 +0.010 on
  instruments and +0.013 ([+0.005, +0.022]) on the top 5 genres, and the 3% pair +0.019
  ([+0.006, +0.032]).

**Supplement 7b (24 runs): the two branches of B4 trained alone.** The seventh round
compares B4 with B1, which changes the read-out and the sharing together. This chain
separates the two: with part- and bar-level pooling, does sharing raise genre, and does
it lower instruments? One primary test, alone; six secondary tests with Holm's
correction ([`crossfit_b4s.md`](results/diagnostics/xfit_b4s/crossfit_b4s.md)). Mean
scores: instrument branch alone 0.746, genre branch alone 0.444 / 0.278.

| | Comparison | Metric | Estimate | 95% interval | p | Holm p | By the rule |
|---|---|---|---|---|---|---|---|
| **primary** | joint B4 − genre branch alone | genre, top 5 | +0.0120 | [+0.0001, +0.0240] | 0.0491 | alone | holds at 0.05 by itself; not at 0.0167 |
| ① | joint B4 − instrument branch alone | instruments | −0.0063 | [−0.0099, −0.0028] | 0.0060 | 0.030 | holds |
| ② | joint B4 − genre branch alone | genre, all 10 | +0.0120 | [+0.0031, +0.0209] | 0.018 | 0.054 | uncorrected only |
| ③ | instrument branch alone − B1 | instruments | +0.0167 | [+0.0123, +0.0211] | 0.0002 | 0.0012 | holds |
| ④ | genre branch alone − B1 | genre, top 5 | +0.0024 | [−0.0039, +0.0086] | 0.37 | 0.75 | not detected |
| ⑤ | (joint B4 − instrument branch) − (B3 − B1) | instruments | +0.0063 | [+0.0027, +0.0098] | 0.0060 | 0.030 | holds |
| ⑥ | (joint B4 − genre branch) − (B3 − B1) | genre, top 5 | +0.0037 | [−0.0081, +0.0154] | 0.46 | 0.75 | not detected |

- Primary test: under part- and bar-level pooling, sharing raises the top-5 genre score
  by 0.012 (interval [+0.0001, +0.024], p = 0.0491, five of six folds). By its rule this
  holds at α = 0.05.
- This is one of three uncorrected primary tests asked of these folds; "The three
  primary tests together" below reads them side by side.
- ① Sharing lowers the instrument score under part-level pooling as well: −0.006, in
  all six folds (holds). On the stored test set this difference was −0.004 with an
  interval that included zero, which the sections above report as "no cost detected".
- ⑤ That cost is half the cost under flat pooling (−0.006 against −0.013; the
  difference holds). On the stored test set this was uncorrected only.
- ③ The part-level read-out without any sharing is 0.017 above B1 on instruments
  (holds). ④ The bar-level read-out alone does not change genre detectably (+0.002).
- The reading fixed beforehand for "is there a way to share that raises both tasks":
  the primary test holds and ① is below zero after correction, so genre is raised and
  instruments pay. B4 is above B1 on instruments (+0.010) because its read-out gains
  0.017 and sharing takes back 0.006; the lead is not a gain from sharing.

**Supplement 7c (24 runs): the pair with 3% of the genre labels, three seeds per
fold.** Seeds 1 and 2 of both models were added to seed 0 of the seventh round. Without
pretraining and with 3% of the genre labels, does sharing raise the genre score, and by
more than with all labels (the hypothesis of the proposal)? One primary test, alone;
three secondary tests with Holm's correction
([`crossfit_more.md`](results/diagnostics/xfit_more/crossfit_more.md)). Mean scores with
3% of the genre labels (genre top 5 / all 10): B1 0.328 / 0.189, B3 0.339 / 0.197; B3 on
instruments 0.700.

| | Comparison | Metric | Seeds | Estimate | 95% interval | p | Holm p | By the rule |
|---|---|---|---|---|---|---|---|---|
| **primary** | B3 − B1, 3% of the genre labels | genre, top 5 | 3 / 3 | +0.0110 | [+0.0001, +0.0218] | 0.0488 | alone | holds at 0.05 by itself; not at 0.0167 |
| ① | B3 − B1, 3% of the genre labels | genre, all 10 | 3 / 3 | +0.0078 | [+0.0036, +0.0120] | 0.0050 | 0.010 | holds |
| ② | (B3 − B1 at 3%) − (B3 − B1 with all labels) | genre, top 5 | 3 / 3, 2 / 2 | +0.0026 | [−0.0140, +0.0193] | 0.70 | 0.70 | not detected |
| ③ | B3 with 3% of the genre labels − B1 | instruments | 3 / 2 | −0.0293 | [−0.0338, −0.0248] | < 0.0001 | < 0.0001 | holds |

- Primary test: with 3% of the genre labels sharing raises the top-5 genre score by
  0.011 (interval [+0.0001, +0.022], p = 0.0488, five of six folds). By its rule this
  holds at α = 0.05. With seed 0 alone the seventh round had +0.020; with three seeds
  the estimate is about half of that.
- ① On the 10-genre average the gain is +0.008, in all six folds (holds).
- ② The gain is not shown to be larger than with all labels: the difference between the
  two gains is +0.003, with an interval from −0.014 to +0.019. The hypothesis of the
  proposal, that sharing helps more when labels are scarce, is not supported on these
  folds either; a difference of that size in either direction is not excluded.
- ③ B3 trained with 3% of the genre labels is 0.029 below B1 on instruments (holds; the
  same value as on the stored test set). That is more than the cost with all labels
  (−0.013), but the recipe repeats the labelled scores, which by itself lowers the
  instrument score on the stored split (see Controls); that control was not run on the
  new folds, so the extra cost is not attributed to sharing.

**Supplement 7d (36 runs): other statements of the sections above, on the new folds.**
No primary test; nine tests in one family with Holm's correction. Each has a counterpart
on the stored test set (five seeds there). B2 has two seeds per fold, the other four
models one. Mean scores (instruments / genre top 5 / all 10): B2 0.715 / 0.451 / 0.291;
B1 at width 180 0.727 on instruments; B4 with shuffled parts 0.726 / 0.456 / 0.288, with
shuffled bars 0.739 / 0.454 / 0.290; B3 with the genre gradient kept out of the shared
encoder 0.731 / 0.381 / 0.233.

| | Comparison | Metric | Seeds | Estimate | 95% interval | p | Holm p | Stored test set | By the rule |
|---|---|---|---|---|---|---|---|---|---|
| R1 | B2 − B1 | instruments | 2 / 2 | −0.0137 | [−0.0154, −0.0120] | < 0.0001 | < 0.0001 | −0.020, holds | seen again; holds |
| R2 | B2 − B1 | genre, top 5 | 2 / 2 | +0.0100 | [−0.0005, +0.0204] | 0.058 | 0.23 | +0.006, not detected | not detected; gain at most 0.020 |
| R3 | B1 at width 180 − B2 | instruments | 1 / 2 | +0.0111 | [+0.0069, +0.0154] | 0.0011 | 0.0066 | +0.012 | seen again; holds |
| R4 | B4 with shuffled parts − B4 | instruments | 1 / 2 | −0.0130 | [−0.0165, −0.0095] | 0.0002 | 0.0014 | −0.016, holds | seen again; holds |
| R5 | B4 with shuffled bars − B4 | instruments | 1 / 2 | −0.0007 | [−0.0019, +0.0006] | 0.25 | 0.75 | −0.001, not detected | not detected |
| R6 | B4 with shuffled bars − B4 | genre, top 5 | 1 / 2 | −0.0016 | [−0.0105, +0.0073] | 0.67 | 1.0 | +0.004, not detected | not detected |
| R7 | B3, genre gradient kept out of the encoder − B3 | instruments | 1 / 2 | +0.0143 | [+0.0079, +0.0207] | 0.0023 | 0.011 | +0.013, holds | seen again; holds |
| R8 | B3, genre gradient kept out of the encoder − B1 | instruments | 1 / 2 | +0.0017 | [−0.0043, +0.0077] | 0.50 | 1.0 | −0.004, not detected | not detected |
| R9 | B3, genre gradient kept out of the encoder − B3 | genre, top 5 | 1 / 2 | −0.0691 | [−0.0802, −0.0579] | < 0.0001 | 0.0001 | −0.080, holds | seen again; holds |

- Five of the nine hold after correction, each in the direction it has on the stored
  test set. The other four were "not detected" there and are again. No test goes against
  the earlier result.
- R1, R2: the instrument cost of B2 is there on new scores, −0.014 in all six folds.
  Like the cost of B3 (−0.013) it is smaller than on the stored test set (−0.020), and
  the new interval does not reach that value. A genre gain of B2 is not detected
  (+0.010, p = 0.058 before correction).
- R3: a B1 pair of the same total size as B2 is 0.011 above B2 on instruments (holds),
  so on the new folds, too, model size does not account for all of the cost of B2.
- R4–R6: shuffling the parts of B4 costs 0.013 on instruments (holds). Shuffling the
  bars changes neither score detectably (instruments within 0.002, genre within 0.011).
- R7–R9: with the genre gradient kept out of the shared encoder, B3 recovers 0.014 on
  instruments (holds), shows no detected cost against B1 (+0.002; the interval allows a
  cost of 0.004), and loses 0.069 on genre (holds). As in the mechanism subsection, this
  is a test of the cause and not a way to train.
- Three runs at their second attempt: B1 at width 180 on folds 2, 3 and 4. The first
  attempt ran out of GPU memory at the first forward pass, before any epoch: our
  hand-over helper had started each of them next to another of our runs on one GPU, and
  this model needs about 21 GB by itself. They were repeated with the same arguments,
  each alone on a GPU, before any score of 7c or 7d had been read. The failed logs are
  kept in `results/v14_xfit_more/f{2,3,4}/b1_inst_d180_s0.oom_1207/`. Only R3 uses these
  runs.

**The three primary tests together.** Each chain has one uncorrected primary test, and
all three are on the same six folds.

| Chain | Primary test (genre, top 5) | Estimate | 95% interval | p | By its own rule | p < 0.0167 |
|---|---|---|---|---|---|---|
| seventh round | B3 − B1, all labels | +0.0083 | [−0.0000, +0.0167] | 0.0504 | not detected | no |
| 7b | joint B4 − its genre branch alone | +0.0120 | [+0.0001, +0.0240] | 0.0491 | holds | no |
| 7c | B3 − B1, 3% of the genre labels | +0.0110 | [+0.0001, +0.0218] | 0.0488 | holds | no |

The three p-values are the same strength of evidence; the labels differ only by the side
of 0.05 each fell on, and none passes p < 0.0167 (Bonferroni over the three). In each of
the three settings the estimated genre gain from sharing is about +0.01, with an
interval from about zero to about +0.02. These tests do not separate a setting in which
sharing helps genre from one in which it does not. On the 10-genre average the
corresponding secondary tests hold for the 3% pair (Holm p 0.010) and for B4 against B1
(0.027), and are uncorrected only for B3 against B1 with all labels (0.11) and for the
joint B4 against its genre branch (0.054).

**Against the predictions.** Seventh round, nine: six as predicted (the size of the
primary estimate and that its interval was more likely to include zero; the cost of B3;
B4 against B1 on the top 5 genres; both instrument differences to B3; the size of the 3%
estimate). Two in part: B4 − B1 on instruments was expected not to be a cost, which is
right, but a gain that holds was not foreseen; the differences on the 10-genre average
have the predicted sign and size, but none was expected to pass the correction and
B4 − B1 does. One wrong: B3 × 0.3 was expected to be indistinguishable from B1 on
instruments (it is above, uncorrected). Supplement, seven: the primary estimate, ②, ④,
⑤ and ⑥ as predicted; for ① an interval including zero had been given 65% (a cost
holds), and ③ is larger than the predicted range (+0.017 against +0.005 to +0.015). The
half-width of the primary intervals was predicted at 0.009 and 0.010 and came out at
0.008 and 0.012. 7c, four: the primary estimate is in the predicted range (+0.005 to
+0.025; an interval above zero had been given 40%, p < 0.0167 25%), ② and ③ as
predicted; ① has the predicted size but was expected not to pass the correction (80%)
and does. Its primary half-width was predicted at 0.015 and came out at 0.011. 7d, nine:
all nine have the predicted outcome (five hold, four include zero). R3 and R7 pass the
correction, which had been given 45% and 30%; the estimate of R1 (−0.014) is just
outside its predicted range (−0.015 to −0.025).

**Limits.** One to three seeds per fold and six folds, so 5 degrees of freedom. The
training sets of the rotations overlap in most of their scores and all contain the
9,231-score group; the tests are conditional on this corpus. No pretraining. The
comparisons were chosen after the stored-split results had been seen; what makes them
confirmatory is that the folds were new and the rules were written first. 7b was added
while the seventh round was running, before any result on the new folds had been read;
so were 7c and 7d. The seventh round and 7b were read while 7c and 7d were still
running, so one of the three seeds of 7c's primary comparison had been seen (as a
secondary test of the seventh round, +0.020) before the other two finished; the rules of
7c were not changed and no run was stopped or chosen on that basis. The four secondary
families (12, 6, 3 and 9 tests) are corrected separately, not against each other and not
against the primary tests. Four of the models in 7d have one seed per fold. A score on these folds is not comparable with
the stored test set: the training sets are a little smaller and the test scores differ.

**Eighth round (58 runs, and two analyses without runs): supplements to the attribution.**
All of it is exploratory: the comparisons were chosen after the scores of B1–B4 on the new
folds had been seen, the rules and predictions were written before the new runs, and
every family has its own Holm correction. Scripts `crossfit_sensitivity.py`,
`crossfit_per_tag.py`, `crossfit_attr8_tests.py`, `run_attr8_analysis.sh`; results in
`results/diagnostics/attr8/`. All 58 runs finished.

*8a, overlap of the folds (no run).* The six training sets share most of their scores,
and the paired t-test treats the six differences as independent. Each of the 34 tests
above was repeated with the variance of the mean multiplied by 1 + n · n_test / n_train
= 1.77 (Nadeau and Bengio; an approximation, derived for repeated random splits). Of the
18 rows that held, 16 still have p < 0.05: every instrument result (the cost of B3 and
B2, the lead of B4 over B1, the cost inside B4 with corrected p 0.019, the size-matched
pair, the shuffled parts, the blocked genre gradient), and on genre the two secondary
tests on all ten tags (B4 − B1, corrected p 0.011; B3 − B1 at 3% of the labels, 0.016).
The three primary tests do not: corrected p 0.112, 0.110 and 0.109, intervals
[−0.003, +0.019], [−0.004, +0.028] and [−0.004, +0.025]. So the two primary tests that
held taken alone hold only if the folds are taken as independent. The verdicts above
are not changed and Holm's correction is not redone.

*8b, tag by tag (no run, no test).* The instrument cost of flat pooling is not carried by
one or two tags: B3 − B1 is below zero for all 12 (largest for chromatic percussion,
−0.033, then brass, reed and bass, −0.017 to −0.019; piano −0.002), and B2 looks the
same. B4 − B1 is above zero for 10 of 12, in all six folds for pipe, drums, reed,
strings, ensemble voice and brass. The mean genre difference comes mostly from two tags,
soundtrack and folk (+0.011 to +0.035 over the five comparisons); classical moves by at
most +0.003 and pop is below zero with all labels (−0.005 to −0.010). Tags with 17–38
positive test scores per fold change sign from fold to fold.

*8c–8e, new folds* (no pretraining, two seeds per fold, paired t-test over the six
folds, Holm inside each family; the last column is the p of 8a's correction, added
after the results):

| | Comparison | Metric | Estimate | 95% interval | p | Holm p | By the rule | Overlap-corrected p |
|---|---|---|---|---|---|---|---|---|
| G1 | B3 − B3 whose instrument loss does not train the encoder | Genre, top 5 | +0.0133 | [+0.0076, +0.0191] | 0.0019 | 0.0078 | holds | 0.0067 |
| G2 | B3 − B3 trained on permuted instrument labels | Genre, top 5 | +0.0179 | [+0.0049, +0.0310] | 0.0165 | 0.0495 | holds | 0.0448 |
| G3 | B3, instrument loss kept out of the encoder − B1 | Genre, top 5 | −0.0050 | [−0.0140, +0.0040] | 0.2115 | 0.3808 | not detected | 0.3312 |
| G4 | B3, permuted instrument labels − B1 | Genre, top 5 | −0.0096 | [−0.0259, +0.0067] | 0.1904 | 0.3808 | not detected | 0.3070 |
| G5 | as G1 | Genre, all 10 | +0.0161 | [+0.0096, +0.0225] | 0.0014 | 0.0068 | holds | 0.0048 |
| G6 | as G2 | Genre, all 10 | +0.0155 | [+0.0114, +0.0197] | 0.0002 | 0.0013 | holds | 0.0008 |
| D1 | B4 with the genre loss kept out of the encoder − B4 | Instrument | +0.0038 | [+0.0024, +0.0053] | 0.0011 | 0.0032 | holds | 0.0038 |
| D2 | the same − instrument branch of B4 trained alone | Instrument | −0.0025 | [−0.0059, +0.0009] | 0.1167 | 0.2334 | not detected | 0.2141 |
| D3 | the same − B4 | Genre, top 5 | −0.0047 | [−0.0145, +0.0050] | 0.2666 | 0.2666 | not detected | 0.3909 |
| E1 | B2 with the genre gradient on the encoder × 0.3 − B2 | Instrument | +0.0122 | [+0.0090, +0.0155] | 0.0002 | 0.0008 | holds | 0.0007 |
| E2 | the same − B1 | Instrument | −0.0015 | [−0.0043, +0.0013] | 0.2339 | 0.4679 | not detected | 0.3561 |
| E3 | the same − B1 | Genre, top 5 | +0.0111 | [−0.0037, +0.0259] | 0.1127 | 0.3381 | not detected | 0.2085 |
| E4 | the same − B2 | Genre, top 5 | +0.0011 | [−0.0090, +0.0112] | 0.7861 | 0.7861 | not detected | 0.8382 |

- *8c, where the genre difference of B3 comes from.* Both controls keep the genre
  supervision, the model, the number of updates and the selection rule of B3. With the
  instrument loss kept out of the encoder, or with instrument labels that no longer
  belong to their scores, genre is 0.013 to 0.018 lower than in B3, and both differences
  hold. By the rule written beforehand: within joint training, the genre score of B3
  depends on real instrument supervision training the encoder. Three things limit this.
  The two controls are not above B1 but nominally below it (−0.005 and −0.010, not
  detected), so the contrast is larger than B3 − B1 itself (+0.008, not established):
  it does not turn that primary test into a gain over independent training. G2 passes
  at Holm p 0.0495 and its corrected p is 0.045. And permuted labels are not a neutral
  regulariser: the instrument loss cannot be fitted (last-epoch training loss 0.635
  against 0.221 in B3 and 0.433 with the blocked gradient), so its gradient may disturb
  the encoder rather than merely not help.
- *8d, the cost left in B4.* Keeping the genre loss out of the shared encoder raises the
  instrument score of B4 by 0.004 (holds), and what is left against the instrument
  branch trained alone, −0.0025, is not detected. By the rule: under part-level pooling
  the cost also comes from the genre loss training the encoder. The interval of D2 still
  admits a remaining cost of up to 0.006. Genre does not fall as it does in B3 (−0.069
  there): −0.005, not detected. In B4 the bar-level read-out of genre has its own
  Transformer layer, which keeps training on an encoder shaped by the instrument loss
  alone; this was predicted wrongly (−0.05 to −0.09).
- *8e, the scaled genre gradient in B2.* As in B3: with the genre gradient on the
  encoder × 0.3 the instrument score rises by 0.012 (holds) and no cost against B1 is
  detected; the interval admits a cost of up to 0.004. The genre score is unchanged
  against B2 and, against B1, +0.011 and not detected. This is a test of cause on one
  more model, not a tuned training recipe.

*8e, pretrained models on the stored split* (five seeds, paired bootstrap of
`compare_runs.py` over the test set and the seeds, Holm over the six comparisons;
descriptive, because the stored test set has been used many times):

| | Comparison | Metric | Estimate | 95% interval | p | Holm p |
|---|---|---|---|---|---|---|
| P1 | B2 × 0.3 − B2 | Instrument | +0.0092 | [+0.0031, +0.0156] | 0.0036 | 0.0216 |
| P2 | B2 × 0.3 − B1 | Instrument | −0.0015 | [−0.0075, +0.0048] | 0.6393 | 1.0000 |
| P3 | B2 × 0.3 − B1 | Genre, top 5 | −0.0030 | [−0.0213, +0.0148] | 0.7351 | 1.0000 |
| P4 | B3 × 0.3 − B3 | Instrument | +0.0065 | [+0.0006, +0.0126] | 0.0342 | 0.1710 |
| P5 | B3 × 0.3 − B1 | Instrument | +0.0010 | [−0.0045, +0.0066] | 0.7169 | 1.0000 |
| P6 | B3 × 0.3 − B1 | Genre, top 5 | +0.0009 | [−0.0176, +0.0175] | 0.9903 | 1.0000 |

With pretraining, scaling the genre gradient recovers 0.009 of instrument score in B2
(holds after correction) and 0.007 in B3 (uncorrected only); against B1 nothing is
detected on either task.

*Against the predictions.* 8a: as predicted (arithmetic). 8c: predicted to include zero
(70% each for G1 and G2, 80% that G5 and G6 fail the correction); all four hold, and G1
is just above its predicted range; G3 and G4 as predicted. 8d: D1 and D2 as predicted;
D3 wrong, see above. 8e: E1–E4 and the six pretrained comparisons as predicted.

*Limits of this round.* Those of the cross-fitted check, and: exploratory throughout;
the families are not corrected against each other; the effect that 8c decomposes is
itself not established against B1; the overlap correction is approximate and was applied
to 8c–8e after their results were known.

**Ninth round: what does the genre loss change in the encoder? (9a and 9d–9g:
measurements on existing runs; 9h and 9b: 36 runs each; 9i: 24 runs; 9c was not run.)** The rounds above tie the instrument
cost to the genre loss training the encoder, and leave open what that training changes.
This round tests one answer, H1: the genre loss makes the state of a note carry more of
the statistics of the whole score and less of the part the note belongs to. Exploratory;
measures, criteria and predictions were written down before the script existed. Scripts
`note_probe.py`, `run_note_probe.sh`; results in `results/diagnostics/attr9/`.

*9a, what the note states keep (no run; existing checkpoints, no pretraining).* Earlier
probes read the mean state of a window for the task labels (mechanism part 2). Here the
last-layer state of single notes is read: up to 96 notes in each of 1,000 test scores
with two or more parts of at least 8 notes, first window. Six measures: (1) the share
of the variance of the note states that lies between the parts of a score; (2) how often
the nearest note of the same score is of the same part, over chance; ridge regressions
(fitted on 1,000 train scores, strength chosen on 300 validation scores, test R²) for
(3) the register of the note's part (mean and spread of its pitches), (4) its rhythm
(mean log duration, note density), (5) the same four statistics of the whole window,
(6) the note's own pitch and duration. Part numbers are arbitrary in training, so a
statistic of a part can be read only if the encoder has gathered it from the part's notes.
Stored split, mean ± standard deviation over 5 seeds:

| Encoder | (1) Part share of variance | (2) Same-part neighbour, lift | (3) R², part register | (4) R², part rhythm | (5) R², window | (6) R², own fields |
|---|---|---|---|---|---|---|
| The note's own input fields, no encoder | 0.124 | 1.95 | 0.452 | 0.385 | 0.298 | 0.999 |
| Untrained encoder | 0.201 ± 0.008 | 2.54 ± 0.01 | 0.412 ± 0.006 | 0.614 ± 0.009 | 0.558 ± 0.007 | 0.732 ± 0.005 |
| Instrument-only B1 | 0.106 ± 0.014 | 2.36 ± 0.03 | 0.468 ± 0.013 | 0.551 ± 0.014 | 0.614 ± 0.025 | 0.715 ± 0.006 |
| Genre-only B1 | 0.087 ± 0.002 | 2.38 ± 0.04 | 0.387 ± 0.019 | 0.489 ± 0.010 | 0.485 ± 0.025 | 0.659 ± 0.012 |
| B2 | 0.086 ± 0.008 | 2.35 ± 0.03 | 0.457 ± 0.013 | 0.557 ± 0.012 | 0.607 ± 0.022 | 0.716 ± 0.009 |
| B3, genre gradient × 0 on the encoder | 0.098 ± 0.007 | 2.36 ± 0.03 | 0.461 ± 0.019 | 0.557 ± 0.017 | 0.617 ± 0.031 | 0.716 ± 0.025 |
| B3, genre gradient × 0.1 | 0.104 ± 0.010 | 2.33 ± 0.01 | 0.465 ± 0.008 | 0.571 ± 0.013 | 0.641 ± 0.013 | 0.726 ± 0.009 |
| B3, genre gradient × 0.3 | 0.129 ± 0.019 | 2.33 ± 0.02 | 0.468 ± 0.014 | 0.562 ± 0.009 | 0.639 ± 0.019 | 0.734 ± 0.014 |
| B3 | 0.126 ± 0.019 | 2.35 ± 0.03 | 0.457 ± 0.008 | 0.535 ± 0.020 | 0.629 ± 0.019 | 0.716 ± 0.013 |
| B3, genre gradient × 3 | 0.104 ± 0.012 | 2.35 ± 0.02 | 0.437 ± 0.011 | 0.534 ± 0.012 | 0.602 ± 0.017 | 0.693 ± 0.012 |

Written down beforehand: a measure among (1)–(4) has the shape H1 predicts if the
instrument-only encoder is above B3 by more than twice the seed standard deviation, the
B3 without the genre gradient recovers at least half of that, and the mean falls from
step to step along the genre gradient × 0, 0.1, 0.3, 1, 3; only such a measure is then
tested on the new folds.

- **By the rule: H1 is not supported.** None of the four measures has the shape. The
  differences between the instrument-only encoder and B3 are +0.010 (2), +0.012 (3) and
  +0.016 (4), all inside twice the seed standard deviation (0.06, 0.02, 0.03), and none
  falls step by step along the strength of the genre gradient. So no measure went on to a
  test, and the numbers of the new folds below are descriptive.
- Measure (1) goes the other way. The note states of B3 have a larger share of their
  variance between the parts (0.126) than those of the instrument-only encoder (0.106)
  or of B3 without the genre gradient (0.098). On the six new folds the same: B3 −
  instrument-only +0.019, [+0.012, +0.027], and blocked − B3 −0.030, [−0.043, −0.017]
  (uncorrected, not a planned test). It is not monotone in the strength of the gradient
  (0.104 again at × 3). Layer by layer it appears in the top two only (layer 5 and the
  output); up to layer 3 the share of B3 is slightly below that of the other two.
- The premise of H1 is not met either. Read note by note, the instrument-only encoder
  carries the statistics of the window better (0.614) than the genre-only encoder
  (0.485): gathering score-level statistics into the notes is something the instrument
  task does at least as much as the genre task.
- The one hint in the direction of H1 is the rhythm of the part, in particular its note
  density (R² 0.516 for the instrument-only encoder, 0.482 for B3, 0.527 without the genre
  gradient, 0.480 at × 3). It does not meet the criteria on the stored split; on the new
  folds B3 − instrument-only is −0.016, [−0.030, −0.001], and blocked − B3 +0.013,
  [+0.002, +0.024], uncorrected. With the genre gradient × 3, where the cost is 0.047,
  the register (0.437) and the note's own pitch are read less well too; at × 1 they are not.
- Controls as expected: the note's own pitch and duration are read equally well from
  both encoders (−0.002), and the statistics of the window are not read worse from B3
  (+0.015, inside the noise).
- Against the predictions: the shape had been given 40%, 40%, 35% and 20% for (1)–(4)
  and 55% for at least one of them; none has it. The two control predictions hold.
- Limits: linear read-outs of the last layer, first window, four statistics per part
  chosen by us; a kind of information that these do not capture can still be what is
  lost. The mean state of a window does show less of the instrument labels in a joint
  encoder (part 2), so what is lost is not among the part statistics measured here. The
  saved checkpoint of a joint model is its best epoch for the mean of the two
  validation scores. That a difference is not seen at 5 seeds does not show it is zero.

*9d–9g, a search instead of one guess (no run; existing checkpoints, training logs and
test predictions; no pretraining).* After 9a the loss was taken apart along four lines
instead of testing one more property: the training curves of the instrument task (9d);
linear probes for the instrument from the mean state of a window, of a part and from
single note states (9e); which test predictions get worse (9f); and whether the loss
lies along the directions the genre is read from (9g). Scripts `find_curves.py`,
`part_families.py`, `find_probe.py`, `run_find.sh`, `find_predictions.py`,
`find_pull.py`, `find_report.py`; all tables in
[`find.md`](results/diagnostics/attr9/find/find.md). Stored split: 5 seeds per model;
new folds: 2 seeds of B1 and B3, 1 with the genre gradient blocked.

Written down before the scripts existed: a quantity is a *candidate* if on the stored
split (a) the instrument-only B1 and B3 differ by more than twice the seed standard
deviation, (b) B3 with the genre gradient blocked is at least half of the way back, and
(c) its mean moves in one direction from step to step along the genre gradient × 0, 0.1,
0.3, 1, 3. Candidates were to be tested on the six new folds (B3 − B1 and blocked − B3,
paired t-tests, Holm over all candidate tests together), and only a candidate with both
tests below 0.05 would count as a change that was found.

**By these rules nothing is found: none of the 13 quantities is a candidate.** Seven meet
(a) and (b) and fail only (c). Criterion (c) was a mistake of ours, and we report it
rather than change the rule: the cost itself is not detected up to × 0.3 (part 13), so a
quantity that follows the cost is flat over the first steps and cannot move step by step
in one direction (the training loss fails it by 0.0003). What follows is therefore
descriptive. The fold tests are uncorrected and were not planned for quantities that are
not candidates.

| Quantity (stored split, mean of 5 seeds) | Instrument-only B1 | B3, genre gradient × 0 | × 0.1 | × 0.3 | B3 | × 3 | New folds: B3 − B1 | New folds: blocked − B3 |
|---|---|---|---|---|---|---|---|---|
| 9d: instrument training loss, last epoch | 0.178 | 0.174 | 0.174 | 0.178 | 0.218 | 0.272 | +0.043 [+0.041, +0.045] | −0.041 [−0.044, −0.039] |
| 9d: validation AP minus B1's at the same training loss* | 0.000 | −0.001 | +0.001 | −0.001 | −0.014 | −0.030 | −0.013 [−0.015, −0.011] | +0.010 [+0.005, +0.015] |
| 9e: instrument labels from the mean state of a window (macro-AP) | 0.697 | 0.681 | 0.685 | 0.679 | 0.656 | 0.619 | −0.032 [−0.043, −0.021] | +0.031 [+0.026, +0.036] |
| 9e: family of a part from its mean state | 0.537 | 0.527 | 0.527 | 0.508 | 0.483 | 0.434 | −0.044 [−0.054, −0.034] | +0.046 [+0.034, +0.058] |
| 9e: the same, parts other than the largest | 0.533 | 0.524 | 0.525 | 0.510 | 0.487 | 0.440 | −0.038 [−0.044, −0.031] | +0.038 [+0.025, +0.051] |
| 9e: the same, the largest part | 0.576 | 0.564 | 0.567 | 0.520 | 0.497 | 0.461 | −0.058 [−0.076, −0.040] | +0.070 [+0.047, +0.093] |
| 9e: family of a note's part from the note state | 0.476 | 0.454 | 0.456 | 0.430 | 0.403 | 0.353 | −0.057 [−0.068, −0.047] | +0.057 [+0.043, +0.070] |
| 9e: genre from the mean state of a window (top 5)* | 0.361 | 0.357 | 0.402 | 0.416 | 0.435 | 0.433 | – | – |
| 9f: log loss of positive labels, instrument under 20% of the notes | 0.565 | 0.601 | 0.583 | 0.574 | 0.586 | 0.613 | +0.011 [−0.019, +0.042] | +0.040 [+0.009, +0.071] |
| 9f: log loss of negative labels | 0.121 | 0.120 | 0.122 | 0.123 | 0.126 | 0.136 | +0.004 [−0.003, +0.011] | −0.011 [−0.016, −0.007] |
| 9f: weight of the genre's usual instruments in the instrument logits* | 0.650 | 0.635 | 0.729 | 0.730 | 0.778 | 0.842 | +0.153 [+0.104, +0.201] | −0.199 [−0.222, −0.175] |
| 9g: window probe after removing the genre directions, minus before | −0.004 | −0.002 | −0.005 | −0.002 | −0.006 | −0.003 | +0.001 [−0.003, +0.004] | −0.000 [−0.004, +0.003] |

\* not among the quantities of the rules. The second row replaces one that the rules
define only inside the range of B1's curve, where most runs of B1 do not end. The weight
is the coefficient of the log-odds of an instrument given the genres of the score (from
the training labels) in a regression of the instrument logits, with an intercept per
instrument; the version in the rules has no such intercepts and is not a candidate.

- **Fitted less far from the first epoch on (9d).** The instrument training loss of B3 is
  above that of B1 after epoch 1 (0.549 against 0.525) and at the end (0.218 against
  0.178). With the genre gradient blocked, and at × 0.1 and × 0.3, it is that of B1. The
  validation gap is there after the first epoch as well (−0.026), so the cost does not
  come from the later epochs, in which the genre loss keeps falling while the genre
  validation score does not rise. At the same training loss B3 validates 0.014 lower, so
  it is not a B1 that is merely behind.
- **Less instrument information at every level (9e).** The instrument is read less well
  from B3 at the level of the window (−0.042), of the part (−0.054) and of the single
  note (−0.073). Blocking the genre gradient brings back 60% to 85% of it on the stored
  split and all of it on the new folds (every row, both comparisons, 6 of 6 folds). So
  the loss is in the note states, not made by averaging them; and it is not a matter of
  small parts: the largest part of a window loses at least as much (−0.079) as the others
  (−0.046). By depth the gap opens from layer 3 on (part level, layers 1 to 5 and output:
  −0.011, −0.024, −0.042, −0.050, −0.047, −0.054), and from there the part states of B3
  are less similar to those of B1 (linear CKA 0.69, 0.58, 0.53 in layers 3 to 5, against
  0.78, 0.76, 0.80 between two seeds of B1 and 0.77, 0.73, 0.78 for B3 with the gradient
  blocked). The rule for reading 9e (missing in the parts, or lost in the aggregation)
  needs candidates and cannot be applied.
- **Genre information is in the encoder before instrument information is lost.** The genre
  is read from the mean state with 0.357 when the gradient is blocked, 0.402 at × 0.1 and
  0.416 at × 0.3, three quarters of the way to B3 (0.435), where neither the test score
  nor the window-level probe has moved. (The part- and note-level probes are 0.016 to
  0.047 lower at × 0.3 than at × 0.1, 1.4 to 2.4 seed standard errors.) That the encoder
  carries the genre is thus not by itself what costs.
- **Not along the genre directions (9g).** Taking the up to 10 directions a linear genre
  read-out uses out of the mean states lowers the instrument probe by 0.004 to 0.006 in B1
  and B3 alike. By the rule written beforehand the lost information is neither covered by
  these directions nor tied to them. Limit: they hold only part of the genre information
  (the genre probe of B3 falls from 0.435 to 0.404, not to the 0.357 of an encoder that
  was not trained on genre).
- **Which predictions (9f).** Not the instruments that are a small part of a score. The log
  loss of the negative labels rises with the genre gradient (short of criterion (a)), and
  the logits follow the instruments that are usual for the genres of the score more
  closely (last starred row; it meets all three criteria and holds on the folds).
- **9f2, added after 9f (rules written before it was run; its own Holm family).** Is that
  pull the cost? The excess of B3's coefficient over B1's was subtracted from the logits
  of B3. Its macro-AP on the scores with genre labels then falls by 0.0036 on the stored
  split (± 0.0016; B1 −0.0001; × 3 −0.0057) and by 0.0028 on the new folds (Holm p 0.0002
  for B3 − B1 and for blocked − B3). The rule asked for a rise of at least a quarter of
  the gap (0.020) before the pull could count as part of the explanation. It goes the
  other way: the pull helps B3 a little, a compensation for what the encoder gives less
  of, not the cause. The extra loss on negative labels sits on the instruments usual for
  the genre (0.180 for B1, 0.192 for B3, 0.208 at × 3, 0.180 blocked; short of (a) by
  0.001, folds +0.012 and −0.027, uncorrected).
- Against the predictions: "at least one candidate confirmed" had 60% and "one sentence
  that answers the question" 40%; neither happened. The window-level probe as a candidate
  had 70% (it fails only (c)); "neither covered nor tied" in 9g had 50% and holds; that the
  pull explains less than a quarter of the cost had 50% and holds, the negative sign was
  not expected.
- What this leaves. Where: in the states of single notes, from layer 3 upwards, for large
  and small parts. Excluded as the content of the change: the part statistics of 9a, the
  genre read-out directions, the pull towards the usual instruments of a genre, and the
  presence of genre information as such. A lead that is not tested here: the two losses
  go through one AdamW and one clipping. The genre gradient on the encoder is 1.1 to 1.4
  times the instrument gradient in norm and nearly orthogonal to it (part 3), so it enters
  the normalisation of every step; by those norms the instrument's part of a step would
  shrink to 0.6–0.7 at × 1, 0.94 at × 0.3 and 0.26 at × 3 (computed, not measured), the
  shape the training loss and the cost have over the strengths of the gradient. Pooling
  layer and head of the instrument task are not shared and keep their step, which would
  fit "lower validation score at the same training loss". Whether the cost comes from this
  coupling or from what the genre teaches the encoder needs training runs (separate
  optimiser statistics per task; shuffled genre labels; B1 with a smaller encoder step);
  these are 9h, below.
- Limits: linear probes on the first window; 2,000 test scores at window level, 3,826 test
  parts with a known family (965 of them the largest of their window); families of
  program-0 tracks with a non-piano name are left out; the saved checkpoint of a joint
  model is its best epoch for the mean of the two validation scores; no correction on the
  fold tests of this block except in 9f2.

*9h, a training test of that lead: the shared optimiser, or what the genre loss teaches the
encoder? (36 runs; no pretraining; new folds 2–7, two seeds per fold; baselines: B1 and B3
of the seventh round.)* Tests, rule and predictions were written down before the runs
existed; exploratory, one Holm family of six. Scripts `attr9h_runs.txt`,
`run_attr9h_chain_shared.sh`, `run_attr9h_analysis.sh`, `crossfit_attr9h_tests.py`; tables
in `results/diagnostics/attr9/crossfit_attr9h.md`. Three configurations:

- *B3, one AdamW per task* (`--sep-opt`). The two losses are differentiated separately,
  clipped separately and stepped by their own optimiser, so the encoder has one set of Adam
  statistics per task and the genre gradient no longer enters the normalisation of the
  instrument's step. The genre loss trains the encoder as before.
- *B3, genre labels shuffled* (`--shuffle-genre-labels`). The genre labels of the training
  scores are permuted over the scores once. A genre loss still goes through the same
  optimiser into the encoder, but its labels say nothing about the score.
- *B1, encoder learning rate × 0.6* (`--enc-lr-scale 0.6`). The instrument-only model with
  the smaller encoder step that the gradient norms of part 3 predict for B3; no genre loss.

Rule: "shared optimiser" if H1 is above zero (Holm) and at least half of the cost on these
folds, and H4 is below zero (Holm); "genre content" if H3 is above zero (Holm) and at least
half of the cost, and the interval of H1 includes zero; otherwise "mixed". H5 below zero
(Holm) and at least half of the cost: the smaller step alone is enough for a loss of this
size.

| | Comparison (instrument macro-AP unless noted) | Estimate | 95% interval | p | Holm | Overlap p | Folds above zero |
|---|---|---|---|---|---|---|---|
| H1 | B3, one AdamW per task − B3 | +0.0047 | [+0.0021, +0.0074] | 0.0057 | 0.023 | 0.018 | 6 of 6 |
| H2 | B3, one AdamW per task − B1 (cost left) | −0.0079 | [−0.0108, −0.0050] | 0.0009 | 0.0047 | 0.0034 | 0 of 6 |
| H3 | B3, genre labels shuffled − B3 | +0.0093 | [+0.0063, +0.0123] | 0.0005 | 0.0030 | 0.0019 | 6 of 6 |
| H4 | B3, genre labels shuffled − B1 (cost left) | −0.0033 | [−0.0061, −0.0005] | 0.028 | 0.055 | 0.069 | 0 of 6 |
| H5 | B1, encoder learning rate × 0.6 − B1 | −0.0032 | [−0.0054, −0.0009] | 0.015 | 0.045 | 0.042 | 1 of 6 |
| H6 | B3, one AdamW per task − B3, genre macro-AP (top 5) | +0.0009 | [−0.0065, +0.0083] | 0.77 | 0.77 | 0.82 | 3 of 6 |
| – | B1 − B3, the cost on these folds (not in the family) | +0.0126 | [+0.0098, +0.0154] | 0.0001 | – | 0.0003 | 6 of 6 |

- **By the rule: mixed.** Half of the cost is 0.0063. Separate optimisers bring back 0.0047
  (holds), less than half, so not "shared optimiser". Shuffled labels bring back 0.0093
  (holds), more than half, but the interval of H1 excludes zero, so not "genre content".
- With one AdamW per task a cost of 0.0079 is left (holds). With shuffled labels 0.0033 is
  left; its interval excludes zero, but it does not pass the correction (Holm p 0.055), so
  a cost left there is not established.
- The smaller encoder step alone costs 0.0032 (holds, Holm p 0.045), a quarter of the cost:
  by the rule not enough for a loss of this size.
- No change of the genre score with separate optimisers is detected (H6; the interval
  allows ±0.007).
- These numbers are not shares of the cost. They come from different interventions, do not
  add up to it (0.0047 + 0.0093 > 0.0126), and each intervention changes more than the one
  thing it is named after (limits below).

Checks of the manipulations (means over folds and seeds; no test):

| Model | Instrument training loss, epoch 1 | Last epoch | Best epoch for instruments | Genre training loss, epoch 1 | Last epoch | Genre validation macro-AP (all 10) | Genre test macro-AP (top 5) |
|---|---|---|---|---|---|---|---|
| Instrument-only B1 | 0.524 | 0.178 | 12.8 | – | – | – | – |
| B3 | 0.553 | 0.221 | 16.2 | 0.439 | 0.139 | 0.298 | 0.450 |
| B3, one AdamW per task | 0.537 | 0.186 | 14.2 | 0.433 | 0.126 | 0.298 | 0.451 |
| B3, genre labels shuffled | 0.555 | 0.210 | 14.6 | 0.480 | 0.333 | 0.127 | 0.234 |
| B1, encoder learning rate × 0.6 | 0.549 | 0.218 | 16.2 | – | – | – | – |

- × 0.6 does what it was meant to: the instrument training loss of that B1 ends where B3's
  does (0.218 against 0.221; B1 0.178). The case in which H5 could say nothing (a training
  loss that stays at the level of B1) did not occur.
- The shuffled labels are hardly fitted (genre training loss 0.333 at the end against
  0.139) and the genre scores are far below B3's (0.127 against 0.298 on validation).
- With one AdamW per task the genre gradient (encoder plus the task's own pooling layer and
  head) is 1.2 to 1.6 times the instrument gradient in norm (0.70 against 0.57 in epoch 1,
  0.55 against 0.36 in epoch 5, 0.65 against 0.45 in epoch 20). Clipping is rare (instrument:
  6% of the steps in epoch 1, none later; genre: 4–15%), so of the two couplings this
  configuration removes, the common clipping was seldom active in the first place.

What the checks add (post hoc, not part of the rule):

- The instrument training loss and the test cost come apart. Separate optimisers bring the
  training loss back to about that of B1 (0.186) and leave 0.0079 of the cost. Shuffled
  labels leave the training loss about where B3 has it (0.210), and 0.0033 of the cost is
  left, not established. The smaller step alone gives B3's training loss (0.218) and costs
  0.0032. So the higher instrument training loss of B3 (9d) goes with the shared optimiser,
  and a model can have it at a quarter of B3's cost. What takes away more of the cost is
  taking the information out of the genre labels: the encoder has to be trained on labels
  that belong to the scores for most of the cost to appear.
- This agrees with 9e (genre information enters the encoder; the instrument information in
  the note states falls from layer 3 upwards). It does not say what those labels change:
  9g excluded the genre read-out directions and 9f2 the pull towards the usual instruments
  of a genre. Which labels do it (classical against the rest, for one) was not tested.
- Against the predictions: "separate optimisers recover at least half" had 45% and did not
  happen; "a cost is left with shuffled labels" had 55% and is not established; "the smaller
  step costs at least half" had 30% and did not happen. Of the three readings "mixed" had
  40%, "shared optimiser" 35% and "genre content" 25%.
- Limits, written down before the runs. Shuffled labels are not a neutral control: the loss
  cannot be fitted, so its gradient differs from the real one in size and structure, and
  which scores carry a label changes too. One AdamW per task removes the common
  normalisation and the common clipping together; it also makes the update of the encoder
  larger (about 1.4 times at a first step) and lets the genre loss step further (its
  training loss ends at 0.126 against 0.139), so H1 can understate what the coupling
  costs. × 0.6 comes from the gradient norms of part 3, not from a measurement of the step.
  Six folds, two seeds, no pretraining, B3 only; the family is not corrected against the
  other families of this README. The runs shared their GPUs with another user's job under
  a memory limit (`capped_train.py`); that changes their speed, not what is computed.

*9b, an intervention on the kind of information 9a measured: an auxiliary target for the
note states (36 runs; no pretraining; new folds 2–7, two seeds per fold; baselines: B1 and B3
of the seventh round).* Designed together with 9a, before 9a had a result: if the genre
loss made the note states carry less of their part (H1), giving that information back
should shrink the cost. A linear head on the note states, used in training only and not
seen by the task heads, predicts four statistics of the part a note belongs to: mean and
standard deviation of its pitches, mean log duration, log note density (squared error on
standardised targets, weight 0.5, not tuned). The targets are computed from the input
window; no labels are involved. Three models: B3 with that target, B1 with it, and as the
control B3 with the same four statistics of the whole window. Tests, rule and predictions
were written down before the switches existed; exploratory, one Holm family of six.
Scripts `attr9_runs.txt`, `crossfit_attr9_tests.py`, `run_attr9_analysis.sh`,
`attr9b_posthoc.py`; tables in `results/diagnostics/attr9/crossfit_attr9.md`,
`note_probe.md` and `crossfit_attr9_posthoc.md`.

Rule: the check of the manipulation passed, A1 and A2 above zero (Holm) and A3 above zero:
"the loss of this information takes part in the cost"; A1 and A4 above zero and the
interval of A2 includes zero: "a general improvement that cannot be attributed to
sharing"; check passed and the interval of A1 includes zero: "this change is not the
bottleneck"; check failed: no reading.

| | Comparison (instrument macro-AP unless noted) | Estimate | 95% interval | p | Holm | Overlap p | Folds above zero |
|---|---|---|---|---|---|---|---|
| A1 | B3 + part statistics − B3 | +0.0340 | [+0.0287, +0.0392] | <0.0001 | 0.0001 | 0.0001 | 6 of 6 |
| A2 | (B3 + part statistics − B1 + part statistics) − (B3 − B1): change of the cost | +0.0006 | [−0.0045, +0.0057] | 0.76 | 0.76 | 0.82 | 3 of 6 |
| A3 | B3 + part statistics − B3 + window statistics | +0.0210 | [+0.0146, +0.0275] | 0.0004 | 0.0012 | 0.0015 | 6 of 6 |
| A4 | B1 + part statistics − B1 | +0.0333 | [+0.0307, +0.0359] | <0.0001 | <0.0001 | <0.0001 | 6 of 6 |
| A5 | B3 + part statistics − B3, genre macro-AP (top 5) | +0.0061 | [−0.0050, +0.0173] | 0.22 | 0.43 | 0.34 | 4 of 6 |
| A6 | B3 + part statistics − B1 | +0.0214 | [+0.0165, +0.0263] | 0.0001 | 0.0004 | 0.0004 | 6 of 6 |

- **The manipulation worked.** Read note by note as in 9a, the encoders trained with the
  part target carry the statistics of the part far better: R² of the part's register 0.93
  against 0.45 for B3 (+0.477, [+0.448, +0.506]) and of its rhythm 0.93 against 0.56
  (+0.373); for B1 with the target 0.95 and 0.96. With the window target it is the
  statistics of the window that rise (0.97 against 0.62). The auxiliary loss falls from
  0.44 to 0.05 (B3, part), 0.42 to 0.03 (B1, part) and 0.37 to 0.02 (B3, window).
- **By the rule: a general improvement that cannot be attributed to sharing.** The part
  target lifts B3 by 0.034 and B1 by 0.033 (both hold), and the cost of sharing stays where
  it was: its change is +0.0006, [−0.0045, +0.0057]. With the target, B1 is still 0.0120
  above B3 ([+0.0082, +0.0157]; post hoc, uncorrected), against 0.0126 without it.
- So H1 is not the answer in this form either, in agreement with 9a: note states that carry
  much more of their part do not make the genre loss cost less. The question of the round
  stays where 9h left it.
- What the target does for the instrument task by itself is the largest gain of any change
  we tried without pretraining. It is tied to the part: the same head with the statistics
  of the window gains less (A3 +0.021, holds), though it gains too (+0.013 over B3, level
  with B1 at +0.0003; post hoc). B3 with the part target is 0.021 above the plain B1 (A6,
  holds): a shared model above the single-task baseline on instruments. No change of its
  genre score is detected (A5; the interval allows −0.005).
- Post hoc, uncorrected (`crossfit_attr9_posthoc.md`). Against part-level pooling on the
  same folds: B3 with the part target is 0.011 above B4 ([+0.006, +0.016], p 0.003), and B1
  with it 0.017 above the instrument branch of B4 trained alone ([+0.013, +0.021]). All
  twelve instrument tags gain, from +0.002 for piano (AP 0.985) to +0.06 for strings and
  guitar and +0.08 for chromatic percussion. The two ways of using the parts were not
  combined.
- Against the predictions: A1 and A4 had been expected between −0.003 and +0.008, with an
  interval that includes zero at 60% and 70%; both are +0.033. A2 including zero had 75%
  and holds; A3 including zero had 70% and does not hold; A5 including zero had 80% and
  holds; a cost left against the plain B1 (A6 below zero) had 70%, and the sign is the
  other way. The check of the manipulation had 85%. The reading "general improvement" was
  not one of the two we held most likely ("not the bottleneck" or nothing detected, 65%).
- Limits: one weight of the auxiliary loss (0.5), not tuned; no pretraining, and masked-note
  pretraining may already give the encoder part of this (not tested); two seeds per fold;
  flat pooling only; the four statistics were our choice. Holm inside the family, no
  correction against the other families of this README. The runs shared their GPUs with
  another user's job under a memory limit, as in 9h.
- 9c (two more input fields: the interval and the time to the previous note of the same
  part; 36 runs, planned as the second intervention) was not run. On the shared GPUs it
  could not have finished before its cutoff and was taken out of the queue before it
  started.

*9i, which part of the genre labels: the classical column or the other nine? (24 runs; no
pretraining; new folds 2–7, two seeds per fold; baselines: B1 and B3 of the seventh round.)*
In 9h most of the cost went away when the genre labels said nothing about the score. 9i
asks which part of the real labels brings it. About 77% of the scores with a genre label
carry the tag classical (24,553 of 32,038); the other nine tags are small (soundtrack, folk, rock, pop,
electronic, jazz, rbfunksoul, worldmusic, religiousmusic). Two configurations of B3: the
genre loss covers the classical column only, or the nine other columns only
(`--genre-keep` / `--genre-drop`: the other columns are taken out of the training mask;
the head keeps its ten outputs). The loss stays the mean over the cells it covers, so
each configuration has a genre loss of the size of a task: the classical column weighs
ten times what it weighs inside B3's loss. The question is therefore whether a genre task
made of this part costs, not which piece of B3's genre gradient does the damage. Every
run records the two task gradients on the shared encoder every 50 steps. Tests, rule and
predictions were written down before the switch existed; exploratory, one Holm family of
five. Scripts `attr9i_runs.txt`, `check_attr9i.py`, `run_attr9i_chain.sh`,
`run_attr9i_analysis.sh`, `crossfit_attr9i_tests.py`; tables in
`results/diagnostics/attr9/crossfit_attr9i.md`.

Rule ("holds" = Holm p < 0.05; "includes zero" = the uncorrected 95% interval does): I4 < 0
holds, I3 includes zero and I5 < 0 holds: "the cost comes with the classical column"; the
mirror image: "with the other nine columns"; I3 < 0 and I4 < 0 both hold: "both parts cost
on their own"; I3 and I4 include zero while I1 > 0 and I2 > 0 hold: "neither part alone is
shown to cost"; anything else: not resolved. A verdict that rests on an interval including
zero is withdrawn if that configuration's genre gradient is less than half as large,
relative to the instrument gradient, as in B3.

| | Comparison (instrument macro-AP) | Estimate | 95% interval | p | Holm | Overlap p | Folds above zero |
|---|---|---|---|---|---|---|---|
| I1 | B3, genre loss without classical − B3 | −0.0008 | [−0.0042, +0.0026] | 0.58 | 0.58 | 0.68 | 2 of 6 |
| I2 | B3, genre loss on classical only − B3 | −0.0045 | [−0.0085, −0.0005] | 0.035 | 0.072 | 0.083 | 1 of 6 |
| I3 | B3, genre loss without classical − B1: cost left | −0.0134 | [−0.0158, −0.0109] | <0.0001 | 0.0001 | 0.0001 | 0 of 6 |
| I4 | B3, genre loss on classical only − B1: cost left | −0.0171 | [−0.0200, −0.0142] | <0.0001 | 0.0001 | 0.0001 | 0 of 6 |
| I5 | Classical only − without classical | −0.0037 | [−0.0067, −0.0007] | 0.024 | 0.072 | 0.061 | 1 of 6 |
| – | B1 − B3: the cost on these folds (not in the family) | +0.0126 | [+0.0098, +0.0154] | 0.0001 | – | 0.0003 | 6 of 6 |

- **By the rule: both parts cost on their own.** A genre loss on the nine columns other
  than classical costs 0.013 and one on the classical column alone 0.017 (both hold); the
  full genre loss costs 0.013 on these folds. Taking the classical column out recovers
  nothing (I1 −0.001, [−0.004, +0.003]), and so does taking the other nine out (I2
  −0.0045; the sign is towards a larger cost and it is not established after Holm). Which
  of the two costs more is not established (I5, Holm 0.07).
- So the cost is not tied to one part of the genre labels, and it does not build up tag by
  tag: one well-learned binary column brings all of it. The two costs are not shares
  (0.017 + 0.013 against 0.013). Next to 9h: labels that say nothing about the score leave
  a cost of 0.003 (not established); real labels of either part bring it in full.
- The manipulations worked. With the loss on classical only, the test AP of classical is
  0.971 (B3 0.969) and the mean AP of the other nine 0.057 (B3 0.214; outputs of an
  untrained head); without classical the other nine reach 0.208 and classical 0.856 (an
  output that was not trained; classical is 79% of the labelled test scores of these folds).
- Size and direction of the genre gradient on the shared encoder (norm relative to the
  instrument gradient; B3: its three runs on the stored split): 1.26 for B3, 1.29 without
  classical, 2.33 on classical only, so the rule on the size of the gradient does not come
  into play. The classical-only loss sends the larger gradient into the encoder (one
  column carries the weight ten have in B3), which may be why its cost tends to be the
  larger one; that was not tested. The cosine between the two task gradients is the same
  in all three: +0.02 on a batch, negative on 38–41% of the steps, +0.18 to +0.21 between
  the expected gradients. Neither part pulls against the instrument gradient.
- Instrument training loss in the last epoch: B1 0.178, B3 0.221, without classical 0.222,
  classical only 0.246; best epoch for instruments 12.8, 16.2, 16.4, 18.2.
- Against the predictions: "both parts" and "the other nine columns" had 30% each, not
  resolved 28%. I3 below zero and holding had 75% (estimate inside the predicted range);
  I1 including zero had 60% and holds. For the classical column we expected a small cost
  (between −0.008 and −0.001, 55%) and a recovery over B3 (I2 > 0, 60%): the cost is
  0.017 and the sign of I2 is the other way. Its gradient ratio above half of B3's had
  60%; it is almost twice B3's.
- Limits: the split of the tags into classical and the rest was our choice, one split; the
  classical column at ten times its weight in B3; two seeds per fold; no pretraining; the
  gradient reference for B3 comes from the stored split, not from these folds. Holm inside
  the family only. The runs shared their GPUs with another user's job under a memory
  limit, as in 9h.

### Reading

- Instruments: every model is 5–6 times chance. The pretrained B1 and B3 are above
  B0's interval; without pretraining the Transformer only ties B0.
- Genre: all models, B0 included, sit within B0's interval on the 10-genre average.
  Three very different methods landing this close suggests the labels, not the model,
  set the limit; we have not measured that limit. In a manual audit of 70 selected
  errors two raters agreed only moderately on whether the label or the model was wrong.
  They also worked differently (one with AI-assisted lookup, one by ear), so the audit
  cannot separate genre being ill-defined for these scores from the difference in
  procedure.
- **When sharing hurts:** on instruments, in every setting we could establish. The
  cost is about half as large with pretraining (−0.011 / −0.006 against −0.020 / −0.017),
  though the difference between the two costs does not survive correction. For the
  pretrained B3 the cost does not pass the correction (it excludes zero uncorrected when
  both tasks are read from one checkpoint); with part-level pooling (B4) no cost is
  detected, with or without pretraining, and without pretraining that step is tied to
  the real parts (shuffling the parts loses it, shuffling the bars does not). Without
  pretraining a B1 pair of the same total size as B2 still beats B2 / B3 on instruments,
  whether it is made smaller by depth or by width, so model size does not seem to
  account for all of it; after correction over the size controls this holds for one
  pair against B2 only. With pretraining a size-matched pair of full depth is above B2
  uncorrected and level with B3, which decides nothing. With 3% or 10% of the instrument labels no cost is detected.
  These costs are those of the two losses at equal weight. With the genre gradient on
  the shared encoder scaled to 0.3, B3 without pretraining shows no detected cost on
  instruments (−0.003 against B1; the interval allows 0.009) and a genre point estimate
  that is not lower (+0.009); tried for that one model only (mechanism part 13).
  On six new test folds (cross-fitted check; no pretraining, two seeds per fold) the
  cost of B3 is there again (−0.013, holds), and a cost of sharing is detected under
  part-level pooling as well: the joint B4 is 0.006 below its instrument branch trained
  alone (holds), half the cost of flat pooling (the difference holds). B4 as a whole is
  still 0.010 above B1 there (holds), because the part-level read-out by itself gains
  0.017. The other statements of this paragraph that could be repeated there are seen
  again as well (7d): B2 is 0.014 below B1 (holds), a B1 pair of the size of B2 is still
  0.011 above B2 (holds), and shuffling the parts of B4 loses 0.013 (holds) while
  shuffling the bars does not. Both flat-pooling costs are smaller on the new folds
  (0.013–0.014) than on the stored test set (0.017–0.020).
- **Why it hurts (post hoc, mechanism subsection):** because the genre loss trains the
  shared encoder. A joint run in which the genre gradient is kept out of the encoder
  recovers +0.013 on instruments (holds after correction) and shows no detectable cost
  against B1, so joint training as such is not the cause; on the six new folds of the
  cross-fitted check the same run recovers +0.014 (holds) and is level with B1 (+0.002,
  not detected). The same block in B2 recovers
  +0.020 without pretraining and +0.010 with it (both hold), again with no detectable
  cost against B1 (part 15). The cost grows with the
  strength of that gradient (−0.029 per tenfold, holds; none detected at 0.1 or 0.3 of
  its size, 0.047 at three times). Not through opposing gradients: we detect none, and
  removing the opposing component at every step (PCGrad) leaves the model where B3 is
  (−0.001). Not through a conflict confined to the upper layers: own upper layers
  per task do not remove the cost (top two layers: +0.005 of the 0.017, interval includes
  zero, still 0.012 below B1), and keeping the genre loss out of the middle or the top
  third of the encoder recovers nothing detectable; out of the embeddings and the two
  lowest layers it recovers about half (+0.009, uncorrected only), which does not locate
  the cost there; on five new seeds that recovery is not replicated (+0.006, interval
  includes zero), and when the genre loss trains one block only, the bottom block gives a
  cost (−0.013) and the top block a smaller one (−0.008), so more than one block can
  produce it. A shared encoder read by flat pooling keeps less of the instrument
  information and uses the parts less, but part membership is not shown to carry the
  cost: models trained without it still differ by 0.011. Letting the instrument head
  read the real parts brings the score back, and under that pooling no cost of sharing is
  detected against the same model without sharing; that the cost itself is smaller there
  is supported uncorrected only (+0.013, Holm p 0.13). On the new folds of the
  cross-fitted check a cost is detected there (−0.006, holds), and that it is smaller
  than under flat pooling holds as well (+0.006). That step needs the encoder to be
  trained with the part-level read-out: on a finished B3 encoder the same read-out
  recovers nothing detectable. What the genre loss changes in the lower layers is not
  settled. A training test of two routes (9h; the six new folds, exploratory) reads as
  mixed by its rule: with one AdamW per task instead of a shared one, B3 gets back +0.005
  of the 0.013 (holds) and a cost of 0.008 is left (holds); with the genre labels permuted
  over the training scores it gets back +0.009 (holds) and what is left (0.003) is not
  established; B1 with the smaller encoder step that the shared optimiser implies loses
  0.003 (holds). So the coupling inside the optimiser is part of it, and the larger
  recovery comes from taking the information out of the genre labels; these are not shares
  of the cost. It is not one part of the labels either (9i; same folds, exploratory): a genre
  loss on the classical column alone costs 0.017 and one on the other nine columns 0.013
  (both hold), against 0.013 for the full loss; by its rule both parts cost on their own.
- **An auxiliary target on the note states (9b; the six new folds, no pretraining,
  exploratory):** a head that makes every note state predict four statistics of its part
  (register, rhythm; computed from the input, used in training only) lifts instrument
  macro-AP by 0.033 for B1 and 0.034 for B3 (both hold) and leaves the cost of sharing
  where it was (change +0.0006, [−0.0045, +0.0057]): by its rule a general improvement, not a
  repair of what sharing costs. B3 with that target is 0.021 above the plain B1 (holds)
  with no change of the genre score detected, and 0.011 above B4 (post hoc, uncorrected).
  One weight of the auxiliary loss, not tuned, and not tried with pretraining.
- **When sharing helps:** on the stored test set we cannot establish any case. The largest gain is on genre
  with 3% of the genre labels and no pretraining (+0.02); it excludes zero only before
  the multiple-comparison correction, and it is smaller again at 1% (+0.01). With all
  labels the gain is within noise. In the mirror experiment (instrument labels scarce)
  no gain on instruments is detected either. On the non-classical test scores, where
  genre is hard, no gain is detected either. B4 without pretraining is the one shared
  model whose point estimates are above B1 on both tasks (+0.006 / +0.018); neither is
  established. Against its own genre branch trained alone it is +0.019 on genre, also
  uncorrected only.
  On the six new folds of the cross-fitted check (no pretraining) the genre gain from
  sharing is about +0.01 in each of three settings and at the edge of detection in each:
  B3 − B1 with all labels +0.008 (p = 0.0504, not detected by its rule), the joint B4
  against its genre branch trained alone +0.012 (p = 0.0491), and B3 − B1 with 3% of the
  genre labels +0.011 (p = 0.0488, three seeds per fold). The last two hold at 0.05 when
  taken alone; none of the three passes a correction over the three. On the 10-genre
  average the gain with 3% of the labels holds (+0.008, Holm p 0.010). The gain with 3%
  of the labels is not shown to be larger than with all labels (difference +0.003,
  [−0.014, +0.019]), so the hypothesis of the proposal is not supported there either.
  B4 is above B1 on instruments and on the 10-genre average (both hold; top 5
  uncorrected only), on instruments through its read-out and not through sharing.
- **Pretraining versus sharing:** at 3% of the genre labels pretraining lifts the
  genre-only model by 0.037 (holds after correction), while sharing gave +0.02 without
  pretraining (not established on the stored test set; +0.011 on the new folds of the
  cross-fitted check, p = 0.049 taken alone) and no detectable gain on top of
  pretraining. That
  pretraining *replaces* sharing is our reading; the interaction test points the same
  way but does not survive correction. Pretraining raises instrument macro-AP for every
  model, and more so with scarce instrument labels (+0.05 to +0.07 against +0.03 to
  +0.04; the difference holds after correction for B1 and for B2 at 10%). Its genre gain
  with all labels (+0.02 to +0.03) does not survive the correction, and it is not larger
  with scarce genre labels.

### Caveats

- **What can be detected.** Five seeds per model. For genre the test set (94–247
  positives for four of the five headline genres), not the number of seeds, limits what
  can be detected, to about ±0.02. "Not established" for a genre difference therefore
  means not detectable here, not shown to be zero. The cross-fitted check tests on six
  new folds (20,100 genre-labelled scores); its intervals for a genre difference are
  ±0.006 to ±0.012 wide with two or three seeds per fold and up to ±0.014 with one.
  The three primary genre gains there (about +0.01 each) sit at that limit.
- **Which p-values are corrected.** Only the 46 headline comparisons, the four follow-up
  families (interactions, mirror, pretraining gain against label fraction), the 12 B4
  tests and the 9 non-classical tests carry a Holm correction, each within its own
  family. The controls, B4 without pretraining and the single-checkpoint tests were
  corrected afterwards, each inside a family that was fixed after the comparisons had
  been run (`controls_holm.md`); they stay exploratory, and the text says which of
  their statements hold. The mechanism subsection adds three such families (12, 18 and
  18 tests); in the second one, six tests were added after the other twelve had been
  read. Its parts 7–10 add four families (8, 6, 9 and 2 tests) whose tests and decision
  rules were written down before the runs; they are exploratory as well. Parts 11–12 add
  three more on the same terms (6, 3 and 11 tests); the three estimates over all 10 seeds
  in part 11 are in no family. Parts 13–14 add two more (21 and 6 tests, three metrics
  per comparison), read by the rules written down before their runs. Part 15 adds one
  more on the same terms (30 tests). The cross-fitted check has one uncorrected primary
  test in each of three chains on the same six folds (the text says for each whether it
  passes p < 0.0167; none does) and four Holm families (12, 6, 3 and 9 tests). These
  families are not corrected against each other.
- **Cross-fitted check.** Without pretraining only; one to three seeds per fold; the
  rotations train on largely the same scores, so its tests are conditional on this
  corpus. Its comparisons were chosen after the stored-split results; the folds were
  new and the rules were written before the runs. Scores on those folds are not
  comparable with the stored test set. Three runs were repeated after running out of
  GPU memory before their first epoch (supplement 7d). The log lines "(exit 0)" written
  by our launch scripts carry no information (they print the exit code of `date`); a
  run counts as finished by the last line `DONE` of its `train.log` and a complete
  `metrics.json`, which is what the analysis scripts check.
- **Label-efficiency recipe.** The comparison holds for our training recipe only. It
  keeps the number of genre-supervised examples per epoch equal, not the number of
  updates: at 3% the genre-only B1 sees 25,582 examples per epoch, B2 / B3 about 64,700,
  and the repeated scores also carry instrument labels. A B1 matched in updates gives the
  same result at every fraction, and the repeated scores by themselves lower the
  instrument score (see Controls).
- **Low-label points may be underestimated.** There the best genre epoch is usually
  epoch 1–3 and validation runs once per epoch.
- **Mirror experiment.** Two label fractions only (3% and 10%).
- **Size controls.** Both smaller pairs match the parameter count of B2 only
  approximately (5.6M and 5.3M against 5.2M); one changes depth, the other width, and
  each pretrained one comes from its own pretraining run. They give no share of the cost
  due to size.
- **Repetition controls.** They change several things at once (repeated scores, updates
  per epoch, schedule length, loss weights), so they show that the recipe is sufficient
  for the drop of the other task's score, not which part causes it.
- **Error analysis** is descriptive (LRAP on seed-averaged predictions, no tests); LRAP
  on the classical-only subset rewards always answering classical. The non-classical
  subset was chosen after seeing that analysis.
- **B4** was added after the main study. Parts and bars were shuffled separately only
  without pretraining; the pretrained control shuffles both together.
- **Mechanism analyses** are post hoc: B4 existed before them. Input ablation, probes, CKA
  and gradients are descriptive (no tests; gradients on 3 seeds), and the ablations take
  the test scores outside the training distribution. They support a reading of the cost;
  they do not establish its cause. Sharing only the lower layers was tried without
  pretraining only, and for K = 2, 4, 5. Parts 7–10 are without pretraining and on the
  instrument metric only; three ways of cutting the encoder and three read-outs were
  tried, and the read-outs sit on the saved checkpoints (best mean validation score).
  The same holds for parts 11–12. The replication in part 11 has five seeds, and its
  interval is too wide to exclude a recovery of the size first seen. Part 12 failed the
  check of its procedure and is reported without a verdict. Parts 13–14 are for B3
  without pretraining only. The factor of part 13 rescales the genre gradient on the
  encoder, not the loss weight, and is not the genre's share of the update; three new
  levels were tried, and "no cost detected" at × 0.3 leaves room for a cost of 0.009 on
  instruments and a loss of 0.008 on genre. PCGrad was tried in one form (whole encoder,
  per step). Part 15 is for B2, without and with pretraining, on the five seeds of the
  main table; its control returns to B1 by construction, and the pretrained B3 and B4
  were not tried.
- **Pooling weights**: first window, no tests.
- **Genre labels.** Whether label quality sets the genre ceiling is not measured. The
  manual audit covers 70 selected errors and two raters who worked differently (one with
  AI-assisted lookup, one by ear) and agree only moderately (kappa 0.24–0.43). That fits
  genre not being well defined for these scores, but the low agreement may also come from
  the two procedures; it does not say how many labels are wrong.
- **Tuning.** The fine-tuning learning rate was chosen on one B3 run only.
- **B0.** A single run; its test predictions were not saved, so it is not part of the
  paired tests.

Earlier versions: v1 scored 0.694 / 0.674 / 0.684 on instruments and 0.269 / 0.292 /
0.281 on 10-genre macro-AP (B1 / B2 / B3); B0 with velocity scores 0.743 / 0.281. Raw
summaries per sweep are in `results/*/summary.txt`.

Figures: [`poster/figures/`](poster/figures/), drawn from `results/` by
`python scripts/make_poster_figures.py` (numpy, matplotlib). `python
scripts/build_poster.py --template <course template>.pptx` puts them on the course poster
template (python-pptx, Pillow; the template is a course hand-out and not in git). The
poster covers the results up to part 10 of the mechanism subsection.

The poster as presented (48 × 36 in) is
[`poster/ECE661_poster_group34_48x36.pdf`](poster/ECE661_poster_group34_48x36.pdf), with
the same page as `.png` and `.pptx`; its figures are in
[`poster/figures_48x36/`](poster/figures_48x36/). The commands that make the figures and
the page in this size are at the top of the two scripts.

## AI assistance

Generative AI tools were used for literature and dataset search, planning, and for
writing and running the code in this repository. In the genre-label audit an AI assistant
looked up the background of the pieces and drafted the reasons for one of the two raters;
the verdicts are the rater's, made after listening. Team members review the code and
results; the final report carries the full disclosure required by the course.

## License

Our code and result files are released under the MIT License ([`LICENSE`](LICENSE)). Not
covered: the course's poster template, on which the poster is laid out, and PDMX, the
data set, which is not in this repository and is distributed by its authors under its own
terms.
