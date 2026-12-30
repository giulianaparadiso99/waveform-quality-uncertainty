# Notebooks

The pipeline runs as a sequence of notebooks. Every parameter is read from `configs/default.yaml`; the notebooks hold no
settings of their own. The code they call is in the `wqu` package (`src/wqu/`).

## Overview

| Notebook | Purpose | Reads | Writes |
|---|---|---|---|
| `01_data_loading_exploration` | Metadata of the two classes, univariate separation of the classes, structure of events and stations, inspection of the waveforms (length, zero padding, gaps, spectra) | ESM25 metadata; traces of `waveforms.source` | `outputs/figures/01_exploration`, `outputs/tables/01_exploration`; the development subset in `data/dev_subset/` on first use |
| `02_preprocessing` | Choice of the analysis window and of the anchoring method on the development subset; spectrogram and scalogram of example records; decibel floor | Development subset | `outputs/*/02_preprocessing`; features of the development subset in `data/processed/dev_subset/` |
| `02b_preprocessing_full` | Spectrograms and scalograms of all ESM25 records, with the window placement of `preprocessing.window.placement` | Full SeisBench datasets | `data/processed/seisbench/[<placement>/]features.h5` and `records.csv` |
| `02c_time_masks` | Time bins of every record that contain recorded data (needed with `model.time_masking: true`) | Feature file, traces | `time_masks.h5` next to the feature file |
| `02d_obspy_features` | Images in the style of Shalabi et al. (ObsPy spectrogram, 64 x 64; settings in `preprocessing.obspy_spectrogram`) and check of the configured network on them | Full SeisBench datasets | `data/processed/seisbench/obspy/<settings>/features.h5`, `records.csv`, `excluded_records.csv` |
| `02e_obspy_goodmp` | Same images as 02d with the good records from the manually processed acceleration of ESM25GoodMP, read from the SeisBench server (`good_source: mp`); the bad images are copied from the 02d file | 02d feature file, remote ESM25GoodMP | `data/processed/seisbench/obspy/<settings>_goodmp/features.h5` |
| `03_split` | Training/validation split grouped by event and stratified by label | ESM25 metadata | `data/splits/esm25_train_validation.csv`, `outputs/tables/03_split` |
| `04_model_check` | Architecture, number of parameters, training speed, MC dropout and Grad-CAM mechanics on an untrained network | Features of the development subset | `outputs/*/04_model` |
| `05_training` | Training of one model and MC dropout predictions on the validation set | Feature file, time masks, split | `runs/<representation>_<date>_<time>/` |
| `06_evaluation` | Metrics, confusion matrices, reliability diagram, error detection by uncertainty, rejection curves | Validation predictions of a run | `<run>/evaluation/` |
| `07_explanation` | Grad-CAM by prediction category, mean maps and profiles, single records, confident errors, padding checks | Run, feature file, traces | `<run>/explanation/` |
| `08a_fold_choice` | Learning curve and choice of the number of folds k of the search | Feature file, time masks, split | `runs/learning_curve/<variant>/` |
| `08_hyperparameter_search` | Optuna search with k-fold cross-validation; out-of-fold MC dropout predictions of the best trial | Feature file, time masks, split | `runs/search/<study>/` |
| `09_goodmp_check` | Size of the ESM25 files on the SeisBench server, metadata of ESM25GoodMP (manually processed good records) and its match with ESM25GoodCV, before downloading it | Remote server, ESM25 metadata | `data/goodmp/metadata.csv` |
| `10_record_selection` | Network, channel and orientation codes of the records; records kept by `training.record_selection` (selection of Shalabi et al.) after each criterion; metrics of the replication run on the selected validation records | 02d records, validation predictions of the replication run | nothing (tables shown in the notebook) |
| `11_shalabi_png_export` | Images of 02d written as the PNG files read by the code of Shalabi et al. (one 8-bit grey-level PNG per component, `GoodQuality/GQ_HNE_<index>.png`), to run their training code on our data | 02d feature file | `data/shalabi_png/<image settings>/Pipeline/` |
| `12_shalabi_flatfile` | ESM flatfile downloaded with the query of the preprocessing script of Shalabi et al. (needs internet): pool of records per class, channel and date, match with ESM25, labels of the records in both | ESM flatfile web service, ESM25 metadata | `data/esm_flatfile/` (flatfile, ESM25 records of the pool) |
| `13_esm_eventdata_check` | A few records per class downloaded from the ESM event-data service as in the script of Shalabi et al. (needs internet and `pyasdf`), compared with ESM25: rate, duration, samples and images | ESM event-data service, ESM25 traces, 02d images, records of 12 | `data/esm_eventdata/` (downloaded files) |
| `14_staged_figures_lanczos` | Figure images computed in saved stages (crops, then every image step) on validation records of the figure run: our chain (grey, bilinear 64) against the chain of Shalabi et al. (LANCZOS 540, grey, bilinear 64); image differences and predictions of the trained network | ESM25 traces, 02d images, run trained on the figure images | `data/staged_figures/<image settings>/` (crops and outputs of every step) |
| `15_feature_file_check` | Scan of every feature file for rows never written (data lost in a run stopped abruptly, before the fix of the write order); blocks of consecutive rows; repair by running again the notebook that wrote the file (02b, 02d, then 02e) | Feature files under `preprocessing.output_dir` | none |
| `16_lanczos_training_effect` | Effect of the LANCZOS step on a network trained with the code of Shalabi et al.: 64 x 64 images of the 2000 records of notebook 14, with and without the step, exported in their layout; their 10 folds x 3 seeds per chain (run with `scripts/run_shalabi_cross_validation.py`); paired differences of the test metrics | Stages of notebook 14, patched code of Shalabi et al. | `data/shalabi_png/lanczos_effect/<chain>/`, `data/shalabi_runs/lanczos_effect/<chain>/seed<seed>/` |
| `17_shalabi_chain_variants` | Three variants of the chain of Shalabi et al. trained with their code and compared in pairs with the reference chain of notebook 16: B LANCZOS 540 of the whole figure then their crop (as in their notebook on the INSTANCE data); C the same with the `gray` colour scale; D jet without the blank bands of ObsPy (`figure_time_limits: windows`) | Records and stages of notebook 14, runs of notebook 16, patched code of Shalabi et al. | `data/staged_figures/<variant>/`, `data/shalabi_png/lanczos_effect/<chain>/`, `data/shalabi_runs/lanczos_effect/<chain>/seed<seed>/` |
| `18_record_twins` | Twins of the ESM records (same event at the same station or site) in the flatfile of notebook 12, events before 2024: records with twins per class, label agreement, similarity of the peak ground acceleration, share of test records with a twin in training under the random split of Shalabi et al.; the same in ESM25 | Flatfile of notebook 12, ESM25 metadata | none |
| `19_reduced_dataset_waveforms` | Traces and metadata of the 1000 + 1000 records of notebooks 14 to 17 in one local file, in the format of the development subset (readable with `waveforms.source: dev_subset`); check against ESM25 | ESM25 (SeisBench cache), records of notebook 14 | `data/waveform_subsets/reduced_2000/waveforms.h5`, `records.csv` |
| `20_esm_original_waveforms` | The 1000 + 1000 records of notebooks 14 to 17 downloaded from the ESM event-data service (resumable, with retries) and drawn at their native sampling rate with the reference chain of notebook 16; agreement with the ESM25 images per class and original rate; paired comparison original ESM against ESM25 with the code of Shalabi et al.; ESM25 drawn at its stored rate of 200 Hz, one seed (section 6); the same comparison, ESM25 at 200 Hz, on a nested extension to 2500 + 2500 records (section 7) | Records of notebook 14 and validation predictions of its run, ESM web service, patched code of Shalabi et al. | `data/esm_eventdata/`, `data/staged_figures/<variant>_esm_eventdata/`, `data/shalabi_png/lanczos_effect/esm_original/`; section 6: `data/staged_figures/<variant with stored rate>/`, `data/shalabi_png/lanczos_effect/esm25_stored_rate/`; section 7: `data/waveform_subsets/reduced_5000/records.csv`, `data/staged_figures/<variant>_esm_eventdata_reduced_5000/`, `data/staged_figures/<variant with stored rate>_reduced_5000/`, `data/shalabi_png/lanczos_effect/*_reduced_5000/` |
| `21_download_order` | Records selected in the order of the flatfile, as in the download of Shalabi et al. (all bad records and as many first good records), in two pools (events before 2024; with and without largest magnitude >= 4), against random controls: composition by year, good against bad and good in the pool against good left out per feature (Cramér's V, Kolmogorov-Smirnov), AUC of a classifier on the metadata only | Flatfile of notebook 12, ESM25 metadata, feature records of notebook 02d | none |
| `22_esm_error_comparison` | Predictions per record of the runs of notebook 20 (2000 records with ESM25 at the original rate or at 200 Hz, or the extension to 5000, `COMPARISON`), rebuilt from the saved fold models of the code of Shalabi et al. (checked against their accuracies); error rates per class (bad predicted good, good predicted bad) with paired differences, records misclassified by one version only per class and original sampling rate, and test AUC per resampling group of ESM25 (upsampled, native 200 Hz, downsampled) with paired differences between versions and between groups | Runs and exports of notebook 20, records of notebook 19, patched code of Shalabi et al. | `predictions.csv` in each run folder |
| `23_esm_labels` | Labels of ESM (processing status in the flatfile of notebook 12, present version) for the records downloaded in notebook 20, against the labels of ESM25; if they differ, exports and runs ESM25 images with ESM25 labels, ESM images with ESM25 labels and ESM images with ESM labels, and compares them | Downloads and images of notebook 20, flatfile of notebook 12, patched code of Shalabi et al. | `data/shalabi_png/lanczos_effect/esm*_common*/` |
| `24_esm_flatfile_shalabi_run` | Selection of the ESM flatfile downloaded by `scripts/download_esm_flatfile.py` as in Shalabi et al. (HNE, HNN and HNZ, events before 2024, first 22,250 records per class in download order), years and sampling rates per class, images drawn by `scripts/draw_esm_selection.py`, export and runs of their code; the same run on a random selection of the same pool and size (section 6); a random selection among the records of the ESM 2.0 metadata dump (December 2022) with their 2022 labels, and a control of the same size on the same events (section 7) | Download folder on the external disk (`records.csv`, `downloads.csv`, `waveforms/`), patched code of Shalabi et al., `data/esm_2.0/waveform.csv` (ESM 2.0 metadata) | `data/esm_flatfile/selections/`, `data/staged_figures/esm_flatfile_<selection>/`, `data/shalabi_png/esm_flatfile/<selection>/`, `data/shalabi_runs/esm_flatfile/` |

`02` and `04` are studies and checks: no later notebook needs their outputs, apart from the window and anchor chosen in
`02`, which are written by hand in the configuration.

## Order

```
01 ──> 02 ──> 02b ──> 02c ──> 03 ──> 05 ──> 06
                                  │       └──> 07
                                  ├──> 08a ──> 08 ──> 05 (best settings, 2-3 seeds)
                                  └──> 04
```

- `02c` is needed only for the network with time masking, and must be run again for every window placement.
- `02d` replaces `02b` and `02c` for the replication of Shalabi et al. (`training.representation: obspy_spectrogram`,
  `model.architecture: shalabi_inception`); it is run again for every combination of image settings.
- `10` is run before `05` when `training.record_selection` is set, to check how many records the selection keeps;
  an empty selection (the default before the replication) keeps every record and leaves the earlier runs unchanged.
- `03` is run once: the split is saved and reused by every experiment. The folds of the search (notebook `08`) are
  computed from the same file.
- `06` and `07` evaluate the run chosen with `evaluation.run` (`latest` = most recent run of
  `training.representation`).

## Settings to check before running

| Key | Used by | Meaning |
|---|---|---|
| `training.representation` | 05, 06, 07, 08a, 08 | `spectrogram`, `scalogram` or `obspy_spectrogram` |
| `training.class_weighting`, `training.standardization` | 05 | weighted or unweighted loss; standardized or stored inputs |
| `training.feature_source` | 02c, 05, 07, 08a, 08 | `seisbench` (full dataset) or `dev_subset` |
| `preprocessing.window.placement` | 02, 02b, 02c, 05, 07, 08a, 08 | `anchored`, `clamped` or `full` |
| `model.time_masking` | 02c, 05, 07, 08a, 08 | network that ignores the zero padding |
| `evaluation.run` | 06, 07 | run to evaluate |
| `search.cross_validation_folds` | 08 | number of folds k (1 = the split of `03`) |

The representation, the window placement, the time masking and the number of folds identify an experiment: the
learning curve and the search use them in their folder names (for example
`runs/search/search_scalogram_full_masked_cv3`), so a different value starts a different experiment instead of
resuming the previous one. Notebook `07` checks that the placement and the masking of the configuration are those of
the run.

## Outputs

**Training run** (`runs/<representation>_<date>_<time>/`):

| File | Content |
|---|---|
| `config.yaml` | copy of the configuration of the run |
| `normalization.npz` | per-frequency statistics of the training records |
| `history.csv` | losses and metrics of every epoch |
| `checkpoint.pt` | state at the last epoch (resuming) |
| `best_model.pt` | weights of the epoch with the lowest validation loss |
| `validation_predictions.csv` | deterministic and MC dropout predictions, uncertainty measures |
| `excluded_records.csv` | records without any recorded data (with time masking; classified bad by rule) |
| `evaluation/`, `explanation/` | outputs of notebooks `06` and `07` |

**Hyperparameter search** (`runs/search/<study>/`): `study.db` (Optuna database), one folder `trial_<number>/` per
trial with one subfolder `fold_<k>/` per fold (checkpoint, best model, history, `fold_predictions.csv`),
normalization statistics of every fold, `trials.csv`, `best_settings.json`, `best_trial_predictions.csv` and the
figures of the search.

## Resuming after an interruption

| Notebook | Behaviour |
|---|---|
| `02b` | continues from the records not yet processed |
| `02c` | starts again from the beginning (no incomplete file is left) |
| `02d` | continues from the records not yet processed |
| `05` | with `training.resume: true`, continues the most recent unfinished run from its last epoch |
| `08a` | finished runs are skipped, the interrupted one continues from its last epoch |
| `08` | finished trials and folds are kept; the interrupted trial is resumed from its last epoch after `search.grace_period_s` seconds |

Settings must not change between the sessions of one run or study.

## Approximate durations

On an Apple M-series GPU with the full traces and time masking: one training (`05`) takes about two hours (about
2.5 minutes per epoch); the Grad-CAM step of `07` about ten minutes on the validation set; `08a` five trainings; `08`
with k = 3 and 21 trials several days, depending on how many trials are pruned. Running two notebooks that use the GPU
at the same time slows both.
