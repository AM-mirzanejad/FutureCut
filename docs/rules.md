# FutureCut rule reference

Every finding is evidence to review, not a verdict. Suppress a reviewed
finding on its line with `# futurecut: ignore FC001` plus your reason.
Run `futurecut explain FC001` for the same text in the terminal.

## FC001 — zero-phase-filter-before-cut [high]

Zero-phase (non-causal) filter runs before the analysis window is cut, so samples after the decision time shape features before it.

**Fix:** Truncate at the decision time first, then filter only what you may see.

## FC002 — feature-reads-future [high]

A feature reads future values: negative shift, centered rolling window, backward fill or backward interpolation.

**Fix:** Use lags and trailing windows only; a feature at time t may use data available at t.

## FC003 — preprocessor-before-split [high]

Scaler/imputer/encoder/PCA fitted on all rows before the train/test split.

**Fix:** Split first; fit on train only, ideally inside a Pipeline.

## FC004 — resampler-before-split [high]

SMOTE/oversampling applied before the split, so synthetic neighbours of test rows enter training.

**Fix:** Resample the training fold only, inside an imblearn Pipeline.

## FC005 — feature-selection-before-split [high]

Feature selection saw the test labels before the split.

**Fix:** Select features on train only, inside a Pipeline.

## FC006 — random-split-with-groups [high]

Random split although an entity id (patient/subject/user/...) is present; the same entity lands on both sides.

**Fix:** GroupShuffleSplit / StratifiedGroupKFold with groups=.

## FC007 — threshold-from-test [high]

Operating point / threshold derived from the test set.

**Fix:** Choose the threshold on validation, lock it, touch test once.

## FC008 — test-as-validation [high]

Test set passed as eval_set/validation_data: early stopping on test is training on test.

**Fix:** Carve validation out of train.

## FC009 — fit-on-test [high]

A transformer or model is fitted on test data.

**Fix:** Fit on train, transform/predict test. Never the reverse.

## FC010 — shuffled-time-split [medium]

Shuffled split on time-stamped data; the future trains the past.

**Fix:** Split by time: shuffle=False or TimeSeriesSplit.

## FC011 — notebook-out-of-order [medium]

Notebook cells were not executed top to bottom; saved outputs may not reproduce.

**Fix:** Restart the kernel and Run All before trusting any number.

## FC012 — whole-recording-normalization [high]

Signal normalized / baseline-corrected with statistics of the whole recording before the window is cut; future samples set the scale of past features.

**Fix:** Cut at the decision time first, or estimate normalization from a causal baseline window only.

## FC013 — augmentation-before-split [high]

Data augmentation runs before the split, so augmented copies of test items enter training.

**Fix:** Split first; augment the training fold only.

## FC014 — target-encoding-on-all-data [high]

Target/mean encoding computed with groupby-transform over all rows, including held-out labels.

**Fix:** Compute encodings out-of-fold on train only; apply the mapping to test.

## FC015 — overlapping-windows-random-split [medium]

Overlapping sliding windows are then split randomly; near-identical windows land on both sides.

**Fix:** Split by recording/entity or by time before windowing, or use non-overlapping windows with a purge gap.

## FC016 — model-selection-on-test [high]

Hyperparameter search or model comparison scored on the test set.

**Fix:** Select on validation / cross-validation inside train; report test once.

## FC017 — resample-before-cut [medium]

Series resampled/interpolated over its full length before the window cut or split; interpolation kernels read future samples.

**Fix:** Cut/split first, or use causal (forward-only) resampling for features.

## FC018 — noncausal-smoothing-before-cut [high]

Centered smoothing (Savitzky-Golay, median/Wiener filter, same-mode convolution, Gaussian filter) over the full signal before the window is cut reads future samples.

**Fix:** Cut at the decision time first, or use a causal filter that only looks backward.

## FC019 — spatial-filter-fitted-on-all-data [high]

ICA/CSP/xDAWN or similar spatial filter fitted on all recordings before the split; held-out data shapes the components.

**Fix:** Fit spatial filters inside the training fold / CV pipeline.

## FC020 — point-in-time-join-from-future [high]

merge_asof with direction='forward' (or nearest) joins each row to a future record.

**Fix:** Use direction='backward' so features only join data that existed at prediction time.

## FC021 — expanding-stats-include-current-row [medium]

Expanding-window statistics include the current row; if the label is derived from the current value, the feature peeks at it.

**Fix:** Shift by one: df['x'].expanding().mean().shift(1), or use a trailing window ending yesterday.

## FC022 — preprocessing-before-cross-validation [high]

Preprocessing/resampling fitted on the full dataset before cross_val_score/GridSearchCV, so every fold's validation rows influenced the transform.

**Fix:** Put preprocessing inside a Pipeline and pass the pipeline to CV/search.

## FC023 — evaluated-on-training-data [medium]

Model scored on its own training data; the number measures memorization, not generalization.

**Fix:** Report held-out or cross-validated scores; train score is only a sanity check.

## FC024 — global-outlier-rejection-before-split [medium]

Outlier clipping/rejection thresholds computed from all rows before the split (quantile clip, z-score filter).

**Fix:** Compute clipping bounds on train only and apply them to test.

## FC025 — vectorizer-before-split [high]

Text vectorizer (TF-IDF/count) fitted before the split; vocabulary and IDF saw held-out documents.

**Fix:** Fit the vectorizer inside a Pipeline on train only.

## FC026 — oversampling-by-duplication-before-split [high]

Minority rows duplicated by concat/sample before the split, so identical copies land on both sides.

**Fix:** Split first; oversample the training fold only.

## FC027 — validation-split-shuffles-time [medium]

Keras validation_split takes the LAST rows before shuffling; with time-ordered or class-ordered data the validation set is unrepresentative, and with shuffle it leaks future into training.

**Fix:** Pass an explicit, time- or group-aware validation set.

## FC028 — feature-built-from-target [high]

A feature column is computed directly from the target/label column.

**Fix:** Remove it: at prediction time the label does not exist.

## FC029 — shuffled-kfold-ignoring-groups-or-time [high]

KFold/StratifiedKFold with shuffling while entity ids or timestamps are present and no groups= is passed; CV folds share entities / future rows.

**Fix:** Use StratifiedGroupKFold/GroupKFold with groups=, or TimeSeriesSplit for time-ordered data.

## FC030 — train-test-concatenated-for-feature-engineering [high]

Train and test concatenated before feature engineering/encoding; held-out rows shape the features.

**Fix:** Engineer features on train only; map/apply to test.

## FC031 — stacking-on-in-sample-predictions [high]

Meta-learner fitted on base models' in-sample predictions instead of out-of-fold predictions.

**Fix:** Generate meta-features with cross_val_predict (out-of-fold).

## FC032 — post-outcome-feature-name [medium]

Feature list contains post-outcome names (discharge_*, outcome, future_*, readmitted, length_of_stay...). Prove each exists at prediction time.

**Fix:** Drop post-outcome columns, or document that they are known at decision time.

## FC033 — label-horizon-without-purge [medium]

Label built from a future horizon (shift(-h)) but the split/CV has no purge gap, so training labels overlap the test period.

**Fix:** Use TimeSeriesSplit(gap=h) or purge horizon-overlapping rows at the boundary.

## DC001 — identical-rows-in-split [high]

Identical rows appear in both train and test CSVs.

**Fix:** Deduplicate before splitting; check for duplicated entities.

## DC002 — group-overlap-in-split [high]

The same entity (group column) appears in train and test.

**Fix:** Split by entity, not by row.

## DC003 — feature-determines-target [high]

A feature perfectly determines the target (or |r| >= 0.98): a label proxy leaked into the features.

**Fix:** Drop the proxy; it will not exist at prediction time in that form.

## DC004 — test-period-overlaps-train [high]

Test timestamps overlap or precede the training period.

**Fix:** Test must start after train ends for a forecasting claim.

## DC005 — near-duplicate-rows-in-split [medium]

Test rows are near-duplicates of train rows on almost every column.

**Fix:** Check duplicated entities / overlapping windows; split by entity or time.

## DC006 — conflicting-labels [medium]

Identical feature rows carry different target values across the split.

**Fix:** Resolve label conflicts and deduplicate before splitting.

## DC007 — train-test-distribution-shift [medium]

A numeric column's distribution differs strongly between train and test (PSI >= 0.25).

**Fix:** Check whether the split is representative; for time data this may be real drift — report it, do not hide it.

## DC008 — constant-or-id-like-column [low]

A column is constant or unique per row (ID-like); it cannot generalize and may encode row order/entity identity.

**Fix:** Drop constant and ID-like columns from features.

## DC009 — duplicated-correlated-features [low]

Two feature columns are near-perfectly correlated (|r| >= 0.99): one is likely derived from the other, possibly after the outcome.

**Fix:** Keep one; verify the survivor exists at prediction time.

## FC034 tainted-value-split (high)
A value produced by preprocessing fitted on all rows is renamed/copied and only then split; taint tracking follows it through aliases. Split the raw data first, then preprocess train only.

## FC035 wrapper-hides-preprocessing (high)
A local helper function hides fit_transform/filtfilt/SMOTE inside and is called before the split. Split first, then call the helper on train only, or move it into a Pipeline.

## FC036 imported-wrapper-preprocessing (high)
An imported helper defined in another project file hides preprocessing and runs before the split. Split first, then call the helper on train only.

## FC037 manual-global-statistics (medium)
Hand-rolled pandas statistics (groupby transform, fillna with global mean, qcut, frequency encoding) computed on all rows before the split; no transformer exists for name-based rules to catch. Compute statistics on train only and map them onto test.

## FC038 selection-score-reported (high)
best_score_/best_value from hyperparameter search reported as the generalization estimate, or the search objective itself uses the test set. Nested CV for the estimate, or lock the search and evaluate once on untouched test.

## FC039 early-stopping-on-test (high)
Early stopping / checkpoint / load-best-model selection driven by the test split (Keras validation_data, HF eval_dataset). Carve a validation set out of train for stopping and checkpoint selection.

## FC040 unshifted-target-rolling (high)
Rolling/expanding/EWM/cumsum over the target column without shift(1): the feature at row t includes y[t] itself. Shift the aggregate by at least one step so row t only sees the past.

## FC041 interpolate-from-future (medium)
interpolate() fills gaps from the next observed value, reading the future into past rows. Forward-fill only, or interpolate inside each split after cutting.

## FC042 seed-cherry-picking (high)
Best score over many seeds/splits reported with max(...) instead of mean and spread; best-of-K exploits noise. Report mean +/- sd over seeds, or pre-register one split.

## FC043 calibration-on-train-or-test (high)
Calibrator fitted on in-sample training predictions (cv='prefit') or directly on test labels. Calibrate with cross-fitting (CalibratedClassifierCV cv>=2) or a held-out calibration set.

## FC044 label-aware-imputation (high)
Features imputed with within-label statistics, or the target column included in the imputer matrix: the answer is written into the feature. Impute from features only, fitted on train.
