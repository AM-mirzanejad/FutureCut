"""Static scanner for leakage patterns in Python code and notebooks.

Design rules:
- Never execute the scanned code.
- A finding is evidence to review, not a verdict. Every finding states the
  mechanism and a concrete fix.
- Prefer silence over noise: correct pipelines must stay clean.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from .findings import Finding
from .rules import RULES

ZERO_PHASE = {"filtfilt", "sosfiltfilt"}
PREPROCESSORS = {
    "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler",
    "SimpleImputer", "KNNImputer", "PCA", "OneHotEncoder", "OrdinalEncoder",
    "TargetEncoder", "PolynomialFeatures", "Normalizer",
    "QuantileTransformer", "PowerTransformer", "FunctionTransformer",
}
RESAMPLERS = {
    "SMOTE", "SMOTENC", "SMOTEENN", "SMOTETomek", "ADASYN",
    "RandomOverSampler", "RandomUnderSampler", "BorderlineSMOTE",
}
VECTORIZERS = {"TfidfVectorizer", "CountVectorizer", "HashingVectorizer"}
SELECTORS = {
    "SelectKBest", "SelectPercentile", "SelectFromModel", "RFE", "RFECV",
    "VarianceThreshold", "mutual_info_classif", "chi2", "f_classif",
}
GROUP_HINTS = (
    "patient_id", "patientid", "subject_id", "subjectid", "user_id",
    "customer_id", "session_id", "hospital_id", "device_id", "group_id",
    "record_id", "stay_id", "admission_id",
)
TIME_HINTS = ("timestamp", "datetime", "event_time", "recorded_at", "date")


def _hint_in(hints, text: str):
    """Word-boundary hint match: 'date' must not match validate/update."""
    for h in hints:
        if re.search(r"(?<![a-z])" + re.escape(h) + r"(?![a-z])", text):
            return h
    return None
IGNORE_RE = re.compile(r"futurecut:\s*ignore\s+([A-Z]{2}\d{3})")
SMOOTHERS = {"savgol_filter", "medfilt", "wiener", "gaussian_filter1d", "uniform_filter1d"}
SPATIAL = {"ICA", "FastICA", "CSP", "XDAWN", "xDAWN", "ERPCovariances", "TangentSpace"}
SEARCHERS = {"GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV", "OptunaSearchCV"}
AUGMENT_RE = re.compile(r"(augment|jitter|time_warp|mixup|add_noise|window_slice)", re.I)
WINDOW_RE = re.compile(r"(sliding_window|create_windows|make_windows|extract_windows|windowed)", re.I)


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _receiver_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return func.value.id
    return ""


def _arg_names(node: ast.Call) -> list[str]:
    names: list[str] = []
    for arg in list(node.args) + [kw.value for kw in node.keywords]:
        for sub in ast.walk(arg):
            if isinstance(sub, ast.Name):
                names.append(sub.id)
    return names


def _keyword(node: ast.Call, name: str):
    for kw in node.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _is_true(node) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _is_false(node) -> bool:
    return isinstance(node, ast.Constant) and node.value is False


LEAK_PRIMITIVES = {"fit_transform", "fit_resample", "filtfilt", "sosfiltfilt"}


def collect_wrappers(source: str) -> set[str]:
    """Names of functions whose body hides a leak primitive.

    A wrapper like ``def prep(df): return scaler.fit_transform(df)`` makes
    the call site look innocent; knowing the name lets the scanner flag
    calls that run before the split, including from other files.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    wrappers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and _call_name(sub) in LEAK_PRIMITIVES:
                    wrappers.add(node.name)
                    break
    return wrappers


class _FileScan:
    def __init__(self, path: str, source: str, line_offset: int = 0,
                 known_wrappers: set[str] | None = None):
        self.known_wrappers = known_wrappers or set()
        self.path = path
        self.source = source
        self.lines = source.splitlines()
        self.offset = line_offset
        self.findings: list[Finding] = []
        self.ignored: dict[int, set[str]] = {}
        for i, line in enumerate(self.lines, start=1):
            m = IGNORE_RE.search(line)
            if m:
                self.ignored.setdefault(i, set()).add(m.group(1))
        lower = source.lower()
        self.has_evaluation = bool(re.search(
            r"train_test_split|cross_val|\.score\(|accuracy_score|"
            r"roc_auc|mean_squared|classification_report|\.evaluate\(",
            lower))
        self.has_test_score = bool(re.search(
            r"score\([^)]*test|accuracy[^\n]*test|test[^\n]*accuracy",
            lower))
        self.library_internal = (
            "/src/" in path and "/examples/" not in path
            and "/tests/" not in path)
        self.class_lines: set[int] = set()
        try:
            tree = ast.parse(source)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    end = getattr(node, "end_lineno", node.lineno)
                    self.class_lines.update(range(node.lineno, end + 1))

    def add(self, rule, severity, line, title, evidence, fix, trace=""):
        if rule in self.ignored.get(line, set()):
            return
        # Context gates from 10-project validation (precision round 2):
        # library-internal estimator code and no-evaluation demos are not
        # end-user pipelines.
        if rule in ("FC012", "FC017", "FC041") and line in self.class_lines:
            return
        if rule == "FC012" and not self.has_evaluation and len(self.lines) > 40:
            return
        if rule in ("FC003", "FC022", "FC025") and severity == "medium" \
                and not self.has_evaluation and len(self.lines) > 40:
            return
        if rule == "FC010" and "def train_test_split" in self.source:
            return  # local chronological splitter shadows sklearn name
        if rule in ("FC004", "FC030") and len(self.lines) > 40 \
                and not self.has_evaluation \
                and "train_test_split" not in self.source:
            return  # demo/gallery code, nothing evaluated downstream
        if rule in ("FC006", "FC029") and not re.search(
                r"['\"][a-z_]*_id['\"]|groupby\([^)]*_id|"
                r"\b(patient|subject|group|hospital|site|device|recording|"
                r"session_group|trial|episode|admission)_id\b",
                self.source):
            return  # *_id is a bare identifier (seed/auth), not a data column
        if rule in ("FC003", "FC001") and severity == "medium" \
                and len(self.lines) > 40 and not re.search(
                r"\.score\(|cross_val|accuracy|roc_auc|\.predict\(",
                "\n".join(self.lines[line:])):
            return  # no downstream evaluation consumes this fit
        if rule == "FC041" and not self.has_evaluation \
                and len(self.lines) > 40:
            return
        if rule == "FC002" and not self.has_evaluation \
                and len(self.lines) > 40 \
                and ("bfill" in evidence or "backfill" in evidence
                     or "interpolate" in evidence):
            return
        if rule == "FC023" and self.has_test_score:
            return  # labelled train-vs-test diagnostic
        if rule == "FC003" and severity == "medium" \
                and not self.has_evaluation and len(self.lines) > 40:
            return
        if self.library_internal and rule in (
                "FC003", "FC016", "FC037", "FC012") \
                and severity != "high":
            return
        if rule in ("FC017", "FC037") and not self.has_evaluation \
                and len(self.lines) > 40:
            return
        self.findings.append(Finding(
            rule=rule, severity=severity, path=self.path,
            line=line + self.offset, title=title, evidence=evidence, fix=fix,
            confidence=RULES.get(rule, {}).get("confidence", "high"),
            trace=trace,
        ))

    def snippet(self, line: int) -> str:
        if 1 <= line <= len(self.lines):
            return self.lines[line - 1].strip()[:160]
        return ""

    def run(self) -> list[Finding]:
        try:
            tree = ast.parse(self.source)
        except SyntaxError:
            return self.findings

        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        calls.sort(key=lambda n: (n.lineno, n.col_offset))
        split_lines = [c.lineno for c in calls if _call_name(c) == "train_test_split"]
        first_split = min(split_lines) if split_lines else None
        lower = self.source.lower()

        # Which variable names hold which kind of transformer?
        kinds: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                ctor = _call_name(node.value)
                kind = None
                if ctor in PREPROCESSORS:
                    kind = "preprocessor"
                elif ctor in RESAMPLERS:
                    kind = "resampler"
                elif ctor in SELECTORS:
                    kind = "selector"
                elif ctor in VECTORIZERS:
                    kind = "vectorizer"
                elif ctor in VECTORIZERS:
                    kind = "vectorizer"
                if kind:
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            kinds[target.id] = kind

        # FC028: feature column computed from the target column.
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                    and isinstance(node.targets[0], ast.Subscript):
                rhs = ast.dump(node.value)
                if re.search(r"'(label|target|y_true|outcome)'", rhs) \
                        and not re.search(r"'(label|target|y_true|outcome)'",
                                          ast.dump(node.targets[0])) \
                        and not re.search(
                            r"metric|loss|score|eval|stim|marker|event",
                            ast.dump(node.targets[0]).lower()) \
                        and isinstance(node.value, (ast.BinOp, ast.Call,
                                                    ast.Compare, ast.IfExp)) \
                        and re.search(
                            r"\[\s*'(label|target|y_true|outcome)'\s*\]",
                            self.snippet(node.lineno)):
                    self.add(
                        "FC028", "high", node.lineno,
                        "Feature column computed from the target column",
                        self.snippet(node.lineno),
                        "Remove it: at prediction time the label does not exist.",
                    )

        # FC032: post-outcome feature names in a feature list.
        post_outcome = ("discharge_", "outcome", "future_", "readmitted",  # futurecut: ignore FC032  # rule definition, not a feature list
                        "length_of_stay", "days_until_", "chargeback_")
        for node in ast.walk(tree):
            if isinstance(node, (ast.List, ast.Tuple)):
                names = [e.value for e in node.elts
                         if isinstance(e, ast.Constant) and isinstance(e.value, str)]
                bad = [n for n in names if n.lower().startswith(post_outcome)]
                if bad and len(names) >= 2:
                    self.add(
                        "FC032", "medium", node.lineno,
                        f"Post-outcome feature name(s) in feature list: {bad}",
                        self.snippet(node.lineno),
                        "Prove each exists at prediction time, or drop it. "
                        "Post-outcome columns are the classic illegitimate feature.",
                    )

        slice_lines = [
            n.lineno for n in ast.walk(tree)
            if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice)
        ]

        for call in calls:
            name = _call_name(call)
            line = call.lineno
            receiver = _receiver_name(call)
            args = _arg_names(call)
            kind = kinds.get(receiver)
            if kind is None and isinstance(call.func, ast.Attribute) \
                    and isinstance(call.func.value, ast.Call):
                ctor = _call_name(call.func.value)  # StandardScaler().fit_transform(X)
                if ctor in PREPROCESSORS:
                    kind = "preprocessor"
                elif ctor in RESAMPLERS:
                    kind = "resampler"
                elif ctor in SELECTORS:
                    kind = "selector"
                elif ctor in VECTORIZERS:
                    kind = "vectorizer"
                elif ctor in VECTORIZERS:
                    kind = "vectorizer"

            # FC001: zero-phase filtering before the analysis window is cut.
            if name in ZERO_PHASE:
                later_slices = [s for s in slice_lines if s > line]
                earlier_slices = [s for s in slice_lines if s < line]
                if later_slices and not earlier_slices:
                    self.add(
                        "FC001", "high", line,
                        "Zero-phase filter runs before the window is cut",
                        f"{self.snippet(line)}  (window slice follows on line {min(later_slices)})",
                        "Truncate the signal at the decision time FIRST, then filter. "
                        "filtfilt/sosfiltfilt are non-causal: samples after the cut "
                        "influence features before it.",
                    )
                elif not earlier_slices:
                    self.add(
                        "FC001", "medium", line,
                        "Zero-phase (non-causal) filter in a prediction pipeline",
                        self.snippet(line),
                        "Confirm the input was already truncated at the decision "
                        "time. If not, cut first, then filter.",
                    )

            # FC002: features that read the future.
            if name == "shift" and call.args:
                first = call.args[0]
                neg = (
                    isinstance(first, ast.UnaryOp) and isinstance(first.op, ast.USub)
                ) or (isinstance(first, ast.Constant) and isinstance(first.value, (int, float)) and first.value < 0)
                if neg:
                    self.add(
                        "FC002", "high", line,
                        "Negative shift pulls future values into the present row",
                        self.snippet(line),
                        "Use a positive lag, or move this column to the label side. "
                        "A feature at time t may only use data available at t.",
                    )
            if name == "rolling" and _is_true(_keyword(call, "center")):
                self.add(
                    "FC002", "high", line,
                    "Centered rolling window reads future samples",
                    self.snippet(line),
                    "Drop center=True so the window ends at the current row.",
                )
            if name == "interpolate":
                direction = _keyword(call, "limit_direction")
                if isinstance(direction, ast.Constant) and direction.value in ("both", "backward"):
                    self.add(
                        "FC002", "medium", line,
                        "Interpolation fills gaps from future values",
                        self.snippet(line),
                        "Use forward-fill / limit_direction='forward' for features "
                        "that must exist at prediction time.",
                    )
            if name == "bfill" or (
                name == "fillna"
                and isinstance(_keyword(call, "method"), ast.Constant)
                and _keyword(call, "method").value in ("bfill", "backfill")
            ):
                self.add(
                    "FC002", "high", line,
                    "Backward fill copies future values into the present row",
                    self.snippet(line),
                    "Forward-fill instead: at prediction time the future value "
                    "does not exist yet.",
                )

            # FC003/FC004/FC005: fitting on all data before the split.
            fit_like = name in ("fit", "fit_transform", "fit_resample")
            if fit_like and kind and first_split is not None and line < first_split:
                rule = {"preprocessor": "FC003", "resampler": "FC004",
                        "selector": "FC005", "vectorizer": "FC025"}[kind]
                label = {
                    "preprocessor": "Preprocessor fitted before the train/test split",
                    "resampler": "Resampler applied before the train/test split",
                    "selector": "Feature selection run before the train/test split",
                    "vectorizer": "Text vectorizer fitted before the train/test split",
                }[kind]
                self.add(
                    rule, "high", line, label, self.snippet(line),
                    "Split first. Fit on the training fold only, ideally inside "
                    "an sklearn/imblearn Pipeline so CV folds stay honest too.",
                )
            if fit_like and kind and first_split is None and any(
                a in ("X", "features", "data", "df") for a in args
            ):
                # No split anywhere in the file: warn, do not convict. The
                # split may live in another module.
                rule = {"preprocessor": "FC003", "resampler": "FC004",
                        "selector": "FC005", "vectorizer": "FC025"}[kind]
                self.add(
                    rule, "medium", line,
                    f"{kind.capitalize()} fitted with no split visible in this file",
                    self.snippet(line),
                    "If this fit sees held-out rows, move it after the split and "
                    "fit on train only. Ignore with '# futurecut: ignore "
                    f"{rule}' if the split happens elsewhere.",
                )

            # FC009: fitting on test data, or refitting on full X after split.
            positional = _arg_names(call)
            if name == "fit" and ("validation_data" in self.snippet(line)
                                  or "eval_set" in self.snippet(line)):
                positional = []  # FC008 covers test-as-validation
            if name == "fit" and any(
                    re.search(r"(?<![a-z])test(?![a-z])|_test$|^test_", a.lower())
                    and "test_input" not in a.lower()
                    and "test_case" not in a.lower()
                    for a in positional):
                self.add(
                    "FC009", "high", line,
                    "Model/transformer fitted on test data",
                    self.snippet(line),
                    "Fit on train, transform/predict test. Never the other way round.",
                )
            elif fit_like and kind and any(
                    re.search(r"_test$|^test_", a.lower()) for a in positional):
                self.add(
                    "FC009", "high", line,
                    "Transformer fitted on test data",
                    self.snippet(line),
                    "Fit on train, transform test. Never the other way round.",
                )

            # FC006: random split over grouped entities.
            if name == "train_test_split":
                has_groups = _keyword(call, "groups") is not None
                shuffle_off = _is_false(_keyword(call, "shuffle"))
                group_hint = _hint_in(GROUP_HINTS, lower)
                if group_hint and not has_groups and not shuffle_off:
                    self.add(
                        "FC006", "high", line,
                        f"Random split although '{group_hint}' is present",
                        self.snippet(line),
                        "Rows from the same entity land on both sides and the score "
                        "measures recognition, not generalization. Use "
                        "GroupShuffleSplit / StratifiedGroupKFold with groups=.",
                    )
                time_hint = _hint_in(
                    TIME_HINTS,
                    "\n".join(ln for ln in lower.splitlines()
                              if ("[" in ln or "column" in ln
                                  or "sort_values" in ln)
                              and not ln.strip().startswith(
                                  ("import ", "from "))))
                if time_hint and not shuffle_off and not group_hint:
                    self.add(
                        "FC010", "medium", line,
                        f"Shuffled split on time-stamped data ('{time_hint}')",
                        self.snippet(line),
                        "If rows are time-ordered, split by time (shuffle=False or "
                        "TimeSeriesSplit) so the future cannot train the past.",
                    )

            # FC012: whole-recording normalization before the window cut.
            axis_kw = _keyword(call, "axis")
            per_trial = isinstance(axis_kw, ast.Constant) \
                and axis_kw.value in (-1, 1, 2)
            if not per_trial and any(s > line for s in slice_lines) \
                    and (name in ("zscore", "detrend") or (
                name in ("mean", "std") and receiver
                and any(s > line for s in slice_lines)
                and not any(s < line for s in slice_lines)
                and re.search(rf"{re.escape(receiver)}\s*[-/]", self.snippet(line))
            )):
                self.add(
                    "FC012", "high" if any(s > line for s in slice_lines) else "medium",
                    line,
                    "Whole-recording normalization/baseline before the window cut",
                    self.snippet(line),
                    "Cut at the decision time first, or estimate mean/std from a "
                    "causal baseline window only. Whole-recording statistics let "
                    "future samples set the scale of past features.",
                )

            # FC013: augmentation before the split.
            if first_split is not None and line < first_split and AUGMENT_RE.search(name):
                self.add(
                    "FC013", "high", line,
                    "Augmentation runs before the train/test split",
                    self.snippet(line),
                    "Split first; augment the training fold only, or augmented "
                    "copies of test items enter training.",
                )

            # FC014: target encoding over all rows: groupby(...)[y].transform('mean')
            if name == "transform" and call.args and isinstance(call.args[0], ast.Constant) \
                    and call.args[0].value in ("mean", "median") \
                    and "groupby" in self.snippet(line):
                self.add(
                    "FC014", "high", line,
                    "Target/mean encoding computed over all rows",
                    self.snippet(line),
                    "Compute encodings out-of-fold on train only and map them "
                    "onto test; groupby-transform embeds held-out labels.",
                )

            # FC015: overlapping windows + random split.
            if WINDOW_RE.search(name) and first_split is not None and line < first_split:
                self.add(
                    "FC015", "medium", line,
                    "Sliding windows created before a random split",
                    self.snippet(line),
                    "If windows overlap, near-identical windows land on both "
                    "sides. Split by recording/entity or time before windowing, "
                    "or purge a gap around the boundary.",
                )

            # FC016: model/hyperparameter selection scored on test or full data.
            if name in ("cross_val_score", "cross_validate") and not any(
                "train" in a.lower() for a in args
            ) and first_split is not None and line > first_split \
                    and any(a in ("X", "df", "data", "features", "X_all")
                            for a in args) \
                    and "Pipeline" not in self.snippet(line) \
                    and "nested" not in self.source.lower() \
                    and not re.search(r"TimeSeriesSplit|RepeatedKFold|"
                                      r"StratifiedKFold|GroupKFold",
                                      self.snippet(line)) \
                    and "TimeSeriesSplit" not in self.snippet(line):
                self.add(
                    "FC016", "medium", line,
                    "Cross-validation run on the full dataset after splitting",
                    self.snippet(line),
                    "Run CV inside the training set only; CV over all rows "
                    "includes the held-out test rows in selection.",
                )
            if name == "score" and any("test" in a.lower() for a in args) \
                    and receiver.lower().startswith(("grid", "search", "cv", "best")):
                self.add(
                    "FC016", "high", line,
                    "Model selection scored on the test set",
                    self.snippet(line),
                    "Select on validation/CV inside train; report test once.",
                )

            # FC017: resampling/interpolation over the full series before cut/split.
            if name in ("resample", "interp", "interp1d") and (
                (first_split is not None and line < first_split)
                or any(s > line for s in slice_lines)
            ):
                self.add(
                    "FC017", "medium", line,
                    "Series resampled/interpolated before the cut/split",
                    self.snippet(line),
                    "Interpolation kernels read future samples. Cut/split first, "
                    "or use causal forward-only resampling for features.",
                )

            # FC018: centered smoothing before the window cut.
            if name in SMOOTHERS or (
                name == "convolve"
                and isinstance(_keyword(call, "mode"), ast.Constant)
                and _keyword(call, "mode").value == "same"
            ):
                later = [s for s in slice_lines if s > line]
                earlier = [s for s in slice_lines if s < line]
                if later and not earlier:
                    self.add(
                        "FC018", "high", line,
                        "Centered smoothing over the full signal before the window cut",
                        self.snippet(line),
                        "This smoother reads future samples around every point. "
                        "Cut at the decision time first, or use a causal filter.",
                    )

            # FC019: spatial filters (ICA/CSP/...) fitted before the split.
            if fit_like and isinstance(call.func, ast.Attribute) \
                    and isinstance(call.func.value, ast.Call) \
                    and _call_name(call.func.value) in SPATIAL \
                    and first_split is not None and line < first_split:
                self.add(
                    "FC019", "high", line,
                    "Spatial filter (ICA/CSP/...) fitted on all data before the split",
                    self.snippet(line),
                    "Fit spatial filters inside the training fold/CV pipeline; "
                    "held-out recordings must not shape the components.",
                )

            # FC020: point-in-time join reading the future.
            if name == "merge_asof":
                direction = _keyword(call, "direction")
                if isinstance(direction, ast.Constant) and direction.value in ("forward", "nearest"):
                    self.add(
                        "FC020", "high", line,
                        f"merge_asof direction='{direction.value}' joins future records",
                        self.snippet(line),
                        "Use direction='backward' so each row only joins data "
                        "that existed at prediction time.",
                    )

            # FC021: expanding statistics include the current row.
            if name in ("mean", "std", "sum", "min", "max") \
                    and "expanding()" in self.snippet(line) \
                    and "shift" not in self.snippet(line):
                self.add(
                    "FC021", "medium", line,
                    "Expanding-window statistic includes the current row",
                    self.snippet(line),
                    "Add .shift(1) so the feature at time t uses only data "
                    "before t.",
                )

            # FC022: preprocessing fitted before CV/search on full data.
            if fit_like and kind and not any(
                "train" in a.lower() for a in args) and any(
                _call_name(c) in ("cross_val_score", "cross_validate",
                                  "GridSearchCV", "RandomizedSearchCV")
                and c.lineno > line for c in calls
            ) and first_split is None:
                self.add(
                    "FC022", "high", line,
                    "Preprocessing fitted on full data before cross-validation",
                    self.snippet(line),
                    "Put preprocessing inside a Pipeline and pass the pipeline "
                    "to CV/search, so each fold refits on its train part only.",
                )

            # FC023: scored on training data.
            if name == "score" and any("train" in a.lower() for a in args):
                self.add(
                    "FC023", "medium", line,
                    "Model scored on its own training data",
                    self.snippet(line),
                    "Report held-out or cross-validated scores; a train score "
                    "measures memorization.",
                )

            # FC024: global quantile clipping before split.
            if name == "clip" and "quantile" in self.snippet(line) \
                    and first_split is not None and line < first_split:
                self.add(
                    "FC024", "medium", line,
                    "Outlier clipping bounds computed from all rows before the split",
                    self.snippet(line),
                    "Compute clipping bounds on train only; apply to test.",
                )

            # FC026: duplication oversampling before split.
            if name == "concat" and first_split is not None and line < first_split \
                    and re.search(r"minority|oversampl|upsampl|duplicate", lower):
                self.add(
                    "FC026", "high", line,
                    "Oversampling by duplication before the split",
                    self.snippet(line),
                    "Split first; oversample the training fold only, or "
                    "identical copies land on both sides.",
                )

            # FC027: Keras validation_split.
            if name == "fit" and _keyword(call, "validation_split") is not None \
                    and "shuffle" not in self.source[:self.source.find(
                        self.snippet(line))].lower()[-2000:]:
                self.add(
                    "FC027", "medium", line,
                    "validation_split carves validation from ordered data",
                    self.snippet(line),
                    "Pass an explicit time- or group-aware validation set; "
                    "validation_split takes the last rows before shuffling.",
                )

            # FC029: shuffled KFold ignoring groups/time.
            if name in ("KFold", "StratifiedKFold") and _is_true(_keyword(call, "shuffle")):
                hint = _hint_in(GROUP_HINTS + TIME_HINTS, lower)
                if hint:
                    self.add(
                        "FC029", "high", line,
                        f"Shuffled {name} although '{hint}' is present",
                        self.snippet(line),
                        "Use StratifiedGroupKFold/GroupKFold with groups=, or "
                        "TimeSeriesSplit for time-ordered data.",
                    )

            # FC030: train+test concatenated for feature engineering.
            if name == "concat" and any("train" in a.lower() for a in args) \
                    and any("test" in a.lower() for a in args):
                self.add(
                    "FC030", "high", line,
                    "Train and test concatenated (feature-engineering contamination)",
                    self.snippet(line),
                    "Engineer features on train only and map/apply them to "
                    "test; concatenated frames let held-out rows shape features.",
                )

            # FC031: stacking meta-learner on in-sample predictions.
            if name == "fit" and "predict(" in self.snippet(line) \
                    and any("train" in a.lower() for a in args) \
                    and not self.snippet(line).split(".fit(")[0].rstrip().endswith(")") \
                    and any(h in _receiver_name(call).lower()
                            for h in ("meta", "stack", "blend", "level2")):
                self.add(
                    "FC031", "high", line,
                    "Meta-learner fitted on in-sample predictions",
                    self.snippet(line),
                    "Generate meta-features out-of-fold with cross_val_predict.",
                )

            # FC033: future-horizon label without purge gap.
            if name == "TimeSeriesSplit":
                gap = _keyword(call, "gap")
                horizon = re.search(r"shift\(\s*-\d+", self.source)
                if horizon and (gap is None or (isinstance(gap, ast.Constant) and gap.value == 0)):
                    self.add(
                        "FC033", "medium", line,
                        "Future-horizon label but TimeSeriesSplit has no purge gap",
                        self.snippet(line),
                        "Set gap= to the label horizon so training labels do "
                        "not overlap the test period.",
                    )

            # FC007: choosing threshold / operating point on the test set.
            if name in ("roc_curve", "precision_recall_curve") and any(
                "test" in a.lower() for a in args
            ) and re.search(r"threshold|\bthr\b|argmax|best.*cut|optimal",
                            self.source, re.I):
                self.add(
                    "FC007", "high", line,
                    "Operating point derived from the test set",
                    self.snippet(line),
                    "Pick the threshold on validation data, lock it, then touch "
                    "test exactly once for reporting.",
                )

            # FC008: test set used for early stopping / validation.
            for kw_name in ("eval_set", "validation_data"):
                value = _keyword(call, kw_name)
                if value is not None:
                    names = [n.id for n in ast.walk(value) if isinstance(n, ast.Name)]
                    if any("test" in n.lower() for n in names):
                        self.add(
                            "FC008", "high", line,
                            f"Test set passed as {kw_name}",
                            self.snippet(line),
                            "Early stopping on test is training on test. Carve a "
                            "validation set out of train instead.",
                        )
        self._taint_pass(tree, first_split)
        self._selection_pass(tree, first_split)
        return self.findings

    def _taint_pass(self, tree, first_split) -> None:
        """Track values produced by leak primitives through aliases.

        Direct ``fit_transform`` before the split is already FC003; this
        pass catches what renaming hides: the tainted value is assigned,
        copied, passed through a helper, and only then split.
        """
        local_wrappers = collect_wrappers(self.source)
        wrappers = local_wrappers | self.known_wrappers
        if first_split is None:
            return
        # Wrapper calls before the split.
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or node.lineno >= first_split:
                continue
            name = _call_name(node)
            if name in local_wrappers:
                self.add(
                    "FC035", "high", node.lineno,
                    f"Helper '{name}()' hides preprocessing and runs before the split",
                    self.snippet(node.lineno),
                    "The helper fits on everything it is given. Split first, "
                    "then call it on train only (or move it into a Pipeline).",
                )
            elif name in self.known_wrappers:
                self.add(
                    "FC036", "high", node.lineno,
                    f"Imported helper '{name}()' hides preprocessing and runs before the split",
                    self.snippet(node.lineno),
                    "That helper (defined in another file) fits on all rows. "
                    "Split first, then call it on train only.",
                )
        # Taint propagation through assignments, in source order.
        # Containers propagate (list/dict/concat/mutation), reassignment
        # from an untainted value sanitizes, and every tainted variable
        # remembers its provenance chain for the finding trace.
        assigns = [n for n in ast.walk(tree)
                   if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign))]
        mutations = [n for n in ast.walk(tree)
                     if isinstance(n, ast.Call)
                     and _call_name(n) in ("append", "extend", "add",
                                           "update", "insert")]
        events = sorted(assigns + mutations,
                        key=lambda n: (n.lineno, n.col_offset))
        tainted: dict[str, tuple[str, list[str]]] = {}
        for node in events:
            if node.lineno >= first_split:
                continue
            if isinstance(node, ast.Call):  # container mutation
                receiver = _receiver_name(node)
                srcs = [a for a in _arg_names(node) if a in tainted]
                if receiver and srcs:
                    tainted[receiver] = (
                        "alias", tainted[srcs[0]][1] + [receiver])
                continue
            value = node.value
            if value is None:
                continue
            origin, chain = None, []
            for sub in ast.walk(value):
                if isinstance(sub, ast.Call):
                    cname = _call_name(sub)
                    if cname in wrappers:
                        origin = "wrapper"
                        chain = [f"{cname}() line {sub.lineno}"]
                    elif cname in LEAK_PRIMITIVES and origin is None:
                        origin = "direct"
                        chain = [f"{cname} line {sub.lineno}"]
                    elif cname in ("concat", "concatenate", "hstack",
                                   "vstack", "column_stack"):
                        for arg_name in _arg_names(sub):
                            if arg_name in tainted:
                                origin = "alias"
                                chain = tainted[arg_name][1] + [
                                    f"{cname} line {sub.lineno}"]
                elif isinstance(sub, ast.Name) and sub.id in tainted:
                    origin = "alias"
                    chain = tainted[sub.id][1]
            targets = (node.targets if isinstance(node, ast.Assign)
                       else [node.target])
            for target in targets:
                if isinstance(target, ast.Subscript) and origin:
                    base = target.value
                    if isinstance(base, ast.Name):
                        tainted[base.id] = (origin, chain + [base.id])
                    continue
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name):
                        if origin:
                            tainted[sub.id] = (origin, chain + [sub.id])
                        elif isinstance(node, ast.Assign):
                            tainted.pop(sub.id, None)  # sanitizer
        if not tainted:
            return
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _call_name(node) == "train_test_split":
                for arg_name in _arg_names(node):
                    entry = tainted.get(arg_name)
                    if entry and entry[0] in ("alias", "wrapper"):
                        trace = " -> ".join(
                            entry[1] + [f"train_test_split line {node.lineno}"])
                        self.add(
                            "FC034", "high", node.lineno,
                            f"'{arg_name}' was produced by preprocessing fitted "
                            "on all rows before this split",
                            self.snippet(node.lineno),
                            "Renaming does not remove the leak: the values "
                            "already absorbed test-set statistics. Split the "
                            "raw data first, then preprocess train only.",
                            trace=trace,
                        )
                        break

    def _selection_pass(self, tree, first_split) -> None:
        """Selection-leakage and manual-statistics rules FC037-FC044."""
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        calls.sort(key=lambda n: (n.lineno, n.col_offset))
        test_hint = ("test", "holdout", "benchmark")
        target_hint = ("y", "target", "label", "sales", "outcome")  # futurecut: ignore FC032 rule definition, not a feature list

        def before_split(node) -> bool:
            return first_split is None or node.lineno < first_split

        for call in calls:
            name = _call_name(call)
            line = call.lineno
            # FC041 interpolate from the future
            if name == "interpolate":
                self.add("FC041", "medium", line,
                         "interpolate() fills gaps from future values",
                         self.snippet(line),
                         "Forward-fill only, or interpolate inside each "
                         "split after cutting.")
            # FC037 manual global statistics before split
            if before_split(call):
                if name == "transform" and "groupby" in ast.dump(call):
                    self.add("FC037", "medium", line,
                             "groupby transform over all rows before the split",
                             self.snippet(line),
                             "Compute the aggregate on train only and map "
                             "it onto test.")
                elif name == "qcut":
                    self.add("FC037", "medium", line,
                             "qcut bin edges from all rows before the split",
                             self.snippet(line),
                             "Fit bin edges on train, apply to test.")
                elif name == "fillna" and "train" not in self.snippet(
                        line).lower() and call.args and isinstance(
                        call.args[0], ast.Call) and _call_name(
                        call.args[0]) in ("mean", "median", "mode"):
                    self.add("FC037", "medium", line,
                             "fillna with a global statistic before the split",
                             self.snippet(line),
                             "Compute the fill value on train only.")
            # FC039 early stopping on test
            for kw in call.keywords:
                if kw.arg in ("validation_data", "eval_dataset", "eval_set"):
                    names = [n.id.lower() for n in ast.walk(kw.value)
                             if isinstance(n, ast.Name)]
                    consts = [str(n.value).lower() for n in ast.walk(kw.value)
                              if isinstance(n, ast.Constant)]
                    if any(h in n for n in names + consts for h in test_hint):
                        if "load_best_model_at_end" in self.source or \
                           "EarlyStopping" in self.source or \
                           "ModelCheckpoint" in self.source:
                            self.add("FC039", "high", line,
                                     "Model selection (early stopping / "
                                     "checkpoint) driven by the test split",
                                     self.snippet(line),
                                     "Carve validation out of train for "
                                     "stopping and checkpoint selection.")
            # FC043 calibration
            if name == "CalibratedClassifierCV":
                cv = _keyword(call, "cv")
                if isinstance(cv, ast.Constant) and cv.value == "prefit":
                    self.add("FC043", "high", line,
                             "CalibratedClassifierCV(cv='prefit') calibrates "
                             "on in-sample predictions",
                             self.snippet(line),
                             "Use cross-fitting (cv>=2) or a held-out "
                             "calibration set.")
            if name in ("fit", "fit_transform"):
                receiver = _receiver_name(call).lower()
                arg_names = [a.lower() for a in _arg_names(call)]
                if "calibrat" in receiver or "isotonic" in receiver:
                    if any(h in a for a in arg_names for h in test_hint):
                        self.add("FC043", "high", line,
                                 "Calibrator fitted on test labels",
                                 self.snippet(line),
                                 "Calibrate on held-out validation, never test.")
                # FC044 imputer including target
                if "imput" in receiver and any(
                        a in ("y", "target", "label") for a in arg_names):
                    self.add("FC044", "high", line,
                             "Imputer matrix includes the target column",
                             self.snippet(line),
                             "Impute from features only, fitted on train.")
            # FC044 label-aware fillna
            if name == "fillna" and "groupby" in ast.dump(call):
                dump = ast.dump(call).lower()
                if any(h in dump for h in ("target", "label", "churn",  # futurecut: ignore FC032 rule definition
                                           "outcome", "'y'")):
                    self.add("FC044", "high", line,
                             "Features imputed with within-label statistics",
                             self.snippet(line),
                             "Impute from features only, fitted on train.")
            # FC040 unshifted rolling of target
            if name in ("rolling", "expanding", "ewm", "cumsum"):
                stmt0 = self.snippet(line)
                if not re.search(r"\[\s*['\"][^'\"]+['\"]\s*\]\s*=", stmt0):
                    pass  # not a feature-column assignment: causal indicator
                dump = ast.dump(call).lower()
                if any(h in dump for h in target_hint) and \
                        "shift" not in self.snippet(line):
                    # require aggregation in same statement chain
                    stmt = self.snippet(line)
                    if any(a in stmt for a in (".mean(", ".sum(", ".max(",
                                               ".min(", ".std(")) \
                            and not re.search(
                                r"ema|rsi|macd|drawdown|indicator|plot|"
                                r"heatmap|stochastic|bollinger|trix",
                                stmt.lower()) \
                            and re.search(
                                r"\[\s*['\"][^'\"]+['\"]\s*\]\s*=",
                                stmt):
                        self.add("FC040", "high", line,
                                 "Unshifted rolling aggregate of the target "
                                 "includes the current row",
                                 stmt,
                                 "Add .shift(1) so row t only sees the past.")
        # Framework idioms: fastai valid='test', MNE raw.filter, vocab on test
        for call in calls:
            cname = _call_name(call)
            for kw in call.keywords:
                if kw.arg in ("valid", "valid_name") and isinstance(
                        kw.value, ast.Constant) and kw.value.value == "test":
                    self.add("FC008", "high", call.lineno,
                             "Test split used as validation (framework API)",
                             self.snippet(call.lineno),
                             "Validate on a held-out slice of train; "
                             "touch test once for reporting.")
            if cname == "filter" and _receiver_name(call).lower() in (
                    "raw", "epochs", "evoked") and (
                    "cross_val" in self.source or "Epochs" in self.source):
                self.add("FC001", "medium", call.lineno,
                         "Zero-phase filter on continuous recording before "
                         "epoching/CV",
                         self.snippet(call.lineno),
                         "Filter inside each fold or confirm boundary "
                         "effects cannot cross the split.")
            if cname in ("build_vocab", "fit_on_texts") and any(
                    "test" in a.lower() for a in _arg_names(call)):
                self.add("FC025", "high", call.lineno,
                         "Vocabulary fitted including test text",
                         self.snippet(call.lineno),
                         "Fit vocabulary on train text only.")
        # FC038 selection score reported / objective on test
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in (
                    "best_score_", "best_value") and re.search(
                    r"print|return|report|score\s*=|accuracy|final",
                    self.snippet(node.lineno)) and "assert" not in \
                    self.snippet(node.lineno) and not re.search(
                    r"cv score|cross.?val|best cv",
                    self.snippet(node.lineno), re.I):
                self.add("FC038", "high", node.lineno,
                         f"{node.attr} is a selection score, not a "
                         "generalization estimate",
                         self.snippet(node.lineno),
                         "Use nested CV for the estimate, or evaluate the "
                         "locked model once on untouched test.")
        # FC042 seed cherry-picking: max() over scores built with seeds
        if "random_state" in self.source and "max(" in self.source:
            for call in calls:
                if _call_name(call) == "max" and call.args:
                    arg_dump = ast.dump(call.args[0]).lower()
                    if any(h in arg_dump for h in ("score", "acc", "auc")):
                        self.add("FC042", "high", call.lineno,
                                 "Best-of-many-seeds score reported with max()",
                                 self.snippet(call.lineno),
                                 "Report mean +/- sd over seeds, or "
                                 "pre-register one split.")


def scan_source(path: str, source: str,
                known_wrappers: set[str] | None = None) -> list[Finding]:
    findings = _FileScan(path, source, known_wrappers=known_wrappers).run()
    # Per-line priority: FC008 beats FC009/FC039 duplicates; FC022 beats FC003.
    lines_with = {}
    for f in findings:
        lines_with.setdefault((f.path, f.line), set()).add(f.rule)
    findings = [f for f in findings if not (
        (f.rule in ("FC009",) and "FC008" in lines_with[(f.path, f.line)])
        or (f.rule == "FC003" and "FC022" in lines_with[(f.path, f.line)]))]
    seen, unique = set(), []
    in_tests = "/tests/" in path or "/test_" in path or path.endswith("_test.py")
    for f in findings:
        key = (f.rule, f.path, f.line, f.evidence)
        if key in seen:
            continue
        seen.add(key)
        if in_tests and f.severity == "high":
            f.severity = "medium"
            f.title += " (in test code)"
        unique.append(f)
    return unique


def scan_notebook(path: Path) -> list[Finding]:
    try:
        nb = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return []
    findings: list[Finding] = []
    counts: list[int] = []
    if not isinstance(nb, dict):
        return findings
    cells = nb.get("cells", [])
    if not isinstance(cells, list):
        return findings
    parts, cell_starts = [], []
    line_no = 1
    for idx, cell in enumerate(cells):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        count = cell.get("execution_count")
        if isinstance(count, int) and not isinstance(count, bool):
            counts.append(count)
        raw_source = cell.get("source", [])
        if isinstance(raw_source, str):
            source = raw_source
        elif isinstance(raw_source, list):
            source = "".join(s for s in raw_source if isinstance(s, str))
        else:
            source = ""
        cleaned = "\n".join(
            "" if ln.lstrip().startswith(("%", "!")) else ln
            for ln in source.splitlines()
        )
        cell_starts.append((line_no, idx))
        parts.append(cleaned)
        line_no += cleaned.count("\n") + 2
    program = "\n\n".join(parts)
    for f in scan_source(str(path), program):
        cell_idx = max((i for start, i in cell_starts if start <= f.line),
                       default=0)
        f.evidence = f"[cell {cell_idx}] " + f.evidence
        findings.append(f)
    if counts != sorted(counts):
        findings.append(Finding(
            rule="FC011", severity="low", path=str(path), line=0,
            title="Notebook cells were not executed top to bottom",
            evidence=f"execution_count order: {counts[:12]}",
            fix="Restart the kernel and Run All. Saved outputs that a fresh "
                "run cannot reproduce are not evidence.",
        ))
    return findings


def scan_path(path: Path) -> list[Finding]:
    if path.is_file():
        if path.suffix == ".py":
            return scan_source(str(path), path.read_text(encoding="utf-8", errors="replace"))
        if path.suffix == ".ipynb":
            return scan_notebook(path)
        if path.suffix == ".md":
            return scan_markdown(path)
        return []
    findings: list[Finding] = []
    skip = {".git", ".venv", "venv", "__pycache__", "node_modules", ".tox"}
    files = [c for c in sorted(path.rglob("*"))
             if not any(part in skip for part in c.parts)
             and c.is_file() and c.suffix in (".py", ".ipynb", ".md")]
    # Cross-file pass: helpers defined anywhere in the project that hide
    # a leak primitive are known wrappers in every other file.
    wrappers: set[str] = set()
    for child in files:
        if child.suffix == ".py":
            try:
                wrappers |= collect_wrappers(
                    child.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
    for child in files:
        if child.suffix == ".py":
            try:
                text = child.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            findings.extend(scan_source(
                str(child), text, known_wrappers=wrappers,
            ))
        elif child.suffix == ".ipynb":
            findings.extend(scan_notebook(child))
        else:
            findings.extend(scan_markdown(child))
    return findings


def scan_markdown(path: Path) -> list[Finding]:
    """Scan fenced ```python blocks in Markdown tutorials."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    findings: list[Finding] = []
    for match in re.finditer(
            r"```(?:python|py|\{\.python[^}]*\})\n(.*?)```", text, re.S):
        offset = text[:match.start(1)].count("\n")
        for f in scan_source(str(path), match.group(1)):
            f.line += offset
            findings.append(f)
    return findings
