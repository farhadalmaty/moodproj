"""
Group 1 - Multi-criteria adaptive model selection (lightweight route)
Management of Organizational Data, Endterm project, KBTU 2026.

Team: Amanbayev Farhad, Aitbaeva Darina, Bekturgan Leila, Ardak Aruzhan.

The script:
  1. loads NASA MDP JM1 (PROMISE / DefectData mirror),
  2. makes train / validation-A / validation-B / test splits,
  3. fits preprocessing on training data only and checks leakage,
  4. trains RF, SVM, Logistic Regression and the new method (MLPClassifier),
  5. simulates 5 %, 10 %, 20 % missing (and noisy) feature values with fixed seeds,
  6. builds the multi-criteria score S(m) = a*F1 + b*R + c*E on validation-A,
  7. fixes weights a, b, c and the band threshold tau on validation-B,
  8. replays held-out test batches (clean -> degraded -> clean) and compares
     the fixed model, the new model alone and the adaptive controller,
  9. writes a MAPE-K event log, results.json and figures.
Final test labels are used ONLY to score policies after all choices are frozen.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "JM1.arff"
OUT = ROOT / "outputs"

CONFIG = {
    "seed": 42,
    "split": {"train": 0.60, "val_a": 0.10, "val_b": 0.10, "test": 0.20},
    "degradation_levels": [0.05, 0.10, 0.20],
    "degradation_kind_main": "missing",      # MCAR missing feature values
    "noise_sigma": 0.5,                        # multiplicative log-noise for the noise check
    "degradation_seeds_val": [101, 102, 103],
    "degradation_seeds_test": list(range(1000, 1010)),
    "n_test_batches": 6,
    "acceptance_stream": [0.0, 0.0, 0.10, 0.10, 0.0, 0.0],
    "extended_stream": [0.0, 0.05, 0.10, 0.20, 0.20, 0.0],
    "tau_candidates": [0.01, 0.025, 0.04],
    "weight_step": 0.1,
    # validation-B macro-F1 differences below this are treated as ties (about the
    # seed-to-seed spread of a 130-sample batch); ties are broken by lower latency
    "f1_tie_tolerance": 0.005,
    "latency_repeats": 5,
}


# --------------------------------------------------------------------------- data
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jm1(path: Path = DATA):
    raw, _ = arff.loadarff(path)
    df = pd.DataFrame(raw)
    df["label"] = (df["label"].str.decode("utf-8") == "Y").astype(int)
    feats = [c for c in df.columns if c != "label"]
    return df, feats


def data_quality_report(df: pd.DataFrame, feats: list[str]) -> dict:
    X = df[feats]
    conflicting = int((df.groupby(feats)["label"].nunique() > 1).sum())
    # target leakage: any feature that is a near copy of the label?
    corr = X.apply(lambda s: abs(np.corrcoef(s, df["label"])[0, 1])).max()
    banned = [c for c in feats if any(k in c.lower() for k in ("bug", "defect", "label"))]
    return {
        "rows": int(len(df)), "features": len(feats),
        "defect_rate": float(df["label"].mean()),
        "missing_cells": int(X.isna().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_feature_vectors": int(X.duplicated().sum()),
        "conflicting_label_duplicates": conflicting,
        "max_abs_feature_label_corr": float(corr),
        "target_named_features": banned,
    }


def make_splits(df, feats, seed):
    s = CONFIG["split"]
    X, y = df[feats], df["label"]
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=s["test"], stratify=y, random_state=seed)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tmp, y_tmp, test_size=(s["val_a"] + s["val_b"]) / (1 - s["test"]), stratify=y_tmp, random_state=seed)
    X_va, X_vb, y_va, y_vb = train_test_split(X_val, y_val, test_size=0.5, stratify=y_val, random_state=seed)
    return {"train": (X_tr, y_tr), "val_a": (X_va, y_va), "val_b": (X_vb, y_vb), "test": (X_te, y_te)}


def cross_split_duplicates(splits) -> dict:
    keys = {k: set(map(tuple, v[0].round(6).values)) for k, v in splits.items()}
    out = {}
    for a, b in itertools.combinations(keys, 2):
        out[f"{a}&{b}"] = len(keys[a] & keys[b])
    return out


# --------------------------------------------------------------------------- models
def preprocessor():
    # log1p tames heavy-tailed size metrics; imputer + scaler are fitted on TRAIN only
    return [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())]


def build_models(seed):
    return {
        "RF": Pipeline(preprocessor() + [("clf", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, class_weight="balanced_subsample",
            n_jobs=1, random_state=seed))]),
        "SVM": Pipeline(preprocessor() + [("clf", SVC(kernel="rbf", C=1.0, class_weight="balanced",
                                                       random_state=seed))]),
        "LogReg": Pipeline(preprocessor() + [("clf", LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=seed))]),
        # NEW METHOD (not tested in Midterm I): neural network with a training-fitted scaler
        "MLP": Pipeline(preprocessor() + [("clf", MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
            max_iter=500, random_state=seed))]),
    }


def oversample(X, y, seed):
    """Random minority oversampling - used for the MLP only, because
    MLPClassifier has no class_weight option (the other models use class_weight)."""
    rng = np.random.default_rng(seed)
    pos = np.where(y.values == 1)[0]
    neg = np.where(y.values == 0)[0]
    extra = rng.choice(pos, size=len(neg) - len(pos), replace=True)
    idx = np.concatenate([neg, pos, extra])
    rng.shuffle(idx)
    return X.iloc[idx], y.iloc[idx]


def fit_models(splits, seed):
    X_tr, y_tr = splits["train"]
    models = build_models(seed)
    for name, m in models.items():
        if name == "MLP":
            m.fit(*oversample(X_tr, y_tr, seed))
        else:
            m.fit(X_tr, y_tr)
    return models


# --------------------------------------------------------------------------- degradation
def degrade(X: pd.DataFrame, rate: float, seed: int, kind: str = "missing") -> pd.DataFrame:
    """Labels are never touched. rate = share of feature cells affected."""
    if rate <= 0:
        return X.copy()
    rng = np.random.default_rng(seed)
    Xd = X.copy().astype(float)
    mask = rng.random(Xd.shape) < rate
    if kind == "missing":
        Xd = Xd.mask(mask)
    elif kind == "noise":
        factor = np.exp(rng.normal(0, CONFIG["noise_sigma"], Xd.shape))
        Xd = Xd.where(~mask, Xd * factor)
    else:
        raise ValueError(kind)
    return Xd


def missing_rate(X: pd.DataFrame) -> float:
    """MONITOR signal - computed from features only, no labels."""
    return float(X.isna().to_numpy().mean())


# --------------------------------------------------------------------------- metrics
def metrics(y, p) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, p),
        "precision_macro": precision_score(y, p, average="macro", zero_division=0),
        "recall_macro": recall_score(y, p, average="macro", zero_division=0),
        "f1_macro": f1_score(y, p, average="macro", zero_division=0),
        "defect_recall": recall_score(y, p, zero_division=0),
        "FN": int(fn), "FP": int(fp), "TP": int(tp), "TN": int(tn),
    }


def latency_ms_per_1k(model, X, repeats):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict(X)
        ts.append((time.perf_counter() - t0) * 1000 * 1000 / len(X))
    return float(np.median(ts))


def minmax(d: dict) -> dict:
    v = np.array(list(d.values()), dtype=float)
    lo, hi = v.min(), v.max()
    if hi - lo < 1e-12:
        return {k: 1.0 for k in d}
    return {k: float((x - lo) / (hi - lo)) for k, x in d.items()}


# --------------------------------------------------------------------------- knowledge (validation-A)
def score_table(models, X_va, y_va, levels, seeds, kind="missing"):
    rows = {}
    for name, m in models.items():
        f1_clean = f1_score(y_va, m.predict(X_va), average="macro")
        f1_levels = {}
        for lv in levels:
            f1_levels[lv] = float(np.mean([f1_score(y_va, m.predict(degrade(X_va, lv, s, kind)), average="macro")
                                           for s in seeds]))
        f1_deg = float(np.mean(list(f1_levels.values())))
        rows[name] = {
            "f1_clean": float(f1_clean),
            "f1_by_level": f1_levels,
            "f1_degraded_mean": f1_deg,
            "R_retained": f1_deg / f1_clean,
            "latency_ms_per_1k": latency_ms_per_1k(m, X_va, CONFIG["latency_repeats"]),
        }
    return rows


def band_scores(table, a, b, c):
    """S(m) = a*F1n + b*Rn + c*En for the two quality bands (lightweight route)."""
    Rn = minmax({m: r["R_retained"] for m, r in table.items()})
    # efficiency: lower latency is better -> use negative latency before min-max
    En = minmax({m: -r["latency_ms_per_1k"] for m, r in table.items()})
    out = {}
    for band, key in (("clean", "f1_clean"), ("degraded", "f1_degraded_mean")):
        Fn = minmax({m: r[key] for m, r in table.items()})
        out[band] = {m: a * Fn[m] + b * Rn[m] + c * En[m] for m in table}
    return out


def weight_grid(step):
    n = int(round(1 / step))
    for i in range(n + 1):
        for j in range(n + 1 - i):
            yield round(i * step, 2), round(j * step, 2), round(1 - (i + j) * step, 2)


# --------------------------------------------------------------------------- controller (MAPE-K)
@dataclass
class AdaptiveController:
    """Self-adaptive model selector.

    Monitor : missing-feature rate of the incoming batch (no labels).
    Analyze : compare with validation-selected threshold tau -> quality band.
    Plan    : look up the model with the highest S(m) for that band (knowledge base).
    Execute : switch the active model if the band changed; log the event.
    Knowledge: config, data version, score table, chosen weights, event history.
    """
    models: dict
    band_choice: dict            # {"clean": model_name, "degraded": model_name}
    tau: float
    knowledge: dict = field(default_factory=dict)
    active: str | None = None
    band: str | None = None
    log: list = field(default_factory=list)
    adaptation_count: int = 0

    def analyze(self, signal: float) -> str:
        return "degraded" if signal >= self.tau else "clean"

    def route(self, X: pd.DataFrame):
        """Stateless Monitor -> Analyze -> Plan (used for timing)."""
        signal = missing_rate(X)
        band = self.analyze(signal)
        return signal, band, self.band_choice[band]

    def predict_batch(self, X: pd.DataFrame, batch_id=None):
        t0 = time.perf_counter()
        signal = missing_rate(X)                       # Monitor
        band = self.analyze(signal)                    # Analyze
        target = self.band_choice[band]                # Plan
        prev_state = {"band": self.band, "model": self.active}
        switched = self.active is not None and target != self.active
        if self.active is None or target != self.active or band != self.band:
            if switched:
                self.adaptation_count += 1
        self.active, self.band = target, band          # Execute
        pred = self.models[target].predict(X)
        ms = (time.perf_counter() - t0) * 1000
        event = {"batch": batch_id, "trigger_missing_rate": round(signal, 4), "tau": self.tau,
                 "previous_state": prev_state, "action": "switch" if switched else "keep",
                 "new_state": {"band": band, "model": target}, "inference_ms": round(ms, 2)}
        self.log.append(event)
        return pred, event


# --------------------------------------------------------------------------- replay
def timed_ms(fn, repeats=3):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def make_batches(X, y, n, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    return [(X.iloc[ch], y.iloc[ch]) for ch in np.array_split(idx, n)]


def replay(models, controller_factory, fixed_name, new_name, X, y, stream, deg_seed, kind="missing"):
    batches = make_batches(X, y, len(stream), CONFIG["seed"])
    ctrl = controller_factory()
    rows = []
    for i, ((Xb, yb), lv) in enumerate(zip(batches, stream)):
        Xd = degrade(Xb, lv, deg_seed + i, kind)
        # one contiguous float block so that every policy is timed on identical input
        Xd = pd.DataFrame(Xd.to_numpy(dtype=float), columns=Xb.columns, index=Xb.index)
        rec = {"batch": i, "level": lv}
        # same batch WITHOUT degradation -> F1_original for the recovery formula
        rec["fixed_clean_ref"] = metrics(yb, models[fixed_name].predict(Xb))
        rec["new_clean_ref"] = metrics(yb, models[new_name].predict(Xb))
        for pol, name in (("fixed", fixed_name), ("new_alone", new_name)):
            p = models[name].predict(Xd)
            rec[pol] = {**metrics(yb, p), "ms": timed_ms(lambda: models[name].predict(Xd))}
        p, ev = ctrl.predict_batch(Xd, batch_id=i)
        ms = timed_ms(lambda: ctrl.models[ctrl.route(Xd)[2]].predict(Xd))   # monitor + plan + predict
        ev["inference_ms"] = round(ms, 2)
        rec["adaptive"] = {**metrics(yb, p), "ms": ms, "model": ev["new_state"]["model"]}
        ev["outcome_f1_macro_post_hoc"] = round(rec["adaptive"]["f1_macro"], 4)  # reporting only
        rows.append(rec)
    return rows, ctrl


def summarize(rows, policy, which):
    if policy.endswith("_clean_ref"):
        sel = [r for r in rows if r["level"] > 0] if which == "degraded" else rows
        keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "defect_recall"]
        out = {k: float(np.mean([r[policy][k] for r in sel])) for k in keys}
        out["FN"] = int(sum(r[policy]["FN"] for r in sel))
        return out
    sel = [r for r in rows if (r["level"] > 0) == (which == "degraded")] if which != "all" else rows
    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "defect_recall", "ms"]
    out = {k: float(np.mean([r[policy][k] for r in sel])) for k in keys}
    out["FN"] = int(sum(r[policy]["FN"] for r in sel))
    return out


def recovery(f1_orig, f1_deg, f1_adapt):
    loss = f1_orig - f1_deg
    return None if loss <= 0 else 100 * (f1_adapt - f1_deg) / loss


# --------------------------------------------------------------------------- main
def run(save=True, verbose=True):
    seed = CONFIG["seed"]
    np.random.seed(seed)
    OUT.mkdir(exist_ok=True)
    df, feats = load_jm1()
    dq = data_quality_report(df, feats)
    splits = make_splits(df, feats, seed)
    dq["cross_split_duplicate_vectors"] = cross_split_duplicates(splits)
    dq["split_sizes"] = {k: int(len(v[0])) for k, v in splits.items()}
    dq["split_defect_rate"] = {k: float(v[1].mean()) for k, v in splits.items()}

    models = fit_models(splits, seed)
    X_va, y_va = splits["val_a"]
    X_vb, y_vb = splits["val_b"]
    X_te, y_te = splits["test"]
    levels = CONFIG["degradation_levels"]

    # ---- knowledge base on validation-A
    table = score_table(models, X_va, y_va, levels, CONFIG["degradation_seeds_val"])
    table_noise = score_table(models, X_va, y_va, levels, CONFIG["degradation_seeds_val"], kind="noise")

    # ---- static baseline = best clean macro-F1 on validation-A among the PREVIOUS
    #      (Midterm-style) models; the MLP is the new method and is not a candidate here
    previous = ["RF", "SVM", "LogReg"]
    fixed_name = max(previous, key=lambda m: table[m]["f1_clean"])
    new_name = "MLP"

    # ---- fix weights (a,b,c) and tau on validation-B replay (never on test)
    vb_stream = [0.0, 0.05, 0.10, 0.20, 0.0, 0.10]
    candidates, cache = [], {}
    for tau in CONFIG["tau_candidates"]:
        for a, b, c in weight_grid(CONFIG["weight_step"]):
            sc = band_scores(table, a, b, c)
            choice = {band: max(s, key=s.get) for band, s in sc.items()}
            key = (tau, choice["clean"], choice["degraded"])
            if key not in cache:
                f1s, lat = [], []
                for ds in CONFIG["degradation_seeds_val"]:
                    rows, _ = replay(models, lambda: AdaptiveController(models, choice, tau), fixed_name,
                                     new_name, X_vb, y_vb, vb_stream, ds)
                    f1s.append(np.mean([r["adaptive"]["f1_macro"] for r in rows]))
                    lat.append(np.mean([table[r["adaptive"]["model"]]["latency_ms_per_1k"] for r in rows]))
                cache[key] = (float(np.mean(f1s)), float(np.mean(lat)))
            candidates.append({"tau": tau, "a": a, "b": b, "c": c, "choice": choice,
                               "val_b_f1": cache[key][0], "val_b_latency_ms_per_1k": cache[key][1]})
    # rule: keep candidates within the F1 tolerance of the best validation-B F1,
    # then pick the lowest expected latency; remaining ties -> the most balanced weights
    # (closest to a=b=c=1/3), then smaller tau
    top = max(d["val_b_f1"] for d in candidates)
    near = [d for d in candidates if d["val_b_f1"] >= top - CONFIG["f1_tie_tolerance"]]
    best = sorted(near, key=lambda d: (round(d["val_b_latency_ms_per_1k"], 3),
                                        round(sum((w - 1 / 3) ** 2 for w in (d["a"], d["b"], d["c"])), 6),
                                        d["tau"]))[0]
    tau, (a, b, c), choice = best["tau"], (best["a"], best["b"], best["c"]), best["choice"]
    distinct = {}
    for d in candidates:
        distinct.setdefault((d["tau"], d["choice"]["clean"], d["choice"]["degraded"]),
                            {"tau": d["tau"], **{f"{k}_model": v for k, v in d["choice"].items()},
                             "val_b_f1": d["val_b_f1"], "val_b_latency_ms_per_1k": d["val_b_latency_ms_per_1k"]})
    final_scores = band_scores(table, a, b, c)

    def factory():
        return AdaptiveController(models, choice, tau, knowledge={
            "config": CONFIG, "data_sha256": sha256(DATA), "weights": {"a": a, "b": b, "c": c},
            "band_choice": choice})

    # ---- held-out test replay (labels used only to score)
    results = {}
    for sname in ("acceptance_stream", "extended_stream"):
        stream = CONFIG[sname]
        per_seed, all_rows, logs = [], [], []
        for ds in CONFIG["degradation_seeds_test"]:
            rows, ctrl = replay(models, factory, fixed_name, new_name, X_te, y_te, stream, ds)
            all_rows.append(rows)
            logs.append(ctrl.log)
            s = {pol: {w: summarize(rows, pol, w) for w in ("clean", "degraded", "all")}
                 for pol in ("fixed", "new_alone", "adaptive")}
            s["adaptation_count"] = ctrl.adaptation_count
            ref_f = summarize(rows, "fixed_clean_ref", "degraded")["f1_macro"]
            ref_n = summarize(rows, "new_clean_ref", "degraded")["f1_macro"]
            s["ref_fixed"], s["ref_new"] = ref_f, ref_n
            s["loss_fixed"] = ref_f - s["fixed"]["degraded"]["f1_macro"]
            s["loss_new"] = ref_n - s["new_alone"]["degraded"]["f1_macro"]
            s["recovery_vs_fixed_pct"] = recovery(ref_f, s["fixed"]["degraded"]["f1_macro"],
                                                  s["adaptive"]["degraded"]["f1_macro"])
            s["recovery_vs_new_pct"] = recovery(ref_n, s["new_alone"]["degraded"]["f1_macro"],
                                                s["adaptive"]["degraded"]["f1_macro"])
            per_seed.append(s)
        agg = {}
        for pol in ("fixed", "new_alone", "adaptive"):
            agg[pol] = {w: {k: [float(np.mean([p[pol][w][k] for p in per_seed])),
                                float(np.std([p[pol][w][k] for p in per_seed]))]
                            for k in per_seed[0][pol][w]} for w in ("clean", "degraded", "all")}
        for ref, pol in (("fixed", "fixed"), ("new", "new_alone")):
            rec = [p[f"recovery_vs_{ref}_pct"] for p in per_seed if p[f"recovery_vs_{ref}_pct"] is not None]
            agg[f"recovery_vs_{ref}_runs_with_positive_loss"] = len(rec)
            # recovery on seed-averaged F1 (the per-seed ratio is unstable when the loss is tiny)
            f_orig = float(np.mean([p[f"ref_{ref}"] for p in per_seed]))
            f_deg = float(np.mean([p[pol]["degraded"]["f1_macro"] for p in per_seed]))
            f_ad = float(np.mean([p["adaptive"]["degraded"]["f1_macro"] for p in per_seed]))
            agg[f"recovery_vs_{ref}_pct"] = recovery(f_orig, f_deg, f_ad)
            agg[f"recovery_inputs_vs_{ref}"] = {"F1_original": f_orig, "F1_degraded": f_deg, "F1_adapted": f_ad}
            agg[f"f1_loss_{ref}"] = [float(np.mean([p[f"loss_{ref}"] for p in per_seed])),
                                     float(np.std([p[f"loss_{ref}"] for p in per_seed]))]
        agg["adaptation_count"] = float(np.mean([p["adaptation_count"] for p in per_seed]))
        results[sname] = {"stream": stream, "aggregate": agg, "rows_seed0": all_rows[0], "log_seed0": logs[0]}

    # ---- quantitative evaluation (mean over 10 degradation seeds)
    quant = {}
    for sname in ("acceptance_stream", "extended_stream"):
        A = results[sname]["aggregate"]
        q = {}
        for ref in ("fixed", "new_alone"):
            fb, fp_ = A[ref]["degraded"]["f1_macro"][0], A["adaptive"]["degraded"]["f1_macro"][0]
            fnb, fnp = A[ref]["all"]["FN"][0], A["adaptive"]["all"]["FN"][0]
            tb, tp_ = A[ref]["all"]["ms"][0], A["adaptive"]["all"]["ms"][0]
            fall_b, fall_p = A[ref]["all"]["f1_macro"][0], A["adaptive"]["all"]["f1_macro"][0]
            q[f"vs_{ref}"] = {
                "abs_f1_improvement_pp_degraded": 100 * (fp_ - fb),
                "rel_f1_improvement_pct_degraded": 100 * (fp_ - fb) / fb,
                "abs_f1_improvement_pp_all": 100 * (fall_p - fall_b),
                "missed_defect_reduction_pct_all": 100 * (fnb - fnp) / fnb if fnb else None,
                "latency_reduction_pct_all": 100 * (tb - tp_) / tb,
            }
        q["recovery_vs_fixed_pct"] = A["recovery_vs_fixed_pct"]
        q["recovery_vs_new_pct"] = A["recovery_vs_new_pct"]
        q["f1_loss_fixed"] = A["f1_loss_fixed"]
        q["f1_loss_new"] = A["f1_loss_new"]
        quant[sname] = q

    out = {"config": CONFIG, "data": {"file": "JM1.arff", "sha256": sha256(DATA),
                                       "source_commit": "klainfo/DefectData@e65993d4bf3de34960a80cf1cc98c07224608789"},
           "data_quality": dq, "score_table_missing": table, "score_table_noise": table_noise,
           "fixed_model": fixed_name, "new_model": new_name,
           "selected": {"tau": tau, "a": a, "b": b, "c": c, "band_choice": choice,
                        "val_b_f1": best["val_b_f1"]},
           "band_scores": final_scores,
           "validation_b_policies": sorted(distinct.values(), key=lambda d: -d["val_b_f1"]),
           "results": results, "quantitative": quant}
    if save:
        (OUT / "results.json").write_text(json.dumps(out, indent=2, default=float))
        with open(OUT / "adaptation_log.jsonl", "w") as f:
            for ev in results["acceptance_stream"]["log_seed0"] + results["extended_stream"]["log_seed0"]:
                f.write(json.dumps(ev) + "\n")
    if verbose:
        print(json.dumps({k: out[k] for k in ("fixed_model", "selected", "quantitative")}, indent=2, default=float))
    return out, models, splits


if __name__ == "__main__":
    run()
