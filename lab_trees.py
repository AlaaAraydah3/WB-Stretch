"""
Module 5 Week B — Applied Lab: Trees & Ensembles

Build and evaluate decision tree and random forest models on the Petra
Telecom churn dataset. Handle class imbalance honestly (class_weight as an
operating-point tool at a fixed threshold), evaluate with PR-AUC and
calibration, and demonstrate what tree models capture that linear models
cannot.

Complete the 12 functions below. See the lab guide for task-by-task detail.
Run with:  python lab_trees.py
Tests:     pytest tests/ -v
"""

import os

# Use a non-interactive matplotlib backend so plots save cleanly in CI
# and on headless environments.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (PrecisionRecallDisplay, average_precision_score,
                             classification_report, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
import seaborn as sns
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import f1_score


NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                    "num_support_calls", "senior_citizen",
                    "has_partner", "has_dependents", "contract_months"]


def load_and_split(filepath="data/telecom_churn.csv", random_state=42):
    """Load the Petra Telecom dataset and split 80/20 with stratification.

    Args:
        filepath: Path to telecom_churn.csv.
        random_state: Random seed for reproducible split.

    Returns:
        Tuple (X_train, X_test, y_train, y_test) where X contains only
        NUMERIC_FEATURES and y is the `churned` column.
    """
    # TODO: Load the CSV, select NUMERIC_FEATURES into X, use `churned` as y,
    #       split with test_size=0.2 and stratify=y.
    df = pd.read_csv(filepath)

    X = df[NUMERIC_FEATURES]
    y = df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2,stratify=y,random_state=random_state
    )

    return X_train, X_test, y_train, y_test
    pass


def build_decision_tree(X_train, y_train, max_depth=5, random_state=42):
    """Train a DecisionTreeClassifier.

    
    Args:
        max_depth: Maximum tree depth (None means unconstrained).
        random_state: Random seed.

    Returns:
        Fitted DecisionTreeClassifier.
    """
    # TODO: Fit a DecisionTreeClassifier with the given max_depth and seed.
    model = DecisionTreeClassifier(
        random_state=random_state,
        max_depth=max_depth
       
    )

    model.fit(X_train, y_train)

    return model
    pass


def compute_ece(y_true, y_prob, n_bins=10):
    """Expected Calibration Error using equal-count (quantile) binning.

    Sort samples by predicted probability, split into `n_bins` equal-size
    chunks, and sum the bin-weighted absolute difference between each bin's
    mean predicted probability and its fraction of true positives.

    A perfectly calibrated model has ECE = 0. Higher ECE means predicted
    probabilities don't correspond to empirical rates.

    Args:
        y_true: 1D array-like of true binary labels (0 or 1).
        y_prob: 1D array-like of predicted probabilities for class 1.
        n_bins: Number of equal-count bins.

    Returns:
        ECE as a float in [0, 1].
    """
    # TODO: Sort indices by y_prob ascending; use np.array_split to make
    #       n_bins equal-size bins; for each bin compute
    #       (bin_size / total) * abs(mean_prob - fraction_positive); sum.

    order = np.argsort(y_prob)

    y_true = np.array(y_true)[order]
    y_prob = np.array(y_prob)[order]

    n = len(y_true)
    bins = np.array_split(np.arange(n), n_bins)

    ECE = 0.0

    for b in bins:
        if len(b) == 0:
            continue

        mean_prob = y_prob[b].mean()
        frac_positive = y_true[b].mean()

        ECE += (len(b) / n) * abs(mean_prob - frac_positive)

    return ECE
    pass


def compare_dt_calibration(X_train, X_test, y_train, y_test):
    """Compare calibration of an unbounded DT vs a depth-5 DT.

    Teaches that pure-leaf trees (unbounded depth) produce extreme
    probabilities → poor calibration; depth-constrained trees smooth
    probabilities → better calibration.

    Returns:
        Dict with keys 'ece_unbounded' and 'ece_depth_5' (floats in [0, 1]).
    """
    # TODO: Fit a DecisionTreeClassifier with max_depth=None; compute ECE on
    #       its test-set predict_proba. Fit another with max_depth=5; same.
    #       Return both as a dict.
    dt_unbounded = build_decision_tree(X_train, y_train, max_depth=None)
    dt_depth_5 = build_decision_tree(X_train, y_train, max_depth=5)

    y_prob_unbounded = dt_unbounded.predict_proba(X_test)[:, 1]
    y_prob_depth_5 = dt_depth_5.predict_proba(X_test)[:, 1]

    ece_unbounded = compute_ece(y_test, y_prob_unbounded)
    ece_depth_5 = compute_ece(y_test, y_prob_depth_5)

    return {
        "ece_unbounded": ece_unbounded,
        "ece_depth_5": ece_depth_5
    }
    pass


def build_random_forest(X_train, y_train, n_estimators=100, max_depth=10,
                        class_weight=None, random_state=42):
    """Train a RandomForestClassifier.

    Args:
        class_weight: None for default, 'balanced' to reweight the loss
            so minority-class samples count more during training.
        random_state: Random seed.

    Returns:
        Fitted RandomForestClassifier.
    """
    # TODO: Fit a RandomForestClassifier with the given parameters.
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=random_state
    )

    model.fit(X_train, y_train)

    return model
    pass


def get_feature_importances(model, feature_names):
    """Return a dict of feature_name -> importance, sorted descending."""
    # TODO: Zip feature_names with model.feature_importances_, sort by
    #       importance descending, return as a regular dict.
    importances = dict(zip(feature_names, model.feature_importances_))

    sorted_importances = dict(
        sorted(importances.items(), reverse=True, key=lambda x: x[1])
    )

    return sorted_importances
    pass


def evaluate_recall_at_threshold(model, X_test, y_test, threshold=0.5):
    """Recall for class 1 at a specified decision threshold.

    Standard .predict() uses threshold 0.5. Passing a different threshold
    lets you observe how recall responds to operating-point choice — which
    is what `class_weight='balanced'` effectively shifts.

    Returns:
        Recall as a float in [0, 1].
    """
    # TODO: Get predict_proba(X_test)[:, 1], threshold it, compute
    #       recall_score(y_test, y_pred, zero_division=0).
    probs = model.predict_proba(X_test)[:, 1]

    y_pred = (probs >= threshold).astype(int)
    recall = recall_score(y_test, y_pred, zero_division=0)
    return recall
    pass


def compute_pr_auc(model, X_test, y_test):
    """PR-AUC (average precision) for the positive class.

    Threshold-independent: measures the model's ability to rank positives
    above negatives across all thresholds. Unlike recall at a specific
    threshold, PR-AUC does not change when you apply class_weight='balanced'
    in a way that merely shifts predicted probabilities uniformly — the
    ranking is what matters.

    Returns:
        Float in [0, 1].
    """
    # TODO: Get predict_proba(X_test)[:, 1] and call average_precision_score.
    probs = model.predict_proba(X_test)[:, 1]
    return average_precision_score(y_test, probs)
    pass


def plot_pr_curves(rf_default, rf_balanced, X_test, y_test, output_path):
    """Plot PR curves for both RF models on the same axes and save as PNG.

    Args:
        output_path: Destination path (e.g., 'results/pr_curves.png').
    """
    # TODO: Create a matplotlib figure. Use PrecisionRecallDisplay.from_estimator
    #       for each model on the same axes. Title the plot. Save to
    #       output_path with plt.savefig. Close the figure.

    fig, ax = plt.subplots(figsize=(8, 6))

    PrecisionRecallDisplay.from_estimator(
        rf_default, X_test, y_test,
        ax=ax,
        name="rf default"
    )

    PrecisionRecallDisplay.from_estimator(
        rf_balanced, X_test, y_test,
        ax=ax,
        name="rf balanced"
    )

    plt.title("Precision-Recall Curves")
    plt.savefig(output_path)
    plt.close()
    pass


def plot_calibration_curves(rf_default, rf_balanced, X_test, y_test, output_path):
    """Plot calibration curves for both RF models and save as PNG."""
    # TODO: Create a figure. Use CalibrationDisplay.from_estimator for each
    #       model on the same axes. Save to output_path. Close the figure.
    fig, ax = plt.subplots(figsize=(8, 6))

    CalibrationDisplay.from_estimator(
        rf_default, X_test, y_test,
        n_bins=10,
        ax=ax,
        name="rf default"
    )

    CalibrationDisplay.from_estimator(
        rf_balanced, X_test, y_test,
        n_bins=10,
        ax=ax,
        name="rf balanced"
    )

    plt.title("Calibration Curves")
    plt.savefig(output_path)
    plt.close()
    pass


def build_logistic_regression(X_train_scaled, y_train, random_state=42):
    """Train a LogisticRegression baseline on scaled features.

    Linear models need their inputs on a common scale, otherwise features
    with larger numeric ranges (total_charges ~ 0-9000) swamp features with
    smaller ranges (binary indicators at 0/1). Apply StandardScaler to the
    training features BEFORE calling this function.

    Returns:
        Fitted LogisticRegression(max_iter=1000).
    """
    # TODO: Fit a LogisticRegression(max_iter=1000, random_state=random_state).
    model = LogisticRegression(
        max_iter=1000,
        random_state=random_state
    )

    model.fit(X_train_scaled, y_train)

    return model
    pass


def find_tree_vs_linear_disagreement(rf_model, lr_model, X_test_raw,
                                     X_test_scaled, y_test, feature_names,
                                     min_diff=0.15):
    """Find ONE test sample where RF and LR predicted probabilities differ most.

    The tree-vs-linear capability demonstration. The random forest can
    capture feature interactions, non-monotonic relationships, and threshold
    effects that a linear model cannot express with per-feature coefficients.
    Finding a sample where the two models disagree — and explaining WHY in
    structural terms — is the lab's evidence that trees have capabilities
    linear models don't, regardless of aggregate PR-AUC.

    Args:
        rf_model: Trained RF (takes raw features).
        lr_model: Trained LR (takes scaled features).
        X_test_raw: Unscaled test features (what RF consumes).
        X_test_scaled: Scaled test features (what LR consumes).
        y_test: True labels for the test set.
        feature_names: List of feature name strings.
        min_diff: Minimum probability difference to count as disagreement.

    Returns:
        Dict with keys:
          - sample_idx (int): test-set row index of the selected sample
          - feature_values (dict): {name: value} for the sample's features
          - rf_proba (float): RF's predicted P(churn=1)
          - lr_proba (float): LR's predicted P(churn=1)
          - prob_diff (float): |rf_proba - lr_proba|
          - true_label (int): 0 or 1
    """
    # TODO: Compute predict_proba(:, 1) for both models on their respective
    #       X_test inputs. Take absolute difference. Find the sample index
    #       with the MAXIMUM difference (must be >= min_diff). Return the
    #       dict with all six fields populated.
    rf_probs = rf_model.predict_proba(X_test_raw)[:, 1]
    lr_probs = lr_model.predict_proba(X_test_scaled)[:, 1]

    difference = np.abs(rf_probs - lr_probs)

    max_idx = np.argmax(difference)

    if difference[max_idx] < min_diff:
        return None

    feature_values = dict(zip(feature_names, X_test_raw.iloc[max_idx]))

    return {
        "sample_idx": int(max_idx),
        "feature_values": feature_values,
        "rf_proba": float(rf_probs[max_idx]),
        "lr_proba": float(lr_probs[max_idx]),
        "prob_diff": float(difference[max_idx]),
        "true_label": int(y_test.iloc[max_idx])
    }
    pass
from sklearn.metrics import precision_score, recall_score, f1_score

# Chall 1 
def threshold_sweep_analysis(model, X_test, y_test, output_path="results/threshold_sweep.png"):
    thresholds = np.arange(0.1, 0.91, 0.05)

    precisions = []
    recalls = []
    f1_scores = []

    probs = model.predict_proba(X_test)[:, 1]

    for threshold in thresholds:
        preds = (probs >= threshold).astype(int)

        precisions.append(precision_score(y_test, preds, zero_division=0))
        recalls.append(recall_score(y_test, preds, zero_division=0))
        f1_scores.append(f1_score(y_test, preds, zero_division=0))

    best_f1_idx = np.argmax(f1_scores)
    best_f1_threshold = thresholds[best_f1_idx]

    recall_80_threshold = None
    for t, r in zip(thresholds, recalls):
        if r >= 0.80:
            recall_80_threshold = t
            break

    # Visulaiztion
    plt.figure(figsize=(8, 6))
    plt.plot(thresholds, precisions, label="Precision")
    plt.plot(thresholds, recalls, label="Recall")
    plt.plot(thresholds, f1_scores, label="F1 Score")

    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Threshold Sweep Analysis")
    plt.legend()
    plt.grid(True)

    plt.savefig(output_path)
    plt.close()

    return {
        "best_f1_threshold": best_f1_threshold,
        "recall_80_threshold": recall_80_threshold
    }
RF_PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 10, 20, None],
    "min_samples_split": [2, 5, 10],
}

RF_NESTED_GRID = RF_PARAM_GRID

DT_PARAM_GRID = {
    "max_depth": [3, 5, 10, 20, None],
    "min_samples_split": [2, 5, 10],
}

def run_grid_search(X_train, y_train, random_state=42):
    rf = RandomForestClassifier(class_weight="balanced", random_state=random_state)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    grid_s = GridSearchCV(
        estimator=rf,
        param_grid=RF_PARAM_GRID,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    grid_s.fit(X_train, y_train)
    return grid_s

def plot_heatmap(grid_s, output_path="results/heatmap_grid_search.png"):
    results = pd.DataFrame(grid_s.cv_results_)

    pivot = (
        results.groupby(["param_max_depth", "param_n_estimators"])["mean_test_score"]
        .mean()
        .unstack()
    )


    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="coolwarm")
    plt.title("Grid Search CV Mean F1")
    plt.savefig(output_path)
    plt.close()

def part_1(X_train, y_train):
    print("\n============= PART_1: GridSearchCV ==============")

    grid_s = run_grid_search(X_train, y_train)

    print("Best params:", grid_s.best_params_)
    print("Best_CV_F1:", round(grid_s.best_score_, 4))

    plot_heatmap(grid_s)

    return grid_s

def nested_cv(estimator_cls, param_grid, X, y, estimator_kwargs=None):
    if estimator_kwargs is None:
        estimator_kwargs = {}

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    outer_scores = []
    inner_scores = []

    for train_idx, test_idx in outer_cv.split(X, y):
        y_train_fold = y.iloc[train_idx]
        y_test_fold = y.iloc[test_idx]
        X_train_fold = X.iloc[train_idx]
        X_test_fold = X.iloc[test_idx]
     

        grid_s = GridSearchCV(
            estimator_cls(**estimator_kwargs),
            param_grid,
            scoring="f1",
            cv=inner_cv,
            n_jobs=-1
        )

        grid_s.fit(X_train_fold, y_train_fold)

        preds = grid_s.best_estimator_.predict(X_test_fold)

        outer_scores.append(f1_score(y_test_fold, preds))
        inner_scores.append(grid_s.best_score_)

    return outer_scores, inner_scores

def part_2(X_train, y_train):
    print("\n=============== PART_2: Nested_Cross_V==============")

    rf_outer, rf_inner = nested_cv(
        RandomForestClassifier,
        RF_NESTED_GRID,
        X_train,
        y_train,
        estimator_kwargs={"class_weight": "balanced", "random_state": 42}
    )

    dt_outer, dt_inner = nested_cv(
        DecisionTreeClassifier,
        DT_PARAM_GRID,
        X_train,
        y_train,
        estimator_kwargs={"class_weight": "balanced", "random_state": 42}
    )
    print("RF mean inner F1:", round(np.mean(rf_inner), 3))
    print("RF mean outer F1:", round(np.mean(rf_outer), 3))
  

    print("DT mean outer F1:", round(np.mean(dt_outer), 3))
    print("DT mean inner F1:", round(np.mean(dt_inner), 3))


def main():
    """Orchestrate all 7 lab tasks. Run with: python lab_trees.py"""
    os.makedirs("results", exist_ok=True)

    

    # Task 1: Load + split
    result = load_and_split()
    if not result:
        print("load_and_split not implemented. Exiting.")
        return
    X_train, X_test, y_train, y_test = result
    print(f"Train: {len(X_train)}  Test: {len(X_test)}  Churn rate: {y_train.mean():.2%}")

    # Task 2: Decision tree + calibration comparison
    dt = build_decision_tree(X_train, y_train)
    if dt is not None:
        print(f"\n--- Decision Tree (max_depth=5) ---")
        print(classification_report(y_test, dt.predict(X_test), zero_division=0))
        # Plot tree (first 3 levels)
        plt.figure(figsize=(14, 8))
        plot_tree(dt, feature_names=NUMERIC_FEATURES, max_depth=3,
                  filled=True, fontsize=8)
        plt.savefig("results/decision_tree.png", dpi=100, bbox_inches="tight")
        plt.close()

    cal = compare_dt_calibration(X_train, X_test, y_train, y_test)
    if cal:
        print(f"DT ECE (max_depth=None): {cal['ece_unbounded']:.3f}")
        print(f"DT ECE (max_depth=5):    {cal['ece_depth_5']:.3f}")

    # Task 3: Random forest + feature importances
    rf = build_random_forest(X_train, y_train)
    if rf is not None:
        print(f"\n--- Random Forest (max_depth=10) ---")
        imp = get_feature_importances(rf, NUMERIC_FEATURES)
        if imp:
            print("Feature importances:")
            for name, value in imp.items():
                print(f"  {name:<22s} {value:.3f}")

    # Task 4: Balanced RF + recall@0.5 comparison + PR-AUC
    rf_bal = build_random_forest(X_train, y_train, class_weight="balanced")
    if rf is not None and rf_bal is not None:
        r_def = evaluate_recall_at_threshold(rf, X_test, y_test, threshold=0.5)
        r_bal = evaluate_recall_at_threshold(rf_bal, X_test, y_test, threshold=0.5)
        print(f"\n--- class_weight effect at default 0.5 threshold ---")
        print(f"  RF default recall@0.5:  {r_def:.3f}")
        print(f"  RF balanced recall@0.5: {r_bal:.3f}  (ratio: {r_bal / max(r_def, 1e-9):.2f}x)")

        auc_def = compute_pr_auc(rf, X_test, y_test)
        auc_bal = compute_pr_auc(rf_bal, X_test, y_test)
        print(f"\n--- PR-AUC (threshold-independent ranking quality) ---")
        print(f"  RF default:  {auc_def:.3f}")
        print(f"  RF balanced: {auc_bal:.3f}")
        print("Note: class_weight='balanced' shifts the operating point at a fixed "
              "threshold; it does not improve the underlying ranking (PR-AUC).")

        # Task 5: PR curves + calibration curves
        plot_pr_curves(rf, rf_bal, X_test, y_test, "results/pr_curves.png")
        plot_calibration_curves(rf, rf_bal, X_test, y_test, "results/calibration_curves.png")

        # chall 1: threshould sweep analysis
        threshold_results = threshold_sweep_analysis(rf_bal, X_test, y_test)
        print("\n--- Threshold Sweep Analysis ---")
        print(f"Best threshold for F1: {threshold_results['best_f1_threshold']:.2f}")
        print(f"Threshold for recall >= 80%: {threshold_results['recall_80_threshold']:.2f}")

    # Task 6: Tree-vs-linear disagreement
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    lr = build_logistic_regression(X_train_scaled, y_train)
    if rf is not None and lr is not None:
        d = find_tree_vs_linear_disagreement(
            rf, lr, X_test, X_test_scaled, y_test, NUMERIC_FEATURES
        )
        if d:
            print(f"\n--- Tree-vs-linear disagreement (sample idx={d['sample_idx']}) ---")
            print(f"  RF P(churn=1)={d['rf_proba']:.3f}  LR P(churn=1)={d['lr_proba']:.3f}")
            print(f"  |diff| = {d['prob_diff']:.3f}   true label = {d['true_label']}")
            print(f"  Feature values: {d['feature_values']}")

    # ─────────────────────────────────────────────
    #  Grid Search
    part_1(X_train, y_train)

    # ─────────────────────────────────────────────
    # Nested CV
    part_2(X_train, y_train)


if __name__ == "__main__":
    main()
