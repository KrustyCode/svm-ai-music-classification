import numpy as np
from typing import Tuple, List, Dict, Sequence
import contextlib
import itertools
from tqdm import tqdm
import inspect
import matplotlib.pyplot as plt
import seaborn as sns
from model import Model, Standardized, reuse_kernel_matrix
import io


def confusion_matrix(predictions: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Count how often each true class was predicted as each class.

    Args:
        predictions: Predicted labels.
        y: True labels, same length as `predictions`.

    Returns:
        ``(cm, labels)``: ``cm[i, j]`` is the number of samples of class
        ``labels[i]`` predicted as ``labels[j]``; `labels` is sorted.
    """
    unique_labels = np.union1d(y, predictions)
    n_labels = len(unique_labels)

    cm = np.zeros((n_labels, n_labels), dtype=int)
    for i, true_label in enumerate(unique_labels):
        masked = predictions[y == true_label]          # predictions for this true class
        for j, pred_label in enumerate(unique_labels):
            cm[i, j] = np.sum(masked == pred_label)

    return cm, unique_labels

def show_confusion_matrix(cm: np.ndarray, labels: np.ndarray) -> None:
    """Plot a confusion matrix from `confusion_matrix` as a heatmap."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)

    plt.title('Confusion Matrix')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.show()

def check_accuracy(prediction: np.ndarray, labels: np.ndarray) -> float:
    """Fraction of predictions equal to the true labels."""
    n_test = len(labels)
    right = np.sum(prediction == labels)
    return right/n_test

# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def stratified_group_k_fold(
        y: np.ndarray, k: int = 5, groups: np.ndarray | None = None, random_state: int | None = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Split sample indices into `k` folds that keep groups whole and classes balanced.

    Every group (e.g. one original clip plus all its augmented copies) goes
    into exactly one fold, so no clip is ever validated against its own
    copy. Groups of each class are shuffled and then dealt out one by one to
    the fold that has the fewest samples of that class so far, which gives
    every fold about the same class proportions as the whole set.

    Args:
        y: Labels, shape ``(n_samples,)``.
        k: Number of folds, at least 2.
        groups: Group of each sample, e.g. ``Features.sources``. ``None``
            makes every sample its own group (plain stratified k-fold).
        random_state: Seed for shuffling the groups.

    Returns:
        ``k`` pairs ``(train_indices, test_indices)``.

    Raises:
        ValueError: If `k` is below 2 or above the number of groups, if
            `groups` differs in length from `y`, or if one group holds more
            than one class.
    """
    y = np.asarray(y)
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    if len(groups) != len(y):
        raise ValueError(f"'groups' has {len(groups)} entries but 'y' has {len(y)}")

    unique_groups, group_index = np.unique(groups, return_inverse=True)
    if not 2 <= k <= len(unique_groups):
        raise ValueError(f"'k'({k}) must be between 2 and the number of groups ({len(unique_groups)})")

    # One label per group
    group_label = np.empty(len(unique_groups), dtype=y.dtype)
    group_label[group_index] = y
    if np.any(group_label[group_index] != y):
        raise ValueError("Every group must contain a single class")
    group_size = np.bincount(group_index)

    # Deal each class's groups out to the folds
    rng = np.random.default_rng(random_state)
    group_fold = np.empty(len(unique_groups), dtype=int)
    fold_total = np.zeros(k, dtype=int)
    for label in np.unique(group_label):
        class_groups = rng.permutation(np.flatnonzero(group_label == label))
        fold_class = np.zeros(k, dtype=int)
        for g in class_groups:
            # fewest of this class; on a tie, the smallest fold overall
            fold = min(range(k), key=lambda f: (fold_class[f], fold_total[f]))
            group_fold[g] = fold
            fold_class[fold] += group_size[g]
            fold_total[fold] += group_size[g]

    sample_fold = group_fold[group_index]
    return [(np.flatnonzero(sample_fold != fold), np.flatnonzero(sample_fold == fold))
            for fold in range(k)]


def _fold_accuracy(
        model: Model, X: np.ndarray, y: np.ndarray,
        train_indices: np.ndarray, test_indices: np.ndarray
) -> float:
    """Train `model` on one fold's training part and return its accuracy on the rest.

    Anything the model prints while fitting is silenced.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        trained = model.fit(X[train_indices], y[train_indices])
    prediction = trained.predict(X[test_indices])
    return check_accuracy(prediction, y[test_indices])


def stratified_k_fold_cross_validation(
        model: Model, X: np.ndarray, y: np.ndarray, k: int = 5,
        groups: np.ndarray | None = None, random_state: int | None = 42
) -> Tuple[float, float]:
    """Estimate a model's accuracy with stratified (group) k-fold cross-validation.

    The model is trained on ``k - 1`` folds and scored on the remaining one,
    ``k`` times. Folds come from `stratified_group_k_fold`. Anything the
    model prints while fitting is silenced during the folds.

    Args:
        model: An untrained model; it is refitted on every fold.
        X: Features, shape ``(n_samples, n_features)``.
        y: Labels, shape ``(n_samples,)``.
        k: Number of folds, at least 2.
        groups: Group of each sample, e.g. ``Features.sources``. Pass it
            whenever `X` contains augmented copies.
        random_state: Seed for the fold assignment.

    Returns:
        ``(mean, std)`` of the fold accuracies.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    accuracies = []

    for train_indices, test_indices in stratified_group_k_fold(y, k, groups, random_state):
        accuracies.append(_fold_accuracy(model, X, y, train_indices, test_indices))

    accuracies = np.asarray(accuracies, dtype=float)
    return accuracies.mean(), accuracies.std()


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------

def create_grid_combinations(
        hyperparams: Dict[str, Sequence], excludes: List[Tuple[Tuple[str, str], Tuple]] | None = None
) -> List[dict]:
    """List every combination of hyperparameter values.

    Args:
        hyperparams: Values to try per parameter, e.g.
            ``{"kernel": ["linear", "rbf"], "C": [1, 10]}``.
        excludes: Rules that drop combinations, each
            ``((key_a, key_b), (value_a, value_b))``: when `key_a` equals
            `value_a`, only `value_b` is kept for `key_b`. For example
            ``(("kernel", "gamma"), ("linear", "scale"))`` tries the linear
            kernel once instead of once per gamma, because gamma does not
            affect it.

    Returns:
        One dict per combination.
    """
    keys = list(hyperparams.keys())
    values = list(hyperparams.values())
    configs = []

    for combination in itertools.product(*values):
        cfg = dict(zip(keys, combination))
        skip = False
        if excludes is not None:
            for ex_keys, ex_values in excludes:
                if cfg[ex_keys[0]] == ex_values[0] and cfg[ex_keys[1]] != ex_values[1]:
                    skip = True
                    break

        if not skip:
            configs.append(cfg)

    return configs


def grid_search(
        hyperparams: Dict[str, Sequence], model: type, X: np.ndarray, y: np.ndarray,
        excludes: List | None = None, random_state: int = 42,
        groups: np.ndarray | None = None, k: int = 5,
) -> Tuple[dict, float]:
    """Find the hyperparameters with the best cross-validated accuracy.

    Combinations that differ only in ``C`` are evaluated together, so that
    SVMs can share one kernel matrix per fold. The progress bar counts fits
    (combinations x folds).

    Args:
        hyperparams: Values to try per parameter (see `create_grid_combinations`).
        model: The model class, e.g. ``SVM`` or ``KNN`` (not an instance).
        X: Training features, shape ``(n_samples, n_features)``.
        y: Training labels.
        excludes: Combinations to skip (see `create_grid_combinations`).
        random_state: Seed for the folds, and for the model if its
            constructor accepts ``random_state``.
        groups: Group of each sample, e.g. ``Features.sources``. Pass it
            whenever `X` contains augmented copies.
        k: Number of cross-validation folds.

    Returns:
        ``(best_params, best_accuracy)``. On a tie the earlier combination wins.
    """
    combinations = create_grid_combinations(hyperparams, excludes)
    takes_seed = "random_state" in inspect.signature(model).parameters
    X = np.asarray(X)
    y = np.asarray(y)
    folds = stratified_group_k_fold(y, k, groups, random_state)

    # Positions in `combinations`, grouped by everything except C
    same_kernel = {}
    for index, combination in enumerate(combinations):
        key = repr([(name, value) for name, value in combination.items() if name != "C"])
        same_kernel.setdefault(key, []).append(index)

    best_accuracy = 0.0
    best_params = {}
    best_index = -1

    with reuse_kernel_matrix(), tqdm(
            total=len(combinations) * k, desc="searching for the best hyperparameter combination") as progress:
        for indices in same_kernel.values():
            accuracies = {index: [] for index in indices}
            for train_indices, test_indices in folds:
                for index in indices:
                    if takes_seed:
                        my_model = model(random_state=random_state, **combinations[index])
                    else:
                        my_model = model(**combinations[index])
                    my_model = Standardized(model=my_model)
                    accuracies[index].append(_fold_accuracy(my_model, X, y, train_indices, test_indices))
                    progress.update()

            for index in indices:
                mean = np.mean(accuracies[index])
                if mean > best_accuracy or (mean == best_accuracy and index < best_index):
                    best_params = combinations[index]
                    best_accuracy = mean
                    best_index = index

                    print(f"new best params: {best_params}")
                    print(f"new best accuracy: {best_accuracy}")

    return best_params, best_accuracy