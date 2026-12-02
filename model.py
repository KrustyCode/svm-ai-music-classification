"""Classification models written from scratch with NumPy.

Every model follows the same interface as scikit-learn:

    model = KNN(k=5, distance="euclidean")      # or SVM(C=10, kernel="rbf")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

`X` is a feature matrix of shape ``(n_samples, n_features)`` and `y` holds
one label per sample (strings such as ``"daluo"`` or integers both work).
Scale the features before fitting (see `preprocessing.fit_scaler` and
`preprocessing.z_score_standardization`): KNN distances and the SVM's RBF
and polynomial kernels otherwise let the features with the largest values
dominate.

Models:
    KNN        k-nearest-neighbours, any number of classes.
    BinarySVM  Support vector machine for exactly two classes, trained with
               SMO (Sequential Minimal Optimization).
    SVM        Any number of classes: one BinarySVM per pair of classes
               (one-vs-one) and a majority vote, like scikit-learn's ``SVC``.

Trained models can be stored with `save_model` and read back with
`load_model`.
"""
import contextlib
import hashlib
import pickle
import warnings
from abc import ABC, abstractmethod
from itertools import combinations
from pathlib import Path
from typing import Callable, Dict, Iterator, Literal, Tuple
from preprocessing import fit_scaler, z_score_standardization

import numpy as np

from config import MODEL_FOLDER


class NotTrainedError(RuntimeError):
    """Raised when predict() is called before fit()."""
    def __init__(self, message="Model is not trained yet. Call fit() before predict()."):
        super().__init__(message)


class SaveModelError(Exception):
    """Raised when a model cannot be written to disk."""
    def __init__(self, message="Model cannot be saved"):
        super().__init__(message)


class ConvergenceWarning(UserWarning):
    """Warned when SVM training stops at `max_iteration` before converging."""


def _check_fit_input(X, y) -> Tuple[np.ndarray, np.ndarray]:
    """Convert `X`, `y` to arrays and check their shapes match.

    Raises:
        ValueError: If `X` is not 2-D or `X` and `y` differ in length.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ValueError(f"'X' must be 2-D (n_samples, n_features), got shape {X.shape}")
    if len(X) != len(y):
        raise ValueError(f"'X' has {len(X)} samples but 'y' has {len(y)} labels")
    return X, y


def _check_predict_input(X, n_features: int) -> np.ndarray:
    """Convert `X` to a 2-D array (one sample becomes one row) and check its width.

    Raises:
        ValueError: If `X` does not have `n_features` features.
    """
    X = np.atleast_2d(np.asarray(X))
    if X.shape[1] != n_features:
        raise ValueError(f"'X' has {X.shape[1]} features but the model was "
                         f"fitted with {n_features}")
    return X


class Model(ABC):
    """Base class for all classifiers: `fit` on training data, then `predict`."""

    @abstractmethod
    def __init__(self, *args, **kwargs):
        pass

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Model":
        """Learn from features `X` of shape ``(n_samples, n_features)`` and labels `y`."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return one predicted label per row of `X`."""
        pass


# ---------------------------------------------------------------------------
# KNN
# ---------------------------------------------------------------------------

class KNN(Model):
    """k-nearest-neighbours classifier.

    `fit` only stores the training data. `predict` finds the `k` training
    samples closest to each query and returns the label most of them share.

    Ties in the vote go to the label that sorts first (alphabetically for
    strings, smallest for numbers), the same as scikit-learn's
    ``KNeighborsClassifier``. An odd `k` avoids ties between two classes.

    Args:
        k: Number of neighbours that vote. Must be at least 1.
        distance: ``"euclidean"`` (straight-line, ``sqrt(sum((a - b)**2))``)
            or ``"manhattan"`` (``sum(|a - b|)``).

    Attributes:
        X: Training features, set by `fit`.
        y: Training labels, set by `fit`.

    Raises:
        ValueError: If `k` is less than 1 or `distance` is unknown.
    """

    def __init__(self, k: int, distance: str = "euclidean"):
        if k < 1:
            raise ValueError(f"'k'({k}) must be at least 1")

        self.k = k
        self.functions = {
            "manhattan": self._manhattan,
            "euclidean": self._euclidian
        }
        if distance not in self.functions:
            raise ValueError(f"'distance'({distance}) must be one of {list(self.functions)}")

        self.distance = distance
        self.selected_distance = self.functions[distance]
        self.X = None
        self.y = None

    def _manhattan(self, a: np.ndarray, b: np.ndarray) -> np.float32:
        """Manhattan (L1) distance: sum of absolute differences."""
        return np.sum(np.abs(a - b))

    def _euclidian(self, a: np.ndarray, b: np.ndarray) -> np.float32:
        """Euclidean (L2) distance: square root of the sum of squared differences."""
        return np.sqrt(np.sum((a - b) ** 2))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNN":
        """Store the training data.

        Args:
            X: Training features of shape ``(n_samples, n_features)``.
            y: Training labels of shape ``(n_samples,)``. A list works too.

        Returns:
            The model itself, so calls can be chained.

        Raises:
            ValueError: If `X` is not 2-D, `X` and `y` differ in length, or
                there are fewer training samples than `k`.
        """
        X, y = _check_fit_input(X, y)
        if len(X) < self.k:
            raise ValueError(f"'k'({self.k}) is larger than the number of training samples ({len(X)})")

        self.X = X
        self.y = y
        # print("Model ready to be used for prediction!!!")
        return self

    def _predict_one(self, a: np.ndarray):
        """Predict the label of a single sample `a` of shape ``(n_features,)``.

        Steps:
            1. Measure the distance from `a` to every training sample.
            2. Keep the labels of the `k` closest ones.
            3. Return the label that appears most often among them.
        """
        # STEP 1) Distance to every training sample
        distances = [self.selected_distance(a, data) for data in self.X]

        # STEP 2) Labels of the k nearest neighbours
        sort_indices = np.argsort(distances)[:self.k]
        y_sorted = self.y[sort_indices]

        # STEP 3) Majority vote (np.unique sorts the labels, so ties go to the first)
        values, counts = np.unique(y_sorted, return_counts=True)
        max_count_index = np.argmax(counts)
        return values[max_count_index]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the label of every sample in `X`.

        Args:
            X: Features of shape ``(n_samples, n_features)``, or a single
                sample of shape ``(n_features,)``.

        Returns:
            Array of shape ``(n_samples,)`` with one label per sample (length 1
            for a single sample).

        Raises:
            NotTrainedError: If `fit` has not been called yet.
            ValueError: If `X` has a different number of features than the
                training data.
        """
        if self.X is None:
            raise NotTrainedError()

        X = _check_predict_input(X, self.X.shape[1])
        return np.array([self._predict_one(a) for a in X])


# ---------------------------------------------------------------------------
# SVM
# ---------------------------------------------------------------------------

Kernel = Literal["linear", "poly", "rbf"]
KERNELS: Tuple[str, ...] = ("linear", "poly", "rbf")

# Default limit on pair updates per fit. Without one, a linear or polynomial
# kernel with a large C can need millions of updates.
DEFAULT_MAX_ITERATION: int = 100_000

# Smallest curvature used in a pair update (avoids dividing by zero when two
# samples are identical).
_MIN_CURVATURE: float = 1e-12

# Alphas above this count as non-zero (the sample is a support vector).
_ALPHA_EPSILON: float = 1e-5

# Holds the last kernel matrix while inside `reuse_kernel_matrix`, else None.
_kernel_cache: Dict[tuple, np.ndarray] | None = None


@contextlib.contextmanager
def reuse_kernel_matrix() -> Iterator[None]:
    """Let consecutive SVM fits on the same data share one kernel matrix.

    The matrix does not depend on `C`, so fits that only differ in `C` can
    reuse it. Only the latest matrix is kept, and it is freed on exit.
    """
    global _kernel_cache
    previous, _kernel_cache = _kernel_cache, {}
    try:
        yield
    finally:
        _kernel_cache = previous


def _check_svm_params(C, kernel, degree, gamma, tolerance, max_iteration) -> None:
    """Validate SVM hyperparameters.

    Raises:
        ValueError: If any value is out of range or unknown.
    """
    if C <= 0:
        raise ValueError(f"'C'({C}) must be greater than 0")
    if kernel not in KERNELS:
        raise ValueError(f"'kernel'({kernel}) must be one of {list(KERNELS)}")
    if int(degree) != degree or degree < 1:
        raise ValueError(f"'degree'({degree}) must be a whole number of at least 1")
    if isinstance(gamma, str):
        if gamma not in ("scale", "auto"):
            raise ValueError(f"'gamma'({gamma}) must be 'scale', 'auto' or a number > 0")
    elif gamma <= 0:
        raise ValueError(f"'gamma'({gamma}) must be 'scale', 'auto' or a number > 0")
    if tolerance <= 0:
        raise ValueError(f"'tolerance'({tolerance}) must be greater than 0")
    if max_iteration == 0 or max_iteration < -1:
        raise ValueError(f"'max_iteration'({max_iteration}) must be -1 (no limit) or at least 1")


class BinarySVM(Model):
    """Support vector machine for exactly two classes, trained with SMO.

    Training solves the soft-margin dual problem: it finds one weight
    (alpha) per training sample, between 0 and `C`. Samples with a
    non-zero alpha are the support vectors, and the prediction for `x` is
    the sign of ``sum(alpha_i * y_i * K(x_i, x)) + bias``.

    SMO repeatedly picks the sample i that breaks the KKT optimality
    conditions the most, pairs it with the sample j that improves the
    objective the most (the second-order rule LIBSVM uses), and solves for
    the best alpha_i and alpha_j analytically. The errors of all samples are
    stored and updated after every step. Training stops when no pair breaks
    the conditions by more than `tolerance`, or after `max_iteration` steps.

    Use `SVM` for more than two classes.

    Args:
        C: Penalty for misclassified training samples. Larger values fit the
            training data more tightly; smaller values give a wider margin.
        kernel: ``"linear"`` ``(a . b)``, ``"poly"``
            ``(gamma * (a . b) + coef0) ** degree`` or ``"rbf"``
            ``exp(-gamma * ||a - b||**2)``.
        degree: Polynomial degree, used by ``"poly"`` only.
        gamma: Kernel coefficient for ``"poly"`` and ``"rbf"``. ``"scale"``
            uses ``1 / (n_features * X.var())``, ``"auto"`` uses
            ``1 / n_features`` (both computed in `fit`), or pass a number.
        coef0: Constant term, used by ``"poly"`` only.
        random_state: No effect: training picks every pair deterministically.
            Kept so that code passing a seed still works.
        tolerance: How far the KKT conditions may be broken when training
            stops.
        max_iteration: Maximum number of pair updates (steps that change two
            alphas), or -1 for no limit.

    Attributes:
        classes: The two labels, sorted. ``classes[1]`` is the positive (+1)
            class inside the model.
        support_vectors: Training samples with a non-zero alpha, shape
            ``(n_support, n_features)``.
        support_y: Their labels as -1 / +1.
        support_alpha: Their alphas.
        bias: Intercept of the decision function.
        n_iteration: Number of pair updates the last `fit` ran.

    Raises:
        ValueError: If a hyperparameter is out of range or unknown.
    """

    def __init__(
            self, C: float = 1.0,
            kernel: Kernel = 'linear',
            degree: int = 3, gamma: Literal['scale', 'auto'] | float = 'scale',
            coef0: float = 0.0, random_state: int | None = None,
            tolerance: float = 1e-3, max_iteration: int = DEFAULT_MAX_ITERATION):
        _check_svm_params(C, kernel, degree, gamma, tolerance, max_iteration)
        self.C = C
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        self.random_state = random_state
        self.tolerance = tolerance
        self.max_iteration = max_iteration
        self.kernel_list: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
            'linear': self._linear,
            'poly': self._poly,
            'rbf': self._rbf,
        }

        self.classes: np.ndarray | None = None
        self.support_vectors: np.ndarray | None = None
        self.support_y: np.ndarray | None = None
        self.support_alpha: np.ndarray | None = None
        self.bias: float | None = None
        self.n_iteration: int = 0
        self._gamma: float | None = None   # numeric gamma, resolved in fit

    # Kernels take a matrix of samples on each side, A (n, d) and B (m, d),
    # and return every pairwise value at once as an (n, m) matrix.
    def _linear(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return A @ B.T

    def _poly(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        K = A @ B.T
        K *= self._gamma
        K += self.coef0
        return np.power(K, self.degree, out=K)

    def _rbf(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b, clipped at 0 against rounding
        # (worked out in place: for 8,500 samples every copy takes ~580 MB)
        K = A @ B.T
        K *= -2
        K += np.sum(A ** 2, axis=1)[:, None]
        K += np.sum(B ** 2, axis=1)[None, :]
        np.maximum(K, 0.0, out=K)
        K *= -self._gamma
        return np.exp(K, out=K)

    def _kernel_matrix(self, X: np.ndarray) -> np.ndarray:
        """Kernel between all training samples, reused inside `reuse_kernel_matrix`."""
        kernel: Callable = self.kernel_list[self.kernel]
        if _kernel_cache is None:
            return kernel(X, X)

        key = (self.kernel, self._gamma, self.degree, self.coef0, X.shape,
               hashlib.sha1(X.tobytes()).digest())
        if key not in _kernel_cache:
            _kernel_cache.clear()   # first, so two matrices never share the memory
            _kernel_cache[key] = kernel(X, X)
        return _kernel_cache[key]

    def _resolve_gamma(self, X: np.ndarray) -> float:
        """Turn ``"scale"`` / ``"auto"`` into a number for the training data `X`."""
        if self.gamma == "scale":
            variance = X.var()
            return 1.0 / (X.shape[1] * variance) if variance > 0 else 1.0
        if self.gamma == "auto":
            return 1.0 / X.shape[1]
        return float(self.gamma)

    def _select_pair(
            self, errors: np.ndarray, can_rise: np.ndarray, can_fall: np.ndarray,
            Kmat: np.ndarray, diagonal: np.ndarray) -> Tuple[int, int, float, float]:
        """Choose the two samples to optimise next (LIBSVM's second-order rule).

        Args:
            errors: ``sum_k(alpha_k * y_k * K(x_k, x_i)) - y_i`` per sample
                (the prediction error, without the bias).
            can_rise: Samples whose ``alpha * y`` can still increase.
            can_fall: Samples whose ``alpha * y`` can still decrease.
            Kmat: Kernel matrix of the training samples.
            diagonal: Diagonal of `Kmat`.

        Returns:
            ``(i, j, lowest, highest)``: the pair, the lowest error of the
            samples that can rise (sample i's) and the highest error of those
            that can fall. The KKT conditions hold when ``highest <= lowest``.
        """
        # i breaks the KKT conditions the most
        rise_errors = np.where(can_rise, errors, np.inf)
        i = int(np.argmin(rise_errors))
        fall_errors = np.where(can_fall, errors, -np.inf)

        # j improves the objective the most when paired with i
        gap = fall_errors - rise_errors[i]
        curvature = np.maximum(diagonal[i] + diagonal - 2 * Kmat[i], _MIN_CURVATURE)
        j = int(np.argmax(np.where(gap > 0, gap * gap / curvature, -1.0)))
        return i, j, float(rise_errors[i]), float(fall_errors.max())

    def _store_train_result(self, alpha: np.ndarray, bias: float, X: np.ndarray, y: np.ndarray) -> None:
        """Keep only the support vectors (alpha > 0) and the bias."""
        is_support = alpha > _ALPHA_EPSILON
        self.support_vectors = X[is_support]
        self.support_y = y[is_support]
        self.support_alpha = alpha[is_support]
        self.bias = bias

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BinarySVM":
        """Train on two-class data with SMO.

        Args:
            X: Training features of shape ``(n_samples, n_features)``.
            y: Training labels with exactly two distinct values, any type.

        Returns:
            The model itself, so calls can be chained.

        Raises:
            ValueError: If `X` is not 2-D or holds NaN or infinity, `X` and
                `y` differ in length, or `y` does not have exactly two classes.

        Warns:
            ConvergenceWarning: If training stopped at `max_iteration`.
        """
        X, y = _check_fit_input(X, y)
        X = X.astype(np.float64)
        if not np.isfinite(X).all():
            raise ValueError("'X' contains NaN or infinity")
        self.classes = np.unique(y)
        if len(self.classes) != 2:
            raise ValueError(f"BinarySVM needs exactly 2 classes, got {len(self.classes)}; "
                             f"use SVM for more")
        y = np.where(y == self.classes[1], 1.0, -1.0)   # SMO needs labels -1 / +1

        self._gamma = self._resolve_gamma(X)

        m: int = X.shape[0]
        Kmat: np.ndarray = self._kernel_matrix(X)
        diagonal: np.ndarray = Kmat.diagonal()

        alpha: np.ndarray = np.zeros(m)
        errors: np.ndarray = -y              # f(x_i) - y_i without the bias
        can_rise: np.ndarray = y > 0         # alpha * y can still increase
        can_fall: np.ndarray = y < 0         # alpha * y can still decrease
        current_iteration: int = 0

        while True:
            i, j, lowest, highest = self._select_pair(errors, can_rise, can_fall, Kmat, diagonal)

            # Converged: every sample satisfies the KKT conditions
            # ("not >=" instead of "<" also stops if the numbers overflow to NaN)
            if not highest - lowest >= 2 * self.tolerance:
                break
            # Out of budget
            if self.max_iteration > 0 and current_iteration >= self.max_iteration:
                warnings.warn(f"SVM stopped at max_iteration={self.max_iteration} before "
                              f"converging", ConvergenceWarning)
                break

            # Move alpha_i * y_i up and alpha_j * y_j down by the best step
            # that keeps both alphas between 0 and C
            curvature = max(diagonal[i] + diagonal[j] - 2 * Kmat[i, j], _MIN_CURVATURE)
            step = min((errors[j] - errors[i]) / curvature,
                       self.C - alpha[i] if y[i] > 0 else alpha[i],
                       alpha[j] if y[j] > 0 else self.C - alpha[j])
            alpha[i] += y[i] * step
            alpha[j] -= y[j] * step
            errors += step * (Kmat[i] - Kmat[j])

            for k in (i, j):
                # Snap to the exact bound, so rounding leaves no tiny steps behind
                if alpha[k] < 1e-12 * self.C:
                    alpha[k] = 0.0
                elif alpha[k] > (1 - 1e-12) * self.C:
                    alpha[k] = self.C
                below_C, above_0 = alpha[k] < self.C, alpha[k] > 0
                can_rise[k], can_fall[k] = (below_C, above_0) if y[k] > 0 else (above_0, below_C)

            current_iteration += 1

        bias = -(lowest + highest) / 2
        self.n_iteration = current_iteration
        self._store_train_result(alpha, bias, X, y)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Raw output ``sum(alpha_i * y_i * K(x_i, x)) + bias`` for every row of `X`.

        Positive values mean ``classes[1]``, negative values ``classes[0]``;
        the further from 0, the more confident.

        Raises:
            NotTrainedError: If `fit` has not been called yet.
        """
        if self.bias is None:
            raise NotTrainedError()

        X = _check_predict_input(X, self.support_vectors.shape[1]).astype(np.float64)
        kernel = self.kernel_list[self.kernel]
        return kernel(X, self.support_vectors) @ (self.support_alpha * self.support_y) + self.bias

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the label (one of `classes`) of every row of `X`.

        Args:
            X: Features of shape ``(n_samples, n_features)``, or a single
                sample of shape ``(n_features,)``.

        Returns:
            Array of shape ``(n_samples,)``.

        Raises:
            NotTrainedError: If `fit` has not been called yet.
        """
        return np.where(self.decision_function(X) >= 0, self.classes[1], self.classes[0])


class SVM(Model):
    """Multi-class support vector machine (one-vs-one).

    `fit` trains one `BinarySVM` for every pair of classes, on the samples
    of those two classes only (6 models for 4 classes). `predict` lets every
    pair model vote and returns the class with the most votes; a tie goes to
    the class that sorts first. This is the same scheme scikit-learn's
    ``SVC`` uses. With two classes it is a single `BinarySVM`.

    Args:
        Same as `BinarySVM`; every pair model gets the same values.

    Attributes:
        classes: All labels, sorted.
        models: The trained pair models, keyed by ``(index_a, index_b)``
            into `classes`.

    Raises:
        ValueError: If a hyperparameter is out of range or unknown.
    """

    def __init__(
            self, C: float = 1.0,
            kernel: Kernel = 'linear',
            degree: int = 3, gamma: Literal['scale', 'auto'] | float = 'scale',
            coef0: float = 0.0, random_state: int | None = None,
            tolerance: float = 1e-3, max_iteration: int = DEFAULT_MAX_ITERATION):
        _check_svm_params(C, kernel, degree, gamma, tolerance, max_iteration)
        self.C = C
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        self.random_state = random_state
        self.tolerance = tolerance
        self.max_iteration = max_iteration

        self.classes: np.ndarray | None = None
        self.models: Dict[Tuple[int, int], BinarySVM] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVM":
        """Train one `BinarySVM` per pair of classes.

        Args:
            X: Training features of shape ``(n_samples, n_features)``.
            y: Training labels with at least two distinct values, any type.

        Returns:
            The model itself, so calls can be chained.

        Raises:
            ValueError: If `X` is not 2-D, `X` and `y` differ in length, or
                `y` has fewer than two classes.
        """
        X, y = _check_fit_input(X, y)
        self.classes = np.unique(y)
        if len(self.classes) < 2:
            raise ValueError(f"SVM needs at least 2 classes, got {len(self.classes)}")

        self.models = {}
        for a, b in combinations(range(len(self.classes)), 2):
            in_pair = (y == self.classes[a]) | (y == self.classes[b])
            self.models[(a, b)] = BinarySVM(
                C=self.C, kernel=self.kernel, degree=self.degree, gamma=self.gamma,
                coef0=self.coef0, random_state=self.random_state,
                tolerance=self.tolerance, max_iteration=self.max_iteration,
            ).fit(X[in_pair], y[in_pair])

        # print("Model ready to be used for prediction!!!")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the label of every row of `X` by one-vs-one voting.

        Args:
            X: Features of shape ``(n_samples, n_features)``, or a single
                sample of shape ``(n_features,)``.

        Returns:
            Array of shape ``(n_samples,)`` with labels from `classes`.

        Raises:
            NotTrainedError: If `fit` has not been called yet.
        """
        if not self.models:
            raise NotTrainedError()

        X = np.atleast_2d(np.asarray(X))
        votes = np.zeros((X.shape[0], len(self.classes)), dtype=int)
        for (a, b), model in self.models.items():
            # BinarySVM's positive class is the later label, classes[b]
            positive = model.decision_function(X) >= 0
            votes[:, b] += positive
            votes[:, a] += ~positive
        # argmax picks the first class on a tie
        return self.classes[np.argmax(votes, axis=1)]


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------

def save_model(model: Model, file_name: str = "model", folder: Path = MODEL_FOLDER) -> Path:
    """Save a model to ``folder / f"{file_name}.pkl"`` with pickle.

    The folder is created if needed.

    Returns:
        Path of the saved file.

    Raises:
        SaveModelError: If the file cannot be written; the original error
            is attached as its cause.
    """
    path = Path(folder) / f"{file_name}.pkl"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as file:
            pickle.dump(model, file)
    except (OSError, pickle.PicklingError) as e:
        raise SaveModelError(f"Model cannot be saved to '{path}': {e}") from e
    print(f"model saved to {path}")
    return path


def load_model(file_name: str = "model", folder: Path = MODEL_FOLDER) -> Model:
    """Load a model saved by `save_model`.

    Only load files you created yourself: unpickling can run arbitrary code.
    """
    with open(Path(folder) / f"{file_name}.pkl", 'rb') as file:
        return pickle.load(file)


class Standardized(Model):
    def __init__(self, model:Model):
        self.model = model
        self.mean = self.std = None

    def fit(self, X: np.ndarray, y:np.ndarray):
        self.mean,self.std = fit_scaler(X)
        self.model.fit(z_score_standardization(X, self.mean, self.std), y)
        return self

    def predict(self, X):
        return self.model.predict(z_score_standardization(X, self.mean, self.std))