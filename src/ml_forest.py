"""Pure-NumPy CART Decision Tree and Random Forest classifier.

Avoids external compiled Cython/DLL extensions while providing standard Gini
splitting, bootstrap aggregation, feature subsampling, probability prediction,
feature importances, and JSON model serialization.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class TreeNode:
    feature_idx: int | None = None
    threshold: float | None = None
    left: TreeNode | None = None
    right: TreeNode | None = None
    probs: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.probs is not None:
            return {"probs": self.probs}
        return {
            "f": self.feature_idx,
            "t": self.threshold,
            "l": self.left.to_dict() if self.left else None,
            "r": self.right.to_dict() if self.right else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TreeNode:
        if "probs" in data:
            return cls(probs=data["probs"])
        return cls(
            feature_idx=data["f"],
            threshold=data["t"],
            left=cls.from_dict(data["l"]) if data["l"] else None,
            right=cls.from_dict(data["r"]) if data["r"] else None,
        )


class DecisionTreeModel:
    """CART Decision Tree classifier using Gini impurity."""

    def __init__(
        self,
        max_depth: int = 8,
        min_samples_leaf: int = 3,
        max_features: int | None = None,
        random_state: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.classes_: list[str] = []
        self.feature_importances_: np.ndarray | None = None
        self.root: TreeNode | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> DecisionTreeModel:
        classes = sorted(set(y.tolist()))
        self.classes_ = classes
        class_to_idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([class_to_idx[v] for v in y], dtype=np.int64)
        weights = np.ones(len(y), dtype=np.float64) if sample_weight is None else sample_weight.astype(np.float64)

        n_features = X.shape[1]
        self._importances = np.zeros(n_features, dtype=np.float64)
        self._rng = np.random.default_rng(self.random_state)
        self._n_classes = len(classes)
        self._total_weight = float(weights.sum())

        self.root = self._build(X, y_idx, weights, depth=0)
        total_imp = float(self._importances.sum())
        self.feature_importances_ = self._importances / total_imp if total_imp > 0 else self._importances
        return self

    def _gini(self, counts: np.ndarray) -> float:
        total = counts.sum()
        if total <= 0:
            return 0.0
        p = counts / total
        return float(1.0 - np.sum(p * p))

    def _leaf_probs(self, y_idx: np.ndarray, weights: np.ndarray) -> list[float]:
        counts = np.bincount(y_idx, weights=weights, minlength=self._n_classes)
        total = counts.sum()
        return (counts / total).tolist() if total > 0 else [1.0 / self._n_classes] * self._n_classes

    def _best_split(
        self, X: np.ndarray, y_idx: np.ndarray, weights: np.ndarray
    ) -> tuple[int | None, float | None, float]:
        n_samples, n_features = X.shape
        if n_samples < 2 * self.min_samples_leaf:
            return None, None, 0.0

        parent_counts = np.bincount(y_idx, weights=weights, minlength=self._n_classes)
        parent_gini = self._gini(parent_counts)
        if parent_gini == 0.0:
            return None, None, 0.0

        parent_w = float(parent_counts.sum())
        k = self.max_features if self.max_features is not None else n_features
        feat_indices = self._rng.choice(n_features, size=min(k, n_features), replace=False)

        best_gain = 0.0
        best_feat: int | None = None
        best_thresh: float | None = None

        for f in feat_indices:
            col = X[:, f]
            unique_vals = np.unique(col)
            if len(unique_vals) <= 1:
                continue
            # Evaluate up to 24 quantile thresholds for speed and generalization
            if len(unique_vals) > 24:
                thresholds = np.unique(np.quantile(col, np.linspace(0.05, 0.95, 20)))
            else:
                thresholds = 0.5 * (unique_vals[:-1] + unique_vals[1:])

            for t in thresholds:
                left_mask = col <= t
                n_left = int(left_mask.sum())
                n_right = n_samples - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                l_counts = np.bincount(y_idx[left_mask], weights=weights[left_mask], minlength=self._n_classes)
                r_counts = parent_counts - l_counts
                w_l = float(l_counts.sum())
                w_r = parent_w - w_l
                if w_l <= 0 or w_r <= 0:
                    continue
                weighted_gini = (w_l / parent_w) * self._gini(l_counts) + (w_r / parent_w) * self._gini(r_counts)
                gain = (parent_w / self._total_weight) * (parent_gini - weighted_gini)
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thresh = float(t)

        return best_feat, best_thresh, best_gain

    def _build(self, X: np.ndarray, y_idx: np.ndarray, weights: np.ndarray, depth: int) -> TreeNode:
        if depth >= self.max_depth or len(np.unique(y_idx)) == 1:
            return TreeNode(probs=self._leaf_probs(y_idx, weights))
        feat, thresh, gain = self._best_split(X, y_idx, weights)
        if feat is None or thresh is None or gain <= 1e-7:
            return TreeNode(probs=self._leaf_probs(y_idx, weights))

        self._importances[feat] += gain
        left_mask = X[:, feat] <= thresh
        return TreeNode(
            feature_idx=feat,
            threshold=thresh,
            left=self._build(X[left_mask], y_idx[left_mask], weights[left_mask], depth + 1),
            right=self._build(X[~left_mask], y_idx[~left_mask], weights[~left_mask], depth + 1),
        )

    def _predict_row(self, node: TreeNode, row: np.ndarray) -> list[float]:
        while node.probs is None:
            if row[node.feature_idx] <= node.threshold:  # type: ignore[index,operator]
                node = node.left  # type: ignore[assignment]
            else:
                node = node.right  # type: ignore[assignment]
        return node.probs

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_row(self.root, row) for row in X], dtype=np.float64)  # type: ignore[arg-type]

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return np.array([self.classes_[i] for i in idx])


class RandomForestModel:
    """Bootstrap-aggregated Random Forest classifier with class-balance weighting."""

    def __init__(
        self,
        n_estimators: int = 80,
        max_depth: int = 10,
        min_samples_leaf: int = 2,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.classes_: list[str] = []
        self.feature_names_: list[str] = []
        self.feature_importances_: np.ndarray | None = None
        self.trees: list[DecisionTreeModel] = []

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str] | None = None) -> RandomForestModel:
        rng = np.random.default_rng(self.random_state)
        self.classes_ = sorted(set(y.tolist()))
        n_samples, n_features = X.shape
        self.feature_names_ = feature_names or [f"f{i}" for i in range(n_features)]
        max_feats = max(1, int(np.sqrt(n_features)))

        # Balanced sample weights
        unique_cls, counts = np.unique(y, return_counts=True)
        cls_w = {c: n_samples / (len(unique_cls) * cnt) for c, cnt in zip(unique_cls, counts)}
        weights = np.array([cls_w[val] for val in y], dtype=np.float64)

        self.trees = []
        imp_sum = np.zeros(n_features, dtype=np.float64)

        for i in range(self.n_estimators):
            idx = rng.integers(0, n_samples, size=n_samples)
            tree = DecisionTreeModel(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_feats,
                random_state=self.random_state + i + 1,
            )
            tree.fit(X[idx], y[idx], sample_weight=weights[idx])
            # Align tree classes if a bootstrap sample missed a rare class
            if tree.classes_ != self.classes_:
                tree = self._align_tree_classes(tree)
            self.trees.append(tree)
            if tree.feature_importances_ is not None:
                imp_sum += tree.feature_importances_

        self.feature_importances_ = imp_sum / max(1, len(self.trees))
        return self

    def _align_tree_classes(self, tree: DecisionTreeModel) -> DecisionTreeModel:
        class_map = {c: i for i, c in enumerate(tree.classes_)}

        def remap(node: TreeNode) -> None:
            if node.probs is not None:
                node.probs = [node.probs[class_map[c]] if c in class_map else 0.0 for c in self.classes_]
            else:
                if node.left:
                    remap(node.left)
                if node.right:
                    remap(node.right)

        if tree.root:
            remap(tree.root)
        tree.classes_ = list(self.classes_)
        return tree

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = np.mean([t.predict_proba(X) for t in self.trees], axis=0)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return np.array([self.classes_[i] for i in idx])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "classes": self.classes_,
            "feature_names": self.feature_names_,
            "feature_importances": self.feature_importances_.tolist() if self.feature_importances_ is not None else [],
            "trees": [t.root.to_dict() for t in self.trees if t.root is not None],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> RandomForestModel:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rf = cls(n_estimators=len(payload["trees"]))
        rf.classes_ = payload["classes"]
        rf.feature_names_ = payload["feature_names"]
        rf.feature_importances_ = np.array(payload["feature_importances"], dtype=np.float64)
        rf.trees = []
        for t_dict in payload["trees"]:
            t = DecisionTreeModel()
            t.classes_ = rf.classes_
            t.root = TreeNode.from_dict(t_dict)
            rf.trees.append(t)
        return rf
