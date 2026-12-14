from dataclasses import dataclass
import numpy as np


@dataclass
class Node:
    prediction: float
    feature: int | None = None
    threshold: float | None = None
    left: 'Node | None' = None
    right: 'Node | None' = None


class RegressionTree:
    def __init__(self, max_features, seed=0, min_samples_split=5):
        """Create a single CART regressor with random-feature splitting."""
        self.max_features = max_features # How many features to consider when looking for the best split
        self.rng = np.random.default_rng(seed) # Random number generator for reproducibility
        self.min_samples_split = min_samples_split

    def fit(self, X, y):
        """Train the tree on feature matrix X and target vector y."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError('X must be a 2D array and y a 1D array of matching length')
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError('X and y must have no missing or infinite values')
        self.root = self._grow(X, y)
        return self

    def _grow(self, X, y):
        """Recursively build the decision tree from a subset of the data."""
        n, p = X.shape
        node = Node(prediction=float(y.mean())) # Create a new node with the mean of the target values as the predictio

        if n < self.min_samples_split or np.all(y == y[0]):
            return node

        best_loss = np.inf
        best_feature = None
        best_threshold = None
        
        m = min(p, self.max_features) # Determine the number of features to consider for splitting at this node
        if m == p:
            features = np.arange(p)
        else:
            features = self.rng.choice(p, size=m, replace=False)


        # i) take each feature in turn, and for each feature
        # ii) consider all possible splits for that feature
        # iii) compute the squared-error loss for each candidate split 
        # iv) Keep the best split overall for the feature and threshold that minimizes the loss
        for feature in features:
            order = np.argsort(X[:, feature], kind='quicksort')
            # Sort the target values according to the sorted feature values
            xs = X[order, feature]
            ys = y[order]
            # Now all the samples are arranged form smallest to largest for this feature, so we can consider splits between each pair of adjacent samples
            # Candidate splits leaving at least one observation in each child.
            candidates = np.arange(1, n)
            candidates = candidates[xs[candidates - 1] < xs[candidates]]
            if not len(candidates):
                continue
            sums = np.cumsum(ys)
            sq_sums = np.cumsum(ys * ys)
            total_sum = sums[-1]
            total_sq = sq_sums[-1]
            left_n = candidates
            right_n = n - candidates
            left_sum = sums[candidates - 1]
            left_sq = sq_sums[candidates - 1]
            right_sum = total_sum - left_sum
            right_sq = total_sq - left_sq
            # Total SSE of the two children:
            # SSE(S) = sum(y_i^2) - (sum(y_i))^2 / |S|
            losses = (left_sq - left_sum**2 / left_n
                      + right_sq - right_sum**2 / right_n)
            j = int(np.argmin(losses))
            if losses[j] < best_loss:
                k = int(candidates[j])
                best_loss = float(losses[j])
                best_feature = int(feature)
                lower = xs[k - 1]
                upper = xs[k]
                
                threshold = lower + (upper - lower) / 2
                
                if not lower <= threshold < upper:
                    threshold = lower
                
                best_threshold = float(threshold)

        # Stop if no valid split exists.
        if best_feature is None:
            return node

        # Split the data into left and right children based on the best feature and threshold found 
        # and recursively grow the left and right subtrees.
        left_mask = X[:, best_feature] <= best_threshold
        node.feature = best_feature
        node.threshold = best_threshold
        node.left = self._grow(X[left_mask], y[left_mask])
        node.right = self._grow(X[~left_mask], y[~left_mask])
        return node

    def _predict_one(self, x):
        """Return the prediction for a single input vector."""
        node = self.root
        while node.feature is not None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.prediction

    def predict(self, X):
        """Predict the target for each sample in X."""
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(x) for x in X])
