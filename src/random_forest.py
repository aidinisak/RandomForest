import numpy as np
from joblib import Parallel, delayed
from src.regression_tree import RegressionTree
from src.bootstrap import valid_block_starts, moving_block_bootstrap


def _fit_single_tree(X, y, max_features, sampled_indices, seed, min_samples_split=5):
    """Train a single bootstrap tree."""

    # Train the tree
    tree = RegressionTree(
            max_features=max_features,
            seed=seed,
            min_samples_split=min_samples_split
        )
    tree.fit(X[sampled_indices], y[sampled_indices])

    return tree


class RandomForestFromScratch:

    def __init__(self, n_trees=100, max_features=4, seed=42, n_jobs=4, min_samples_split=5, block_length=1):
        """Create a random forest of regression trees."""

        self.n_trees = n_trees
        self.max_features = max_features
        self.seed = seed
        self.n_jobs = n_jobs
        self.min_samples_split = min_samples_split
        self.block_length = block_length

        self.trees = []
        
    def fit(self, X, y, timestamps=None):
        """Train the bootstrap regression trees in parallel."""

        X = np.asarray(X, dtype=float) # convert feature matrix into NumPy array containing floating-point numbers
        y = np.asarray(y, dtype=float)

        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y): # Check if X 2-dim, y 1-dim and bot hcontain same amount of data
            raise ValueError("Invalid dimensions of X or y")

        if X.shape[0] == 0 or X.shape[1] == 0: # atleast one obersvation and one feature
            raise ValueError("Empty training data")

        if not np.isfinite(X).all() or not np.isfinite(y).all(): # no NaN or infinity
            raise ValueError("X and y must contain finite values")

        if self.n_trees < 1 or self.max_features < 1: # forest has atleast one tree and one feature is considered at each split
            raise ValueError("Invalid forest parameters")

        n = len(y) # number of training observations 
        rng = np.random.default_rng(self.seed) # generating random seeds for the reg trees

        if timestamps is not None:
            # determines where a bootrstrap block can start (there are n-b+1 overlapping block where b block lenght)
            valid_starts = valid_block_starts(
                timestamps,
                self.block_length
            )

        else:

            valid_starts = np.arange(
                n - self.block_length + 1
            )

        # Generate bootstrap samples and individual tree seeds
        tasks = []

        for _ in range(self.n_trees):

            sampled_indices = moving_block_bootstrap(
                n=n,
                block_length=self.block_length,
                rng=rng,
                valid_starts=valid_starts
            )
            # generate the indices of the observations belonging to the bootrstrap sample for the current tree

            tree_seed = int(rng.integers(0, 2**32 - 1))
            # store tuple: bootstrap indices and seed 
            tasks.append((sampled_indices, tree_seed))

        # Train independent trees in parallel
        self.trees = Parallel(
            n_jobs=self.n_jobs,
            prefer="processes",
            verbose=10
        )(
            delayed(_fit_single_tree)( # delayed() packages the function and its arguments into a task that joblib can execute (to parallelize and not train the tree sequential)
                X,
                y,
                self.max_features,
                sampled_indices,
                tree_seed,
                self.min_samples_split
            )
            for sampled_indices, tree_seed in tasks
        )

        return self

    def predict(self, X):
        """Average the predictions of all trees in the forest."""

        if not self.trees:
            raise RuntimeError("Forest has not been fitted")

        X = np.asarray(X, dtype=float)

        predictions = np.zeros(len(X), dtype=float)

        for tree in self.trees:
            predictions += tree.predict(X)

        return predictions / len(self.trees)