import numpy as np
import pandas as pd


def valid_block_starts(timestamps, block_length):
    """Find starting positions of consecutive hourly blocks."""

    n = len(timestamps)

    if not 1 <= block_length <= n:
        raise ValueError("Invalid block length")

    if block_length == 1:
        return np.arange(n)

    # Identify temporal gaps using timedeltas directly
    gaps = (
        timestamps[1:] - timestamps[:-1]
        != pd.Timedelta(hours=1)
    )

    cumulative = np.concatenate(([0], np.cumsum(gaps)))

    starts = np.arange(n - block_length + 1)

    valid = (
        cumulative[starts + block_length - 1]
        - cumulative[starts]
    ) == 0

    return starts[valid]


def moving_block_bootstrap(n, block_length, rng, valid_starts):
    """Moving block bootstrap following Goehry et al. (2023)."""

    # Number of blocks to draw
    K = n // block_length

    if len(valid_starts) == 0:
        raise ValueError("No valid blocks available")

    # Randomly select block starting indices with replacement
    starts = rng.choice(
        valid_starts,
        size=K,
        replace=True
    )

    # Construct and concatenate the selected blocks
    sampled_indices = (
        starts[:, None] + np.arange(block_length)
    ).ravel() # we flatten the array to get a 1D array of indices

    return sampled_indices
