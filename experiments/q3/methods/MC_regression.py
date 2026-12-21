"""Fixed MC_regression branch for the unmodified course driver."""
from causal import fit as fit_branch, predict


def fit(train):
    return fit_branch(train,'MC_regression')
