"""Fixed Joint research entry, independent calls."""
from ninth import fit, action


def predict(models,history,forecast):
    return action(models,history,forecast,'Joint')
