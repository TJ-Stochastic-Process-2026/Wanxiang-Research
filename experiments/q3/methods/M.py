"""Stage-six M, seven-day inputs and frozen threshold."""
from seventh import fit, action


def predict(models,history,forecast):
    return action(models,history,forecast,'M')
