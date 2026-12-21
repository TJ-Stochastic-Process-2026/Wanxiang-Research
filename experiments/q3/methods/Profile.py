"""Fixed shared-error Profile research entry."""
from eleventh import fit, evaluate


def predict(models,history,forecast):
    return evaluate(models,history,forecast,'Profile')
