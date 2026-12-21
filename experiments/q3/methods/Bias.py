"""Fixed shared-error Bias research entry."""
from eleventh import fit, evaluate


def predict(models,history,forecast):
    return evaluate(models,history,forecast,'Bias')
