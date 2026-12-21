"""Fixed shared-error Analog research entry."""
from eleventh import fit, evaluate


def predict(models,history,forecast):
    return evaluate(models,history,forecast,'Analog')
