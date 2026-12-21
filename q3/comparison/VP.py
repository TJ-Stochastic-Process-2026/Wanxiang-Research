"""Fixed VP forecast from the archived third-stage code."""
from third import fit, evaluate


def predict(models,history,forecast):
    return evaluate(models,history,forecast)[0]['VP']
