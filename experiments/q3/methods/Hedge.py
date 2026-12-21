"""Fixed daily Hedge research entry."""
from sixth import fit
from tenth import evaluate


def predict(models,history,forecast):
    return evaluate(models,history,forecast,'Hedge')
