"""Fixed daily Recall research entry."""
from tenth import fit
from tenth import evaluate


def predict(models,history,forecast):
    return evaluate(models,history,forecast,'Recall')
