"""Fixed Overlay research entry, independent calls."""
from eighth import fit, action


def predict(models,history,forecast):
    return action(models,history,forecast,'Overlay')
