"""E_profile research challenger. Standalone with solar.py, smooth.py and profile_trees.py."""
import smooth
import profile_trees


def fit(train):
    return smooth.fit(train), profile_trees.fit(train)


def predict(models, history, forecast):
    analog, trees = models
    a = smooth.predict(analog, history, forecast)
    b = profile_trees.predict(trees, history, forecast)["T_profile"]
    return (a+b)/2
