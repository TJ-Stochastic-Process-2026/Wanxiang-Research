"""Phase 4 E_duo. Equal weights, fixed LightGBM parameters and three seeds."""
import numpy as np
import pandas as pd
import lightgbm as lgb
import smooth
from path_models import TREE, ROUNDS, SEEDS, _features


def fit_tree(train, key="full"):
    sites = sorted(train.site.unique())
    blocks, labels = [], []
    for _, df in train.groupby("site"):
        df = df.sort_values("time")
        blocks.append(_features(df, sites))
        labels.append((df.power_mw/df.capacity_mw).to_numpy()[672:])
    active = np.concatenate([b[4] for b in blocks])
    w = np.concatenate([b[3] for b in blocks])[active]
    base = np.concatenate([b[1] for b in blocks])[active]
    x = np.vstack([b[0][key] for b in blocks])[active]
    target = (np.concatenate(labels)[active]-base)/w
    data = lgb.Dataset(x,label=target,weight=w,params=TREE)
    return sites, [lgb.train(dict(TREE,seed=s),data,num_boost_round=ROUNDS) for s in SEEDS]


def tree_values(bundle, history, forecast, key="full"):
    sites, trees = bundle
    x, base, _, scale, active = _features(pd.concat([history,forecast],ignore_index=True),sites)
    residuals = [tree.predict(x[key],num_threads=1) for tree in trees]
    cap = float(forecast.capacity_mw.iloc[0])

    def project(residual):
        return np.clip(cap*np.where(active,base+scale*residual,0),0,cap)

    return project(np.mean(residuals,axis=0)), [project(p) for p in residuals]


def fit(train):
    return smooth.fit(train), fit_tree(train)


def predict(models, history, forecast):
    analog, trees = models
    tree, _ = tree_values(trees,history,forecast)
    return .5*(smooth.predict(analog,history,forecast)+tree)
