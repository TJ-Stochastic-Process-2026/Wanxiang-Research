"""Historical latent weather diagnostics. No forecasts of power or access to the validation period."""
from pathlib import Path
import sys
import os
import time
from datetime import datetime
import hashlib
import json
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from scipy.special import logsumexp


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gaussian(x, mu, var):
    return -.5*(np.log(2*np.pi*var)+(x[:,None,:]-mu)**2/var).sum(axis=2)


def estep(logpdf, P):
    """Scaled forward-backward for EM on training observations only, uniform initial law."""
    offset = logpdf.max(axis=1)
    b = np.exp(logpdf-offset[:,None])
    a = np.empty_like(b)
    c = np.empty(len(b))
    prior = np.ones(len(P))/len(P)
    for t, emission in enumerate(b):
        f = prior*emission
        c[t] = f.sum()
        a[t] = f/c[t]
        prior = a[t]@P
    back = np.ones_like(b)
    for t in range(len(b)-2,-1,-1):
        back[t] = P@(back[t+1]*b[t+1])/c[t+1]
    xi = P * (a[:-1].T@(b[1:]*back[1:]/c[1:,None]))
    return (np.log(c)+offset).sum(),a*back,xi


def train(x,k,seed,plan):
    # Independent comparator is fitted from scratch. No state count or seed chosen by May-June.
    gmm = GaussianMixture(n_components=k, covariance_type="diag", reg_covar=.01,
                          n_init=1,max_iter=plan["max_iter"],tol=plan["tol"]/len(x),
                          init_params="kmeans",random_state=seed).fit(x)
    mu, var = gmm.means_.copy(), gmm.covariances_.copy()
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(k),k)*.5+np.eye(k)*.5
    old = -np.inf
    converged = False
    for iteration in range(1,plan["max_iter"]+1):
        ll, gamma, xi = estep(gaussian(x,mu,var),P)
        counts = gamma.sum(axis=0)
        if not np.isfinite(ll) or counts.min()<1 or ll+1e-7<old:
            break
        if ll-old < plan["tol"]:
            converged = True
            break
        old = ll
        P = xi/xi.sum(axis=1,keepdims=True)
        mu = gamma.T@x/counts[:,None]
        var = np.maximum((gamma[:,:,None]*(x[:,None,:]-mu)**2).sum(axis=0)/counts[:,None],.01)
    rank = np.argsort(mu[:,0])
    diag = dict(seed=seed,iterations=iteration,loglik=ll,eligible=converged,
                min_days=counts.min(),gmm_eligible=bool(gmm.converged_ and gmm.weights_.min()*len(x)>=1),
                gmm_iterations=gmm.n_iter_,gmm_loglik=gmm.score(x)*len(x))
    return diag,(mu[rank],var[rank],P[rank,:][:,rank],gamma[:,rank]),gmm


def iid_weights(logpdf):
    # Optimize only the mixing proportions, holding the HMM emissions fixed.
    b = np.exp(logpdf-logpdf.max(axis=1,keepdims=True))
    w = np.ones(b.shape[1])/b.shape[1]
    for _ in range(20000):
        p = w*b
        u = (p/p.sum(axis=1,keepdims=True)).mean(axis=0)
        if max(abs(u-w))<1e-10:
            return u
        w = u
    raise ArithmeticError("Fixed-emission mixture did not converge")


def gain_table(x, dates, cut, model, gmm):
    mu,var,P,_ = model
    logpdf = gaussian(x,mu,var)
    prior = iid_weights(logpdf[:cut])
    result = []
    gm = gmm.score_samples(x[cut:])
    for d in range(cut,len(x)):
        q = prior.copy()
        for obs in logpdf[d-7:d]:
            u = q*np.exp(obs-obs.max())
            q = (u/u.sum())@P
        # The target observation enters only via density evaluation, after q is fixed.
        hmm = logsumexp(logpdf[d],b=q)
        iid = logsumexp(logpdf[d],b=prior)
        result.append(dict(date=dates[d],history_start=dates[d-7],history_end=dates[d-1],
            hmm=hmm,iid=iid,gmm=gm[d-cut],gain=hmm-iid,vs_gmm=hmm-gm[d-cut],
            max_prior=q.max(),entropy=-np.sum(q*np.log(np.maximum(q,1e-300)))))
    return prior,pd.DataFrame(result)


def intervals(x,plan):
    rng = np.random.default_rng(plan["seed"])
    n = len(x)
    result = {}
    for j,length in enumerate(plan["block_days"]):
        starts = rng.integers(n,size=(plan["reps"],(n+length-1)//length))
        idx = ((starts[:,:,None]+np.arange(length))%n).reshape(len(starts),-1)[:,:n]
        lo,hi = np.quantile(x[idx].mean(axis=1),[.025,.975])
        suffix = "" if j==0 else str(length)
        result.update({"lo"+suffix:lo,"hi"+suffix:hi})
    return result


def main(run):
    tick = time.monotonic()
    start = datetime.now().astimezone().isoformat(timespec="seconds")
    cfg = json.loads((run/"plan.json").read_text(encoding="utf-8"))
    plan = cfg["latent"]
    source = run/"stats/daily.csv"
    if sha(source)!=json.loads((source.parent/"manifest.json").read_text())["files"]["daily.csv"]:
        raise ValueError("Daily source mismatch")
    daily = pd.read_csv(source,parse_dates=["date"],float_precision="round_trip")
    records,parameters,checks,summaries,states,transitions = [],[],[],[],[],[]
    for site,df in daily.groupby("site"):
        dates = pd.DatetimeIndex(df.date)
        if not dates.equals(pd.date_range(cfg["start"],cfg["explore_end"])):
            raise ValueError("Study dates")
        cut = int((dates<=plan["fit_end"]).sum())
        raw = df[plan["features"]].to_numpy()
        mean,sd = raw[:cut].mean(axis=0),raw[:cut].std(axis=0)
        x = (raw-mean)/sd
        for k in plan["k"]:
            trials = [train(x[:cut],k,seed,plan) for seed in plan["seeds"]]
            winner,model,_ = max((z for z in trials if z[0]["eligible"]),key=lambda z:z[0]["loglik"])
            best,_,gmm = max((z for z in trials if z[0]["gmm_eligible"]),key=lambda z:z[0]["gmm_loglik"])
            prior,scored = gain_table(x,dates,cut,model,gmm)
            gains = []
            for row,alt,_ in trials:
                if row["eligible"]:
                    _,alt_scores = gain_table(x,dates,cut,alt,gmm)
                    row["check_gain"] = alt_scores.gain.mean()
                    gains.append(row["check_gain"])
                records.append(dict(site=site,k=k,best=row is winner,best_gmm=row is best,**row))
            checks.append(scored.assign(site=site,k=k))
            mu,var,P,gamma = model
            parameters.append(dict(site=site,k=k,mean=mean.tolist(),sd=sd.tolist(),mu=mu.tolist(),
                var=var.tolist(),P=P.tolist(),prior=prior.tolist(),gmm_mu=gmm.means_.tolist(),
                gmm_var=gmm.covariances_.tolist(),gmm_prior=gmm.weights_.tolist(),
                seed=winner["seed"],gmm_seed=best["seed"]))
            for h in range(k):
                weights = gamma[:,h]
                def avg(name):
                    return np.average(df[name].to_numpy()[:cut],weights=weights)
                states.append(dict(site=site,k=k,state=h+1,days=weights.sum(),share=weights.mean(),
                    self_prob=P[h,h],mean_run=1/(1-P[h,h]) if P[h,h]<1 else np.inf,
                    mean_ghi=np.average(np.expm1(raw[:cut,0]),weights=weights),
                    variation=avg("variability"),bias=avg("ghi_bias"),mae=avg("ghi_mae"),
                    yield_h=avg("yield_h"),temp_bias=avg("temp_bias")))
                for j in range(k):
                    transitions.append(dict(site=site,k=k,source=h+1,dest=j+1,prob=P[h,j]))
            gm_ci = intervals(scored.vs_gmm.to_numpy(),cfg["bootstrap"])
            summaries.append(dict(site=site,k=k,seed=winner["seed"],gmm_seed=best["seed"],
                 gain=scored.gain.mean(),**intervals(scored.gain.to_numpy(),cfg["bootstrap"]),
                 vs_gmm=scored.vs_gmm.mean(),gm_lo=gm_ci["lo"],gm_hi=gm_ci["hi"],
                 may=scored.loc[scored.date.dt.month==5,"gain"].mean(),
                 june=scored.loc[scored.date.dt.month==6,"gain"].mean(),
                 wins=int((scored.gain>0).sum()),eligible=len(gains),
                 min_gain=min(gains),max_gain=max(gains),min_days=winner["min_days"]))
    out = run/"latent"
    out.mkdir()
    for name,table in dict(starts=records,summary=summaries,density=pd.concat(checks),
                           states=states,transitions=transitions).items():
        pd.DataFrame(table).to_csv(out/f"{name}.csv",index=False)
    (out/"parameters.json").write_text(json.dumps(parameters,indent=2,allow_nan=False),encoding="utf-8")
    report = dict(started=start,seconds=round(time.monotonic()-tick,3),script_sha256=sha(Path(__file__)),
        daily_sha256=sha(source),files={p.name:sha(p) for p in out.iterdir()})
    (out/"manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(pd.DataFrame(summaries).round(4).to_string(index=False))
    print(pd.DataFrame(states).query("k==3").round(4).to_string(index=False))


if __name__=="__main__":
    main(Path(sys.argv[1]))
