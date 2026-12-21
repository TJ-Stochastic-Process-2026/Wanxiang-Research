"""Fixed-policy replay. Inner predictions are diagnostic only, never used to retune."""
import json
import time

import numpy as np
import pandas as pd

import assess_development
import engine
import recent


def main(frame, directory, plan, driver):
    directory.mkdir()
    fit_log, training, inner, outer, ghi, calendar = [], {}, [], [], [], []
    assert tuple(plan["fixed_panel"]) == engine.PANEL
    assert (plan["inner_folds"], plan["inner_days"], plan["outer_days"], plan["block_days"]) == (3,24,32,8)

    def evaluate(fold, j, train, first, part, policy=None):
        start = time.monotonic()
        assert train.time.max()+pd.Timedelta(minutes=15)==first==part.time.min()
        assert len(part)==3*96*(24 if j else 32)
        cases = list(engine.cases(part, first, 3 if j else 4))
        for h, f, _ in cases:
            assert len(h)==672 and len(f)==96 and h.time.max()<f.time.min()
            assert list(f)==engine.VISIBLE
            calendar.append(dict(fold=fold,inner=j,site=h.site.iloc[0],fit_end=train.time.max(),
                                 history_start=h.time.iloc[0],history_end=h.time.iloc[-1],target=f.time.iloc[0]))

        if not j:
            inputs = [(str(i),h,f) for i,(h,f,_) in enumerate(cases)]
            naive = driver.replay(train,inputs,True)
            ridge = driver.replay(train,inputs)
            pd.testing.assert_frame_equal(naive[["case_id","time"]],ridge[["case_id","time"]])
        models,_ = engine.fit_base(train)
        extra = recent.fit(train)
        training[f"{fold}-{j}"] = {m.__name__:m.diagnostics(models[m.__name__]) for m in engine.MODULES}
        rows = []
        for i,(h,f,truth) in enumerate(cases):
            values,weather,_ = engine.predict_base(models,h,f)
            extended = recent.predict(extra,h,f)
            if not j:
                values.update(engine.combine(values,policy,f))
                extended["C_nested"] = extended[policy["C_nested"]]
                extended["E_duo"] = (values["C_smooth"]+values["D_tree"])/2
                w = policy["weight_C"]
                extended["E_duo_cv"] = w*values["C_smooth"]+(1-w)*values["D_tree"]
                ref = naive[naive.case_id==str(i)]
                assert np.array_equal(f.time,ref.time)
                values = dict(SeasonalNaive=ref.prediction_mw.to_numpy(),
                              solution=ridge[ridge.case_id==str(i)].prediction_mw.to_numpy(),**values)
                # Align observations only after all methods have returned their forecasts.
                site = f.site.iloc[0]
                observed = part.loc[(part.site==site)&part.time.isin(f.time),"lmd_ghi"].to_numpy()
                ghi.append(dict(fold=fold,inner=j,site=site,date=str(f.time.iloc[0].date()),
                           **{m:float(abs(v-observed).mean()) for m,v in
                              {"raw":f.nwp_ghi.to_numpy(),**weather}.items()}))
            values.update(extended)
            assert all(v.shape==(96,) and np.isfinite(v).all() and
                       np.all((0<=v)&(v<=f.capacity_mw.to_numpy())) for v in values.values())
            arr = truth.assign(**values)
            arr.insert(0,"inner",j)
            arr.insert(0,"fold",fold)
            rows.append(arr)
        fit_log.append(dict(fold=fold,inner=j,fit_end=train.time.max(),train_rows=len(train),
                            cases=len(rows),seconds=time.monotonic()-start))
        print(f"development fold={fold} inner={j} cases={len(rows)}",flush=True)
        return pd.concat(rows,ignore_index=True)

    assert len(plan["historical_policy"])==len(plan["first_targets"])==3
    for fold,(target,policy) in enumerate(zip(plan["first_targets"],plan["historical_policy"]),1):
        assert fold==policy["fold"] and tuple(policy["members"])==engine.PANEL
        start = pd.Timestamp(target)-pd.Timedelta(days=7)
        prefix = frame[frame.time<start]
        for split in engine.inner_splits(prefix):
            inner.append(evaluate(fold,*split))
        section = frame[(frame.time>=start)&(frame.time<start+pd.Timedelta(days=32))]
        outer.append(evaluate(fold,0,prefix,start,section,policy))
    inside = pd.concat(inner,ignore_index=True)
    held = pd.concat(outer,ignore_index=True)
    assert inside.shape==(7776,41) and held.shape==(3456,50)
    for name,data in [("inner",inside),("outer",held),("ghi_mae",pd.DataFrame(ghi)),
                      ("fits",pd.DataFrame(fit_log)),("calendar",pd.DataFrame(calendar))]:
        data.to_csv(directory/(name+".csv"),index=False)
    (directory/"training.json").write_text(json.dumps(training,indent=2,allow_nan=False),encoding="utf8")
    assess_development.main(directory,held,plan["resampling"])
