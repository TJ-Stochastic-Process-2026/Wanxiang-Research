"""Reproduce the published April–September comparison. No parameter search."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
SITE = ('A', 'B', 'C')
METHODS = ('C_smooth', 'VP', 'Combo', 'GLS', 'Support', 'Guard', 'Half')
END = {60: 90, 90: 273, 120: 151, 151: 181, 181: 273, 212: 243, 243: 273}
VISIBLE = ['site', 'time', 'capacity_mw', 'nwp_ghi', 'nwp_temp']
TRAIN_SHA = '31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a'


def panels(cut, day):
    if cut == 60:
        return ['cold']
    tags = []
    if cut == 90:
        tags.append('fixed')
    if cut == (90 if day <= 181 else 181):
        tags.append('quarter')
    if cut == max(c for c in END if c < day):
        tags.append('month')
    return tags


def data(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != TRAIN_SHA:
        raise ValueError('Expected the original student train.csv, including its line endings.')
    frame = pd.read_csv(path, parse_dates=['time'], float_precision='round_trip')
    return frame[frame.time.dt.dayofyear <= 273].sort_values(['site', 'time']).reset_index(drop=True)


def cases(frame, cut, held):
    for site, station in frame.groupby('site'):
        if held and site != held:
            continue
        for day in range(cut+1, END[cut]+1):
            start = 96*(day-1)
            history = station.iloc[start-672:start].reset_index(drop=True)
            forecast = station.iloc[start:start+96][VISIBLE].reset_index(drop=True)
            assert history.time.iloc[-1] + pd.Timedelta('15min') == forecast.time.iloc[0]
            assert len(history) == 672 and len(forecast) == 96 and day > cut
            yield site, day, history, forecast


def held_prediction(model, history, forecast):
    # For transfer diagnostics the target site never enters the training data.
    import third
    import tenth
    *_, rows, meta = tenth.endpoint(model, history, forecast)
    base = third.evaluate(model, history, forecast)[0]
    pred = {m: base[m] for m in ('VP', 'Combo', 'GLS')}
    for m in ('Support', 'Guard'):
        pred[m] = rows[m]*forecast.capacity_mw.to_numpy()
    pred['Half'] = tenth.mix(pred['Support'], pred['Guard'], .5)
    return pred


def forecast_split(task):
    """Each worker fits on one training prefix. No fitted state crosses tasks."""
    frame, cut, held = task
    for path in (HERE.parent / 'study', HERE, HERE.parent / 'submission'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import smooth as C_smooth
    import VP, Combo, GLS, Support, Guard, solution, sixth
    entries = dict(zip(METHODS, (C_smooth, VP, Combo, GLS, Support, Guard, solution), strict=True))
    with threadpool_limits(limits=1):
        train = frame.loc[(frame.time.dt.dayofyear <= cut) & (frame.site != held)].reset_index(drop=True)
        assert len(train) == cut*96*(2 if held else 3)
        print('Training through day', cut, 'on', ''.join(train.site.unique()), flush=True)
        if held:
            model = sixth.fit(train.copy())
        else:
            trained = {m: mod.fit(train.copy()) for m, mod in entries.items()}
        results = []
        for site, day, history, forecast in cases(frame, cut, held):
            if held:
                values = held_prediction(model, history, forecast)
            else:
                values = {m: mod.predict(trained[m], history.copy(), forecast.copy())
                          for m, mod in entries.items()}
            for key, value in values.items():
                if np.shape(value) != (96,) or not np.isfinite(value).all():
                    raise ArithmeticError((cut, held, site, day, key))
            results.append(forecast[['site', 'time']].assign(cut=cut, held=held, day=day, **values))
    return pd.concat(results, ignore_index=True)


def forecast_all(frame, transfer, jobs):
    held_sites = ('', *SITE) if transfer else ('',)
    tasks = [(frame, cut, held) for cut in END for held in held_sites]
    if jobs == 1:
        return pd.concat(map(forecast_split, tasks), ignore_index=True)
    # map preserves the original cutoff/site order even when workers finish out of order.
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return pd.concat(pool.map(forecast_split, tasks), ignore_index=True)


def summarize(daily, transfer):
    rows = []
    for external in ([False, True] if transfer else [False]):
        methods = list(METHODS[1:] if external else METHODS)
        group = daily[(daily.held != '') == external]
        for tag in ('quarter', 'month', 'fixed', 'cold'):
            chosen = [tag in panels(c, d) for c, d in zip(group.cut, group.day)]
            part = group.loc[chosen]
            if (len(part) != (90 if tag == 'cold' else 549)
                    or part.duplicated(['site','day']).any() or part[methods].isna().any().any()):
                raise ValueError('Missing or repeated forecasts in '+tag)
            by_site = part.groupby('site')[methods].mean()
            for station, vals in [*by_site.iterrows(), ('all', by_site.mean(axis=0))]:
                rows.append(dict(panel=('out_' if external else '')+tag, site=station, **vals.to_dict()))
    scores = pd.DataFrame(rows)
    base = scores[scores.site == 'all'].set_index('panel').loc[['quarter','month','fixed'],list(METHODS)]
    comparison = base.T.copy()
    comparison['max_regret'] = base.sub(base.min(axis=1), axis=0).max(axis=0)
    return scores, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--transfer', action='store_true')
    parser.add_argument('--jobs', type=int, default=1, choices=range(1, 9),
                        help='Independent cutoff/site workers. Use 1 to minimize memory.')
    args = parser.parse_args()
    frame = data(args.train)
    args.out.mkdir(parents=True, exist_ok=False)
    predictions = forecast_all(frame, args.transfer, args.jobs)
    predictions.to_csv(args.out/'predictions.csv', index=False)
    joined = predictions.merge(frame[['site', 'time', 'capacity_mw', 'power_mw']],
                               on=['site','time'], how='left', validate='many_to_one')
    errors = (joined[list(METHODS)].sub(joined.power_mw, axis=0).abs()
              .div(joined.capacity_mw, axis=0)*100)
    keys = ['held', 'cut', 'site', 'day']
    daily = pd.concat([joined[keys], errors], axis=1).groupby(keys, as_index=False).mean()
    daily.to_csv(args.out/'daily.csv', index=False)
    scores, table = summarize(daily, args.transfer)
    scores.to_csv(args.out/'scores.csv', index=False)
    table.to_csv(args.out/'comparison.csv', index_label='model')
    print(table)


if __name__ == '__main__':
    main()
