"""Run python analyze.py after the six MT-ICL experiments. Only reads the saved CSV/JSON files."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

OUT = Path(__file__).resolve().parent
METHODS = ('none', 'all', 'random', 'similarity', 'median', 'hybrid')
SCORES = ('accuracy', 'kl', 'bce', 'tv', 'bad_kept')
KS = (5, 10, 15)
LEVELS = range(0, 51, 10)
N = 60


def read(file):
    with file.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write(file, rows):
    with (OUT/file).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def key(r):
    return round(100 * float(r['noise'])), r['method']


def values(rows, metric):
    # Each draw has 100 query labels. Restore integer counts before differencing.
    if metric == 'accuracy':
        return [round(float(r[metric]) * 100) / 100 for r in rows]
    return [float(r[metric]) for r in rows]


def load():
    groups, summary = {}, []
    reference = json.loads((OUT.parent/'selection/settings.json').read_text())
    for mu in (0, 4):
        for k in KS:
            name = 'selection' if (mu, k) == (4, 10) else f'selection_mu{mu}_k{k}'
            folder = OUT.parent/name
            config = json.loads((folder/'settings.json').read_text())
            assert config['k'] == k and config['draws'] == N and config['queries'] == 100
            assert config['data'] == reference['data'].replace('wmean4_', f'wmean{mu}_')
            assert all(config[z] == reference[z] for z in ['checkpoint','torch','device','seed','threads'])
            raw = read(folder/'draws.csv')
            lookup = {(*key(r), int(r['draw'])):r for r in raw}
            saved = read(folder/'summary.csv')
            means = {key(r):r for r in saved}
            assert len(raw) == len(lookup) == 2160 and len(saved) == len(means) == 36
            for noise in LEVELS:
                for method in METHODS:
                    rows = [lookup[noise, method, i] for i in range(N)]
                    groups[mu,k,noise,method] = rows
                    kept = {'none':0, 'all':20}.get(method,k)
                    for i,r in enumerate(rows):
                        ids = list(map(int,r['selected'].split()))
                        assert ids == sorted(set(ids)) and len(ids) == int(r['kept']) == kept
                        assert all(0 <= x < 20 for x in ids)
                        assert max(0, kept+noise//5-20) <= int(r['bad_kept']) <= min(kept,noise//5)
                        if k > 5:
                            prev = groups[mu,k-5,noise,method][i]
                            assert set(prev['selected'].split()) <= set(r['selected'].split())
                            if method in ('all','none'):
                                assert all(abs(float(prev[z])-float(r[z])) < 1e-5 for z in SCORES)
                    row = dict(mu=mu, k=k, flip_pct=noise, method=method, kept=kept, n=N, source=name)
                    for z in (*SCORES,'ms','kept'):
                        v = [float(r[z]) for r in rows]
                        assert all(map(math.isfinite, v))
                        assert abs(mean(v)-float(means[noise,method][z])) < 1e-8
                    for z in SCORES:
                        v = values(rows,z)
                        row[z] = mean(v)
                        row[z+'_se'] = stdev(v)/math.sqrt(N)
                    summary.append(row)
    return groups, summary


def paired(groups):
    results = []
    for (mu,k,noise,method), rows in groups.items():
        if method != 'similarity':
            continue
        controls = [(k,m) for m in METHODS if m != method]
        controls += [(j,method) for j in KS if j<k]
        for j, m in controls:
            ctrl = groups[mu,j,noise,m]
            d = dict(mu=mu, flip_pct=noise, similarity_k=k, control=m, control_k=j, n=N)
            for z in ('accuracy','kl','bce','tv'):
                delta = [a-b for a,b in zip(values(rows,z),values(ctrl,z))]
                metric = 'accuracy_pp' if z=='accuracy' else z
                if z=='accuracy':
                    delta = [round(x*100) for x in delta]
                    d.update(wins=sum(x>0 for x in delta), ties=delta.count(0), losses=sum(x<0 for x in delta))
                d[metric] = mean(delta)
                d[metric+'_se'] = stdev(delta)/math.sqrt(N)
            results.append(d)
    return results


if __name__ == '__main__':
    groups, summary = load()
    write('summary_all.csv',summary)
    write('paired.csv',paired(groups))
    print(f'Validated {len(groups)*N} rows and {len(summary)} groups. Paired deltas = similarity minus control.')
