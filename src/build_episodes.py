"""Istanbul trend snapshot'larından trend 'episode' (ömür) tablosu üretir.
Kullanım: python build_episodes.py <jsons klasörü> <çıktı.csv>
"""
import json, glob, re, sys, datetime as dt
import pandas as pd

SNAP_GAP_MIN = 30      # veri boşluğu eşiği (dk): bu kadar boşlukta gözlem kesilir
ABSENT_TOL_MIN = 60    # trend bu süreden az kaybolup dönerse aynı episode sayılır

P = lambda s: dt.datetime.strptime(s, '%Y-%m-%dT%H:%M:%SZ')

def load(folder):
    snaps = {}
    for f in glob.glob(f'{folder}/*Istanbul_20*.jsons'):
        for line in open(f):
            r = json.loads(line)
            t = P(r['as_of'])
            snaps[t] = r['trends']          # aynı as_of tekrarını ezer
    return dict(sorted(snaps.items()))

def build(snaps):
    times = list(snaps)
    # veri boşluğu sonrası yeni 'segment' başlar
    seg, segs = 0, []
    for i, t in enumerate(times):
        if i and (t - times[i-1]).total_seconds()/60 > SNAP_GAP_MIN:
            seg += 1
        segs.append(seg)
    open_ep, episodes = {}, []   # name -> dict
    def close(name, ep, censored):
        ep['censored_right'] = censored
        ep['duration_min'] = (ep['last_seen'] - ep['first_seen']).total_seconds()/60
        episodes.append(ep)
    for i, t in enumerate(times):
        names = {x['name']: x.get('tweet_volume') for x in snaps[t]}
        # segment değiştiyse açık episode'lar sağdan sansürlü kapanır
        if i and segs[i] != segs[i-1]:
            for n, ep in list(open_ep.items()):
                close(n, ep, True); del open_ep[n]
        for n, v in names.items():
            if n in open_ep:
                ep = open_ep[n]; ep['last_seen'] = t; ep['n_snaps'] += 1
                ep['has_volume'] |= v is not None
                ep['max_volume'] = max(ep['max_volume'], v or 0)
            else:
                open_ep[n] = dict(name=n, first_seen=t, last_seen=t, n_snaps=1,
                                  has_volume=v is not None, max_volume=v or 0,
                                  left_censored=(i == 0 or segs[i] != segs[i-1]),
                                  rank0=[x['name'] for x in snaps[t]].index(n)+1)
        for n, ep in list(open_ep.items()):
            if n not in names and (t - ep['last_seen']).total_seconds()/60 > ABSENT_TOL_MIN:
                close(n, ep, False); del open_ep[n]
    for n, ep in open_ep.items(): close(n, ep, True)
    return pd.DataFrame(episodes)

if __name__ == '__main__':
    s = load(sys.argv[1]); print('snapshots', len(s), min(s), max(s))
    df = build(s); df.to_csv(sys.argv[2], index=False); print(df.shape)
