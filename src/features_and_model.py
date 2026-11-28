import re, sys, pandas as pd, numpy as np
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import proportional_hazard_test

POL = ['erdoğan','erdogan','kılıçdaroğlu','kilicdaroglu','akp','chp','mhp','hdp','iyi parti','akşener','aksener',
 'bahçeli','bahceli','imamoğlu','imamoglu','mansur yavaş','davutoğlu','babacan','muharrem ince','sinan oğan',
 'seçim','secim','sandık','sandik','cumhurbaşkan','cumhurbaskan','ittifak','altılı masa','6lı masa','yüksek seçim','ysk',
 'milletvekili','meclis','iktidar','muhalefet','hükümet','hukumet','miting','tutanak','kurultay','kayyum','anayasa',
 'saadet','deva partisi','gelecek partisi','demirtaş','demirtas','parti','#istifa','reis',
 'başbakan','bakan ','belediye','vekil']
NOT_POL = ['partizan', 'moreishere']   # anahtar kelime içeren ama politik olmayan alt diziler

def norm_tr(s): return s.replace('İ','i').replace('I','ı').lower()   # Türkçe: I -> ı
def is_pol(n):
    # hem Türkçe hem ASCII küçük harfe çevir: 'IMAMOGLU' -> 'imamoglu' da eşleşsin
    for f in {norm_tr(n), n.lower()}:
        f = ' '+f+' '
        for x in NOT_POL: f = f.replace(x, '')
        if any(k in f for k in POL): return True
    return False

def features(d):
    loc = d.first_seen + pd.Timedelta(3, unit='h')   # yerel saat (UTC+3)
    # örnekleme aralığı (15 dk -> 31 Eki 2022'den itibaren 10 dk -> Şubat 2023'ten itibaren ~8 dk):
    # tek snapshot'lık episode 0 dk olmasın
    iv = np.select([d.first_seen < '2022-10-31', d.first_seen < '2023-02-01'],[15,10],default=8)
    d['sampling_min'] = iv
    d['dur_h'] = (d.duration_min + iv)/60
    d['event'] = (~d.censored_right).astype(int)
    d['night'] = loc.dt.hour.isin([0,1,2,3,4,5]).astype(int)
    d['weekend'] = (loc.dt.weekday>=5).astype(int)
    d['hashtag'] = d.name.str.startswith('#').astype(int)
    d['n_words'] = d.name.str.split().str.len().clip(upper=5)
    d['political'] = d.name.map(is_pol).astype(int)
    d['rank_entry'] = d.rank0
    d['period'] = np.select([loc<'2023-02-06', loc<'2023-04-01', loc<'2023-05-14'],
                            ['0_pre_quake','1_post_quake','2_campaign'],default='3_post_first_round')
    return d

COVS = ['political','hashtag','night','weekend','n_words','rank_entry']
def design(m, covs=COVS):
    X = pd.get_dummies(m[['dur_h','event',*covs,'period']], columns=['period'], drop_first=True, dtype=float)
    X['name'] = m.name.values
    return X

def cox(X, **kw):
    # aynı trend adı birçok episode'da tekrar ediyor -> trend adına göre kümelenmiş (robust) standart hata
    return CoxPHFitter().fit(X, 'dur_h', 'event', cluster_col='name', **kw)

if __name__ == '__main__':
    d = features(pd.read_csv('data/episodes.csv', parse_dates=['first_seen','last_seen']))
    d.to_csv('data/episodes_features.csv.gz', index=False)

    m = d[~d.left_censored].copy()
    print('episodes',len(d),'left-censored dropped',d.left_censored.sum(),'used',len(m),'events',m.event.sum(),
          'unique trend names',m.name.nunique())
    print('political share',m.political.mean().round(3),'hashtag share',m.hashtag.mean().round(3))
    print('\nMedyan ömür (saat, Kaplan-Meier):')
    kmf=KaplanMeierFitter()
    kmf.fit(m.dur_h,m.event); print(f'  all: n={len(m)} median={kmf.median_survival_time_:.2f}')
    for col in ['political','hashtag','night','weekend','period']:
        for v,g in m.groupby(col):
            kmf.fit(g.dur_h,g.event); print(f'  {col}={v}: n={len(g)} median={kmf.median_survival_time_:.2f}')

    cols = ['exp(coef)','exp(coef) lower 95%','exp(coef) upper 95%','p']
    cph = cox(design(m))
    print('\nCox, kümelenmiş SE (HR>1: daha hızlı biter / ömür kısalır):'); print(cph.summary[cols].round(3).to_string())
    print('concordance',round(cph.concordance_index_,3))
    print('rank 50 vs 1: HR =', round(cph.hazard_ratios_['rank_entry']**49, 2))

    # proportional hazards varsayımı (Schoenfeld artıkları; hız için 20k örneklem)
    Xs = design(m).drop(columns='name').sample(20000, random_state=0)
    ph = proportional_hazard_test(CoxPHFitter().fit(Xs,'dur_h','event'), Xs, time_transform='rank')
    print('\nPH testi (p<0.05: varsayım ihlali):'); print(ph.summary[['test_statistic','p']].round(4).to_string())

    # sağlamlık 1: PH'yi ihlal eden night ve giriş sırası (5'li dilim) strata olarak
    m['rank_q'] = pd.qcut(m.rank_entry, 5, labels=False)
    st = cox(design(m, ['political','hashtag','weekend','n_words','night','rank_q']), strata=['night','rank_q'])
    print('\nStratified Cox (strata: night, rank quintile):'); print(st.summary[cols].round(3).to_string())

    # sağlamlık 2: sadece 31 Eki 2022 sonrası (15 dk örnekleme dönemi hariç)
    m2 = m[m.first_seen >= '2022-10-31']
    s2 = cox(design(m2))
    print(f'\nSadece 31 Eki 2022 sonrası (n={len(m2)}):'); print(s2.summary[cols].round(3).to_string())
