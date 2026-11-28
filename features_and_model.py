import re, sys, pandas as pd, numpy as np
from lifelines import KaplanMeierFitter, CoxPHFitter

POL = ['erdoğan','erdogan','kılıçdaroğlu','kilicdaroglu','akp','chp','mhp','hdp','iyi parti','akşener','aksener',
 'bahçeli','bahceli','imamoğlu','imamoglu','mansur yavaş','davutoğlu','babacan','muharrem ince','sinan oğan',
 'seçim','secim','sandık','sandik','cumhurbaşkan','cumhurbaskan','ittifak','altılı masa','6lı masa','yüksek seçim','ysk',
 'milletvekili','meclis','iktidar','muhalefet','hükümet','hukumet','miting','tutanak','kurultay','kayyum','anayasa',
 'saadet','deva partisi','gelecek partisi','demirtaş','demirtas','parti','#istifa','reis',
 'başbakan','bakan ','belediye','vekil']
def norm(s): return s.replace('İ','i').replace('I','ı').lower()
def is_pol(n):
    n=' '+norm(n)+' '
    n=n.replace('partizan','')
    return any(k in n for k in POL)

d = pd.read_csv('data/episodes.csv', parse_dates=['first_seen','last_seen'])
# yerel saat (UTC+3)
loc = d.first_seen + pd.Timedelta(3, unit='h')
# örnekleme aralığı dönemine göre: tek snapshot'lık episode 0 dk olmasın
iv = np.select([d.first_seen < '2022-10-31', d.first_seen < '2023-02-01'],[15,10],default=8)
d['dur_h'] = (d.duration_min + iv)/60
d['event'] = (~d.censored_right).astype(int)
d['hour'] = loc.dt.hour
d['night'] = loc.dt.hour.isin([0,1,2,3,4,5]).astype(int)
d['weekend'] = (loc.dt.weekday>=5).astype(int)
d['hashtag'] = d.name.str.startswith('#').astype(int)
d['n_words'] = d.name.str.split().str.len().clip(upper=5)
d['political'] = d.name.map(is_pol).astype(int)
d['rank_entry'] = d.rank0
t = loc
d['period'] = np.select([t<'2023-02-06', t<'2023-04-01', t<'2023-05-14'],
                        ['0_pre_quake','1_post_quake','2_campaign'],default='3_post_first_round')
d['days_to_election'] = (pd.Timestamp('2023-05-14') - t).dt.days
d.to_csv('data/episodes_features.csv.gz', index=False)

m = d[~d.left_censored].copy()
print('episodes',len(d),'left-censored dropped',d.left_censored.sum(),'used',len(m),'events',m.event.sum())
print('political share',m.political.mean().round(3),'hashtag share',m.hashtag.mean().round(3))
print('\nMedyan ömür (saat, Kaplan-Meier):')
kmf=KaplanMeierFitter()
for col in ['political','hashtag','night','weekend']:
    for v,g in m.groupby(col):
        kmf.fit(g.dur_h,g.event); print(f'  {col}={v}: n={len(g)} median={kmf.median_survival_time_:.2f}')
for v,g in m.groupby('period'):
    kmf.fit(g.dur_h,g.event); print(f'  period={v}: n={len(g)} median={kmf.median_survival_time_:.2f}')

X = pd.get_dummies(m[['dur_h','event','political','hashtag','night','weekend','n_words','rank_entry','period']],
                   columns=['period'],drop_first=True,dtype=float)
cph = CoxPHFitter(penalizer=0.0).fit(X,'dur_h','event')
s = cph.summary[['coef','exp(coef)','se(coef)','p']].round(3)
print('\nCox (HR>1: daha hızlı biter / ömür kısalır):'); print(s.to_string())
print('concordance',round(cph.concordance_index_,3))
