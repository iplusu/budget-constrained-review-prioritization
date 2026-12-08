# Mean S0 test AP per model on the four Y/N datasets (Table 7, last rows).
# Input: results/yn5_ranking_metrics_S0.csv (per-seed ranking_metrics.csv rows of the Y/N scope, S0, seeds 42-46).
# Usage: python make_yn_abs_ap.py results/yn5_ranking_metrics_S0.csv  -> rows appended to tables/tab_yn_ap.tex
import csv,statistics as st,collections,sys
DS=['yelpchi_hotel_ynctx','yelpchi_hotel_yn','yelpchi_restaurant_ynctx','yelpchi_restaurant_yn']
MODELS=['B6','G1','G2']; SEEDS={42,43,44,45,46}
d=collections.defaultdict(dict)
for ds,sp,seed,run,scope,cond,ap,auc in csv.reader(open(sys.argv[1])):
    if ds=='dataset_id': continue
    m=run.split('.')[0]
    if sp!='S0' or scope!='global_queue' or cond!='all' or m not in MODELS: continue
    if run!='%s.main.CFULL.deterministic.RC-LOO.full.s%s' % (m,seed): continue
    assert int(seed) not in d[(ds,m)], ('duplicate', ds, m, seed)
    d[(ds,m)][int(seed)]=float(ap)
for ds in DS:
    for m in MODELS: assert set(d[(ds,m)])==SEEDS, ('seeds', ds, m, sorted(d[(ds,m)]))
mean=lambda ds,m: st.mean(d[(ds,m)].values())
# self-check: paired means reproduce Table 7 Panel B AP contrasts
assert abs(mean('yelpchi_hotel_ynctx','G1')-mean('yelpchi_hotel_ynctx','B6')-(-0.0456))<6e-5
assert abs(mean('yelpchi_restaurant_ynctx','G2')-mean('yelpchi_restaurant_ynctx','B6')-(-0.0427))<6e-5
f=lambda ds,m: '%.4f' % mean(ds,m)
rows=['\\addlinespace','\\multicolumn{3}{@{}l}{\\textit{Mean test AP, Y/N + context / Y/N only}} \\\\']
for m in MODELS:
    rows.append('%s & %s / %s & %s / %s \\\\' % (m,*[f(ds,m) for ds in DS]))
print('\n'.join(rows))
