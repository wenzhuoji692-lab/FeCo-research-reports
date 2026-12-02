"""Usage: python3 check_noise.py draws.bin archived_gaussian.bin output_directory"""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np

bases = [913731,923731,933731,310913731,410923731,510933731,154680121,487310567,762945379]
draws = Path(sys.argv[1]).read_bytes()
prior = Path(sys.argv[2]).read_bytes()
assert len(prior) == 48*65536*8 and draws.startswith(prior)
x = np.frombuffer(draws, dtype=np.float64).reshape(72,65536)
destination = Path(sys.argv[3])
destination.mkdir(exist_ok=True,parents=True)
seeds = [base + rank for base in bases for rank in range(8)]
assert len(set(seeds)) == 72 and max(seeds) <= 900000000
lags = [1,2,3,4,5,10,32]
streams = []
for i, seq in enumerate(x):
    xyz = seq[:(len(seq)//3)*3].reshape(-1,3)
    cross = np.corrcoef(xyz.T)[np.triu_indices(3,1)]
    autocorr = [np.corrcoef(seq[:-k],seq[k:])[0,1] for k in lags]
    row = dict(base=bases[i//8], rank=i%8, rng_seed=seeds[i], n=len(seq), mean=seq.mean(),
               variance=seq.var(ddof=1), max_abs_component_corr=np.max(abs(cross)),
               max_abs_lag_corr=np.max(np.abs(autocorr)))
    streams.append(row)
with (destination/'rng_streams.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(streams[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(streams)
corr = np.corrcoef(x)
output = dict(lags=lags, draws_sha256=hashlib.sha256(draws).hexdigest(),
              old_prefix_sha256=hashlib.sha256(prior).hexdigest())
for group,subset in [('all',range(72)),('historical',range(48)),('proposed',range(48,72))]:
    rr=[streams[i] for i in subset]
    output[group]=dict(mean_range=[min(r['mean'] for r in rr),max(r['mean'] for r in rr)],
                       variance_range=[min(r['variance'] for r in rr),max(r['variance'] for r in rr)],
                       component_abs_max=max(r['max_abs_component_corr'] for r in rr),
                       lag_abs_max=max(r['max_abs_lag_corr'] for r in rr),
                       cross_abs_max=max(abs(corr[i,j]) for i,j in itertools.combinations(subset,2)))
output['old_vs_proposed_cross_abs_max']=float(np.max(abs(corr[:48,48:])))
(destination/'rng_summary.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(output))
