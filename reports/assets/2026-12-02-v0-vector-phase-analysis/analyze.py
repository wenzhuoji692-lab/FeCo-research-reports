"""Analyze original V0 LAMMPS thermo blocks and adaptive macro samples (NumPy only).

python analyze.py PROJECT_ROOT OUTPUT_DIRECTORY [--export-stride 100]
Stride 1 exports the vector and phase-curve tables at every 20 fs sample.
The stride affects these two CSV exports only, not any calculations.
"""
import argparse
import csv
import hashlib
import itertools
from pathlib import Path

import numpy as np

SEEDS = (913731, 923731, 933731)
MS = 7744.5504
ORIGIN, PERIOD, GRID, DT = 250000, 10000000, 100, .0002
N = PERIOD // GRID
JOIN = ORIGIN + 5 * PERIOD
HEADER = 'Step v_b c_mvec[1] c_mvec[2] c_mvec[3] c_totalmu v_mxn v_myn v_mzn c_spin[6] c_maxerr c_mumax f_field'.split()
QUANTITIES = ['mz', 'perp', 'total', 'theta_deg']


def log_blocks(path, lengths):
    blocks = []
    block = None
    with path.open() as src:
        for line in src:
            if line.lstrip().startswith('Step '):
                assert block is None and line.split() == HEADER
                block = np.empty((lengths[len(blocks)], 13))
                i = 0
            elif line.startswith('Loop time of'):
                assert block is not None and len(block) == i
                blocks.append(block)
                block = None
            elif block is not None:
                fields = line.split()
                if fields and fields[0].isdigit():
                    assert len(fields) == 13
                    block[i] = fields
                    i += 1
    assert block is None and len(blocks) == len(lengths)
    return blocks


def checksum(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda: f.read(1048576), b''):
            h.update(buf)
    return h.hexdigest()


def to_macro(rows):
    assert np.max(abs(rows[:, 5]-MS)) < 1e-8
    assert np.max(abs(rows[:, 2:5]/MS-rows[:, 6:9])) < 1e-11
    return np.column_stack((rows[:, 0], rows[:, 0]*DT, rows[:, 1], rows[:, 2:5], rows[:, 8], rows[:, 9]))


def angles(m):
    # m is the Cartesian vector normalized by Ms.
    transverse = np.hypot(m[..., 0], m[..., 1])
    total = np.hypot(transverse, m[..., 2])
    cos_theta = np.divide(m[..., 2], total, out=np.full_like(total, np.nan), where=total>0)
    theta = np.degrees(np.arccos(np.clip(cos_theta, -1, 1)))
    phi = np.where(transverse>0, np.arctan2(m[..., 1], m[..., 0]), np.nan)
    return transverse, total, theta, phi


def circular(phi, axis):
    valid = np.isfinite(phi)
    n = valid.sum(axis=axis)
    z = np.where(valid, np.exp(1j*phi), 0j).sum(axis=axis) / np.where(n, n, np.nan)
    R = np.abs(z)
    mean = np.where(R > 1e-12, np.degrees(np.angle(z)), np.nan)
    return mean, R, n


def save(out, name, data):
    with (out/(name+'.csv')).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def read_samples(project, seed, files):
    old = project/'stage2_v0_20261128'/str(seed)/'cycle.log'
    case = project/'v0_cycle8_20261130'/str(seed)/'production'
    new, high = case/'run.log', case/'high.tsv'
    warm, hist = log_blocks(old, [2501, 500001])
    initial, cont = log_blocks(new, [1, 300001])
    for edge in (initial[0], cont[0]):
        assert np.max(abs(edge-hist[-1])) < 1e-8
    assert np.max(abs(warm[-1]-hist[0])) < 1e-8
    macro = np.vstack((to_macro(hist), to_macro(cont[1:])))
    assert np.array_equal(macro[:, 0], ORIGIN+GRID*np.arange(8*N+1))
    grid = macro[5*N:]
    fine = np.vstack((grid[:1], np.loadtxt(str(high))))
    steps = fine[:, 0].astype(np.int64)
    assert np.array_equal(steps, fine[:, 0])
    stride = np.where(abs(fine[:-1, 6]) < .12, 1, np.where(abs(fine[:-1, 6]) < .75, 5, 100))
    assert np.array_equal(steps[1:], (steps[:-1]//stride+1)*stride)
    assert np.max(abs(fine[steps % GRID == 0]-grid)) < 1e-8
    for a in (macro, fine):
        assert np.isfinite(a).all()
        assert np.max(abs(a[:, 2]-np.cos(2*np.pi*(a[:, 0]-ORIGIN)/PERIOD))) < 1e-12
        assert np.max(abs(a[:, 1]-a[:, 0]*DT)) < 1e-8
        assert np.max(abs(a[:, 6]-a[:, 5]/MS)) < 1e-11
    for p in (old, new, high):
        files.append(dict(seed=seed, path=p.relative_to(project).as_posix(), bytes=p.stat().st_size, sha256=checksum(p)))
    return macro, fine


def net_switches(z, threshold):
    poles = np.sign(z[np.abs(z)>=threshold])
    return int(np.count_nonzero(np.diff(poles)))


def reversal(rows, seed, cycle, branch, events):
    m = rows[:, 3:6]/MS
    z = m[:, 2]
    sense = 1 if branch == 'up' else -1
    assert sense*z[0] < -.90 and sense*z[-1] > .90
    # For these measured samples every crossing has a strict sign bracket.
    assert np.all(z != 0)
    idx = np.flatnonzero(np.signbit(z[:-1]) != np.signbit(z[1:]))
    frac = -z[idx]/(z[idx+1]-z[idx])
    mt = m[idx] + frac[:, None]*(m[idx+1]-m[idx])
    mp, mag, theta, phi = angles(mt)
    t = (rows[idx, 0]-ORIGIN + frac*(rows[idx+1, 0]-rows[idx, 0]))*DT
    assert np.all(rows[idx+1, 0]-rows[idx, 0] == 1)
    for j, i in enumerate(idx):
        events.append(dict(seed=seed, cycle=cycle, branch=branch, root=j+1, step_before=int(rows[i,0]),
                           step_after=int(rows[i+1,0]), mz_before=z[i], mz_after=z[i+1], t_ac_ps=t[j],
                           phase=(t[j]/2000)-(cycle-1), mx=mt[j,0], my=mt[j,1], mz=mt[j,2],
                           perp=mp[j], total=mag[j], theta_deg=theta[j], phi_deg=np.degrees(phi[j])))
    hit = np.flatnonzero(sense*z>=.90)[0]
    leave = np.flatnonzero(sense*z[:hit]<=-.90)[-1]
    pol = angles(m[[leave,hit]])[2]
    after = sense*z[hit:]
    return dict(seed=seed, cycle=cycle, branch=branch, roots=len(idx),
                switches_080=net_switches(z,.8), switches_090=net_switches(z,.9), switches_095=net_switches(z,.95),
                root_span_ps=t[-1]-t[0], perp_root_min=mp.min(), perp_root_max=mp.max(),
                crossing_phi_first_deg=np.degrees(phi[0]), crossing_phi_last_deg=np.degrees(phi[-1]),
                pole_to_pole_ps=(rows[hit,0]-rows[leave,0])*DT, theta_leave_deg=pol[0], theta_hit_deg=pol[1],
                dwell_after_last_root_ps=(rows[-1,0]-ORIGIN)*DT-t[-1],
                min_target_signed_mz_after_hit=after.min())


def area(a):
    return np.trapz(a[:,5], a[:,2])


def run(project, out, export_stride):
    out.mkdir(parents=True, exist_ok=True)
    full_curves = {}
    tables = {k:[] for k in ('vector_phase','vector_closure','phase_statistics','phi_distribution',
                             'area_resampling','cycle_vectors','root_vectors','reversal_summary',
                             'window_comparison','source_manifest','reversal_example')}
    with (project/'v0_cycle8_20261130/eight_cycles/cycles.csv').open() as f:
        prior = {(int(r['seed']),int(r['cycle'])):float(r['area']) for r in csv.DictReader(f)}
    pick = np.unique(np.r_[np.arange(0,N+1,export_stride),N])
    for seed in SEEDS:
        macro, fine = read_samples(project, seed, tables['source_manifest'])
        vectors = []
        previous = None
        for c in range(1,9):
            sl = slice((c-1)*N,c*N+1)
            a = macro[sl]
            m = a[:,3:6]/MS
            perp, total, theta, phi = angles(m)
            arrays = [m[:,2],perp,total,theta]
            vectors.append((np.stack(arrays),phi))
            assert np.isfinite(theta).all()
            row = dict(seed=seed,cycle=c,area=abs(area(a)))
            assert abs(row['area']-prior[(seed,c)]) < 1e-7
            for name,value in zip(QUANTITIES,arrays):
                row[name+'_min'] = value.min()
                row[name+'_max'] = value.max()
                row[name+'_mean'] = value[:-1].mean()
            row.update(end_mx=m[-1,0],end_my=m[-1,1],end_mz=m[-1,2],end_perp=perp[-1],
                       end_theta_deg=theta[-1],end_phi_deg=np.degrees(phi[-1]))
            tables['cycle_vectors'].append(row)
            for i in pick:
                tables['vector_phase'].append(dict(seed=seed,cycle=c,phase=i/N,step=int(a[i,0]),B_T=a[i,2],
                      mx=m[i,0],my=m[i,1],mz=m[i,2],perp=perp[i],total=total[i],
                      theta_deg=theta[i],phi_deg=np.degrees(phi[i])))
            if previous is not None:
                assert np.array_equal(previous,m[0])
                dx,dy,dz = m[-1]-previous
                tables['vector_closure'].append(dict(seed=seed,from_cycle=c-1,to_cycle=c,
                    step_from=int(a[0,0]),step_to=int(a[-1,0]),dx=dx,dy=dy,dz=dz,
                    delta_xy=np.hypot(dx,dy),delta_vector=np.linalg.norm(m[-1]-previous),
                    delta_perp_magnitude=perp[-1]-perp[0]))
            previous=m[-1].copy()
            if c>=6:
                left,right=np.searchsorted(fine[:,0],a[[0,-1],0])
                h=fine[left:right+1]
                halves=np.searchsorted(h[:,0],a[N//2,0])
                diffs={}
                for b,co,de in [('down',a[:N//2+1],h[:halves+1]),('up',a[N//2:],h[halves:])]:
                    summary = reversal(de,seed,c,b,tables['root_vectors'])
                    tables['reversal_summary'].append(summary)
                    # This branch has the most sign changes in the prior eight-cycle audit.
                    if (seed,c,b)==(923731,6,'up'):
                        t0=tables['root_vectors'][-summary['roots']]['t_ac_ps']
                        relative=(de[:,0]-ORIGIN)*DT-t0
                        for view, mask in [('rotation',(abs(relative)<=100)&(de[:,0]%500==0)),
                                           ('recrossing',(relative>=-.05)&(relative<=summary['root_span_ps']+.05))]:
                            v=de[mask,3:6]/MS
                            pp,tt,th,ph=angles(v)
                            for j,k in enumerate(np.flatnonzero(mask)):
                                tables['reversal_example'].append(dict(seed=seed,cycle=c,branch=b,view=view,
                                     step=int(de[k,0]),relative_ps=relative[k],mx=v[j,0],my=v[j,1],mz=v[j,2],
                                     perp=pp[j],total=tt[j],theta_deg=th[j],phi_deg=np.degrees(ph[j])))
                    diffs[b]=area(de)-area(co)
                ac,ah=area(a),area(h)
                assert abs(ah-ac-sum(diffs.values()))<1e-8
                tables['area_resampling'].append(dict(seed=seed,cycle=c,regular_points=len(a),merged_points=len(h),
                      area_20fs=abs(ac),area_merged=abs(ah),delta_area=abs(ah)-abs(ac),
                      delta_percent=100*(abs(ah)/abs(ac)-1),signed_20fs=ac,signed_merged=ah,
                      signed_delta_down=diffs['down'],signed_delta_up=diffs['up']))
        for lo,hi in ((3,5),(6,8)):
            window='%d-%d'%(lo,hi)
            stack=np.array([v[0] for v in vectors[lo-1:hi]])
            phis=np.array([v[1] for v in vectors[lo-1:hi]])
            mean,sd=stack.mean(axis=0),stack.std(axis=0,ddof=1)
            cp,R,n=circular(phis,axis=0)
            full_curves[seed,window]=mean
            for i in pick:
                r=dict(seed=seed,window=window,phase=i/N,B_T=macro[i,2],cycles=len(stack),
                       phi_circ_deg=cp[i],phi_R=R[i],phi_defined=n[i])
                for k,name in enumerate(QUANTITIES):
                    r[name+'_mean'],r[name+'_sd']=mean[k,i],sd[k,i]
                tables['phase_statistics'].append(r)
            # Equal duration on the uniform time grid: 40 phase bins, 12 angular sectors.
            for b in range(40):
                ind=slice(b*(N//40),(b+1)*(N//40))
                pp=phis[:,ind].ravel()
                defined=np.isfinite(pp)
                hist,edges=np.histogram(np.degrees(pp[defined]),bins=np.linspace(-180,180,13))
                assert hist.sum()==defined.sum()
                _,br,_=circular(pp,axis=0)
                for j,count in enumerate(hist):
                    tables['phi_distribution'].append(dict(seed=seed,window=window,phase_start=b/40,
                        phase_end=(b+1)/40,angle_lo=edges[j],angle_hi=edges[j+1],count=count,
                        defined=defined.sum(),probability=count/defined.sum(),R=br,
                        weak_perp_fraction=np.mean(stack[:,1,ind]<.05)))
            for k,name in enumerate(QUANTITIES):
                tables['window_comparison'].append(dict(kind='within_window_cycle_sd',seed_a=seed,seed_b=seed,
                    window_a=window,window_b=window,quantity=name,rms=rms(sd[k,:-1])))
    for (s1,w1),(s2,w2) in itertools.combinations(full_curves,2):
        if s1!=s2 and w1!=w2:
            continue
        delta=full_curves[s2,w2]-full_curves[s1,w1]
        for k,name in enumerate(QUANTITIES):
            tables['window_comparison'].append(dict(kind='window_mean_difference' if s1==s2 else 'seed_mean_difference',
                 seed_a=s1,seed_b=s2,window_a=w1,window_b=w2,quantity=name,rms=rms(delta[k,:-1])))
    for name,rows in tables.items():
        save(out,name,rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('project',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--export-stride',type=int,default=100)
    args=p.parse_args()
    if not 1 <= args.export_stride <= N:
        p.error('export stride must be between 1 and 100000')
    run(args.project,args.output,args.export_stride)
