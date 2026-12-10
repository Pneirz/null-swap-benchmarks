"""Post hoc learner diagnosis on the saved primary design; no power retest."""
import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

import benchmark as b


VARIANTS=('baseline','more_trees','full_bootstrap','leaf_one','supplied_xor')


def has_joint_path(tree, a, bb, engineered):
    stack=[(0,0)]
    while stack:
        node,mask=stack.pop()
        feature=tree.feature[node]
        if feature<0:continue
        if engineered is not None and feature==engineered:return True
        mask=mask | (1 if feature==a else 2 if feature==bb else 0)
        if mask==3:return True
        stack.append((tree.children_left[node],mask))
        stack.append((tree.children_right[node],mask))
    return False


def features(x,variant):
    cols=[1,*range(4,34),0]
    result=x[:,cols]
    if variant=='supplied_xor':
        result=np.column_stack((result,x[:,0].astype(int)^x[:,1].astype(int)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--decisions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', type=int, default=100)
    args = parser.parse_args()
    if args.datasets < 2:
        parser.error('--datasets must be at least 2')
    saved=pd.read_csv(args.decisions)
    raw=[]
    real=b.source_data()
    for n,config_index in [(512,1),(1024,4)]:
        for dataset in range(args.datasets):
            rng=np.random.default_rng(np.random.SeedSequence([67722801,config_index,dataset]))
            x,y=b.generate(rng,'noisy_copy',n)
            order=rng.permutation(n);train=order[:n//2];test=order[n//2:]
            fit_seed=int(rng.integers(0,2**31-1))
            for variant in (VARIANTS if n==512 else ('baseline',)):
                model=RandomForestRegressor(n_estimators=256 if variant=='more_trees' else 32,
                    max_features='sqrt',min_samples_leaf=1 if variant=='leaf_one' else 5,
                    bootstrap=True,max_samples=None if variant=='full_bootstrap' else int((n//2)**.6),
                    random_state=fit_seed,n_jobs=1)
                inputs=features(x,variant)
                model.fit(inputs[train],y[train])
                predicted=model.predict(inputs[test])
                risk=float(np.mean((y[test]-predicted)**2))
                if variant=='baseline':
                    expected=saved[(saved.scenario=='noisy_copy')&(saved.n==n)&(saved.dataset==dataset)&(saved.entry==0)&(saved.method=='conditional_relearn_rank')].original_brier.iloc[0]
                    np.testing.assert_allclose(risk,expected,atol=1e-14,rtol=0)
                probability=[]
                for a,bb in [(0,0),(0,1),(1,0),(1,1)]:
                    grid=np.zeros((len(real),34))
                    grid[:,0]=a;grid[:,1]=bb;grid[:,4:]=real
                    probability.append(model.predict(features(grid,variant)))
                contrast=float(np.mean((probability[1]+probability[2]-probability[0]-probability[3])/2))
                active=np.mean([has_joint_path(t.tree_,31,0,32 if variant=='supplied_xor' else None) for t in model.estimators_])
                assert abs(contrast)<=active+1e-12
                raw.append(dict(n=n,dataset=dataset,variant=variant,brier=risk,
                    xor_contrast=contrast,signal_path_fraction=active,
                    mean_leaves=np.mean([t.get_n_leaves() for t in model.estimators_]),
                    mean_depth=np.mean([t.get_depth() for t in model.estimators_]),
                    mean_unique_rows=np.mean([t.tree_.n_node_samples[0] for t in model.estimators_])))
            if dataset%25==0:print('Diagnosed',n,dataset,flush=True)
    frame=pd.DataFrame(raw)
    out=args.output
    out.mkdir(parents=True, exist_ok=False)
    frame.to_csv(out/'fits.csv',index=False)
    summary=frame.groupby(['n','variant'],as_index=False).agg(
        datasets=('dataset','nunique'),mean_brier=('brier','mean'),sd_brier=('brier','std'),
        mean_xor_contrast=('xor_contrast','mean'),sd_xor_contrast=('xor_contrast','std'),
        mean_signal_path_fraction=('signal_path_fraction','mean'),mean_leaves=('mean_leaves','mean'),
        mean_depth=('mean_depth','mean'),mean_unique_rows=('mean_unique_rows','mean'))
    summary.to_csv(out/'summary.csv',index=False)
    paired=frame[frame.n==512].pivot(index='dataset',columns='variant',values='xor_contrast')
    changes=[]
    for variant in VARIANTS[1:]:
        diff=paired[variant]-paired.baseline
        changes.append(dict(variant=variant,mean_change=float(diff.mean()),paired_mc_se=float(diff.std(ddof=1)/np.sqrt(args.datasets))))
    pd.DataFrame(changes).to_csv(out/'paired_changes.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(status='post_hoc_mechanism_diagnosis',datasets_per_comparison=args.datasets,
        baseline_reproduction='exact saved original-fit seeds',new_power_tests=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2),encoding='utf-8')
    print(summary.to_string(index=False),flush=True)
    print(pd.DataFrame(changes).to_string(index=False),flush=True)


if __name__=='__main__':main()
