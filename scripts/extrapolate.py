from pathlib import Path
import json
import statistics as stat
import math
import numpy as np
from collections import defaultdict

def extrapolate(rows, output):
    groups=defaultdict(list)
    for r in rows:
        c=r['config']
        groups[c['width'],c['shared'],c['seed']].append((c['steps'], r['test_bpb']))
    report = {}
    for (width, shared, seed), observations in sorted(groups.items()):
        if len(observations)!=4:
            raise ValueError((width,shared,seed))
        x,y=np.array(sorted(observations)).T
        assert np.all(x[1:]==2*x[:-1])
        a,b,c=y[:3]
        # Power law plus a floor. A doubling multiplies excess by a constant.
        if a<=b or b<=c or a-b<=b-c:
            pred=None
        else:
            pred=c-(b-c)**2/(a-b)
        label=f"width{width}-seed{seed}"
        report.setdefault(label,{})["shared" if shared else "independent"] = dict(
            predicted=pred,actual=y[-1],error=None if pred is None else pred-y[-1])
    for key,pair in report.items():
        vals=list(pair.values())
        pair['rank_agrees']=None if any(r['predicted'] is None for r in vals) else bool(
            (vals[0]['predicted']-vals[1]['predicted'])*(vals[0]['actual']-vals[1]['actual'])>0)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    extrapolate(json.loads(Path("results/study.json").read_text()),Path("results/extrapolation.json"))
