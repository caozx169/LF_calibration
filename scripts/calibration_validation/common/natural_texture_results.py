"""E38 summary of fitted joint solutions and held-out natural-scene observers."""
from __future__ import annotations

from configs.contracts import RUNS_ROOT
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=RUNS_ROOT / 'calibration/20261009_natural_texture_e38'


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def mean(rows,key):
    values=[float(r[key]) for r in rows if r.get(key) not in (None,"","None")]
    return float(np.mean(values)) if values else None


def paired(rows,metric,a,b):
    av={r["key"]:float(r[metric]) for r in rows if r["method"]==a and r.get(metric) not in (None,"","None")}
    bv={r["key"]:float(r[metric]) for r in rows if r["method"]==b and r.get(metric) not in (None,"","None")}
    keys=sorted(set(av)&set(bv))
    d=np.array([av[k]-bv[k] for k in keys])
    if not len(d):return None
    return dict(a=a,b=b,metric=metric,n=len(d),mean_a_minus_b=float(d.mean()),median_a_minus_b=float(np.median(d)),
      wins_a=int(np.sum(d<0)),losses_a=int(np.sum(d>0)),p=1. if not np.any(d) else float(wilcoxon(d).pvalue),
      worst_increase=float(d.max()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--scheme",default="interleaved5")
    parser.add_argument("--fit-root",type=Path)
    parser.add_argument("--label")
    args=parser.parse_args()
    root=args.root;scheme=args.scheme
    fit_root=args.fit_root or root
    tracker_tag=(args.label+"_"+scheme) if args.label else scheme
    photo=read_csv(fit_root/scheme/"photo_per_frame.csv")
    tracker=read_csv(root/"tracker"/(tracker_tag+"_per_frame.csv"))
    corners=read_csv(fit_root/scheme/"corner_per_frame.csv") if (fit_root/scheme/"corner_per_frame.csv").exists() else []
    results,comparisons=[],[]
    pairs=[("checker_joint","geometry_joint"),("natural_joint","geometry_joint"),("combined_joint","geometry_joint"),
      ("checker_joint","checker_fixed"),("combined_joint_w05","combined_joint"),("combined_joint_w005","combined_joint"),
      ("natural_photo_fixed","corner_xy")]
    for ds in sorted({r['dataset'] for r in photo}):
        for group in sorted({r['set'] for r in photo if r['dataset']==ds}):
            p=[r for r in photo if r['dataset']==ds and r['set']==group]
            t=[r for r in tracker if r['dataset']==ds and r.get('group',r.get('set'))==group]
            c=[r for r in corners if r['dataset']==ds and r['key'].split('/')[0]==group]
            for method in sorted({r['method'] for r in p}):
                pm,tm,cm=[[r for r in x if r['method']==method] for x in [p,t,c]]
                results.append(dict(dataset=ds,group=group,method=method,photo_frames=len(pm),
                  photo_affine_l1=mean(pm,'affine_l1'),photo_raw_l1=mean(pm,'raw_l1'),photo_ncc=mean(pm,'ncc'),
                  photo_min_query_coverage=min(float(r['query_coverage']) for r in pm),
                  tracker_frames=len(tm),tracker_mae_mm=mean(tm,'depth_mae_mm'),tracker_bias_mm=mean(tm,'depth_bias_mm'),
                  tracker_along_rms_px=mean(tm,'along_rms_px'),tracker_transverse_rms_px=mean(tm,'transverse_rms_px'),
                  tracker_view_MAD_px=mean(tm,'view_disparity_MAD_px'),
                  tracker_common_points=sum(int(r['common_points']) for r in tm),
                  tracker_detected_points=sum(int(r['detected_points']) for r in tm),
                  tracker_eligible_points=sum(int(r['eligible_points']) for r in tm),
                  tracker_invalid_inverse=sum(int(r['invalid_inverse']) for r in tm),
                  checker_frames=len(cm),checker_mae_mm=mean(cm,'depth_mae_mm'),
                  checker_xy_rms_px=mean(cm,'residual_component_rms_px'),
                  checker_common_points=sum(int(r['common_all_methods']) for r in cm),
                  checker_requested_points=sum(int(r['n_requested_points']) for r in cm),
                  checker_invalid_inverse=sum(int(r['n_invalid_inverse']) for r in cm)))
            for domain,rr,metric in [('photo',p,'affine_l1'),('tracker',t,'depth_mae_mm'),('checker',c,'depth_mae_mm')]:
                methods=sorted({r['method'] for r in rr})
                for a,b in [(m,'raw') for m in methods if m!='raw']+pairs:
                    value=paired(rr,metric,a,b)
                    if value:comparisons.append(dict(dataset=ds,group=group,domain=domain,**value))
    summary=dict(scheme=scheme,scope="Frozen reference K/T; new curve+2Dfield fit; whole-frame heldout or unseen-scene protocol, reference is not certified truth",
      results=results,paired_comparisons=comparisons,
      p_interpretation="nominal within-group frame paired Wilcoxon; no multiplicity or historical reuse correction",
      scoring="same image/LK support across all methods, positive-inverse coverage also reported; no error clipping")
    (fit_root/scheme/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    with (fit_root/scheme/"summary_table.csv").open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    if scheme=='interleaved5':
        groups=sorted({(r['dataset'],r['group']) for r in results if r['tracker_frames']})
        selected=['raw','corner_xy','geometry_joint','checker_joint','natural_joint','combined_joint','combined_joint_w05','combined_joint_w005']
        labels=['Raw','Corner','Geom','Checker\njoint','Natural\njoint','Combined\n5','Combined\n0.5','Combined\n0.05']
        fig,axes=plt.subplots(len(groups),2,figsize=(13,3.2*len(groups)),squeeze=False,constrained_layout=True)
        for row,(ds,g) in enumerate(groups):
            lookup={r['method']:r for r in results if r['dataset']==ds and r['group']==g}
            methods=[m for m in selected if m in lookup]
            x=np.arange(len(methods));names=[labels[selected.index(m)] for m in methods]
            axes[row,0].bar(x,[lookup[m]['photo_affine_l1']*100 for m in methods],color='#468f9d')
            axes[row,1].plot(x,[lookup[m]['tracker_mae_mm'] for m in methods],'o-',color='#cb772b')
            axes[row,0].set_ylabel('Heldout affine image L1 (% intensity)')
            axes[row,1].set_ylabel('Natural LK: SL-relative Z MAE (mm)')
            for ax in axes[row]:ax.set_xticks(x,names,fontsize=8);ax.set_title(ds+' / '+g);ax.grid(axis='y',alpha=.2)
        fig.savefig(root/'joint_natural_comparison.png',dpi=130);plt.close(fig)
    print(json.dumps({'scheme':scheme,'groups':len({(r['dataset'],r['group']) for r in results}),'results':results},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
