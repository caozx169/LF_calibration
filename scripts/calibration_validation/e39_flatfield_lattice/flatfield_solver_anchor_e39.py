"""Compare E39's faster IRLS solver with original LSMR on each actual batch."""
import json
import time
import numpy as np
from threadpoolctl import threadpool_limits
import scripts.calibration_validation.common.flatfield_scene_e39 as e
import scripts.calibration_validation.common.texture_sl_corner_bridge as bridge


def main():
    original=bridge._robust_linear;threadpool_limits(1);rows=[]
    for dataset in ["20251031","20251222","20260524","20260526","20260526_2"]:
        records=[]
        for path in e.packets_for(dataset):
            with np.load(path) as p:
                if str(p["set_type"])=="checker":records.append({k:p[k] for k in p.files})
        with np.load(e.E38/"inputs"/dataset/"corner_packet.npz") as p:keys=list(p["frame_keys"].astype(str))
        common=[];center=[];side=[];z=[];frame_id=[]
        for r in records:
            names=list(r["variants"].astype(str));vi=names.index("ideal__current")
            common.append(np.all(r["corner_valid"][:,e.SIDES],axis=(0,1))&np.all(r["corner_valid"][:,e.CENTER],axis=0))
            center.append(r["corner_xy"][vi,e.CENTER]);side.append(r["corner_xy"][vi,e.SIDES]);z.append(r["corner_depth_mm"])
            frame_id.extend([keys.index(str(r["key"]))]*len(z[-1]))
        packet=dict(center_xy=np.concatenate(center),side_xy=np.concatenate(side,axis=1),depth_mm=np.concatenate(z),
                    valid=np.ones((16,sum(len(v) for v in z)),bool),uv_vu=e.UV[e.SIDES],image_shape_hw=records[0]["image_shape_hw"])
        train=np.concatenate(common)&(np.array(frame_id)%5!=0)&np.isfinite(packet["depth_mm"])&(packet["depth_mm"]>0)
        fits=[];times=[]
        for solver in [original,e.fast_robust_linear]:
            bridge._robust_linear=solver;start=time.time()
            fits.append(bridge.fit_corner_calibration(packet,train,field_mode="vector"));times.append(time.time()-start)
        uvxy=packet["uv_vu"][:,::-1]
        compare=np.concatenate(common)&np.isfinite(packet["depth_mm"])&(packet["depth_mm"]>0)
        pred=[(f["A"]/packet["depth_mm"][compare]+f["C"])[None,:,None]*uvxy[:,None]+
              bridge.sample_field(f["field"],packet["side_xy"][:,compare],packet["image_shape_hw"]) for f in fits]
        row=dict(dataset=dataset,train_corners=int(train.sum()),original_seconds=times[0],fast_seconds=times[1],
                 compared_common_positive_depth_corners=int(compare.sum()),
                 nonpositive_or_nonfinite_depth_corners=int(np.sum(~np.isfinite(packet["depth_mm"])|(packet["depth_mm"]<=0))),
                 max_all_checker_native_forward_difference_px=float(np.max(abs(pred[1]-pred[0]))),
                 A_difference=float(fits[1]["A"]-fits[0]["A"]),C_difference=float(fits[1]["C"]-fits[0]["C"]))
        rows.append(row);print(row,flush=True)
    bridge._robust_linear=original
    e.dump(e.ROOT/"synthesis/solver_all_families_anchor.json",dict(rows=rows,passed=all(np.isfinite(r["max_all_checker_native_forward_difference_px"]) and r["max_all_checker_native_forward_difference_px"]<.001 for r in rows),
           boundary="Numerical algorithm regression, not physical accuracy. Not bit-identical; old0526 full-summary comparison maxMAE difference0.001292mm."))


if __name__=="__main__":main()
