"""Compare two foam-white groups using native pixels and CFA-pooled profiles."""
from pathlib import Path
import json
import sys

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _p in (str(_HERE), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.tools.validate_mer3_centers_geometry import balance_parities, estimate_grid, displacement_stats
from inspect_mer3_aperture_sweep import local_template


def periodic_width(profile, threshold):
    """Cross both half-height boundaries without truncating at a cell edge."""
    p=np.tile(profile,3)
    peak=len(profile)+int(np.argmax(profile))
    left=right=None
    for i in range(peak-1,peak-len(profile),-1):
        if p[i]<threshold:
            left=i+(threshold-p[i])/(p[i+1]-p[i]);break
    for i in range(peak+1,peak+len(profile)):
        if p[i]<threshold:
            right=i-1+(p[i-1]-threshold)/(p[i-1]-p[i]);break
    return None if left is None or right is None else float(right-left)


def measure_zone(raw,grid,fy,fx):
    """local_template plus periodic half-modulation widths and valley/peak ratios.

    Reading limit: this is a zeroth moment (how much light lands where). It cannot tell whether that light
    carries angular information or what share of the total it is; see AGENTS.md "观测量能说明什么".
    """
    z,_=local_template(raw,grid,fy,fx)
    t=np.array(z['peak_centered_template_dn'])
    threshold=(t.min()+t.max())/2
    z['periodic_half_modulation_width_x_px']=periodic_width(t[3],threshold)
    z['periodic_half_modulation_width_y_px']=periodic_width(t[:,3],threshold)
    z['horizontal_valley_over_peak']=float(t[3].min()/t[3].max())
    z['vertical_valley_over_peak']=float(t[:,3].min()/t[:,3].max())
    return z


def main():
    out=Path('runs/mer3_20261015_2/foam_analysis'); out.mkdir(exist_ok=True)
    base=Path('runs/mer3_7x7_20261010/capture_20261010_162124/white_analysis')
    old=np.load(base/'mla_centers_white_candidate_yx.npy')
    prior=np.load('runs/mer3_7x7_20261012_center_validation/centers_aperture_06_yx.npy')
    meta=json.loads((base/'white_lattice_candidate.json').read_text(encoding='utf-8'))
    indices=np.rint(old[...,::-1]@np.array(meta['reciprocal_vectors_cycles_per_pixel_xy']).T+meta['phase_offset_cycles'])
    groups={'batch1_foam':sorted(Path('runs/mer3_20261015/foam_raw').glob('*.raw')),
            'batch2_foam':sorted(Path('runs/mer3_20261015_2/source_raw').glob('Pic_202610152330*.raw'))}
    result={'groups':{},'method':'No dark, flat or demosaic. Fourier grid uses global CFA mean balance only. Profiles equally pool four CFA parities. Widths are half-modulation response widths, not physical pupil diameter or PSF.'}
    means=[]; grids=[]
    for name,files in groups.items():
        assert files and all(f.stat().st_size==4504**2 for f in files)
        avg=np.zeros((4504,4504),np.float32); frames=[]
        for f in files:
            raw=np.fromfile(f,np.uint8).reshape(4504,4504)
            avg+=raw.astype(np.float32)/len(files)
            zone=measure_zone(raw,prior,.5,.5)
            frames.append({'file':str(f),'raw_mean_dn':float(raw.mean()),'saturation_fraction':float(np.mean(raw==255)),
                           'central_old_pupil_grid_response':zone})
        balanced,cfa=balance_parities(avg)
        grid,info,residual,tiles=estimate_grid(balanced,old,indices)
        np.save(out/f'centers_{name}_yx.npy',grid)
        zones=[]
        for fy in [.15,.5,.85]:
            for fx in [.15,.5,.85]:
                z=measure_zone(avg,grid,fy,fx); zones.append(z)
        info['difference_from_previous_small_aperture']=displacement_stats((grid-prior)[...,::-1])
        repeated=np.array([f['central_old_pupil_grid_response']['template_dn'] for f in frames])
        repeated/=repeated.mean(axis=(1,2),keepdims=True)
        repeat_rms=np.sqrt(np.mean((repeated-repeated.mean(axis=0))**2,axis=(1,2)))
        result['groups'][name]={'frames':frames,'mean_cfa_values':cfa.tolist(),'grid':info,'zones':zones,
                              'central_template_repeat_rms_fraction_of_mean':repeat_rms.tolist()}
        means.append(avg); grids.append(grid)
        print(name, 'pitch', info['pitch_column_row_sensor_px'],'center periodic width',zones[4]['periodic_half_modulation_width_x_px'],zones[4]['periodic_half_modulation_width_y_px'],flush=True)
    result['between_groups_grid_difference']=displacement_stats((grids[1]-grids[0])[...,::-1])
    # Identical sensor coordinates across groups; nearest-neighbour display only.
    fig,axs=plt.subplots(2,3,figsize=(12,8),constrained_layout=True)
    for j,(avg,name) in enumerate(zip(means,groups)):
        for k,(fy,fx,label) in enumerate([(.15,.15,'upper left'),(.5,.5,'centre'),(.85,.85,'lower right')]):
            r,c=round(fy*(old.shape[0]-1)),round(fx*(old.shape[1]-1))
            y,x=np.rint(old[r,c]).astype(int); patch=avg[y-21:y+21,x-21:x+21]
            ax=axs[j,k]; ax.imshow(patch,cmap='gray',vmin=0,vmax=float(np.percentile(patch,99.5)),interpolation='nearest')
            ax.set_title(f'{name}: {label}\n42 x 42 native pixels, mean of {len(groups[name])} frames'); ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('Foam-white microimages: native Bayer DN (no demosaic / flat)')
    fig.savefig(out/'native_microimages.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,4.7),constrained_layout=True)
    y,x=np.rint(old[old.shape[0]//2,old.shape[1]//2]).astype(int)
    for ax,avg,name in zip(axs,means,groups):
        patch=avg[y-21:y+21,x-21:x+21]
        ax.imshow(patch,cmap='gray',vmin=0,vmax=float(np.percentile(patch,99.5)),interpolation='nearest')
        ax.set_title(f'{name}: centre / 42 x 42 sensor pixels');ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('Native Bayer microimages; group means, independent display scales')
    fig.savefig(out/'central_microimages.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(12,8),constrained_layout=True)
    for k,(idx,label) in enumerate([(0,'upper left'),(4,'centre'),(8,'lower right')]):
        for name,color in zip(groups,['#dc2626','#2563eb']):
            zone=result['groups'][name]['zones'][idx]
            t=np.array(zone['peak_centered_template_dn']); t=(t-t.min())/np.ptp(t)
            for axis in range(2):
                profile=t[3,:] if axis==0 else t[:,3]
                axs[axis,k].plot(np.arange(-3,4),profile,'o-',color=color,label=name)
                axs[axis,k].set(title=f'{label}: {"horizontal" if axis==0 else "vertical"}',xlabel='Sensor pixel offset',ylabel='Peak-bottom normalized response',ylim=(-.05,1.05))
                axs[axis,k].grid(alpha=.2);axs[axis,k].legend(fontsize=8)
                axs[axis,k].axhline(.5,c='gray',ls=':',lw=.5)
    fig.savefig(out/'response_profiles.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(3,3,figsize=(9,9),constrained_layout=True)
    for ax,z in zip(axs.ravel(),result['groups']['batch2_foam']['zones']):
        t=np.array(z['peak_centered_template_dn']); t=(t-t.min())/np.ptp(t)
        ax.imshow(t,cmap='viridis',vmin=0,vmax=1,interpolation='nearest',extent=(-3.5,3.5,3.5,-3.5))
        wx,wy=z['periodic_half_modulation_width_x_px'],z['periodic_half_modulation_width_y_px']
        ax.set_title(f'Half-mod width {wx:.2f} x {wy:.2f}' if wx is not None and wy is not None else 'Width exceeds window')
    fig.suptitle('Batch 2: nine-field CFA-pooled responses; NOT optical PSF')
    fig.savefig(out/'batch2_response9.png',dpi=140);plt.close(fig)
    (out/'foam_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    main()
