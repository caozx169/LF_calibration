"""Analyze a Mono8 65MP aperture sweep without changing RAW/calibration.

Native pixels are pooled using their actual offsets from a small-stop phase
grid. Response moments and blurred-disk fits are descriptive image measures,
not independent pupil/axial-gap metrology.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.stats import ncx2

from scripts.tools.inspect_lf_white_raw import fundamental_vectors, phase_lattice, rectangular_centers


SHAPE=(7000,9344)
STOPS=[2.8,4.,5.6,8.,16.]


def save_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def phase(image, reference=None):
    vectors, offsets, basis, residuals, tiles=phase_lattice(image,fundamental_vectors(image,9))
    if reference is None:
        grid=rectangular_centers(vectors,offsets,basis,image.shape,10)
    else:
        old,old_indices=reference
        mid=tuple(np.array(old.shape[:2])//2)
        shift=np.rint(old[mid]@vectors.T+offsets-old_indices[mid])
        grid=((old_indices+shift-offsets)@basis.T).astype(np.float32)
    info={'reciprocal_xy':vectors.tolist(),'offsets':offsets.tolist(),
          'pitch_column_row_px':np.linalg.norm(basis,axis=0).tolist(),
          'basis_xy':basis.tolist(),'angle_deg':float(np.degrees(np.arctan2(basis[1,0],basis[0,0]))),
          'phase_residual_rms_px':float(np.sqrt(np.mean(np.sum(residuals**2,axis=1)))),
          'phase_residual_p95_px':float(np.percentile(np.linalg.norm(residuals,axis=1),95))}
    return grid,info


def disk_response(r,radius,sigma):
    return ncx2.cdf((radius/sigma)**2,2,(r/sigma)**2)


def local_measure(image,grid,fy,fx):
    row,col=round(fy*(grid.shape[0]-1)),round(fx*(grid.shape[1]-1))
    centers=grid[row-25:row+25,col-25:col+25].reshape(-1,2)
    nearest=np.rint(centers).astype(int)
    oy,ox=np.mgrid[-4:5,-4:5]
    sx=nearest[:,0,None,None]+ox;sy=nearest[:,1,None,None]+oy
    values=image[sy,sx].astype(float)
    x=sx-centers[:,0,None,None];y=sy-centers[:,1,None,None]
    saturated=(values>=254.99).any(axis=(1,2))
    contrast=values.max(axis=(1,2))-np.percentile(values,5,axis=(1,2))
    good=(~saturated)&(contrast>1)
    if good.sum()<100:
        return {'field_yx':[fy,fx],'eligible_cells':int(good.sum()),'requested_cells':len(good),'status':'INSUFFICIENT_UNSATURATED_CELLS'},None
    v=values[good];x=x[good];y=y[good]
    measures=[]
    for quantile in [5,10]:
        bg=np.percentile(v,quantile,axis=(1,2))[:,None,None]
        weight=np.maximum(v-bg,0)
        mass=weight.sum(axis=(1,2))
        mx=(weight*x).sum(axis=(1,2))/mass;my=(weight*y).sum(axis=(1,2))/mass
        xx=(weight*(x-mx[:,None,None])**2).sum(axis=(1,2))/mass
        yy=(weight*(y-my[:,None,None])**2).sum(axis=(1,2))/mass
        xy=(weight*(x-mx[:,None,None])*(y-my[:,None,None])).sum(axis=(1,2))/mass
        measures.append({'background_percentile':quantile,'centroid_xy_px':np.median(np.c_[mx,my],axis=0).tolist(),
                         'variance_x_y_px2':np.mean(np.c_[xx,yy],axis=0).tolist(),
                         'covariance_xy_px2':float(xy.mean()),'isotropic_variance_px2':float(np.mean((xx+yy)/2))})
    corner=(x*x+y*y)>5.0**2
    corner_values=v[corner]
    limits=np.percentile(corner_values,[10,90])
    corner_bg=float(corner_values[(corner_values>=limits[0])&(corner_values<=limits[1])].mean())
    signed=v-corner_bg
    signed_mass=signed.sum(axis=(1,2))
    smx=(signed*x).sum(axis=(1,2))/signed_mass;smy=(signed*y).sum(axis=(1,2))/signed_mass
    sxx=(signed*(x-smx[:,None,None])**2).sum(axis=(1,2))/signed_mass
    syy=(signed*(y-smy[:,None,None])**2).sum(axis=(1,2))/signed_mass
    signed_moment={'background_method':'10-90 percent trimmed mean of native samples at r>5px; signed weights, no clipping',
                   'background_dn':corner_bg,'variance_x_y_px2':np.mean(np.c_[sxx,syy],axis=0).tolist(),
                   'isotropic_variance_px2':float(np.mean((sxx+syy)/2))}
    weight=np.maximum(v-np.percentile(v,5,axis=(1,2))[:,None,None],0)
    normalized=weight/weight.sum(axis=(1,2),keepdims=True)
    cx,cy=measures[0]['centroid_xy_px']
    radius=np.sqrt((x-cx)**2+(y-cy)**2)
    edges=np.arange(0,6.61,.15);bins=np.digitize(radius.ravel(),edges)-1
    select=(bins>=0)&(bins<len(edges)-1)
    count=np.bincount(bins[select],minlength=len(edges)-1)
    total=np.bincount(bins[select],weights=normalized.ravel()[select],minlength=len(edges)-1)
    radial=np.divide(total,count,out=np.zeros_like(total),where=count>0)
    rr=(edges[:-1]+edges[1:])/2
    fitmask=(count>30)&(rr<6.1)
    z=radial[fitmask];r=rr[fitmask]
    sigma0=.6;rad0=max(.4,2*np.sqrt(max(measures[0]['isotropic_variance_px2']-.36,.04)))
    def residual(p):
        return p[2]*disk_response(r,p[0],p[1])+p[3]-z
    fit=least_squares(residual,[min(rad0,4.6),sigma0,float(z.max()),0.],
                      bounds=([.05,.08,0.,-.1],[7.,4.,2.,.1]),max_nfev=140)
    pred=fit.x[2]*disk_response(r,fit.x[0],fit.x[1])+fit.x[3]
    error=float(np.sqrt(np.mean((pred-z)**2))/max(np.ptp(z),1e-9))
    identified=bool(.06<fit.x[0]<6.95 and .085<fit.x[1]<3.95 and fit.x[2]<1.99 and abs(fit.x[3])<.099)
    # Empirical radial half-height crossing, independent of disk-radius fits.
    radial_peak=int(np.argmax(radial[:20]));threshold=(radial[radial_peak]+np.median(radial[(rr>5)&(count>30)]))/2
    crossing=None
    for k in range(radial_peak+1,len(rr)):
        if count[k]>30 and radial[k]<=threshold:
            crossing=float(2*(rr[k-1]+(threshold-radial[k-1])/(radial[k]-radial[k-1])*(rr[k]-rr[k-1])));break
    template=values[good].mean(axis=0)
    return {'field_yx':[fy,fx],'sensor_center_xy':grid[row,col].tolist(),'requested_cells':len(good),
            'eligible_cells':int(good.sum()),'saturated_cells':int(saturated.sum()),
            'mean_cell_dn':float(v.mean()),'cell_sum_dn':float(v.sum(axis=(1,2)).mean()),
            'local_baseline_dn':float(np.median(np.percentile(v,5,axis=(1,2)))),
            'peak_dn':float(np.mean(v.max(axis=(1,2)))),
            'moments':measures,'signed_corner_background_moment':signed_moment,
            'empirical_radial_half_height_diameter_px':crossing,'integer_pooled_9x9_dn':template.tolist(),
            'radial_r_px':rr.tolist(),'radial_normalized_response':radial.tolist(),'radial_sample_counts':count.tolist(),
            'blurred_disk_fit':{'radius_px':float(fit.x[0]),'effective_sigma_px':float(fit.x[1]),
                                'amplitude':float(fit.x[2]),'background':float(fit.x[3]),
                                'relative_rms':error,'optimizer_success':bool(fit.success),
                                'parameters_clear_of_bounds':identified,
                                'note':'Descriptive radial disk+Gaussian response; sigma includes detector integration, sampling and optical blur. Not an axial gap.'}},template


def summarize(out,result):
    widths=np.array([[z['empirical_radial_half_height_diameter_px'] for z in result['groups'][f'F{n:g}']['zones']] for n in STOPS])
    flux=np.array([[z['mean_cell_dn'] for z in result['groups'][f'F{n:g}']['zones']] for n in STOPS])
    global_flux=np.array([np.mean([r['mean_dn'] for r in result['groups'][f'F{n:g}']['frames']]) for n in STOPS])
    ns=np.array(STOPS);theory=25.2/ns
    ratio=flux[0]/flux[1]/((4/2.8)**2)
    summary={'central_half_height_diameter_px':widths[:,17].tolist(),
             'nominal_geometric_diameter_px':theory.tolist(),
             'central_half_height_diameter_times_f_number_px':(widths[:,17]*ns).tolist(),
             'global_mean_dn':global_flux.tolist(),'global_mean_dn_times_f_number_squared':(global_flux*ns**2).tolist(),
             'F4_F16_global_brightness_power_law_exponent':float(np.polyfit(np.log(ns[1:]),np.log(global_flux[1:]),1)[0]),
             'F28_over_F4_flux_relative_to_inverse_square_expectation_5x7':ratio.reshape(5,7).tolist(),
             'corner_indices_in_5x7':[0,6,28,34],
             'central_F28_to_F4_relative_throughput':float(ratio[17]),
             'corner_F28_to_F4_relative_throughputs':ratio[[0,6,28,34]].tolist(),
             'per_stop':{}}
    for i,n in enumerate(STOPS):
        group=result['groups'][f'F{n:g}']
        summary['per_stop'][f'F{n:g}']={
            'field_half_height_diameter_p05_p50_p95_px':np.percentile(widths[i],[5,50,95]).tolist(),
            'field_width_times_f_number_p05_p50_p95_px':np.percentile(widths[i]*n,[5,50,95]).tolist(),
            'corner_over_center_dn_ratios':(flux[i,[0,6,28,34]]/flux[i,17]).tolist(),
            'bounded_or_degenerate_disk_fits':sum(not z['blurred_disk_fit']['parameters_clear_of_bounds'] for z in group['zones']),
            'central_descriptive_disk_fit_diameter_px':2*group['zones'][17]['blurred_disk_fit']['radius_px'],
            'central_descriptive_disk_parameters_clear_of_bounds':group['zones'][17]['blurred_disk_fit']['parameters_clear_of_bounds']}
    save_json(out/'summary.json',summary)
    fig,axs=plt.subplots(1,3,figsize=(16,4.8),constrained_layout=True)
    inv=1/ns
    axs[0].plot(inv,theory,'k--',label='Nominal geometric diameter = 25.2/N')
    axs[0].plot(inv,widths[:,17],'o-',label='Central half-height diameter')
    axs[0].fill_between(inv,np.percentile(widths,5,axis=1),np.percentile(widths,95,axis=1),alpha=.17,label='35-zone P05-P95')
    axs[0].set(xlabel='1 / F-number',ylabel='Diameter (native sensor px)',title='Core width follows the aperture')
    axs[0].grid(alpha=.2);axs[0].legend(fontsize=8)
    im=axs[1].imshow(ratio.reshape(5,7),vmin=.75,vmax=1,cmap='viridis',origin='upper')
    for y,x in np.ndindex(5,7):axs[1].text(x,y,f'{ratio.reshape(5,7)[y,x]:.2f}',ha='center',va='center',fontsize=8,color='white')
    axs[1].set(title='F2.8 / F4 flux, divided by ideal area ratio',xlabel='Sensor field: left to right',ylabel='Sensor field: top to bottom')
    fig.colorbar(im,ax=axs[1],fraction=.046)
    im=axs[2].imshow(widths[-1].reshape(5,7),vmin=1.4,vmax=2.05,cmap='magma',origin='upper')
    for y,x in np.ndindex(5,7):axs[2].text(x,y,f'{widths[-1].reshape(5,7)[y,x]:.2f}',ha='center',va='center',fontsize=8,color='white')
    axs[2].set(title='F16: core width is sensitive to sampling',xlabel='Sensor field: left to right',ylabel='Sensor field: top to bottom')
    fig.colorbar(im,ax=axs[2],fraction=.046,label='Half-height diameter / px')
    fig.savefig(out/'findings.png',dpi=155);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('runs/mars65_20261015_apertures'))
    p.add_argument('--summary-only',action='store_true')
    args=p.parse_args();cv2.setNumThreads(4)
    out=args.root/'analysis';out.mkdir(exist_ok=True)
    if args.summary_only:
        summarize(out,json.loads((out/'aperture_analysis.json').read_text(encoding='utf-8')))
        return
    averages={};audits={}
    fig,axs=plt.subplots(1,5,figsize=(16,3.6),constrained_layout=True)
    for ax,n in zip(axs,STOPS):
        name=f'F{n:g}';files=sorted((args.root/'source_raw'/name).glob('*.raw'))
        assert len(files)==10 and all(f.stat().st_size==np.prod(SHAPE) for f in files)
        mean=np.zeros(SHAPE,np.float32); rows=[];central=[]
        for f in files:
            raw=np.fromfile(f,np.uint8).reshape(SHAPE)
            hist=np.bincount(raw.ravel(),minlength=256)
            rows.append({'filename':f.name,'bytes':f.stat().st_size,'mean_dn':float(raw.mean()),
                         'saturation_fraction':float(hist[255]/raw.size),'zero_fraction':float(hist[0]/raw.size),
                         'histogram_counts':hist.tolist()})
            central.append(raw[3350:3650,4522:4822].astype(float))
            mean+=raw.astype(np.float32)/len(files)
        averages[name]=mean
        c=np.stack(central);c/=c.mean(axis=(1,2),keepdims=True)
        audits[name]={'f_number':n,'frames':rows,'central_repeat_rms_fraction_of_mean':np.sqrt(np.mean((c-c.mean(axis=0))**2,axis=(1,2))).tolist()}
        ax.imshow(cv2.resize(mean,(584,438),interpolation=cv2.INTER_AREA),cmap='gray',vmin=0,vmax=float(np.percentile(mean,99.5)))
        ax.set_title(f'{name}: mean {mean.mean():.2f} DN');ax.set_xticks([]);ax.set_yticks([])
        print(name,'mean',mean.mean(),'sat',max(r['saturation_fraction'] for r in rows),flush=True)
    fig.savefig(out/'white_overviews.png',dpi=130);plt.close(fig)
    reference,refinfo=phase(averages['F16'])
    old_vectors=np.array(refinfo['reciprocal_xy']); old_offsets=np.array(refinfo['offsets'])
    indices=np.rint(reference@old_vectors.T+old_offsets)
    result={'hardware':{'line':'65MP mono, user identified 105mm F2.8 / MLA F2.8','shape_h_w':SHAPE,'pixel_um':3.2,
                        'design_pitch_um':28.8,'design_mla_f_um':80.64,'model_diameter_sensor_px':{f'F{n:g}':25.2/n for n in STOPS}},
            'source_remote':'P16Gen2:D:/20261015_1','fixed_settings_user_confirmed':True,
            'processing':'Native Mono8. No CFA, dark, flat, gamma, image registration or production updates. Each group averages all 10 repeats. Small-stop affine phase grid fixes cell identities for native-coordinate response measures.',
            'groups':{},'limits':['White-only data do not measure disparity or depth accuracy.',
             'Physical pupil diameter and MLA-sensor gap require additional response/pupil assumptions.',
             'Background-percentile subtraction in moment diagnostics is not a measured dark frame.',
             'Smooth radial disk fits do not represent iris blades, asymmetry or coherent diffraction exactly.']}
    fig,axs=plt.subplots(5,3,figsize=(11,16),constrained_layout=True)
    for j,n in enumerate(STOPS):
        name=f'F{n:g}';mean=averages[name]
        grid,info=phase(mean,(reference,indices));np.save(out/f'centers_{name}_xy.npy',grid)
        delta=grid-reference
        info['difference_from_f16_norm_p50_p95_max_px']=np.percentile(np.linalg.norm(delta,axis=-1),[50,95,100]).tolist()
        zones=[]
        for fy in [.1,.3,.5,.7,.9]:
            for fx in [.1,.233333,.366667,.5,.633333,.766667,.9]:
                zone,_=local_measure(mean,reference,fy,fx);zones.append(zone)
        result['groups'][name]={**audits[name],'phase_grid':info,'zones':zones}
        for k,(fy,fx,label) in enumerate([(.1,.1,'upper left'),(.5,.5,'centre'),(.9,.9,'lower right')]):
            r,c=round(fy*(reference.shape[0]-1)),round(fx*(reference.shape[1]-1))
            x,y=np.rint(reference[r,c]).astype(int);patch=mean[y-27:y+27,x-27:x+27]
            axs[j,k].imshow(patch,cmap='gray',vmin=0,vmax=float(np.percentile(patch,99.5)),interpolation='nearest')
            axs[j,k].set_title(f'{name} {label}: 54 x 54 native pixels');axs[j,k].set_xticks([]);axs[j,k].set_yticks([])
        print(name,'central',zones[17]['moments'][0],zones[17]['blurred_disk_fit'],flush=True)
    fig.savefig(out/'native_microimages.png',dpi=140);plt.close(fig)
    fig,axs=plt.subplots(1,5,figsize=(16,4),constrained_layout=True)
    for ax,n in zip(axs,STOPS):
        name=f'F{n:g}';mean=averages[name]
        x,y=np.rint(reference[reference.shape[0]//2,reference.shape[1]//2]).astype(int)
        patch=mean[y-18:y+18,x-18:x+18]
        ax.imshow(patch,cmap='gray',vmin=0,vmax=float(np.percentile(patch,99.5)),interpolation='nearest')
        ax.set_title(name);ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('Central 36 x 36 native sensor pixels; independent display scales')
    fig.savefig(out/'central_sweep.png',dpi=170);plt.close(fig)
    # A uniform disk has per-axis variance D^2/16. Check the 1/N^2 law and
    # background sensitivity without treating the intercept as axial defocus.
    trends=[]
    for i in range(35):
        if any('moments' not in result['groups'][f'F{n:g}']['zones'][i] for n in STOPS):continue
        cases=[]
        for mi in range(2):
            v=np.array([result['groups'][f'F{n:g}']['zones'][i]['moments'][mi]['isotropic_variance_px2'] for n in STOPS])
            for scope,select in [('all5',np.ones(5,bool)),('F4_to_F16',np.arange(5)>0)]:
                design=np.c_[np.ones(select.sum()),1/np.array(STOPS)[select]**2]
                beta=np.linalg.lstsq(design,v[select],rcond=None)[0];prediction=design@beta
                r2=1-float(np.sum((prediction-v[select])**2)/np.sum((v[select]-v[select].mean())**2))
                cases.append({'background_percentile':[5,10][mi],'scope':scope,'variance_intercept_px2':float(beta[0]),
                              'inverse_f_number_squared_slope_px2':float(beta[1]),'r_squared':r2,
                              'equivalent_diameter_times_f_number_px':float(4*np.sqrt(max(beta[1],0))),
                              'model_value_px':25.2,'variance_by_f_number_px2':v.tolist()})
        trends.append({'field_yx':result['groups']['F16']['zones'][i]['field_yx'],'cases':cases})
    result['moment_scaling_trends']=trends
    signed_trends=[]
    for i in range(35):
        v=np.array([result['groups'][f'F{n:g}']['zones'][i]['signed_corner_background_moment']['isotropic_variance_px2'] for n in STOPS])
        design=np.c_[np.ones(5),1/np.array(STOPS)**2]
        beta=np.linalg.lstsq(design,v,rcond=None)[0]
        signed_trends.append({'field_yx':result['groups']['F16']['zones'][i]['field_yx'],
                              'variance_intercept_px2':float(beta[0]),'slope_px2':float(beta[1]),
                              'r_squared':float(1-np.sum((design@beta-v)**2)/np.sum((v-v.mean())**2)),
                              'equivalent_diameter_times_f_number_px':float(4*np.sqrt(max(beta[1],0))),
                              'variances_px2':v.tolist()})
    result['signed_corner_background_scaling']=signed_trends
    save_json(out/'aperture_analysis.json',result)
    summarize(out,result)
    fig,axs=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    for n,color in zip(STOPS,['#dc2626','#ea580c','#16a34a','#2563eb','#7c3aed']):
        z=result['groups'][f'F{n:g}']['zones'][17];r=np.array(z['radial_r_px']);v=np.array(z['radial_normalized_response'])
        axs[0].plot(r,v/max(v),'o-',ms=3,label=f'F{n:g}',color=color)
    axs[0].set(xlabel='Radius (native sensor px)',ylabel='Normalized pooled radial response',xlim=(0,4.5),title='Central response shapes');axs[0].legend()
    med=[];lo=[];hi=[]
    for n in STOPS:
        vals=[z['moments'][0]['isotropic_variance_px2'] for z in result['groups'][f'F{n:g}']['zones'] if 'moments' in z]
        med.append(np.median(vals));lo.append(np.percentile(vals,5));hi.append(np.percentile(vals,95))
    inv=1/np.array(STOPS)**2
    axs[1].plot(inv,med,'o-',label='Measured 35-zone median');axs[1].fill_between(inv,lo,hi,alpha=.15,label='Field P05-P95')
    axs[1].plot(inv,(25.2**2/16)*inv+1/12,'k--',label='Nominal disk + unit-pixel variance')
    axs[1].set(xlabel='1 / F-number squared',ylabel='Per-axis response variance (px squared)',title='Aperture shrinkage vs nominal model');axs[1].legend(fontsize=8)
    central=[result['groups'][f'F{n:g}']['zones'][17]['mean_cell_dn'] for n in STOPS]
    axs[2].loglog(STOPS,central,'o-',label='Central cell mean DN')
    axs[2].loglog(STOPS,central[0]*(np.array(STOPS)/2.8)**-2,'k--',label='F^-2, aligned at F2.8')
    axs[2].set(xlabel='F-number',ylabel='Saved mean DN',title='Fixed exposure / gain; no measured dark');axs[2].legend(fontsize=8)
    for ax in axs:ax.grid(alpha=.2)
    fig.savefig(out/'aperture_trends.png',dpi=145);plt.close(fig)


if __name__=='__main__':main()
