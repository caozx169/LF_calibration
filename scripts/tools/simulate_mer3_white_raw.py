"""Ideal MER3 white-board RAW: periodic Fresnel propagation, pupil and RGGB.

An extended incoherent uniform white target gives an incoherent angular spectrum
inside the image-side pupil. Fresnel propagation of every incident tilt is an
exact shift of the on-axis periodic intensity, so a uniform circular pupil is
integrated analytically by a disc convolution. Pixel-area integration happens
before the fixed sensor RGGB mask. This is an ideal, paraxial reference; it is
not a fit of the measured MLA surface or an assembly-gap measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import nnls
from scipy.special import j1

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PITCH_UM = 19.18
PIXEL_UM = 2.74
FOCAL_UM = 26.85
WAVELENGTHS_UM = np.array([.620, .550, .460])  # representative R/G/B, not sensor QE
NAMES = ("R", "G", "B")


def diffraction_spectra(gaps, resolution):
    """Fourier spectra of on-axis periodic intensities, mean irradiance one."""
    coord = np.arange(resolution) / resolution * PITCH_UM - PITCH_UM / 2
    yy, xx = np.meshgrid(coord, coord, indexing="ij")
    freq = np.fft.fftfreq(resolution, d=PITCH_UM / resolution)
    fy, fx = np.meshgrid(freq, freq, indexing="ij")
    f2 = fx * fx + fy * fy
    spectra = {}
    for gap in gaps:
        channels = []
        for wavelength in WAVELENGTHS_UM:
            # Same paraxial approximation in thin-lens phase and propagation.
            transmittance = np.exp(-1j * np.pi * (xx * xx + yy * yy) / (wavelength * FOCAL_UM))
            transfer = np.exp(-1j * np.pi * wavelength * gap * f2)
            field = np.fft.ifft2(np.fft.fft2(transmittance) * transfer)
            intensity = np.abs(field) ** 2
            intensity /= intensity.mean()
            # The transmittance cell was centred at the middle of the array.
            channels.append(np.fft.fft2(np.fft.ifftshift(intensity)))
        spectra[float(gap)] = np.stack(channels)
    return spectra, freq


def irradiance_cell(spectra, freq, gap, f_number):
    fy, fx = np.meshgrid(freq, freq, indexing="ij")
    radius = gap / (2 * f_number) if np.isfinite(f_number) else 0.
    argument = 2 * np.pi * radius * np.hypot(fx, fy)
    disc_mtf = np.ones_like(argument)
    np.divide(2 * j1(argument), argument, out=disc_mtf, where=argument != 0)
    cell = np.real(np.fft.ifft2(spectra * disc_mtf, axes=(-2, -1)))
    if cell.min() < -1e-8:
        raise ValueError("Unexpected negative irradiance from pupil integration")
    return np.maximum(cell, 0)


def native_sampling_coordinates(shape, origin_yx, center_yx, resolution, supersample):
    """Quadrature nodes are in absolute sensor pixel coordinates, not per lenslet."""
    h, w = shape
    sub = (np.arange(supersample) + .5) / supersample - .5
    y = (np.arange(h)[:, None] + origin_yx[0] + sub).reshape(-1)
    x = (np.arange(w)[:, None] + origin_yx[1] + sub).reshape(-1)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return np.array([((yy-center_yx[0])*PIXEL_UM/PITCH_UM % 1)*resolution,
                     ((xx-center_yx[1])*PIXEL_UM/PITCH_UM % 1)*resolution])


def sample_raw(cell, coordinates, shape, supersample, origin_yx, gains):
    h, w = shape
    channels = np.array([map_coordinates(c, coordinates, order=1, mode="grid-wrap")
                         .reshape(h, supersample, w, supersample).mean(axis=(1, 3)) for c in cell])
    yy, xx = np.indices(shape)
    py, px = (yy+origin_yx[0]) % 2, (xx+origin_yx[1]) % 2
    colors = np.where((py == 0) & (px == 0), 0, np.where((py == 1) & (px == 1), 2, 1))
    parity = py*2 + px
    return channels[colors, yy, xx] * np.array(gains)[parity], channels


def parity_gain_estimate(raw):
    means = np.array([raw[y::2, x::2].mean(dtype=np.float64) for y in range(2) for x in range(2)])
    return means / means.mean()


def shape_score(model, measured):
    # Unknown DN scale and nonnegative shared pedestal are nuisance parameters.
    # This is a conditional shape comparison, not a noise likelihood or gap CI.
    m = model.ravel()
    y = measured.ravel()
    coef, _ = nnls(np.c_[m, np.ones_like(m)], y)
    predicted = (coef[0]*model+coef[1])
    return float(np.sqrt(np.mean((predicted-measured)**2)) / measured.mean()), coef.tolist()


def geometric_numbers(gap, f_number):
    a = 1-gap/FOCAL_UM
    return {"square_defocus_side_sensor_px": abs(a)*PITCH_UM/PIXEL_UM,
            "pupil_disc_diameter_sensor_px": gap/f_number/PIXEL_UM,
            "single_lenslet_geometric_axis_rms_sensor_px":
                float(np.sqrt((a*PITCH_UM)**2/12+gap**2/(16*f_number**2))/PIXEL_UM)}


def render_confirmed_f14(output, raw, report):
    """User-confirmed 25 mm/F1.4 setup; no aperture sweep is needed to view it."""
    y, x = report["sample_origin_yx"]
    measured = raw[y:y+42, x:x+42].astype(float)
    cases = [(10., "明显偏近"), (16., "偏近"), (21., "略近"), (26.85, "名义设计距离"),
             (33., "偏远"), (40., "更远"), (48., "更远"), (None, "当前实拍")]
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.7), constrained_layout=True)
    for ax, (gap, label) in zip(axes.ravel(), cases):
        image = measured if gap is None else cv2.imread(str(output/f"theory_N1.4_b{gap:g}um_RGGB.tif"), -1).astype(float)
        ax.imshow(image/image.mean(), cmap="gray", vmin=0, vmax=3.4, interpolation="nearest")
        ax.set(xticks=[], yticks=[])
        ax.set_title("当前实拍" if gap is None else f"b = {gap:g} μm  ·  {label}", fontsize=13)
        if gap == FOCAL_UM:
            for spine in ax.spines.values():
                spine.set_color("#2563eb")
                spine.set_linewidth(3)
    fig.suptitle("25 mm 主镜头，F1.4：理论白板 Bayer RAW\n像元 2.74 μm · MLA节距 19.18 μm · 焦距 26.85 μm · 固定sensor RGGB", fontsize=16)
    fig.supxlabel("每格42×42原生像素，最近邻放大；均值归一化、同灰度范围。理想薄透镜＋衍射＋像素面积积分。", fontsize=11)
    fig.savefig(output/"F1p4_theoretical_white_RAW_gap_sweep.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), constrained_layout=True)
    for ax, (gap, title) in zip(axes, [(16., "理论：b=16 μm"), (26.85, "理论：b=f=26.85 μm"), (None, "当前实拍")]):
        image = measured if gap is None else cv2.imread(str(output/f"theory_N1.4_b{gap:g}um_RGGB.tif"), -1).astype(float)
        ax.imshow(image/image.mean(), cmap="gray", vmin=0, vmax=3.4, interpolation="nearest")
        ax.set(xticks=[], yticks=[])
        ax.set_title(title, fontsize=14)
    fig.suptitle("固定 F1.4；均含 RGGB，42×42 传感器像素", fontsize=15)
    fig.savefig(output/"F1p4_theory_vs_current.png", dpi=170)
    plt.close(fig)


def numerical_checks(gaps, spectra, freq, resolution):
    # Uniform angular-source integration in Fresnel optics must equal shifted
    # on-axis intensities. A converging polar quadrature checks the disc MTF.
    gap, f_number = float(gaps[len(gaps)//2]), 2.8
    f = spectra[gap][1]
    fy, fx = np.meshgrid(freq, freq, indexing="ij")
    exact = irradiance_cell(spectra[gap], freq, gap, f_number)[1]
    errors = []
    from numpy.polynomial.legendre import leggauss
    for radial_count, angular_count in ((12, 48), (24, 96)):
        nodes, weights = leggauss(radial_count)
        radii = np.sqrt((nodes+1)/2)*gap/(2*f_number)
        result = np.zeros_like(exact)
        for radius, weight in zip(radii, weights/2):
            for phi in np.arange(angular_count)*2*np.pi/angular_count:
                shift = np.exp(-2j*np.pi*(fx*radius*np.cos(phi)+fy*radius*np.sin(phi)))
                result += np.real(np.fft.ifft2(f*shift))*weight/angular_count
        errors.append(float(np.sqrt(np.mean((result-exact)**2))))
    if errors[-1] > .02:
        raise ValueError("Circular pupil quadrature did not converge to the analytic MTF")
    return {"pupil_mtf_vs_independent_angular_sum_rms": errors,
            "mean_energy_per_channel": exact.mean(), "cell_resolution": resolution}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("outputs/p16gen2_color_20261110/frame_raw.tif"))
    p.add_argument("--centers", type=Path, default=Path("outputs/p16gen2_color_20261110/center_comparison/centers_current_yx.npy"))
    p.add_argument("--output", type=Path, default=Path("outputs/p16gen2_color_20261110/white_theory"))
    p.add_argument("--resolution", type=int, default=224)
    p.add_argument("--supersample", type=int, default=8)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    raw = cv2.imread(str(args.raw), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape != (4504, 4504) or raw.dtype != np.uint8:
        raise ValueError("Expected native MER3 BayerRG8 input")
    centers = np.load(args.centers)
    mid = tuple(np.array(centers.shape[:2])//2)
    center = centers[mid].astype(float)
    origin = (np.rint(center).astype(int)-21)//2*2
    shape = (42, 42)
    measured = raw[origin[0]:origin[0]+42, origin[1]:origin[1]+42].astype(float)
    # Global parity weights remove the 7-px / 2-px phase interaction bias by
    # pooling many complete 14-px joint cells in the central 840x840 region.
    gains = parity_gain_estimate(raw[1832:2672, 1832:2672])
    coordinates = native_sampling_coordinates(shape, origin, center, args.resolution, args.supersample)
    display_gaps = [10., 16., 21., FOCAL_UM, 33., 40., 48.]
    dense_gaps = np.unique(np.r_[np.arange(8., 50.01, .5), display_gaps])
    apertures = [1.4, 2., 2.8, 4., 5.6, 8.]
    spectra, freq = diffraction_spectra(dense_gaps, args.resolution)
    checks = numerical_checks(dense_gaps, spectra, freq, args.resolution)
    models, records = {}, []
    scores = np.empty((len(apertures), len(dense_gaps)))
    for i, f_number in enumerate(apertures):
        for j, gap in enumerate(dense_gaps):
            cell = irradiance_cell(spectra[float(gap)], freq, gap, f_number)
            model, channels = sample_raw(cell, coordinates, shape, args.supersample, origin, gains)
            score, nuisance = shape_score(model, measured)
            scores[i, j] = score
            record = dict(gap_um=float(gap), image_f_number=f_number, relative_rms_shape_error=score,
                          scale_dn=nuisance[0], shared_pedestal_dn=nuisance[1], **geometric_numbers(gap, f_number))
            records.append(record)
            if gap in display_gaps:
                models[(f_number, float(gap))] = (model, channels, cell)
                # Lossless, single-channel RAW-like uint8 reference at a common
                # mean DN, with no fitted dark pedestal, gamma or demosaicing.
                float_dn = (model*measured.mean()/model.mean()).astype(np.float32)
                raw_sim = np.rint(np.clip(float_dn, 0, 255)).astype(np.uint8)
                record["display_tiff_clipping_fraction"] = float(np.mean(float_dn > 255))
                cv2.imwrite(str(args.output/f"theory_N{f_number:g}_b{gap:g}um_RGGB.tif"), raw_sim)
                cv2.imwrite(str(args.output/f"theory_N{f_number:g}_b{gap:g}um_RGGB_float32.tif"), float_dn)
        best = np.argmin(scores[i])
        print(json.dumps({"N": f_number, "conditional_best_gap_um": float(dense_gaps[best]),
                          "relative_shape_rms": float(scores[i, best])}), flush=True)

    # Spatial-resolution convergence uses identical 8x8 pixel quadrature.
    low_spectra, low_freq = diffraction_spectra([FOCAL_UM], args.resolution//2)
    low_cell = irradiance_cell(low_spectra[FOCAL_UM], low_freq, FOCAL_UM, 2.8)
    low_coords = native_sampling_coordinates(shape, origin, center, args.resolution//2, args.supersample)
    low_model, _ = sample_raw(low_cell, low_coords, shape, args.supersample, origin, gains)
    hi_model = models[(2.8, FOCAL_UM)][0]
    checks["half_resolution_native_raw_rms_fraction_of_mean"] = float(np.sqrt(np.mean((low_model-hi_model)**2))/hi_model.mean())
    if checks["half_resolution_native_raw_rms_fraction_of_mean"] > .02:
        raise ValueError("Native RAW did not converge with spatial resolution")
    # Fixed sensor CFA: monochromatic optics repeat after 7 px; RAW after 14.
    testcell = models[(2.8, FOCAL_UM)][2]
    c14 = native_sampling_coordinates((42, 42), (0, 0), (0., 0.), args.resolution, args.supersample)
    tile, _ = sample_raw(testcell, c14, (42, 42), args.supersample, (0, 0), gains)
    checks["14px_joint_period_max_difference"] = float(np.max(np.abs(tile[:-14, :-14]-tile[14:, 14:])))
    checks["7px_cfa_phase_change_rms"] = float(np.sqrt(np.mean((tile[:-7, :-7]-tile[7:, 7:])**2)))
    if checks["14px_joint_period_max_difference"] > 1e-8:
        raise ValueError("Fixed RGGB mask does not preserve the expected 14-px joint period")

    # RGGB raw mosaics: per-panel equal mean DN, all panels use the same upper DN.
    fig, axes = plt.subplots(len(apertures), len(display_gaps)+1, figsize=(17, 12), constrained_layout=True)
    for i, f_number in enumerate(apertures):
        for j, gap in enumerate(display_gaps):
            model = models[(f_number, gap)][0]
            shown = model/model.mean()*measured.mean()
            ax=axes[i,j]
            ax.imshow(shown, cmap="gray", vmin=0, vmax=measured.mean()*3.4, interpolation="nearest")
            if i==0: ax.set_title(f"b={gap:g} μm", fontsize=11)
            if j==0: ax.set_ylabel(f"F{f_number:g}", fontsize=13)
            ax.set(xticks=[],yticks=[])
        axes[i,-1].imshow(measured,cmap="gray",vmin=0,vmax=measured.mean()*3.4,interpolation="nearest")
        axes[i,-1].set(xticks=[],yticks=[])
        if i==0:axes[i,-1].set_title("当前实拍",fontsize=11)
    fig.suptitle("理想白板 RAW：间距 × 像方光圈，含衍射、像素面积积分与固定 RGGB\n每格42×42传感器像素；同均值显示；26.85 μm为名义焦距，当前光圈未知",fontsize=15)
    fig.savefig(args.output/"theoretical_raw_gap_aperture_grid.png",dpi=150);plt.close(fig)

    # Separate optical irradiance, pixel integration and the actual CFA mosaic.
    select=[(2.8,16.),(2.8,FOCAL_UM),(2.8,40.)]
    fig,axes=plt.subplots(3,4,figsize=(13,10),constrained_layout=True)
    small_shape=(28,28)
    small_origin=origin+7
    for i,(f_number,gap) in enumerate(select):
        model,channels,cell=models[(f_number,gap)]
        cont=np.tile(np.fft.fftshift(cell[1]),(4,4))
        axes[i,0].imshow(cont,cmap="gray",interpolation="nearest",vmin=0,vmax=3.4)
        axes[i,1].imshow(channels[1],cmap="gray",interpolation="nearest",vmin=0,vmax=3.4)
        axes[i,2].imshow(model/model.mean(),cmap="gray",interpolation="nearest",vmin=0,vmax=3.4)
        # 14x14 tile showing actual R/G/G/B pixel labels and synthetic DN.
        patch=model[14:28,14:28]
        colored=np.zeros((14,14,3))
        for y in range(14):
            for x in range(14):
                channel=0 if (y%2==0 and x%2==0) else 2 if (y%2==1 and x%2==1) else 1
                colored[y,x,channel]=min(patch[y,x]/3.4,1)
        axes[i,3].imshow(colored,interpolation="nearest")
        axes[i,0].set_ylabel(f"b={gap:g} μm\nF2.8",fontsize=12)
        for ax in axes[i]:ax.set(xticks=[],yticks=[])
    for ax,title in zip(axes[0],["光学照度（绿色，连续）","像素面积积分（绿色）","真实形式的灰度 Bayer RAW","14×14 CFA位置着色示意"]):ax.set_title(title,fontsize=11)
    fig.suptitle("RGGB会让相邻微像的亮核外观交替；着色图不是去马赛克照片\n几何周期7 px，光学模型与CFA的联合周期14 px",fontsize=15)
    fig.savefig(args.output/"rggb_sampling_explained.png",dpi=150);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for i,n in enumerate(apertures):axes[0].plot(dense_gaps,scores[i],label=f"F{n:g}")
    axes[0].axvline(FOCAL_UM,c="gray",ls="--",label="名义焦距26.85 μm")
    axes[0].set(xlabel="有效MLA—sensor传播距离 / μm",ylabel="RAW形状RMS / 实拍均值",title="不同光圈给出不同距离解释")
    axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    colors=["#2563eb","#dc2626","#059669"]
    for (n,g),color in zip(select,colors):
        model=models[(n,g)][0]
        # Four-CFA parity averaging separates the colour checkerboard from the
        # optical phase; average complete 14px horizontal joint periods.
        axes[1].plot(model[20]/model[20].mean(),"o-",ms=3,c=color,label=f"F2.8, b={g:g} μm")
    axes[1].plot(measured[20]/measured[20].mean(),"k.-",label="当前RAW同一行")
    axes[1].set(xlabel="同一sensor位置的像素列",ylabel="各自行均值归一化DN",title="含RGGB的原生像素剖面")
    axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
    fig.savefig(args.output/"conditional_shape_comparison.png",dpi=150);plt.close(fig)

    best_by_aperture=[]
    for n in apertures:
        case=min((r for r in records if r["image_f_number"]==n),key=lambda r:r["relative_rms_shape_error"])
        best_by_aperture.append(case)
    report={
        "status":"IDEAL_FORWARD_MODEL_CONDITIONAL_ON_APERTURE_NOT_GAP_MEASUREMENT",
        "physical_parameters":{"pixel_um":PIXEL_UM,"mla_pitch_um":PITCH_UM,"mla_focal_um":FOCAL_UM,
            "material":"quartz; refractive index specified at 550nm as 1.4601",
            "substrate_mm":.5,"fill":"square 100%","main_lens_nominal_mm":25.,
            "nominal_mla_f_number":FOCAL_UM/PITCH_UM,"wavelengths_R_G_B_um":WAVELENGTHS_UM.tolist()},
        "source_raw":str(args.raw.resolve()),"source_sha256":hashlib.sha256(args.raw.read_bytes()).hexdigest(),
        "sample_origin_yx":origin.tolist(),"sample_center_yx":center.tolist(),"parity_R_G1_G2_B_relative_means":gains.tolist(),
        "model":"Periodic quadratic thin-lens phase; paraxial scalar Fresnel propagation; continuous uniform circular angular pupil integrated by analytic disc MTF; incoherent RGB wavelengths; native pixel area quadrature then absolute sensor RGGB mask.",
        "geometric_check":"x_sensor=(1-b/f)rho+b theta; disc diameter b/N, square defocus side |1-b/f|P; axis variance (1-b/f)^2P^2/12+b^2/(16N^2) before periodic overlap and pixel integration.",
        "best_by_aperture":best_by_aperture,"all_conditional_scores":records,"numerical_checks":checks,
        "geometric_variance_min_gap_by_aperture":[{"image_f_number":n,"gap_um":FOCAL_UM/(1+3*(FOCAL_UM/PITCH_UM)**2/(4*n*n))} for n in apertures],
        "limitations":[
            "User subsequently confirmed the same 25mm lens at F1.4 and that only the MLA-CMOS spacing was changed. Other aperture rows are sensitivity illustrations; use the fixed-F1.4 figures for the confirmed setup. Exit pupil distance is unknown; lens ring f-number approximates image-side f-number.",
            "b is the ideal thin-lens reference-plane to active-sensor propagation distance. MLA sag, principal-plane shift, remaining cover layers and their refractive indices affect its relation to a mechanical spacer or surface-vertex gap.",
            "Ideal paraxial scalar model; no actual measured MLA surface, nonparaxial/vector effects at F1.4, sensor microlenses, diffusion, scatter, vignetting or finite exit-pupil curvature. No claim that the current MLA has an ideal surface.",
            "Representative RGB wavelengths, constant focal length at all three wavelengths and empirical current parity mean gains; actual illuminant spectrum, CFA spectral sensitivity and chromatic focal shift are not known.",
            "No current matched dark; a nonnegative shared pedestal and global exposure scale are fitted only for shape scoring. Model TIFFs use equal mean DN without that fitted pedestal; absolute radiometry is not predicted.",
            "Model lenslet origins are aligned to measured white-phase centers as a display convention. Some gap/aperture cases invert the white fundamental, so conditional scores also depend on this alignment hypothesis; they do not eliminate unknown mechanical translation. No installed gap is measured by these scores.",
            "8bit display TIFFs can clip for narrow high peaks; float32 TIFFs retain the common-mean untruncated DN reference. Scores always use the untruncated model. The fixed-F1.4 display cases have no clipping.",
        ],
        "sources":["docs/calibration/experiments/20261015_mer3_mla_surface.md",
                   "https://graphics.stanford.edu/papers/lfcamera/lfcamera-150dpi.pdf",
                   "https://interactivetextbooks.tudelft.nl/tn2421/content/Chap6_Diffraction/DiffractiveOptics_2022_01Clean.html"]}
    (args.output/"white_theory.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    render_confirmed_f14(args.output, raw, report)
    print(json.dumps({"output":str(args.output.resolve()),"checks":checks,"best_by_aperture":best_by_aperture},ensure_ascii=False),flush=True)


if __name__=="__main__":main()
