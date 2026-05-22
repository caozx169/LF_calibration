from __future__ import annotations

from pathlib import Path
import numpy as np
import tifffile as tiff
import cv2

TEMPLATE_SIZE = 9
RADIUS = TEMPLATE_SIZE / 2 - 0.5
CORR_THRESHOLD = 0.5
NMS_SIZE = TEMPLATE_SIZE
REFINE_SIZE = 7
REFINE_RADIUS = REFINE_SIZE // 2

def calc_parabolic_template(sz: int, radius: float) -> np.ndarray:
    y, x = np.ogrid[-sz // 2 + 1: sz // 2 + 1, -sz // 2 + 1: sz // 2 + 1]
    dist_sq = x ** 2 + y ** 2
    mask = dist_sq <= radius ** 2
    template = np.zeros((sz, sz), dtype=np.float32)
    template[mask] = 1.0 - dist_sq[mask] / (radius ** 2)
    return template

def fit_circle_algebraic(patch: np.ndarray) -> tuple[float, float, float, bool]:
    h, w = patch.shape
    smooth = cv2.GaussianBlur(patch.astype(np.float32), (3, 3), 0.8)
    grad_x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    grad_y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

    max_g = grad_mag.max()
    if max_g < 1e-5:
        return 0, 0, 0, False

    mask = grad_mag > (max_g * 0.2)
    yy, xx = np.mgrid[:h, :w]
    ex = xx[mask].astype(np.float64)
    ey = yy[mask].astype(np.float64)
    ew = grad_mag[mask].astype(np.float64)
    if len(ex) < 5:
        return 0, 0, 0, False

    a = np.column_stack([2 * ex, 2 * ey, np.ones(len(ex))])
    b = ex ** 2 + ey ** 2
    w_sqrt = np.sqrt(ew)
    a *= w_sqrt[:, None]
    b *= w_sqrt

    try:
        res, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return 0, 0, 0, False

    cx, cy = res[0], res[1]
    r_sq = res[2] + cx ** 2 + cy ** 2
    if r_sq <= 0:
        return 0, 0, 0, False
    return cx, cy, np.sqrt(r_sq), True

def main():
    print("Comparing Circle vs Paraboloid sub-pixel refinement near center...")
    slope_path = Path("D:/BBNC/Dataset/20251222/raw_calib_assets/slope_map.tif")
    if not slope_path.exists():
        print(f"Slope map not found at {slope_path}")
        return
        
    img = tiff.imread(slope_path).astype(np.float32)
    
    # Template match for coarse peaks
    template = calc_parabolic_template(TEMPLATE_SIZE, RADIUS)
    corr = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
    
    offset = TEMPLATE_SIZE // 2
    cy, cx = 3500 - offset, 4672 - offset
    corr_crop = corr[cy-100:cy+100, cx-100:cx+100]
    
    local_max = corr_crop == cv2.dilate(corr_crop, np.ones((NMS_SIZE, NMS_SIZE), np.uint8))
    peak_mask = local_max & (corr_crop > CORR_THRESHOLD)
    ys, xs = np.where(peak_mask)
    
    peaks = sorted(zip(ys, xs), key=lambda p: (p[0], p[1]))
    peaks = [p for p in peaks if 5 <= p[0] < 195 and 5 <= p[1] < 195]
    print(f"Total coarse peaks in crop: {len(peaks)}")
    
    # 2D Paraboloid Fit setup
    yy_ref, xx_ref = np.mgrid[-REFINE_RADIUS:REFINE_RADIUS+1, -REFINE_RADIUS:REFINE_RADIUS+1]
    A = np.column_stack([xx_ref.flatten()**2, yy_ref.flatten()**2, (xx_ref*yy_ref).flatten(), xx_ref.flatten(), yy_ref.flatten(), np.ones_like(xx_ref.flatten())])
    A_pinv = np.linalg.pinv(A)
    
    para_pts = []
    circle_7_pts = []
    circle_11_pts = []
    
    for ry, rx in peaks:
        # Get coordinates in full image space
        fy_coarse = ry + cy + offset
        fx_coarse = rx + cx + offset
        
        # 1. Paraboloid Fit 7x7
        patch_7 = img[fy_coarse-REFINE_RADIUS:fy_coarse+REFINE_RADIUS+1, fx_coarse-REFINE_RADIUS:fx_coarse+REFINE_RADIUS+1]
        z = patch_7.flatten()
        coeffs = A_pinv @ z
        a, b, c, d, e = coeffs[0], coeffs[1], coeffs[2], coeffs[3], coeffs[4]
        denom = 4 * a * b - c**2
        if denom > 0 and a < 0 and b < 0:
            py = fy_coarse + (c * d - 2 * a * e) / denom
            px = fx_coarse + (c * e - 2 * b * d) / denom
            para_pts.append([py, px])
            
        # 2. Circle Fit 7x7
        cx_local_7, cy_local_7, r_7, success_7 = fit_circle_algebraic(patch_7)
        if success_7:
            cy_fit_7 = fy_coarse - REFINE_RADIUS + cy_local_7
            cx_fit_7 = fx_coarse - REFINE_RADIUS + cx_local_7
            circle_7_pts.append([cy_fit_7, cx_fit_7])
            
        # 3. Circle Fit 11x11
        r_11 = 5
        patch_11 = img[fy_coarse-r_11:fy_coarse+r_11+1, fx_coarse-r_11:fx_coarse+r_11+1]
        cx_local_11, cy_local_11, r_val_11, success_11 = fit_circle_algebraic(patch_11)
        if success_11:
            cy_fit_11 = fy_coarse - r_11 + cy_local_11
            cx_fit_11 = fx_coarse - r_11 + cx_local_11
            circle_11_pts.append([cy_fit_11, cx_fit_11])
            
    print(f"Successfully refined with Paraboloid 7x7: {len(para_pts)}")
    print(f"Successfully refined with Circle 7x7: {len(circle_7_pts)}")
    print(f"Successfully refined with Circle 11x11: {len(circle_11_pts)}")
    
    # Analyze spacing statistics for both
    def analyze_spacing(pts, label):
        pts = np.array(pts)
        horiz_diffs = []
        vert_diffs = []
        for i in range(len(pts)):
            p1 = pts[i]
            h_cand = []
            v_cand = []
            for j in range(len(pts)):
                if i == j:
                    continue
                p2 = pts[j]
                dy, dx = p2[0] - p1[0], p2[1] - p1[1]
                if abs(dy) < 1.5 and 7.5 < dx < 10.5:
                    h_cand.append(dx)
                if abs(dx) < 1.5 and 7.5 < dy < 10.5:
                    v_cand.append(dy)
            if h_cand:
                horiz_diffs.append(min(h_cand, key=lambda x: abs(x - 9.0)))
            if v_cand:
                vert_diffs.append(min(v_cand, key=lambda y: abs(y - 9.0)))
                
        print(f"\n{label} Spacing Statistics:")
        print(f"  - Mean horizontal spacing: {np.mean(horiz_diffs):.6f}")
        print(f"  - Mean vertical spacing: {np.mean(vert_diffs):.6f}")
        print(f"  - Horizontal spacing std: {np.std(horiz_diffs):.6f}")
        print(f"  - Vertical spacing std: {np.std(vert_diffs):.6f}")
        
    analyze_spacing(para_pts, "Paraboloid 7x7")
    analyze_spacing(circle_7_pts, "Circle 7x7")
    analyze_spacing(circle_11_pts, "Circle 11x11")

if __name__ == "__main__":
    main()
