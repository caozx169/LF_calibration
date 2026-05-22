from __future__ import annotations

from pathlib import Path
import numpy as np
import tifffile as tiff
import cv2

TEMPLATE_SIZE = 9
RADIUS = TEMPLATE_SIZE / 2 - 0.5
CORR_THRESHOLD = 0.5
NMS_SIZE = TEMPLATE_SIZE

def calc_parabolic_template(sz: int, radius: float) -> np.ndarray:
    y, x = np.ogrid[-sz // 2 + 1: sz // 2 + 1, -sz // 2 + 1: sz // 2 + 1]
    dist_sq = x ** 2 + y ** 2
    mask = dist_sq <= radius ** 2
    template = np.zeros((sz, sz), dtype=np.float32)
    template[mask] = 1.0 - dist_sq[mask] / (radius ** 2)
    return template

def main():
    print("Analyzing template correlation peaks near center...")
    slope_path = Path("D:/BBNC/Dataset/20251222/raw_calib_assets/slope_map.tif")
    if not slope_path.exists():
        print(f"Slope map not found at {slope_path}")
        return
        
    img = tiff.imread(slope_path).astype(np.float32)
    print(f"Loaded slope map of shape: {img.shape}")
    
    # Compute correlation
    template = calc_parabolic_template(TEMPLATE_SIZE, RADIUS)
    corr = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
    
    # Crop correlation map around center [3500, 4672]
    # Since matchTemplate reduces image size by TEMPLATE_SIZE - 1, we offset coordinates
    offset = TEMPLATE_SIZE // 2
    cy, cx = 3500 - offset, 4672 - offset
    
    corr_crop = corr[cy-100:cy+100, cx-100:cx+100]
    
    # NMS in the crop
    local_max = corr_crop == cv2.dilate(corr_crop, np.ones((NMS_SIZE, NMS_SIZE), np.uint8))
    peak_mask = local_max & (corr_crop > CORR_THRESHOLD)
    ys, xs = np.where(peak_mask)
    print(f"Found {len(ys)} correlation peaks in the 200x200 crop")
    
    # Refine in crop using paraboloid fit
    refine_radius = 3
    yy, xx = np.mgrid[-refine_radius:refine_radius+1, -refine_radius:refine_radius+1]
    A = np.column_stack([xx.flatten()**2, yy.flatten()**2, (xx*yy).flatten(), xx.flatten(), yy.flatten(), np.ones_like(xx.flatten())])
    A_pinv = np.linalg.pinv(A)
    
    peaks = sorted(zip(ys, xs), key=lambda p: (p[0], p[1]))
    
    refined_peaks = []
    print("\nRefined Peak Coordinates relative to crop:")
    for ry, rx in peaks:
        if ry - refine_radius < 0 or ry + refine_radius >= corr_crop.shape[0] or rx - refine_radius < 0 or rx + refine_radius >= corr_crop.shape[1]:
            continue
            
        patch = corr_crop[ry-refine_radius:ry+refine_radius+1, rx-refine_radius:rx+refine_radius+1]
        z = patch.flatten()
        coeffs = A_pinv @ z
        a, b, c, d, e = coeffs[0], coeffs[1], coeffs[2], coeffs[3], coeffs[4]
        denom = 4 * a * b - c**2
        if denom > 0 and a < 0 and b < 0:
            py = ry + (c * d - 2 * a * e) / denom
            px = rx + (c * e - 2 * b * d) / denom
            refined_peaks.append([py, px])
            
    print(f"Successfully refined {len(refined_peaks)} peaks")
    
    # Sort refined peaks by y then x
    # Group them into rows using our robust col/row differences
    refined_peaks = np.array(refined_peaks)
    
    # Print the first 20 peaks
    for idx, (py, px) in enumerate(refined_peaks[:20]):
        print(f"Peak {idx}: y={py:.4f}, x={px:.4f}")
        
    # Check differences between adjacent peaks in horizontal and vertical directions
    print("\nAnalyzing spacing between adjacent peaks:")
    # Horizontal spacing
    horiz_diffs = []
    vert_diffs = []
    for i in range(len(refined_peaks)):
        p1 = refined_peaks[i]
        # Find horizontal neighbor (dx ≈ 9.0, dy ≈ 0)
        h_cand = []
        v_cand = []
        for j in range(len(refined_peaks)):
            if i == j:
                continue
            p2 = refined_peaks[j]
            dy, dx = p2[0] - p1[0], p2[1] - p1[1]
            if abs(dy) < 1.5 and 7.5 < dx < 10.5:
                h_cand.append(dx)
            if abs(dx) < 1.5 and 7.5 < dy < 10.5:
                v_cand.append(dy)
        if h_cand:
            horiz_diffs.append(min(h_cand, key=lambda x: abs(x - 9.0)))
        if v_cand:
            vert_diffs.append(min(v_cand, key=lambda y: abs(y - 9.0)))
            
    print(f"Mean horizontal spacing: {np.mean(horiz_diffs):.6f} (N={len(horiz_diffs)})")
    print(f"Mean vertical spacing: {np.mean(vert_diffs):.6f} (N={len(vert_diffs)})")
    print(f"Horizontal spacing std: {np.std(horiz_diffs):.6f}")
    print(f"Vertical spacing std: {np.std(vert_diffs):.6f}")

if __name__ == "__main__":
    main()
