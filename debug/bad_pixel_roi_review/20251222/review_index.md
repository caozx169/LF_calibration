# Bad-Pixel ROI Review

Config: `configs\dataset_20251222.py`
Output: `debug\bad_pixel_roi_review\20251222`

## ROI Summary

| # | Name | Category | Position | Bad Count | Bad % |
|--:|------|----------|----------|----------:|------:|
| 1 | roi01_dense | dense | y=[0,288), x=[9036,9324) | 1998 | 2.409% |
| 2 | roi02_dense | dense | y=[6267,6555), x=[8185,8473) | 934 | 1.126% |
| 3 | roi03_dense | dense | y=[6696,6984), x=[1443,1731) | 490 | 0.591% |
| 4 | roi04_dense | dense | y=[6476,6764), x=[8231,8519) | 775 | 0.934% |
| 5 | roi05_moderate | moderate | y=[0,288), x=[2831,3119) | 39 | 0.047% |
| 6 | roi06_moderate | moderate | y=[0,288), x=[3552,3840) | 42 | 0.051% |
| 7 | roi07_edge | edge | y=[0,288), x=[93,381) | 447 | 0.539% |
| 8 | roi08_edge | edge | y=[6696,6984), x=[0,288) | 169 | 0.204% |
| 9 | roi09_sparse_clean | sparse_clean | y=[0,288), x=[2368,2656) | 1 | 0.001% |
| 10 | roi10_sparse_clean | sparse_clean | y=[0,288), x=[6197,6485) | 1 | 0.001% |

## Per-ROI Details

Each ROI has 4 views:
- `_slope.png`: grayscale slope map (percentile-normalized)
- `_heatmap.png`: slope colormap (INFERNO) for contrast
- `_mask.png`: binary bad pixel mask (white = bad)
- `_overlay.png`: slope + mask overlay (red = bad)
- `_cmos_overlay.png` (if available): red=MLA-only bad, cyan=CMOS-only bad, magenta=both

### 1. roi01_dense (dense)

Position: y=[0,288), x=[9036,9324), bad_count=1998, bad_fraction=2.409%

![overlay](roi01_dense_overlay.png)

![heatmap](roi01_dense_heatmap.png)

### 2. roi02_dense (dense)

Position: y=[6267,6555), x=[8185,8473), bad_count=934, bad_fraction=1.126%

![overlay](roi02_dense_overlay.png)

![heatmap](roi02_dense_heatmap.png)

### 3. roi03_dense (dense)

Position: y=[6696,6984), x=[1443,1731), bad_count=490, bad_fraction=0.591%

![overlay](roi03_dense_overlay.png)

![heatmap](roi03_dense_heatmap.png)

### 4. roi04_dense (dense)

Position: y=[6476,6764), x=[8231,8519), bad_count=775, bad_fraction=0.934%

![overlay](roi04_dense_overlay.png)

![heatmap](roi04_dense_heatmap.png)

### 5. roi05_moderate (moderate)

Position: y=[0,288), x=[2831,3119), bad_count=39, bad_fraction=0.047%

![overlay](roi05_moderate_overlay.png)

![heatmap](roi05_moderate_heatmap.png)

### 6. roi06_moderate (moderate)

Position: y=[0,288), x=[3552,3840), bad_count=42, bad_fraction=0.051%

![overlay](roi06_moderate_overlay.png)

![heatmap](roi06_moderate_heatmap.png)

### 7. roi07_edge (edge)

Position: y=[0,288), x=[93,381), bad_count=447, bad_fraction=0.539%

![overlay](roi07_edge_overlay.png)

![heatmap](roi07_edge_heatmap.png)

### 8. roi08_edge (edge)

Position: y=[6696,6984), x=[0,288), bad_count=169, bad_fraction=0.204%

![overlay](roi08_edge_overlay.png)

![heatmap](roi08_edge_heatmap.png)

### 9. roi09_sparse_clean (sparse_clean)

Position: y=[0,288), x=[2368,2656), bad_count=1, bad_fraction=0.001%

![overlay](roi09_sparse_clean_overlay.png)

![heatmap](roi09_sparse_clean_heatmap.png)

### 10. roi10_sparse_clean (sparse_clean)

Position: y=[0,288), x=[6197,6485), bad_count=1, bad_fraction=0.001%

![overlay](roi10_sparse_clean_overlay.png)

![heatmap](roi10_sparse_clean_heatmap.png)

