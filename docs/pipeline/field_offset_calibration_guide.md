# Field Offset Calibration Guide (Corner-based, No Structured Light)

This guide documents the local mathematics, logic, and data structure for calibrating and applying the 2D spatially varying **Field Offset (aberration correction)** grid using only checkerboard corner detections. It is designed to assist in adapting the workflow to a pure Python implementation on a remote environment that lacks MATLAB and structured light.

---

## 1. Context and Constraints
* **No Structured Light**: In the absence of a structured light system, dense depth caches (`_x/_y/_z.tif`) cannot be generated. 
* **PnP Corner Depth**: The physical metric depth ($z$) of each corner must be recovered using OpenCV's `solvePnP` on the center view (using the known physical size of the checkerboard grid).
* **Corner-Only Calibration**: Because dense depth is unavailable, intensity-based **Photometric Refinement** (`run_photometric_field_refine.py`) cannot be performed. The field offset must be fitted solely by aligning corner pixel shifts to the global depth-disparity curve.

---

## 2. Mathematical Model and Conventions

### 2.1 View Grid Coordinate System
The multi-view light-field camera is defined on an $N \times N$ pupil grid (e.g., $9 \times 9$, with index $0$ to $80$).
* **Center View**: Located at $[v_{center}, u_{center}] = [4, 4]$ (index $40$).
* **View Offset**: For any view $v$ with grid coordinates $(v, u)$, the offset relative to the center view is:
  $$du = u - u_{center}, \quad dv = v - v_{center}$$
  * Convention: `uv_order = 'vu'` (i.e., offsets are represented as tuples of `[dv, du]`).

### 2.2 Corner Disparity and Normalization
Let $(x_{center}, y_{center})$ be the detected 2D corner position in the center view, and $(x_v, y_v)$ be the corresponding corner position in view $v$.
1. **Raw Pixel Disparity**:
   $$dx = x_v - x_{center}, \quad dy = y_v - y_{center}$$
2. **Normalized Observed Shift**:
   $$\Delta s_{obs} = \frac{dx \cdot du + dy \cdot dv}{du^2 + dv^2}$$
3. **Model Disparity**:
   By convention, the model disparity ($D_{model}$) is defined as:
   $$D_{model} = -\Delta s_{obs} = -\frac{dx \cdot du + dy \cdot dv}{du^2 + dv^2}$$

### 2.3 Depth-Disparity Curve Model (`coef`)
The global relationship between metric depth ($z$ in mm) and model disparity is governed by the three-parameter curve:
$$D_{model} = \frac{a}{z + b} + c$$
* Locally, $a$, $b$, and $c$ are calibrated globally. If the focus is fixed, $b$ is often set to $0$, simplifying the model to:
  $$D_{model} = \frac{a}{z} + c$$

---

## 3. Spatially Varying Field Offset Calibration

Because lens aberration varies across the field of view (FOV), the image plane is divided into a grid of spatial blocks (e.g., $4 \times 4$ blocks, each of size $192 \times 256$ pixels for a $768 \times 1024$ image).

For each block $(B_x, B_y)$:
1. **Data Gathering**: Collect all corner points $(x_{center}, y_{center})$ from all calibration captures that fall within the boundaries of block $(B_x, B_y)$. Let their PnP-recovered depths be $z_i$ and their raw disparities in view $v$ be $(dx_i, dy_i)$.
2. **Fitting Local Offsets**:
   Fix the global curve parameters $a$, $b$, and $c_{global}$ (obtained from the global or center-block calibration).
   For each non-center view $v$ with offsets $(dv, du)$, fit a local translation parameter $c_{view}$ to align this view's corners with the global curve. Specifically, we minimize the residual:
   $$\min_{c_{view}} \sum_i \left( D_{model, i} - \left( \frac{a}{z_i + b} + c_{view} \right) \right)^2$$
   * In MATLAB, this is solved robustly using Bisquare nonlinear least squares.
   * Mathematically, since $c_{view}$ is the only free parameter, the difference $\Delta c_v = c_{view} - c_{global}$ is simply the robust mean or median of the residuals:
     $$\Delta c_v = \text{median}_i \left( D_{model, i} - \left( \frac{a}{z_i + b} + c_{global} \right) \right)$$
3. **Calculating 2D Pixel Offset**:
   The aberration shift $\Delta c_v$ in normalized disparity translates directly to 2D pixel offsets $(dx, dy)$ for this block and view:
   $$dx_{offset} = -du \cdot \Delta c_v$$
   $$dy_{offset} = -dv \cdot \Delta c_v$$
   * Note: For the center view, $du=0, dv=0$, so the offset is always $(0, 0)$.

This results in a 4D calibration grid `fieldoffset` of shape `[numBlocksX, numBlocksY, numViews, 2]`, containing `[dx_offset, dy_offset]` for each spatial block and view.

---

## 4. Calibration File Structure (`field_calibration.mat`)

The final output is saved as a MATLAB `.mat` file containing the following key variables:
* **`fieldoffset`**: Array of shape `[numBlocksX, numBlocksY, numViews, 2]`.
  * Axis order: `block_axis_order = 'xy'` (X is first, Y is second).
  * Component order: `offset_component_order = 'xy'` (index 0 is $dx$, index 1 is $dy$).
* **`a`**, **`b`**, **`c`**: Grid arrays of shape `[numBlocksX, numBlocksY]` containing the block-specific fitted coefficients.
* **Metadata strings**:
  * `uv_order = 'vu'`
  * `offset_component_order = 'xy'`
  * `block_axis_order = 'xy'`
  * `image_size = [height, width]`
  * `block_size = [block_height, block_width]`

---

## 5. Runtime Application (Field Offset Warping)

During online inference or point-cloud generation, the calibration grid must be applied to warp each extracted view:

1. **Bilinear Interpolation**:
   The coarse block grid of shape `(numBlocksX, numBlocksY, numViews, 2)` is transposed and bilinearly interpolated to the full image size `(height, width, numViews, 2)`.
   * PyTorch implementation pattern:
     ```python
     # shifts shape: (numViews, 2, numBlocksY, numBlocksX)
     full_shifts = F.interpolate(
         shifts,
         size=(height, width),
         mode="bilinear",
         align_corners=False
     ) # output shape: (numViews, 2, height, width)
     ```
2. **Coordinate Warping**:
   For each view, a grid mapping is created where each target pixel coordinate $(x, y)$ is shifted by the corresponding interpolated offset $(dx, dy)$:
   $$x_{source} = x - dx, \quad y_{source} = y - dy$$
   A standard backward warping (e.g., via PyTorch's `F.grid_sample` with bicubic interpolation and border padding) is performed to produce the corrected view stack.
