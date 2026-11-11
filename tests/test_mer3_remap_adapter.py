import numpy as np

from scripts.tools.decode_mer3_subaperture import extract_gray_views


def test_fractional_centers_remain_continuous_across_rounding_boundary():
    """A half-pixel crossing must not jump one angular pixel in the decoder."""
    yy, xx = np.indices((64, 64))
    illumination = (30 + .5*yy + .25*xx).astype(np.float32)
    parity_response = np.array([.8, 1.2, 1.1, .6], np.float32)
    raw = illumination * parity_response[(yy % 2)*2 + xx % 2]
    rows, cols = np.indices((3, 4))
    centers = np.stack([6.49 + 7.001*rows, 7.23 + 7.002*cols], -1).astype(np.float32)
    offsets = np.array([[-1, 0], [0, 0], [1, 0]], np.float32)
    before, _ = extract_gray_views(raw, centers, offsets, parity_response)
    shifted = centers.copy()
    shifted[..., 0] += .02
    after, _ = extract_gray_views(raw, shifted, offsets, parity_response)
    # OpenCV INTER_LINEAR quantizes fractions to 1/32; allow that rounding,
    # while rejecting the much larger jump from nearest sensor indexing.
    expected = (30 + .5*centers[..., 0] + .25*centers[..., 1])*parity_response.mean()
    np.testing.assert_allclose(before[1], expected, atol=.012, rtol=0)
    assert np.max(np.abs(after-before)) < .025
