"""Numerical/coordinate anchors for opt-in continuous MLA observers."""
import numpy as np

from algorithms.raw_calib.mla_continuous import (
    subpixel_ncc_peak, continuous_circle, integrated_pupil,
)


def test_quadratic_peak_coordinate_order_and_flat_peak_rejection():
    yy, xx = np.mgrid[:25, :27]
    expected = np.array([12.2, 10.3])
    # NCC array index corresponds to template upper-left, not its center.
    x, y = xx+4-expected[0], yy+4-expected[1]
    corr = 1-.05*x*x-.04*y*y-.01*x*y
    center, ok = subpixel_ncc_peak(corr, [12, 10])
    assert ok
    np.testing.assert_allclose(center, expected, atol=1e-12)
    assert not subpixel_ncc_peak(np.ones_like(corr), [12, 10])[1]


def test_symmetric_continuous_center_and_native_translation():
    yy, xx = np.mgrid[:61, :61]
    image = (8+100/(1+np.exp((np.hypot(xx-30, yy-30)-3.9)/.22))).astype(np.float32)
    result = continuous_circle(image, [30, 30], iterations=16)
    assert result["valid"] and result["converged"]
    np.testing.assert_allclose(result["xy"], [30, 30], atol=1e-6)
    shift = np.array([3, 5])
    moved = np.roll(image, (shift[1], shift[0]), axis=(0, 1))
    result2 = continuous_circle(moved, np.array([30.23, 29.71])+shift, iterations=16)
    result1 = continuous_circle(image, [30.23, 29.71], iterations=16)
    assert result1["valid"] and result2["valid"]
    np.testing.assert_allclose(result2["xy"]-result1["xy"], shift, atol=1e-6)


def test_integrated_model_identifies_symmetric_pupil_and_preserves_identity():
    yy, xx = np.mgrid[:39, :39]
    # Generate the same area-integrated model without using its fitting code.
    q = (np.arange(4)+.5)/4-.5
    image = np.zeros_like(xx, dtype=float)
    for dy in q:
        for dx in q:
            r = np.hypot(xx+dx-19, yy+dy-19)
            image += 8/16+100/(1+np.exp((r-3.9)/.22))/16
    result = integrated_pupil(image, [19, 19], [19.2, 18.8])
    assert result["valid"]
    np.testing.assert_allclose(result["xy"], [19, 19], atol=1e-5)
