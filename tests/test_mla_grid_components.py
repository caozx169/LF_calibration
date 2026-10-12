"""Physical index and existing-detector compatibility for optional MLA parts."""
import numpy as np

from algorithms.raw_calib.mla_calibration import process_full_image
from algorithms.raw_calib.mla_grid_components import (
    affine_grid_yx0, fit_indexed_affine, fit_indexed_fixed_basis,
    refine_indexed_circles,
)


def test_indexed_circle_matches_existing_detector_and_preserves_cell_identity():
    yy, xx = np.indices((80, 95))
    image = np.zeros((80, 95), np.float32)
    seeds = np.array([(x, y) for y in range(15, 69, 9) for x in range(15, 87, 9)], float)
    for x, y in seeds:
        image += (((xx-x)**2+(yy-y)**2) < 3.9**2).astype(np.float32)*100
    old = {(int(r[0]), int(r[1])): r for r in process_full_image(image)}
    new = refine_indexed_circles(image, seeds)
    assert new["valid"].all()
    np.testing.assert_array_equal(new["coarse_xy"], seeds)
    for i, coarse in enumerate(new["coarse_xy"]):
        np.testing.assert_array_equal(new["xy"][i], old[tuple(coarse.astype(int))][2:4])


def test_missing_cells_do_not_reindex_the_fitted_grid():
    shape = (20, 25, 2)
    rc = np.array([(r, c) for r in (2, 5, 11, 17) for c in (3, 7, 14, 21)])
    basis = np.array([[9.010, -.017], [.009, 9.023]])
    origin = np.array([.31, .57])
    xy = origin + rc[:, ::-1]@basis.T
    valid = np.ones(len(rc), bool); valid[[1, 6, 9]] = False
    observed = xy.copy(); observed[~valid] = np.nan
    coeff = fit_indexed_affine(rc, observed, valid)
    full = affine_grid_yx0(coeff, shape)
    rows, cols = np.indices(shape[:2])
    expected = (origin + np.stack([cols, rows], axis=-1)@basis.T)[..., ::-1].astype(np.float32)
    np.testing.assert_array_equal(full, expected)


def test_fixed_period_component_estimates_translation_only():
    rc = np.array([(r, c) for r in range(4) for c in range(6)])
    basis = np.array([[9.02, -.035], [.018, 9.01]])
    origin = np.array([12.4, 17.8])
    xy = origin + rc[:, ::-1]@basis.T
    coeff = fit_indexed_fixed_basis(rc, xy, np.ones(len(rc), bool), basis)
    np.testing.assert_allclose(coeff[0], origin, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(coeff[1:], basis.T)
