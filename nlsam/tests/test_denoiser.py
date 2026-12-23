import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal

from nlsam.angular_tools import read_bvals_bvecs
from nlsam.denoiser import local_denoise, nlsam_denoise, processer
from nlsam.utils import col2im_nd, im2col_nd

datasets = Path(__file__).parent / 'datasets'
rng = np.random.default_rng(1234)

# The test data only hold a few hundred patches, fewer than the default mini batch size (500) of the dictionary learning,
# a smaller one avoids the warning when it is reduced (tested in test_nlsam_denoise_batchsize)
BATCHSIZE = 256


@pytest.fixture(scope='module')
def small_dataset():
    """A small crop of the test dataset with added gaussian noise, returned with its noiseless version.

    There must be at least as many patches inside the mask as atoms in the dictionary (2 * patch size),
    otherwise the dictionary can not be learned and nlsam_denoise raises an error.
    """
    data = nib.load(datasets / 'dwi_crop.nii.gz').get_fdata(dtype=np.float32)[:, :, 14:34]
    mask = nib.load(datasets / 'mask_crop.nii.gz').get_fdata().astype(bool)[:, :, 14:34]
    bvals, bvecs = read_bvals_bvecs(datasets / 'bvals', datasets / 'bvecs')

    # keep the b0 and a few dwis to go faster
    volumes = np.hstack((np.flatnonzero(bvals == 0), np.flatnonzero(bvals > 0)[:16]))
    data, bvals, bvecs = data[..., volumes], bvals[volumes], bvecs[volumes]

    sigma_value = 0.1 * np.median(data[mask][:, bvals > 0])
    noisy = (data + rng.normal(0, sigma_value, data.shape)).astype(np.float32)
    sigma = np.full(data.shape[:-1], sigma_value, dtype=np.float32)

    return data, noisy, sigma, mask, bvals, bvecs


def _with_two_b0s(data, bvals, bvecs):
    """Duplicate the single b0 of the test dataset so that the volumes hold two b0s."""
    b0 = np.flatnonzero(bvals == 0)[0]
    data = np.concatenate((data[..., b0:b0 + 1], data), axis=-1)
    bvals = np.concatenate(([0], bvals))
    bvecs = np.vstack(([0, 0, 0], bvecs))
    return data, bvals, bvecs


@pytest.mark.parametrize('options', [{},
                                     {'split_shell': True},
                                     {'is_symmetric': True},
                                     {'dtype': np.float32}])
def test_nlsam_denoise(small_dataset, options):
    data, noisy, sigma, mask, bvals, bvecs = small_dataset

    denoised = nlsam_denoise(noisy.copy(), sigma, bvals, bvecs, (3, 3, 3, 5), mask=mask, n_cores=1, batchsize=BATCHSIZE, **options)

    assert denoised.shape == data.shape
    assert denoised.dtype == np.float32
    assert np.all(np.isfinite(denoised))

    # inside the mask, the denoised data follows the original data voxelwise and volume by volume,
    # which would not be the case if blocks were put back at the wrong place
    assert np.corrcoef(denoised[mask].ravel(), data[mask].ravel())[0, 1] > 0.95
    assert_allclose(denoised[mask].mean(axis=0), data[mask].mean(axis=0), rtol=0.2)


@pytest.mark.parametrize('split_shell', [False, True])
def test_nlsam_denoise_many_b0s(small_dataset, split_shell):
    data, noisy, sigma, mask, bvals, bvecs = small_dataset
    noisy, bvals, bvecs = _with_two_b0s(noisy, bvals, bvecs)

    # averaged b0s, then each b0 used in turn
    for split_b0s in [False, True]:
        denoised = nlsam_denoise(noisy.copy(), sigma, bvals, bvecs, (3, 3, 3, 5), mask=mask, n_cores=1,
                                 split_b0s=split_b0s, split_shell=split_shell, verbose=True, batchsize=BATCHSIZE)
        assert denoised.shape == noisy.shape
        assert np.all(np.isfinite(denoised))


def test_nlsam_denoise_more_b0s_than_blocks():
    # 6 b0s, but only 4 dwis in 2 groups once subsampled
    # 9**3 voxels give enough patches to learn the 2 * 3**3 * 2 atoms of the dictionary
    shape = (9, 9, 9)
    bvals = np.array([0] * 6 + [1000] * 4)
    bvecs = np.vstack((np.zeros((6, 3)), np.eye(3), [[1, 1, 0]]))
    data = rng.uniform(50, 100, shape + (bvals.size,))
    sigma = np.ones(shape)

    with pytest.raises(ValueError, match='more b0s'):
        nlsam_denoise(data, sigma, bvals, bvecs, (3, 3, 3, 2), split_b0s=True, n_cores=1)

    # without subsampling, there are enough blocks for 4 b0s
    data = data[..., 2:]
    denoised = nlsam_denoise(data, sigma, bvals[2:], bvecs[2:], (3, 3, 3, 2), split_b0s=True, subsample=False, n_cores=1,
                             batchsize=BATCHSIZE)
    assert denoised.shape == data.shape
    assert np.all(np.isfinite(denoised))


def test_nlsam_denoise_errors():
    shape = (5, 5, 5, 6)
    data = np.ones(shape)
    sigma = np.ones(shape[:-1])
    bvals = np.array([0, 1000, 1000, 1000, 1000, 1000])
    bvecs = np.vstack(([0, 0, 0], np.eye(3), [[1, 1, 0], [0, 1, 1]]))
    block_size = (3, 3, 3, 3)

    with pytest.raises(ValueError, match='mask shape'):
        nlsam_denoise(data, sigma, bvals, bvecs, block_size, mask=np.ones((5, 5, 4), dtype=bool))

    with pytest.raises(ValueError, match='sigma shape'):
        nlsam_denoise(data, sigma[..., :4], bvals, bvecs, block_size)

    with pytest.raises(ValueError, match='Block shape'):
        nlsam_denoise(data, sigma, bvals, bvecs, (3, 3, 3))

    with pytest.raises(ValueError, match='dtype'):
        nlsam_denoise(data, sigma, bvals, bvecs, block_size, dtype=np.int32)

    for gamma in [0, -1]:
        with pytest.raises(ValueError, match='gamma'):
            nlsam_denoise(data, sigma, bvals, bvecs, block_size, gamma=gamma)


def test_processer():
    shape = (6, 6, 6, 4)
    block_size = np.array((3, 3, 3, 4))
    overlap = block_size - 1
    data = rng.uniform(50, 100, shape)
    variance = np.ones(shape[:-1])
    current_slice = np.index_exp[:, :, 0:3]

    D = rng.uniform(0, 1, (np.prod(block_size), 10))
    D /= np.linalg.norm(D, axis=0, keepdims=True)
    param_alpha = {'D': np.asfortranarray(D), 'pos': True, 'mode': 1, 'numThreads': 1}

    with pytest.raises(ValueError, match='gamma'):
        processer(data, np.ones(shape[:-1], dtype=bool), variance, block_size, overlap, param_alpha, current_slice, gamma=None)

    # empty mask gives back zeros
    out = processer(data, np.zeros(shape[:-1], dtype=bool), variance, block_size, overlap, param_alpha, current_slice)
    assert out.shape == data[current_slice].shape
    assert_equal(out, 0)

    out = processer(data, np.ones(shape[:-1], dtype=bool), variance, block_size, overlap, param_alpha, current_slice)
    assert out.shape == data[current_slice].shape
    assert np.all(np.isfinite(out))
    assert np.any(out != 0)


def test_nlsam_denoise_too_few_patches(small_dataset):
    data, noisy, sigma, mask, bvals, bvecs = small_dataset

    # 8 slices of this mask do not have enough patches for a dictionary of 2 * 3 * 3 * 3 * 6 atoms
    with pytest.raises(ValueError, match='dictionary of 324 atoms'):
        nlsam_denoise(noisy[:, :, :8].copy(), sigma[:, :, :8], bvals, bvecs, (3, 3, 3, 5), mask=mask[:, :, :8], n_cores=1)

    # same thing with an empty mask
    with pytest.raises(ValueError, match='Only 0 non zero patches'):
        nlsam_denoise(noisy.copy(), sigma, bvals, bvecs, (3, 3, 3, 5), mask=np.zeros_like(mask), n_cores=1)


def test_nlsam_denoise_zero_patches(small_dataset):
    # patches of zeros inside the mask (e.g. zero filled voxels) are not used for training and stay zero
    data, noisy, sigma, mask, bvals, bvecs = small_dataset
    noisy = noisy.copy()
    noisy[:4, :4, :4] = 0
    mask = np.ones_like(mask)

    denoised = nlsam_denoise(noisy, sigma, bvals, bvecs, (3, 3, 3, 5), mask=mask, n_cores=1, batchsize=BATCHSIZE)

    assert np.all(np.isfinite(denoised))
    assert_equal(denoised[:2, :2, :2], 0)


def test_local_denoise_mask_edges():
    # Blocks mostly outside the mask are not reconstructed, they must not darken the voxels of the mask they overlap with
    data = nib.load(datasets / 'dwi_crop.nii.gz').get_fdata(dtype=np.float32)[:, :, 14:34, :6]
    mask = nib.load(datasets / 'mask_crop.nii.gz').get_fdata().astype(bool)[:, :, 14:34]
    sigma = 0.1 * np.median(data[mask][:, 1:])
    noisy = (data + rng.normal(0, sigma, data.shape)).astype(np.float32)

    block_size = np.array((3, 3, 3, 6))
    overlap = block_size - 1
    denoised = local_denoise(noisy, block_size, overlap, np.full(mask.shape, sigma**2, dtype=np.float32), mask=mask, n_cores=1, gamma=3., batchsize=BATCHSIZE)

    # fraction of the blocks covering each voxel which are not reconstructed
    blocks_mask = im2col_nd(mask, block_size[:-1], overlap[:-1])
    dropped = (blocks_mask.sum(axis=0) <= blocks_mask.shape[0] / 2).astype(np.float64)
    dropped = col2im_nd(np.broadcast_to(dropped, blocks_mask.shape).copy(), block_size[:-1], mask.shape, overlap[:-1])

    interior = mask & (dropped == 0)
    edges = mask & (dropped > 0)
    assert edges.sum() > 20

    ratio_interior = denoised[interior][:, 1:].mean() / data[interior][:, 1:].mean()
    ratio_edges = denoised[edges][:, 1:].mean() / data[edges][:, 1:].mean()
    # the edges were about 50% darker when the dropped blocks counted as zeros
    assert ratio_edges > 0.75
    assert abs(ratio_edges - ratio_interior) < 0.15

    assert np.all(np.isfinite(denoised))
    assert_equal(denoised[~mask], 0)


@pytest.mark.parametrize('dtype', [np.uint8, np.int64, np.float32])
def test_local_denoise_mask_dtype(dtype):
    # a 0/1 mask of any type gives the same result as a boolean mask (the command line script converts it to bool)
    data = nib.load(datasets / 'dwi_crop.nii.gz').get_fdata(dtype=np.float32)[:, :, 14:34, :6]
    mask = nib.load(datasets / 'mask_crop.nii.gz').get_fdata().astype(bool)[:, :, 14:34]
    block_size = np.array((3, 3, 3, 6))
    variance = np.ones(mask.shape, dtype=np.float32)

    # same random draws for both runs, the denoiser itself uses the module rng
    import nlsam.denoiser
    state = nlsam.denoiser.rng.bit_generator.state
    expected = local_denoise(data, block_size, block_size - 1, variance, mask=mask, n_cores=1, gamma=3., batchsize=BATCHSIZE)
    nlsam.denoiser.rng.bit_generator.state = state
    denoised = local_denoise(data, block_size, block_size - 1, variance, mask=mask.astype(dtype), n_cores=1, gamma=3., batchsize=BATCHSIZE)

    assert_allclose(denoised, expected, rtol=1e-5, atol=1e-3)
    assert_equal(denoised[~mask], 0)


def test_nlsam_denoise_batchsize(small_dataset, caplog):
    # 420 patches lie inside the mask, enough for the 324 atoms but fewer than the default mini batch size,
    # which is reduced to the number of patches with a warning
    data, noisy, sigma, mask, bvals, bvecs = small_dataset

    with caplog.at_level(logging.WARNING, logger='nlsam'):
        denoised = nlsam_denoise(noisy.copy(), sigma, bvals, bvecs, (3, 3, 3, 5), mask=mask, n_cores=1)

    assert any(record.levelno == logging.WARNING and 'mini batch size is reduced to 420' in record.getMessage()
               for record in caplog.records)

    assert denoised.shape == noisy.shape
    assert np.all(np.isfinite(denoised))
    assert np.corrcoef(denoised[mask].ravel(), data[mask].ravel())[0, 1] > 0.95


def test_nlsam_denoise_more_atoms_than_patches(small_dataset):
    # blocks of 3 * 3 * 3 * 9 (8 dwis and the b0) need 2 * 243 = 486 atoms, more than the 420 patches inside the mask,
    # even if the mini batch size fits
    data, noisy, sigma, mask, bvals, bvecs = small_dataset

    with pytest.raises(ValueError, match='dictionary of 486 atoms'):
        nlsam_denoise(noisy.copy(), sigma, bvals, bvecs, (3, 3, 3, 8), mask=mask, n_cores=1, batchsize=BATCHSIZE)
