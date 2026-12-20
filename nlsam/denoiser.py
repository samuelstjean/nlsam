import logging

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from time import time
from itertools import cycle

from nlsam.utils import im2col_nd, col2im_nd
from nlsam.angular_tools import angular_neighbors, split_per_shell, greedy_set_finder

import spams

from autodmri.blocks import extract_patches
from joblib import Parallel, delayed
from tqdm.autonotebook import tqdm

logger = logging.getLogger('nlsam')

type IntSequence = Sequence[int] | npt.NDArray[np.integer]
"""Block size or overlap, as a sequence of int or an integer array."""
rng = np.random.default_rng()

def nlsam_denoise(data: npt.NDArray,
                  sigma: npt.NDArray,
                  bvals: npt.NDArray,
                  bvecs: npt.NDArray,
                  block_size: IntSequence,
                  mask: npt.NDArray | None = None,
                  is_symmetric: bool = False,
                  n_cores: int = -1,
                  split_b0s: bool = False,
                  split_shell: bool = False,
                  subsample: bool = True,
                  n_iter: int = 10,
                  b0_threshold: int = 10,
                  bval_threshold: int = 25,
                  dtype: npt.DTypeLike = np.float64,
                  verbose: bool = False,
                  gamma: float = 3.0,
                  batchsize: int = 500) -> npt.NDArray:
    """Main nlsam denoising function which sets up everything nicely for the local
    block denoising.

    Input
    -----------
    data : ndarray
        Input volume to denoise.

    sigma : ndarray
        Noise standard deviation estimation at each voxel.
        Converted to variance internally.

    bvals : 1D array
        the N bvalues associated to each of the N diffusion volume.

    bvecs : N x 3 2D array
        the N 3D vectors for each acquired diffusion gradients.

    block_size : tuple, length = data.ndim
        Patch size + number of angular neighbors to process at once as similar data.

    Optional parameters
    -------------------
    mask : ndarray, default None
        Restrict computations to voxels inside the mask to reduce runtime. Voxels outside the mask are set to 0 in the output.

    is_symmetric : bool, default False
        If True, assumes that for each coordinate (x, y, z) in bvecs,
        (-x, -y, -z) was also acquired.

    n_cores : int, default -1
        Number of processes to use for the denoising. Default is to use
        all available cores.

    split_b0s : bool, default False
        If True and the dataset contains multiple b0s, a different b0 will be used for
        each run of the denoising. If False, the b0s are averaged and the average b0 is used instead.

    split_shell : bool, default False
        If True and the dataset contains multiple bvalues, each shell is processed independently.
        If False, all the data is used at the same time for computing angular neighbors.

    subsample : bool, default True
        If True, find the smallest subset of indices required to process each
        dwi at least once.

    n_iter : int, default 10
        Maximum number of iterations for the reweighted l1 solver.

    b0_threshold : int, default 10
        A bvalue below b0_threshold will be considered as a b0 image.

    bval_threshold : int, default 25
        Any bvalue within += bval_threshold of each others will be considered on the same shell (e.g. b=990 and b=1000 are on the same shell).

    dtype : np.float32 or np.float64, default np.float64
        Precision to use for inner computations. Note that np.float32 should only be used for
        very, very large datasets (that is, your ram starts swapping) as it can lead to numerical precision errors.
        The dictionary is always learned in np.float64.

    verbose : bool, default False
        print useful messages.

    gamma : float, default 3.0
        Controls the inner factor of smoothing, a lower value reduces the smoothing factor

    batchsize : int, default 500
        Number of patches in each mini batch of the dictionary learning (spams.trainDL).
        If fewer patches lie inside the mask, which only happens with very small masks,
        it is reduced to the number of patches with a warning.

    Output
    -----------
    data_denoised : ndarray
        The denoised dataset

    Raises
    ------
    ValueError
        If the inputs have incompatible shapes or invalid values, or if the mask holds too few
        non zero patches to learn the dictionary (at least 2 * prod(block_size) are needed).
    """

    if verbose:
        logger.setLevel(logging.INFO)

    if mask is None:
        mask = np.ones(data.shape[:-1], dtype=bool)

    if data.shape[:-1] != mask.shape:
        raise ValueError(f'data shape is {data.shape}, but mask shape {mask.shape} is different!')

    if data.shape[:-1] != sigma.shape:
        raise ValueError(f'data shape is {data.shape}, but sigma shape {sigma.shape} is different!')

    if len(block_size) != len(data.shape):
        raise ValueError(f'Block shape {tuple(block_size)} and data shape {data.shape} are not of the same length')

    if not ((dtype == np.float32) or (dtype == np.float64)):
        raise ValueError(f'dtype should be either np.float32 or np.float64, but is {dtype}')

    if gamma <= 0:
        raise ValueError(f'gamma should be strictly positive but has value {gamma}')

    b0_loc = np.flatnonzero(bvals <= b0_threshold)
    dwis = np.flatnonzero(bvals > b0_threshold)
    num_b0s = len(b0_loc)
    variance = sigma**2
    angular_size = block_size[-1]

    # We also convert bvecs associated with b0s to exactly (0,0,0), which
    # is not always the case when we hack around with the scanner.
    bvecs = np.where(bvals[:, None] <= b0_threshold, 0, bvecs)

    logger.info(f"Found {num_b0s} b0s at position {b0_loc}")

    # Average all b0s if we don't split them in the training set
    if num_b0s > 1 and not split_b0s:
        num_b0s = 1
        data[..., b0_loc] = np.mean(data[..., b0_loc], axis=-1, keepdims=True)

    # Split the b0s in a cyclic fashion along the training data
    # If we only had one, cycle just return b0_loc indefinitely, else we go through all indexes.
    rng.shuffle(b0_loc)
    split_b0s_idx = cycle(b0_loc)

    # Double bvecs to find neighbors with assumed symmetry if needed
    if is_symmetric:
        logger.info('Data is assumed to be already symmetric.')
        sym_bvecs = bvecs
    else:
        sym_bvecs = np.vstack((bvecs, -bvecs))

    if split_shell:
        logger.info('Data will be split in neighborhoods for each shells separately.')
        neighbors = split_per_shell(bvals, bvecs, angular_size, dwis, is_symmetric=is_symmetric, bval_threshold=bval_threshold)
        full_indexes = [x for shell in neighbors for x in shell]

        if subsample:
            for n in range(len(neighbors)):
                neighbors[n] = greedy_set_finder(neighbors[n])

        indexes = [x for shell in neighbors for x in shell]
    else:
        neighbors = angular_neighbors(sym_bvecs, angular_size - 1) % data.shape[-1]
        neighbors = neighbors[:data.shape[-1]]  # everything was doubled for symmetry

        full_indexes = [(dwi,) + tuple(neighbors[dwi]) for dwi in range(data.shape[-1]) if dwi in dwis]

        if subsample:
            indexes = greedy_set_finder(full_indexes)
        else:
            indexes = full_indexes

    # Full overlap for dictionary learning
    overlap = np.array(block_size, dtype=np.int16) - 1

    # If we have more b0s than indexes, then we have to add a few more blocks since
    # we won't do a full cycle. If we have more b0s than indexes after that, then it breaks.
    if num_b0s > len(indexes):
        the_rest = [rest for rest in full_indexes if rest not in indexes]
        indexes += the_rest[:(num_b0s - len(indexes))]

    if num_b0s > len(indexes):
        error = (f'Seems like you still have more b0s {num_b0s} than available blocks {len(indexes)},'
                 ' either average them or deactivate subsampling.')
        raise ValueError(error)

    b0_block_size = tuple(block_size[:-1]) + ((angular_size + 1,))
    data_denoised = np.zeros(data.shape, np.float32)
    divider = np.zeros(data.shape[-1])

    # Put all idx + b0 in this array in each iteration
    to_denoise = np.empty(data.shape[:-1] + (angular_size + 1,), dtype=dtype)

    for i, idx in enumerate(indexes, start=1):
        b0_idx = (int(next(split_b0s_idx)),)
        to_denoise[..., 0] = data[..., b0_idx].squeeze()
        to_denoise[..., 1:] = data[..., idx]
        divider[list(b0_idx + idx)] += 1

        logger.info(f'Now denoising volumes {np.hstack((b0_idx, idx))} / block {i} out of {len(indexes)}.')

        data_denoised[..., b0_idx + idx] += local_denoise(to_denoise,
                                                          b0_block_size,
                                                          overlap,
                                                          variance,
                                                          n_iter=n_iter,
                                                          mask=mask,
                                                          dtype=dtype,
                                                          n_cores=n_cores,
                                                          verbose=verbose,
                                                          gamma=gamma,
                                                          batchsize=batchsize)

    data_denoised /= divider
    return data_denoised

def local_denoise(data: npt.NDArray,
                  block_size: IntSequence,
                  overlap: IntSequence,
                  variance: npt.NDArray,
                  n_iter: int = 10,
                  mask: npt.NDArray | None = None,
                  dtype: npt.DTypeLike = np.float64,
                  n_cores: int = -1,
                  verbose: bool = False,
                  gamma: float | None = None,
                  batchsize: int = 500) -> npt.NDArray[np.float32]:
    """Denoise a group of volumes (a b0 and its angular neighbors) with a learned dictionary.

    A dictionary is first learned on the patches inside the mask, then each patch is
    reconstructed with a reweighted l1 sparse coding using that dictionary
    (see `processer`). Slabs along the third axis are processed in parallel.

    Parameters
    ----------
    data : ndarray, 4D
        The volumes to denoise, the last axis holding the b0 followed by the angular neighbors.
    block_size : sequence of int, length 4
        Patch size, the last value being the number of volumes in data.
    overlap : sequence of int, length 4
        Overlap between neighboring patches along each axis.
    variance : ndarray, 3D
        Noise variance at each voxel.
    n_iter : int, default 10
        Maximum number of iterations for the reweighted l1 solver.
    mask : ndarray, 3D, optional
        Only patches mostly inside the mask are used and reconstructed, and voxels outside the mask are set to 0
        in the output. Default is the whole volume.
    dtype : np.float32 or np.float64, default np.float64
        Precision to use for inner computations, except the dictionary which is always learned in np.float64.
    n_cores : int, default -1
        Number of processes to use, -1 uses all of them.
    verbose : bool, default False
        If True, log progress information and display a progress bar.
    gamma : float
        Controls the inner factor of smoothing, required by `processer`.
    batchsize : int, default 500
        Number of patches in each mini batch of the dictionary learning (spams.trainDL),
        reduced to the number of patches inside the mask with a warning if there are fewer.

    Returns
    -------
    data_subset : ndarray, float32, same shape as data
        The denoised volumes.

    Raises
    ------
    ValueError
        If there are not enough non zero patches inside the mask to learn the dictionary,
        which needs at least 2 * prod(block_size) of them, or if the learned dictionary is not usable.
    """
    if verbose:
        logger.setLevel(logging.INFO)

    if mask is None:
        mask = np.ones(data.shape[:-1], dtype=bool)

    m = np.prod(block_size)
    X = extract_patches(data, block_size, [1, 1, 1, block_size[-1]]).reshape(-1, m).T

    # Solving for D
    param_alpha: dict[str, Any] = {}
    param_alpha['pos'] = True
    param_alpha['mode'] = 1
    param_alpha['numThreads'] = 1

    param_D: dict[str, Any] = {}
    param_D['verbose'] = False
    param_D['posAlpha'] = True
    param_D['posD'] = True
    param_D['mode'] = 2
    param_D['lambda1'] = 1.2 / np.sqrt(m)
    param_D['K'] = int(2 * m)
    param_D['iter'] = 150
    param_D['batchsize'] = batchsize
    param_D['numThreads'] = n_cores

    mask_col = extract_patches(mask, block_size[:-1], (1, 1, 1), flatten=False)
    axis = tuple(range(mask_col.ndim//2, mask_col.ndim))
    train_idx = np.sum(mask_col, axis=axis).ravel() > (np.prod(block_size[:-1]) / 2)

    # The dictionary is always learned in float64, whatever dtype is: in float32, spams.trainDL left most atoms empty on macOS (arm64).
    # Only the training patches are converted, the reconstruction below uses dtype.
    # Patches which are all zeros carry no information and can not be normalized, so they are not used for training
    train_data = X[:, train_idx].astype(np.float64, copy=False)
    norms = np.linalg.norm(train_data, axis=0, keepdims=True)
    nonzero = norms[0] > 0
    train_data = np.asfortranarray(train_data[:, nonzero] / norms[:, nonzero])

    # With fewer patches than atoms, some atoms are never used and the dictionary can not be normalized
    n_atoms = param_D['K']
    error = (f'Only {train_data.shape[1]} non zero patches lie inside the mask to learn a dictionary of {n_atoms} atoms, '
             f'but at least {n_atoms} are needed. Use a larger mask or a smaller block size.')

    if train_data.shape[1] < n_atoms:
        raise ValueError(error)

    # spams.trainDL needs at least a full mini batch of patches, fewer made it crash in the Windows CI
    if train_data.shape[1] < batchsize:
        logger.warning(f'Only {train_data.shape[1]} non zero patches lie inside the mask, fewer than the mini batches of '
                       f'{batchsize} patches of the dictionary learning, the mini batch size is reduced to {train_data.shape[1]}.')
        param_D['batchsize'] = train_data.shape[1]

    D = spams.trainDL(train_data, **param_D)
    D_norms = np.linalg.norm(D, axis=0, keepdims=True)

    if not (np.all(np.isfinite(D)) and np.all(D_norms > 0)):
        error = (f'The learned dictionary is not usable, it has {np.sum(~np.isfinite(D))} non finite values '
                 f'and {np.sum(D_norms == 0)} empty atoms out of {n_atoms}.')
        raise ValueError(error)

    # spams needs the dictionary in the same precision as the patches it reconstructs
    param_alpha['D'] = np.asfortranarray(D / D_norms, dtype=dtype)

    del train_idx, train_data, X, mask_col

    slicer = [np.index_exp[:, :, k:k + block_size[2]] for k in range((data.shape[2] - block_size[2] + 1))]

    if verbose:
        progress_slicer = tqdm(slicer) # This is because tqdm consumes the (generator) slicer, but we also need it later :/
    else:
        progress_slicer = slicer

    time_multi = time()

    data_denoised = Parallel(n_jobs=n_cores)(delayed(processer)(data,
                                                                mask,
                                                                variance,
                                                                block_size,
                                                                overlap,
                                                                param_alpha,
                                                                current_slice,
                                                                dtype,
                                                                n_iter,
                                                                gamma)
                                                                for current_slice in progress_slicer)

    logger.info(f'Multiprocessing done in {int(time() - time_multi)}s')

    # Put together the multiprocessed results
    data_subset = np.zeros_like(data, dtype=np.float32)
    divider = np.zeros_like(data, dtype=np.int16)

    for current_slice, content in zip(slicer, data_denoised):
        data_subset[current_slice] += content
        divider[current_slice] += 1

    data_subset /= divider

    # Voxels outside the mask are not denoised, even if a block of the mask overlaps them
    data_subset[np.logical_not(mask)] = 0
    return data_subset


def processer(data: npt.NDArray,
              mask: npt.NDArray,
              variance: npt.NDArray,
              block_size: IntSequence,
              overlap: IntSequence,
              param_alpha: dict[str, Any],
              current_slice: tuple[slice, ...],
              dtype: npt.DTypeLike = np.float64,
              n_iter: int = 10,
              gamma: float | None = 3.0,
              tau: float = 1,
              tolerance: float = 1e-5) -> npt.NDArray:
    """Reconstruct the patches of one slab of data with a reweighted l1 sparse coding.

    This is the function run in parallel by `local_denoise`. Each patch is coded on the
    dictionary `param_alpha['D']` by iteratively solving a weighted lasso, where the
    regularization depends on the local noise variance, then the patches are put back together.

    Parameters
    ----------
    data : ndarray, 4D
        The full volumes to denoise, only `data[current_slice]` is processed.
    mask : ndarray, 3D
        Only patches with more than half of their voxels inside the mask are reconstructed.
    variance : ndarray, 3D
        Noise variance at each voxel.
    block_size : sequence of int, length 4
        Patch size, the last value being the number of volumes in data.
    overlap : sequence of int, length 4
        Overlap between neighboring patches along each axis.
    param_alpha : dict
        Parameters passed to `spams.lassoWeighted`, which must contain the dictionary as 'D'.
        The keys 'L' and 'lambda1' are set by this function.
    current_slice : tuple of slices
        The slab of the volumes to process.
    dtype : np.float32 or np.float64, default np.float64
        Precision to use for inner computations.
    n_iter : int, default 10
        Maximum number of iterations for the reweighted l1 solver.
    gamma : float, default 3.0
        Controls the inner factor of smoothing, a lower value reduces the smoothing factor.
    tau : float, default 1
        Power applied to the coefficients when computing the weights of the next iteration.
    tolerance : float, default 1e-5
        A patch has converged when its coefficients change by less than tolerance.

    Returns
    -------
    out : ndarray, same shape as data[current_slice]
        The denoised slab, or zeros if no patch lies inside the mask.

    Raises
    ------
    ValueError
        If gamma is None.
    """

    # Fetch the current slice for parallel processing since now the arrays are dumped and read from disk
    # instead of passed around as smaller slices by the function to 'increase performance'

    data = data[current_slice]
    mask = mask[current_slice]
    variance = variance[current_slice]

    if gamma is None:
        error = 'gamma should be set to a value but is None (default: 3.0)'
        raise ValueError(error)

    orig_shape = data.shape
    mask_array = im2col_nd(mask, block_size[:-1], overlap[:-1])
    train_idx = np.sum(mask_array, axis=0) > (mask_array.shape[0] / 2)

    # If mask is empty, return a bunch of zeros as blocks
    if not np.any(train_idx):
        return np.zeros_like(data)

    X = im2col_nd(data, block_size, overlap)
    var_mat = np.median(im2col_nd(variance, block_size[:-1], overlap[:-1])[:, train_idx], axis=0)
    X_full_shape = X.shape
    X = X[:, train_idx].astype(dtype)
    D = param_alpha['D']

    m, n = X.shape
    p = D.shape[1]
    param_alpha['L'] = m // 2

    alpha = np.zeros((p, n), dtype=dtype)
    alpha_old = np.ones_like(alpha)
    W = np.ones_like(alpha, order='F', dtype=dtype)

    not_converged = np.ones(n, dtype=bool)
    nonzero_ind = np.zeros(alpha.shape, dtype=bool)

    xi = rng.standard_normal((m, n)) * var_mat
    var_mat *= (m + gamma * np.sqrt(2 * m))
    eps = np.max(np.abs(D.T @ xi), axis=0)

    # Rescale to ensure lambda1=1 as a constant, this allows passing everything to spams.lassoWeighted
    # but the output coefficients are scaled by an extra np.sqrt(var_mat) factor since we do not rescale D to keep it constant also
    scale = np.sqrt(var_mat)
    X = np.asfortranarray(X / scale, dtype=dtype)
    param_alpha['lambda1'] = 1

    for _ in range(n_iter):
        Xi = X[:, not_converged]
        Wi = W[:, not_converged]
        alpha[:, not_converged] = spams.lassoWeighted(X=Xi, W=Wi, **param_alpha).toarray() * scale[not_converged]

        nonzero_ind[:] = alpha != 0
        not_converged[:] = np.max(np.abs(alpha_old - alpha), axis=0) > tolerance

        if not np.any(not_converged):
            break

        alpha_old[:] = alpha
        W[:] = 1 / (np.abs(alpha_old**tau) + eps)

    # Blocks mostly outside the mask are not reconstructed, so they get no weight in the average.
    # Otherwise they would count as zeros and darken the voxels inside the mask they overlap with.
    weights = np.zeros(X_full_shape[1], dtype=dtype)
    weights[train_idx] = 1 / (np.sum(alpha != 0, axis=0) + 1)
    X = np.zeros(X_full_shape, dtype=dtype, order='F')
    X[:, train_idx] = D @ alpha

    out = col2im_nd(X, block_size, orig_shape, overlap, weights)
    del X, W, alpha, alpha_old

    # Voxels covered only by blocks which were not reconstructed have no estimate (0/0 in the average), they are set to 0.
    # The reconstructed blocks are always finite, so this is the only source of nans.
    out[np.isnan(out)] = 0
    return out
