import logging
import numpy as np
import numpy.typing as npt

from nlsam.stabilizer import root_finder_loop, multiprocess_stabilization

from joblib import Parallel, delayed
from tqdm.autonotebook import tqdm

logger = logging.getLogger('nlsam')


def stabilization(data: npt.ArrayLike,
                  m_hat: npt.ArrayLike,
                  sigma: npt.ArrayLike,
                  N: npt.ArrayLike,
                  mask: npt.ArrayLike | None = None,
                  clip_eta: bool = True,
                  return_eta: bool = False,
                  n_cores: int = -1,
                  verbose: bool = False) -> npt.NDArray[np.float32] | tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Transform noncentral chi (or Rician) distributed data into Gaussian distributed data.

    This is the bias correction framework of Koay et al. (2009), where each value is mapped
    to a Gaussian distributed value with the same underlying signal intensity eta.
    Each volume (last axis) is processed in parallel.

    Parameters
    ----------
    data : ndarray, 4D
        Noisy magnitude data to stabilize.
    m_hat : ndarray, same shape as data
        Initial estimation of the underlying signal used by the fixed point finder,
        usually the data itself.
    sigma : ndarray, 3D or 4D
        Noise standard deviation. A 3D map is used for every volume.
    N : ndarray or float
        Number of coils of the acquisition (N=1 for Rician noise),
        either as a scalar or a map broadcastable to data.
    mask : ndarray, 3D, optional
        Only voxels inside the mask are processed, the rest is set to 0. Default is the whole volume.
    clip_eta : bool, default True
        If True, eta is clipped to non negative values, since negative values are physically impossible.
    return_eta : bool, default False
        If True, also return the estimated signal intensity eta.
    n_cores : int, default -1
        Number of threads to use for parallel processing, -1 uses all of them.
    verbose : bool, default False
        If True, displays a progress bar.

    Returns
    -------
    data_stabilized : ndarray, float32, same shape as data
        The data with a Gaussian noise distribution.
    eta : ndarray, float32, same shape as data
        Estimated underlying signal intensity, only returned if return_eta is True.

    Raises
    ------
    ValueError
        If the shapes of sigma, mask or m_hat are not compatible with data.
    """
    data = np.asarray(data)
    m_hat = np.asarray(m_hat)
    sigma = np.atleast_3d(sigma).astype(np.float32)
    N = np.atleast_3d(N).astype(np.float32)

    if mask is None:
        mask = np.ones(data.shape[:-1], dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)

    if N.ndim < data.ndim:
        N = np.broadcast_to(N[..., None], data.shape)

    if sigma.ndim == (data.ndim - 1):
        sigma = np.broadcast_to(sigma[..., None], data.shape)

    # Check all dims are ok
    if (data.shape != sigma.shape):
        raise ValueError(f'data shape {data.shape} is not compatible with sigma shape {sigma.shape}')

    if (data.shape[:-1] != mask.shape):
        raise ValueError(f'data shape {data.shape} is not compatible with mask shape {mask.shape}')

    if (data.shape != m_hat.shape):
        raise ValueError(f'data shape {data.shape} is not compatible with m_hat shape {m_hat.shape}')

    slicer = [np.index_exp[..., k] for k in range(data.shape[-1])]

    if verbose:
        slicer = tqdm(slicer)

    with Parallel(n_jobs=n_cores, prefer='threads') as parallel:
        output = parallel(delayed(multiprocess_stabilization)(data[current_slice],
                                                              m_hat[current_slice],
                                                              mask,
                                                              sigma[current_slice],
                                                              N[current_slice],
                                                              clip_eta) for current_slice in slicer)

    data_stabilized = np.zeros_like(data, dtype=np.float32)
    eta = np.zeros_like(data, dtype=np.float32)

    for idx, content in enumerate(output):
        data_stabilized[..., idx] = content[0]
        eta[..., idx] = content[1]

    if return_eta:
        return data_stabilized, eta
    return data_stabilized


def root_finder_sigma(data: npt.ArrayLike,
                      sigma: npt.ArrayLike,
                      N: npt.ArrayLike,
                      mask: npt.ArrayLike | None = None,
                      verbose: bool = False,
                      n_cores: int = -1) -> npt.NDArray[np.float32]:
    """Compute the local corrected standard deviation for the adaptive nonlocal
    means according to the correction factor xi.

    Parameters
    ----------
    data : ndarray
        Signal intensity
    sigma : ndarray
        Noise magnitude standard deviation
    N : ndarray or double
        Number of coils of the acquisition (N=1 for Rician noise)
    mask : ndarray, optional
        Compute only the corrected sigma value inside the mask.
    verbose : bool, optional
        displays a progress bar if True
    n_cores : int, optional
        number of cores to use for parallel processing

    Returns
    -------
    output : ndarray
        Corrected sigma value, where sigma_gaussian = sigma / sqrt(xi)
    """
    data = np.asarray(data)
    sigma = np.asarray(sigma)
    N = np.asarray(N)

    if mask is None:
        mask = np.ones(data.shape[:-1], dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)

    # Force 3D/4D broadcasting if needed
    if sigma.ndim == (data.ndim - 1):
        sigma = np.broadcast_to(sigma[..., None], data.shape)

    if N.ndim < data.ndim:
        N = np.broadcast_to(N[..., None], data.shape)

    corrected_sigma = np.zeros_like(data, dtype=np.float32)

    # The mask is only 3D, so this will make a 1D array to loop through
    data = data[mask]
    sigma = sigma[mask]
    N = N[mask]

    slicer = [np.index_exp[..., k] for k in range(data.shape[-1])]

    if verbose:
        slicer = tqdm(slicer)

    with Parallel(n_jobs=n_cores, prefer='threads') as parallel:
        output = parallel(delayed(root_finder_loop)(data[current_slice],
                                                    sigma[current_slice],
                                                    N[current_slice]) for current_slice in slicer)

    for idx, content in enumerate(output):
        corrected_sigma[mask, idx] = content

    return corrected_sigma
