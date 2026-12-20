# cython: wraparound=False, cdivision=True, boundscheck=False, initializedcheck=False, language_level=3, infer_types=True, autotestdict=False
"""Conversion between 3D or 4D volumes and 2D arrays of flattened (possibly overlapping) blocks.

`im2col_nd` cuts a volume into blocks, one per column, and `col2im_nd` puts the
blocks back together, averaging overlapping voxels.
Only 3D and 4D arrays are supported. For 4D arrays, the blocks always span the full last axis.
"""

import numpy as np


cdef inline Py_ssize_t _n_steps(Py_ssize_t end, Py_ssize_t step) noexcept nogil:
    """Number of values in range(0, end, step), for a strictly positive step."""
    if end <= 0:
        return 0
    return (end + step - 1) // step


cdef void _im2col3D(const double[:,:,::1] A, double[::1,:] R, const int[:] size) noexcept nogil:
    """Blocks of A with a step of 1 voxel (full overlap) as columns of R."""
    cdef:
        Py_ssize_t k = 0, l = 0
        Py_ssize_t a, b, c, m, n, o
        Py_ssize_t x = A.shape[0], y = A.shape[1], z = A.shape[2]
        Py_ssize_t s0 = size[0], s1 = size[1], s2 = size[2]

    for a in range(x - s0 + 1):
        for b in range(y - s1 + 1):
            for c in range(z - s2 + 1):

                l = 0

                for m in range(s0):
                    for n in range(s1):
                        for o in range(s2):
                            R[l, k] = A[a+m, b+n, c+o]
                            l += 1
                k += 1


cdef void _im2col3D_overlap(const double[:,:,::1] A, double[::1,:] R, const int[:] size, const int[:] overlap) noexcept nogil:
    """Blocks of A with a step of (size - overlap) voxels as columns of R."""
    cdef:
        Py_ssize_t k = 0, l = 0
        Py_ssize_t a, b, c, ia, ib, ic, m, n, o
        Py_ssize_t x = A.shape[0], y = A.shape[1], z = A.shape[2]
        Py_ssize_t s0 = size[0], s1 = size[1], s2 = size[2]
        Py_ssize_t over0 = overlap[0], over1 = overlap[1], over2 = overlap[2]

    # Same block positions as range(0, x - over0, s0 - over0) and so on,
    # but as counted loops so that Cython generates plain C loops without the GIL
    for ia in range(_n_steps(x - over0, s0 - over0)):
        a = ia * (s0 - over0)
        for ib in range(_n_steps(y - over1, s1 - over1)):
            b = ib * (s1 - over1)
            for ic in range(_n_steps(z - over2, s2 - over2)):
                c = ic * (s2 - over2)

                l = 0

                for m in range(s0):
                    for n in range(s1):
                        for o in range(s2):
                            R[l, k] = A[a+m, b+n, c+o]
                            l += 1

                k += 1


cdef void _im2col4D(const double[:,:,:,::1] A, double[::1,:] R, const int[:] size) noexcept nogil:
    """Blocks of A spanning the full last axis, with a spatial step of 1 voxel, as columns of R."""
    cdef:
        Py_ssize_t k = 0, l = 0
        Py_ssize_t a, b, c, m, n, o, p
        Py_ssize_t x = A.shape[0], y = A.shape[1], z = A.shape[2], t = A.shape[3]
        Py_ssize_t s0 = size[0], s1 = size[1], s2 = size[2]

    for a in range(x - s0 + 1):
        for b in range(y - s1 + 1):
            for c in range(z - s2 + 1):

                l = 0

                for m in range(s0):
                    for n in range(s1):
                        for o in range(s2):
                            for p in range(t):

                                R[l, k] = A[a+m, b+n, c+o, p]
                                l += 1

                k += 1


cdef void _im2col4D_overlap(const double[:,:,:,::1] A, double[::1,:] R, const int[:] size, const int[:] overlap) noexcept nogil:
    """Blocks of A spanning the full last axis, with a spatial step of (size - overlap) voxels, as columns of R."""
    cdef:
        Py_ssize_t k = 0, l = 0
        Py_ssize_t a, b, c, ia, ib, ic, m, n, o, p
        Py_ssize_t x = A.shape[0], y = A.shape[1], z = A.shape[2], t = A.shape[3]
        Py_ssize_t s0 = size[0], s1 = size[1], s2 = size[2]
        Py_ssize_t over0 = overlap[0], over1 = overlap[1], over2 = overlap[2]

    # Same block positions as range(0, x - over0, s0 - over0) and so on,
    # but as counted loops so that Cython generates plain C loops without the GIL
    for ia in range(_n_steps(x - over0, s0 - over0)):
        a = ia * (s0 - over0)
        for ib in range(_n_steps(y - over1, s1 - over1)):
            b = ib * (s1 - over1)
            for ic in range(_n_steps(z - over2, s2 - over2)):
                c = ic * (s2 - over2)

                l = 0

                for m in range(s0):
                    for n in range(s1):
                        for o in range(s2):
                            for p in range(t):

                                R[l, k] = A[a+m, b+n, c+o, p]
                                l += 1

                k += 1


def _is_full_overlap(block_shape, overlap):
    """True if the blocks move by a single voxel along each spatial axis."""
    return bool((block_shape[:3] - overlap[:3] == 1).all())


def _check_shapes(shape, block_shape, overlap):
    """Validate the block shape and overlap for a volume of the given shape.

    Returns the block shape and overlap as int32 arrays.
    """
    ndim = len(shape)

    if ndim not in (3, 4):
        raise ValueError(f"Only 3D or 4D arrays are supported, but the array has shape {tuple(shape)}")

    block_shape = np.array(block_shape, dtype=np.int32)
    overlap = np.array(overlap, dtype=np.int32)

    if block_shape.shape != (ndim,) or overlap.shape != (ndim,):
        raise ValueError(f"block_shape {tuple(block_shape)} and overlap {tuple(overlap)} must have one value "
                         f"for each of the {ndim} dimensions of the array with shape {tuple(shape)}")

    if (block_shape < 1).any():
        raise ValueError(f"block_shape {tuple(block_shape)} must be strictly positive")

    if (overlap < 0).any() or (overlap >= block_shape).any():
        raise ValueError(f"Invalid overlap value {tuple(overlap)}, it must lie between 0 and block_shape - 1 {tuple(block_shape - 1)}")

    if ndim == 4 and block_shape[3] != shape[3]:
        raise ValueError(f"For 4D arrays, the block must span the full last axis of size {shape[3]}, "
                         f"but block_shape is {tuple(block_shape)}")

    return block_shape, overlap


def _number_of_blocks(padded_shape, block_shape, overlap):
    """Number of blocks along each of the 3 spatial axes of an (already padded) volume."""
    shape = np.asarray(padded_shape[:3])
    step = block_shape[:3] - overlap[:3]
    return np.maximum((shape - block_shape[:3]) // step + 1, 0)


def im2col_nd(A, block_shape, overlap):
    """Cut a 3D or 4D array into blocks, each block flattened as a column of a 2D array.

    The array is first padded with zeros at the end (see `padding`) so that
    the blocks fit an integer number of times along each spatial axis.

    Parameters
    ----------
    A : 3D or 4D array
        The volume to cut into blocks, converted to float64.
    block_shape : sequence of int, one per dimension of A
        Shape of each block. For a 4D array, the block must span the full last axis.
    overlap : sequence of int, one per dimension of A
        Number of voxels shared by neighboring blocks along each axis, between 0 and block_shape - 1.
        For a 4D array, the overlap along the last axis is not used since the blocks span all of it.

    Returns
    -------
    R : 2D array of float64, Fortran ordered, shape (prod(block_shape), number of blocks)
        The flattened blocks, one per column.

    Raises
    ------
    ValueError
        If A is not 3D or 4D, or if block_shape or overlap are invalid.
    """
    A = np.asarray(A)
    block_shape, overlap = _check_shapes(A.shape, block_shape, overlap)

    A = np.ascontiguousarray(padding(A, block_shape, overlap), dtype=np.float64)

    dim0 = np.prod(block_shape)
    dim1 = np.prod(_number_of_blocks(A.shape, block_shape, overlap))
    R = np.zeros((dim0, dim1), dtype=np.float64, order='F')

    # if A is zeros, R will also be zeros
    if not np.any(A):
        return R

    cdef:
        double[::1, :] R_view = R
        int[:] block_view = block_shape
        int[:] overlap_view = overlap
        double[:, :, ::1] A3
        double[:, :, :, ::1] A4

    full_overlap = _is_full_overlap(block_shape, overlap)

    if A.ndim == 3:
        A3 = A
        if full_overlap:
            with nogil:
                _im2col3D(A3, R_view, block_view)
        else:
            with nogil:
                _im2col3D_overlap(A3, R_view, block_view, overlap_view)
    else:
        A4 = A
        if full_overlap:
            with nogil:
                _im2col4D(A4, R_view, block_view)
        else:
            with nogil:
                _im2col4D_overlap(A4, R_view, block_view, overlap_view)

    return R


cdef void _col2im3D_overlap(double[:,:,::1] A, double[:,:,::1] div, const double[::1,:] R, const double[:] weights,
                            const int[:] block_shape, const int[:] overlap) noexcept nogil:
    """Weighted sum of the columns of R into A, for blocks with a step of (block_shape - overlap) voxels."""
    cdef:
        Py_ssize_t k = 0, l = 0
        Py_ssize_t a, b, c, ia, ib, ic, m, n, o
        Py_ssize_t x = A.shape[0], y = A.shape[1], z = A.shape[2]
        Py_ssize_t s0 = block_shape[0], s1 = block_shape[1], s2 = block_shape[2]
        Py_ssize_t over0 = overlap[0], over1 = overlap[1], over2 = overlap[2]

    # Same block positions as range(0, x - over0, s0 - over0) and so on,
    # but as counted loops so that Cython generates plain C loops without the GIL
    for ia in range(_n_steps(x - over0, s0 - over0)):
        a = ia * (s0 - over0)
        for ib in range(_n_steps(y - over1, s1 - over1)):
            b = ib * (s1 - over1)
            for ic in range(_n_steps(z - over2, s2 - over2)):
                c = ic * (s2 - over2)

                l = 0

                for m in range(s0):
                    for n in range(s1):
                        for o in range(s2):

                            A[a+m, b+n, c+o] += R[l, k] * weights[k]
                            div[a+m, b+n, c+o] += weights[k]
                            l += 1
                k += 1


cdef void _col2im3D(double[:,:,::1] A, double[:,:,::1] div, const double[::1,:] R, const double[:] weights,
                    const int[:] block_shape) noexcept nogil:
    """Weighted sum of the columns of R into A, for blocks with a step of 1 voxel."""
    cdef:
        Py_ssize_t k = 0, l = 0
        Py_ssize_t a, b, c, m, n, o
        Py_ssize_t x = A.shape[0], y = A.shape[1], z = A.shape[2]
        Py_ssize_t s0 = block_shape[0], s1 = block_shape[1], s2 = block_shape[2]

    for a in range(x - s0 + 1):
        for b in range(y - s1 + 1):
            for c in range(z - s2 + 1):

                l = 0

                for m in range(s0):
                    for n in range(s1):
                        for o in range(s2):

                            A[a+m, b+n, c+o] += R[l, k] * weights[k]
                            div[a+m, b+n, c+o] += weights[k]
                            l += 1
                k += 1


cdef void _col2im4D(double[:,:,:,::1] A, double[:,:,::1] div, const double[::1,:] R, const double[:] weights,
                    const int[:] block_shape) noexcept nogil:
    """Weighted sum of the columns of R into A, for blocks spanning the full last axis with a spatial step of 1 voxel."""
    cdef:
        Py_ssize_t k = 0, l = 0
        Py_ssize_t a, b, c, m, n, o, p
        Py_ssize_t x = A.shape[0], y = A.shape[1], z = A.shape[2], t = A.shape[3]
        Py_ssize_t s0 = block_shape[0], s1 = block_shape[1], s2 = block_shape[2]

    for a in range(x - s0 + 1):
        for b in range(y - s1 + 1):
            for c in range(z - s2 + 1):

                l = 0

                for m in range(s0):
                    for n in range(s1):
                        for o in range(s2):
                            for p in range(t):
                                A[a+m, b+n, c+o, p] += R[l, k] * weights[k]
                                l += 1

                            div[a+m, b+n, c+o] += weights[k]
                k += 1


cdef void _col2im4D_overlap(double[:,:,:,::1] A, double[:,:,::1] div, const double[::1,:] R, const double[:] weights,
                            const int[:] block_shape, const int[:] overlap) noexcept nogil:
    """Weighted sum of the columns of R into A, for blocks spanning the full last axis
    with a spatial step of (block_shape - overlap) voxels."""
    cdef:
        Py_ssize_t k = 0, l = 0
        Py_ssize_t a, b, c, ia, ib, ic, m, n, o, p
        Py_ssize_t x = A.shape[0], y = A.shape[1], z = A.shape[2], t = A.shape[3]
        Py_ssize_t s0 = block_shape[0], s1 = block_shape[1], s2 = block_shape[2]
        Py_ssize_t over0 = overlap[0], over1 = overlap[1], over2 = overlap[2]

    # Same block positions as range(0, x - over0, s0 - over0) and so on,
    # but as counted loops so that Cython generates plain C loops without the GIL
    for ia in range(_n_steps(x - over0, s0 - over0)):
        a = ia * (s0 - over0)
        for ib in range(_n_steps(y - over1, s1 - over1)):
            b = ib * (s1 - over1)
            for ic in range(_n_steps(z - over2, s2 - over2)):
                c = ic * (s2 - over2)

                l = 0

                for m in range(s0):
                    for n in range(s1):
                        for o in range(s2):
                            for p in range(t):
                                A[a+m, b+n, c+o, p] += R[l, k] * weights[k]
                                l += 1

                            div[a+m, b+n, c+o] += weights[k]
                k += 1


def col2im_nd(R, block_shape, end_shape, overlap, weights=None):
    """Put back together blocks made by `im2col_nd` into a 3D or 4D array, the inverse of `im2col_nd`.

    Voxels covered by many blocks are the weighted average of all these blocks.

    Parameters
    ----------
    R : 2D array, shape (prod(block_shape), number of blocks)
        The flattened blocks, one per column, as returned by `im2col_nd`.
    block_shape : sequence of int, one per dimension of end_shape
        Shape of each block. For a 4D array, the block must span the full last axis.
    end_shape : sequence of int, length 3 or 4
        Shape of the output array, before padding.
    overlap : sequence of int, one per dimension of end_shape
        Number of voxels shared by neighboring blocks along each axis, between 0 and block_shape - 1.
        For a 4D array, the overlap along the last axis is not used since the blocks span all of it.
    weights : 1D array, one value per block, optional
        Weight of each block in the average. Default is the same weight for all blocks.

    Returns
    -------
    A : 3D or 4D array of float64, shape end_shape
        The reconstructed array. Voxels covered by no block (or only by blocks of weight 0) are nan.

    Raises
    ------
    ValueError
        If end_shape is not 3D or 4D, if block_shape or overlap are invalid,
        or if R or weights do not have the size expected from these shapes.
    """
    end_shape = tuple(int(s) for s in end_shape)
    block_shape, overlap = _check_shapes(end_shape, block_shape, overlap)

    # Work on the padded shape used by im2col_nd, so that no block goes past the end of the array
    padded_shape = np.array(end_shape)
    padded_shape[:3] += _padding_size(end_shape, block_shape, overlap)
    padded_shape = tuple(padded_shape)
    n_blocks = np.prod(_number_of_blocks(padded_shape, block_shape, overlap))

    R = np.asarray(R, order='F', dtype=np.float64)

    if R.shape != (np.prod(block_shape), n_blocks):
        raise ValueError(f"R has shape {R.shape}, but {(np.prod(block_shape), n_blocks)} was expected from "
                         f"block_shape {tuple(block_shape)}, end_shape {end_shape} and overlap {tuple(overlap)}")

    if weights is None:
        weights = np.ones(R.shape[1], dtype=np.float64)
    else:
        weights = np.ascontiguousarray(weights, dtype=np.float64)

    if weights.shape != (R.shape[1],):
        raise ValueError(f"weights has shape {weights.shape}, but there are {R.shape[1]} blocks")

    A = np.zeros(padded_shape, order='C', dtype=np.float64)
    div = np.zeros(padded_shape[:3], order='C', dtype=np.float64)
    crop = tuple(slice(0, s) for s in end_shape)

    # if R is zeros, A will also be zeros
    if not np.any(R):
        return A[crop]

    cdef:
        const double[::1, :] R_view = R
        const double[:] weights_view = weights
        double[:, :, ::1] div_view = div
        int[:] block_view = block_shape
        int[:] overlap_view = overlap
        double[:, :, ::1] A3
        double[:, :, :, ::1] A4

    full_overlap = _is_full_overlap(block_shape, overlap)

    if A.ndim == 3:
        A3 = A
        if full_overlap:
            with nogil:
                _col2im3D(A3, div_view, R_view, weights_view, block_view)
        else:
            with nogil:
                _col2im3D_overlap(A3, div_view, R_view, weights_view, block_view, overlap_view)
    else:
        A4 = A
        if full_overlap:
            with nogil:
                _col2im4D(A4, div_view, R_view, weights_view, block_view)
        else:
            with nogil:
                _col2im4D_overlap(A4, div_view, R_view, weights_view, block_view, overlap_view)
        div = div[..., None]

    with np.errstate(divide='ignore', invalid='ignore'):
        A /= div

    return A[crop]


def _padding_size(shape, block_shape, overlap):
    """Number of voxels to add at the end of each of the 3 spatial axes so that the blocks fit exactly."""
    shape = np.asarray(shape[:3])
    block_shape = np.asarray(block_shape[:3])
    step = block_shape - np.asarray(overlap[:3])

    fit = (shape - block_shape) % step
    return np.where(fit > 0, step - fit, 0)


def padding(A, block_shape, overlap):
    """Pad A with zeros at the end of the 3 spatial axes so that block_shape will cut an integer number of blocks.

    Parameters
    ----------
    A : 3D or 4D array
        The array to pad. A 4D array is only padded along its first 3 axes.
    block_shape : sequence of int, at least 3 values
        Shape of the blocks, only the first 3 values are used.
    overlap : sequence of int, at least 3 values
        Overlap between neighboring blocks, only the first 3 values are used.

    Returns
    -------
    padded : array
        A itself if no padding is needed, else a zero padded copy with the same dtype.

    Raises
    ------
    ValueError
        If A is not 3D or 4D.
    """
    if A.ndim not in (3, 4):
        raise ValueError(f"Only 3D or 4D arrays are supported, but the array has shape {A.shape}")

    fit = _padding_size(A.shape, block_shape, overlap)

    if np.sum(fit) == 0:
        return A

    padded = np.zeros(tuple(np.array(A.shape[:3]) + fit) + A.shape[3:], dtype=A.dtype)
    padded[:A.shape[0], :A.shape[1], :A.shape[2]] = A

    return padded


# Python wrapper of the cdef helper, only used in the tests
def _test_n_steps(end, step):
    return _n_steps(end, step)
