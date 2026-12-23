import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal

from nlsam.utils import col2im_nd, im2col_nd, padding, _check_shapes, _is_full_overlap, _number_of_blocks, _padding_size, _test_n_steps
from autodmri.blocks import extract_patches

rng = np.random.default_rng()

def test_reshaping():

    a = rng.integers(0, 10000, size=(30, 30, 30))
    assert_allclose(a, col2im_nd(im2col_nd(a, (2, 2, 2), (1, 1, 1)), (2, 2, 2), (30, 30, 30), (1, 1, 1)))
    assert_allclose(a, col2im_nd(im2col_nd(a, (3, 3, 3), (2, 2, 2)), (3, 3, 3), (30, 30, 30), (2, 2, 2)))

    b = rng.integers(0, 10000, size=(30, 30, 30, 10))
    assert_allclose(b, col2im_nd(im2col_nd(b, (2, 2, 2, 10), (1, 1, 1, 1)), (2, 2, 2, 10), (30, 30, 30, 10), (1, 1, 1, 1)))
    assert_allclose(b, col2im_nd(im2col_nd(b, (3, 3, 3, 10), (2, 2, 2, 1)), (3, 3, 3, 10), (30, 30, 30, 10), (2, 2, 2, 1)))

    a = rng.random(1000).reshape(10, 10, 10)
    out = im2col_nd(a, (3, 3, 3), (2, 2, 2))
    redo = col2im_nd(out, (3, 3, 3), (10, 10, 10), (2, 2, 2))
    assert_allclose(a, redo)

    out = extract_patches(a, (3, 3, 3), (1, 1, 1)).reshape(-1, 3**3).T
    redo = col2im_nd(out, (3, 3, 3), (10, 10, 10), (2, 2, 2))
    assert_allclose(a, redo)

    a = rng.random(100000).reshape(10, 100, 10, 10)
    out = extract_patches(a, (3, 3, 3, 10), (1, 1, 1, 10)).reshape(-1, 3**3 * 10).T
    redo = col2im_nd(out, (3, 3, 3, 10), (10, 100, 10, 10), (2, 2, 2, 0))
    assert_allclose(a, redo)

    out = im2col_nd(a, (3, 3, 3, 10), (2, 2, 2, 0))
    redo = col2im_nd(out, (3, 3, 3, 10), (10, 100, 10, 10), (2, 2, 2, 0))
    assert_allclose(a, redo)

    a = rng.random(1000).reshape(10, 10, 10)
    out = im2col_nd(a, (2, 2, 2), (0, 0, 0))
    redo = col2im_nd(out, (2, 2, 2), (10, 10, 10), (0, 0, 0))
    assert_allclose(a, redo)

    out = extract_patches(a, (2, 2, 2), (2, 2, 2)).reshape(-1, 2**3).T
    redo = col2im_nd(out, (2, 2, 2), (10, 10, 10), (0, 0, 0))
    assert_allclose(a, redo)

    a = rng.random(10000).reshape(10, 10, 10, 10)
    out = im2col_nd(a, (2, 2, 2, 10), (0, 0, 0, 0))
    redo = col2im_nd(out, (2, 2, 2, 10), (10, 10, 10, 10), (0, 0, 0, 0))
    assert_allclose(a, redo)

    out = extract_patches(a, (2, 2, 2, 10), (1, 1, 1, 10)).reshape(-1, 2**3 * 10).T
    redo = col2im_nd(out, (2, 2, 2, 10), (10, 10, 10, 10), (1, 1, 1, 0))  # extract_patches used a step of 1, so blocks fully overlap
    assert_allclose(a, redo)


@pytest.mark.parametrize('shape, block_shape, overlap', [
    ((10, 11, 12), (3, 3, 3), (2, 2, 2)),
    ((10, 11, 12), (3, 3, 3), (0, 0, 0)),
    ((10, 11, 12), (3, 4, 2), (1, 2, 0)),
    ((7, 9, 8, 5), (3, 3, 3, 5), (2, 2, 2, 0)),
    ((7, 9, 8, 5), (3, 3, 3, 5), (1, 0, 2, 0)),
    ((7, 9, 8, 5), (2, 2, 2, 5), (0, 0, 0, 4)),
    ])
def test_reshaping_roundtrip(shape, block_shape, overlap):
    # shapes which do not fit an integer number of blocks are padded, then cropped back
    a = rng.random(shape)
    out = im2col_nd(a, block_shape, overlap)

    assert out.shape[0] == np.prod(block_shape)
    assert out.flags.f_contiguous
    assert_allclose(col2im_nd(out, block_shape, shape, overlap), a)

    # each column is one block, the first one being the corner of the array
    assert_equal(out[:, 0], a[tuple(slice(0, s) for s in block_shape)].ravel())


def test_reshaping_number_of_blocks():
    a = rng.random((10, 10, 10))
    assert im2col_nd(a, (3, 3, 3), (2, 2, 2)).shape == (27, 8**3)
    assert im2col_nd(a, (2, 2, 2), (0, 0, 0)).shape == (8, 5**3)
    # 10 voxels with blocks of 3 and no overlap is padded to 12, so 4 blocks per axis
    assert im2col_nd(a, (3, 3, 3), (0, 0, 0)).shape == (27, 4**3)

    b = rng.random((10, 10, 10, 4))
    assert im2col_nd(b, (3, 3, 3, 4), (2, 2, 2, 3)).shape == (27 * 4, 8**3)
    assert im2col_nd(b, (2, 2, 2, 4), (0, 0, 0, 0)).shape == (8 * 4, 5**3)


def test_col2im_weights():
    a = rng.random((8, 8, 8))
    out = im2col_nd(a, (3, 3, 3), (2, 2, 2))

    # same weight everywhere does not change the average
    weights = np.full(out.shape[1], 7.)
    assert_allclose(col2im_nd(out, (3, 3, 3), a.shape, (2, 2, 2), weights), a)

    # only the first block counts where it is
    weights = np.zeros(out.shape[1])
    weights[0] = 1
    redo = col2im_nd(out, (3, 3, 3), a.shape, (2, 2, 2), weights)
    assert_allclose(redo[:3, :3, :3], a[:3, :3, :3])
    assert np.all(np.isnan(redo[4:, 4:, 4:]))

    with pytest.raises(ValueError, match='weights'):
        col2im_nd(out, (3, 3, 3), a.shape, (2, 2, 2), weights[:-1])


def test_reshaping_zeros():
    a = np.zeros((6, 6, 6, 2))
    out = im2col_nd(a, (2, 2, 2, 2), (1, 1, 1, 0))
    assert_equal(out, 0)

    redo = col2im_nd(out, (2, 2, 2, 2), a.shape, (1, 1, 1, 0))
    assert_equal(redo, a)
    assert redo.shape == a.shape


def test_padding():
    a = rng.random((10, 10, 10))
    # already fits
    assert padding(a, (3, 3, 3), (2, 2, 2)) is a
    assert padding(a, (2, 2, 2), (0, 0, 0)) is a

    padded = padding(a, (3, 3, 3), (0, 0, 0))
    assert padded.shape == (12, 12, 12)
    assert padded.dtype == a.dtype
    assert_equal(padded[:10, :10, :10], a)
    assert_equal(padded[10:], 0)

    # 4D arrays are only padded spatially, any trailing block size is ignored
    b = rng.random((10, 11, 12, 5)).astype(np.float32)
    padded = padding(b, (3, 3, 3, 5), (0, 1, 2, 0))
    assert padded.shape == (12, 11, 12, 5)
    assert padded.dtype == np.float32
    assert_equal(padded[:10], b)
    assert_equal(padded[10:], 0)


@pytest.mark.parametrize('shape', [(10, 10), (4, 4, 4, 4, 4), (10,)])
def test_only_3D_and_4D(shape):
    a = np.ones(shape)
    block = (2,) * len(shape)
    overlap = (1,) * len(shape)

    for func in [lambda: im2col_nd(a, block, overlap),
                 lambda: col2im_nd(np.ones((2**len(shape), 4)), block, shape, overlap),
                 lambda: padding(a, block, overlap)]:
        with pytest.raises(ValueError, match='Only 3D or 4D'):
            func()


@pytest.mark.parametrize('block_shape, overlap, message', [
    ((3, 3, 3), (-1, 0, 0), 'overlap'),
    ((3, 3, 3), (3, 0, 0), 'overlap'),
    ((3, 3, 3), (4, 2, 2), 'overlap'),
    ((3, 0, 3), (0, 0, 0), 'strictly positive'),
    ((3, 3), (2, 2), 'one value for each'),
    ((3, 3, 3), (2, 2), 'one value for each'),
    ])
def test_reshaping_invalid_blocks(block_shape, overlap, message):
    a = np.ones((8, 8, 8))

    with pytest.raises(ValueError, match=message):
        im2col_nd(a, block_shape, overlap)

    with pytest.raises(ValueError, match=message):
        col2im_nd(np.ones((27, 10)), block_shape, a.shape, overlap)


def test_reshaping_4D_needs_full_last_axis():
    a = np.ones((8, 8, 8, 5))

    with pytest.raises(ValueError, match='full last axis'):
        im2col_nd(a, (3, 3, 3, 4), (2, 2, 2, 0))

    with pytest.raises(ValueError, match='full last axis'):
        col2im_nd(np.ones((27 * 4, 6**3)), (3, 3, 3, 4), a.shape, (2, 2, 2, 0))


def test_col2im_wrong_number_of_blocks():
    # blocks made with a step of 1 can not be put back with a step of 3
    a = rng.random((9, 9, 9))
    out = im2col_nd(a, (3, 3, 3), (2, 2, 2))

    with pytest.raises(ValueError, match='was expected'):
        col2im_nd(out, (3, 3, 3), a.shape, (0, 0, 0))

    with pytest.raises(ValueError, match='was expected'):
        col2im_nd(out[:-1], (3, 3, 3), a.shape, (2, 2, 2))


def test_n_steps():
    # the counted loops of the overlapping blocks visit the same positions as range(0, end, step)
    for end in range(-5, 20):
        for step in range(1, 7):
            assert _test_n_steps(end, step) == len(range(0, end, step))


def test_number_of_blocks():
    for size in range(1, 15):
        for block in range(1, size + 1):
            for over in range(block):
                padded = padding(np.zeros((size, 1, 1)), (block, 1, 1), (over, 0, 0)).shape
                n = _number_of_blocks(padded, np.array([block, 1, 1]), np.array([over, 0, 0]))
                assert n[0] == len(range(0, padded[0] - over, block - over))

    # blocks larger than the array
    assert_equal(_number_of_blocks((2, 5, 5), np.array([3, 3, 3]), np.array([0, 0, 0])), [0, 1, 1])


def test_padding_size():
    assert_equal(_padding_size((10, 10, 10), (3, 3, 3), (2, 2, 2)), [0, 0, 0])
    assert_equal(_padding_size((10, 11, 12, 5), (3, 3, 3, 5), (0, 1, 2, 0)), [2, 0, 0])
    assert_equal(_padding_size((10, 10, 10), (4, 4, 4), (1, 1, 1)), [0, 0, 0])
    assert_equal(_padding_size((10, 10, 10), (4, 4, 4), (0, 0, 0)), [2, 2, 2])


def test_is_full_overlap():
    assert _is_full_overlap(np.array([3, 3, 3]), np.array([2, 2, 2]))
    assert _is_full_overlap(np.array([3, 3, 3, 5]), np.array([2, 2, 2, 0]))
    assert not _is_full_overlap(np.array([3, 3, 3]), np.array([2, 1, 2]))


def test_check_shapes():
    block, overlap = _check_shapes((10, 10, 10, 4), [3, 3, 3, 4], (2, 2, 2, 0))
    assert block.dtype == np.int32 and overlap.dtype == np.int32
    assert_equal(block, [3, 3, 3, 4])
    assert_equal(overlap, [2, 2, 2, 0])

    with pytest.raises(ValueError, match='Only 3D or 4D'):
        _check_shapes((10, 10), (3, 3), (2, 2))
