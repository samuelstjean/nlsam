import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal

from nlsam.angular_tools import angular_neighbors, _angle, greedy_set_finder, split_per_shell, read_bvals_bvecs
from os.path import join, dirname

def test_angular_neighbors():

    vectors = [[0, 0, 1],
               [0, 0, 3],
               [1, 2, 3],
               [-1, -2, -3]]
    neighbors = angular_neighbors(vectors, 2)
    true_neighbors = np.array([[1, 2],
                               [0, 2],
                               [0, 1],
                               [0, 1]])

    assert_equal(neighbors, true_neighbors)


def test_angle():

    vec = [[-np.pi, 0, 0],
           [0,      0, 0],
           [0,      0, np.pi / 2]]
    angles = _angle(vec)
    correct = [[0,             np.pi / 2, np.pi / 2],
               [np.pi / 2,     np.pi / 2, np.pi / 2],
               [np.pi / 2,     np.pi / 2, 0]]

    assert_allclose(angles, correct)


def test_greedy_set_finder():
    sets = ((1, 2, 3),
            (2, 3, 4),
            (3, 4, 5),
            (1, 3, 5))

    min_set = ((1, 2, 3),
               (3, 4, 5))

    assert_equal(min_set, greedy_set_finder(sets))


def test_split_per_shell():
    bvecs = np.array([[-0.923,0.254,-0.289],
                        [-0.371,-0.786,0.494],
                        [0.106,-0.563,-0.819],
                        [0.190,0.953,0.237],
                        [0.430,-0.713,0.554],
                        [0.723,-0.573,-0.388],
                        [-0.335,-0.160,0.929],
                        [0.592,0.220,0.775],
                        [0.898,0.410,-0.161],
                        [-0.184,0.800,-0.571],
                        [-0.261,0.059,0.964],
                        [-0.852,0.483,0.203],
                        [-0.406,-0.405,-0.819],
                        [0.974,0.225,0.033],
                        [0.281,0.960,-0.011],
                        [-0.899,-0.247,0.361],
                        [-0.436,0.840,-0.323],
                        [0.102,0.251,-0.963],
                        [-0.753,-0.183,-0.632],
                        [-0.550,0.680,0.484],
                        [-0.179,-0.874,-0.452],
                        [0.784,0.587,0.202],
                        [0.309,-0.420,0.854],
                        [-0.697,-0.007,0.717],
                        [-0.442,0.266,-0.856],
                        [0.793,0.178,-0.583],
                        [0.318,-0.929,-0.189],
                        [-0.478,-0.754,0.450],
                        [0.872,-0.377,0.314],
                        [0.508,0.690,0.516]])

    bvals = np.array([5 * [0], 5 * [995], 5 * [1000], 5 * [1995], 5 * [2000], 5 * [3000]]).ravel()
    dwis = np.arange(len(bvals))[bvals > 0]
    angular_size = 5
    true_idx = list(range(5,15)), list(range(15,25)), list(range(25,30))

    idx = split_per_shell(bvals, bvecs, angular_size, dwis, is_symmetric=False, bval_threshold=25)

    for n, ii in enumerate(idx):
        assert_equal(np.unique(ii), true_idx[n])

    for n, ii in enumerate(idx):
        assert_equal(np.unique(greedy_set_finder(ii)), true_idx[n])


def test_read_bvals_bvecs():
    path = dirname(__file__)
    fbvals = join(path, 'datasets', 'bvals')
    fbvecs = join(path, 'datasets', 'bvecs')

    bvals, bvecs = read_bvals_bvecs(fbvals, fbvecs)
    zeros = bvals == 0
    nonzeros = np.logical_not(zeros)
    norm = np.linalg.norm(bvecs, axis=1)

    assert_allclose(norm[nonzeros], 1.0)
    assert_allclose(norm[zeros], 0)


def test_angular_neighbors_repeated_vectors():
    # With repeated directions, the vector itself may not be the first sorted index,
    # but it must never be returned as its own neighbor
    vectors = [[1, 0, 0],
               [1, 0, 0],
               [1, 0, 0],
               [0, 1, 0]]
    neighbors = angular_neighbors(vectors, 2)

    assert_equal(neighbors.shape, (4, 2))
    for i, n in enumerate(neighbors):
        assert i not in n

    assert_equal(np.sort(neighbors[0]), [1, 2])
    assert_equal(np.sort(neighbors[1]), [0, 2])
    assert_equal(np.sort(neighbors[2]), [0, 1])


def test_angle_wrong_shape():
    with pytest.raises(ValueError):
        _angle([[0, 0, 1, 0], [1, 0, 0, 0]])


def test_greedy_set_finder_covers_everything():
    sets = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
    out = greedy_set_finder(sets)
    covered = set().union(*out)
    assert covered == {0, 1, 2, 3}
    assert len(out) == 2
    assert greedy_set_finder([]) == []


def test_read_bvals_bvecs_transposed(tmp_path):
    bvals = np.array([0, 1000, 1000, 2000])
    bvecs = np.array([[0, 0, 0],
                      [2, 0, 0],
                      [0, 1, 0],
                      [0, 0, 5]], dtype=float)
    fbvals = tmp_path / 'bvals'
    fbvecs_rows = tmp_path / 'bvecs_rows'
    fbvecs_cols = tmp_path / 'bvecs_cols'

    np.savetxt(fbvals, bvals[None])
    np.savetxt(fbvecs_rows, bvecs.T)
    np.savetxt(fbvecs_cols, bvecs)

    for fbvecs in [fbvecs_rows, fbvecs_cols]:
        out_bvals, out_bvecs = read_bvals_bvecs(fbvals, fbvecs)
        assert_equal(out_bvals, bvals)
        assert_equal(out_bvecs.shape, (4, 3))
        assert_allclose(out_bvecs, [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])


def test_read_bvals_bvecs_errors(tmp_path):
    fbvals = tmp_path / 'bvals'
    fbvecs = tmp_path / 'bvecs'
    np.savetxt(fbvals, np.zeros((1, 4)))

    # not 3 components
    np.savetxt(fbvecs, np.ones((4, 4)))
    with pytest.raises(ValueError, match='three rows'):
        read_bvals_bvecs(fbvals, fbvecs)

    # bvals on many rows
    np.savetxt(fbvals, np.zeros((2, 4)))
    np.savetxt(fbvecs, np.ones((4, 3)))
    with pytest.raises(ValueError, match='one row'):
        read_bvals_bvecs(fbvals, fbvecs)

    # mismatched number of bvals and bvecs
    np.savetxt(fbvals, np.zeros((1, 5)))
    with pytest.raises(ValueError, match='do not correspond'):
        read_bvals_bvecs(fbvals, fbvecs)
