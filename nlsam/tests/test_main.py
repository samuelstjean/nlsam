import sys
import gzip
import shutil
import subprocess

import nibabel as nib
import numpy as np
import pytest

from pathlib import Path

from nlsam.smoothing import local_standard_deviation

# Each test runs the full command line script, these are the slowest tests by far
pytestmark = pytest.mark.slow

# Only read from, the tests write their outputs in a temporary folder instead of the installed package
datasets = Path(__file__).parent / 'datasets'


@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    """The test data with uncompressed copies and a sigma map, prepared once for all the tests of this file."""
    folder = tmp_path_factory.mktemp('inputs')

    for file in ['bvals', 'bvecs', 'dwi_crop.nii.gz', 'mask_crop.nii.gz', 'noise.nii.gz']:
        shutil.copy(datasets / file, folder / file)

    for file in ['dwi_crop.nii.gz', 'mask_crop.nii.gz']:
        with gzip.open(folder / file, 'rb') as f_in, open(folder / file.removesuffix('.gz'), 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)

    # Some commands load a sigma map, so each test can run on its own and in any order
    dwi = nib.load(folder / 'dwi_crop.nii.gz')
    sigma = nib.Nifti1Image(local_standard_deviation(dwi.get_fdata(dtype=np.float32), n_cores=1), dwi.affine)
    nib.save(sigma, folder / 'sigma.nii.gz')
    nib.save(sigma, folder / 'sigma.nii')

    return folder


@pytest.fixture
def workdir(tmp_path, inputs):
    """A fresh copy of the test data for each test, where the outputs are written."""
    shutil.copytree(inputs, tmp_path, dirs_exist_ok=True)
    return tmp_path


commands = [
    ('nlsam_denoising', 'dwi_crop.nii.gz', 'dwi_nlsam.nii.gz', 'bvals', 'bvecs', '-f', '-N', '1', '--noise_est', 'local_std', '--cores', '1', '-m', 'mask_crop.nii.gz', '-v'),
    ('nlsam_denoising', 'dwi_crop.nii.gz', 'dwi_nlsam.nii.gz', 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', '-f', '-N', '1', '--noise_est', 'local_std', '--iterations', '5', '--verbose', '--save_sigma', 'sigma.nii.gz', '--log', 'log.txt'),
    ('nlsam_denoising', 'dwi_crop.nii.gz', 'dwi_nlsam.nii.gz', 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', '-f', '--noise_est', 'auto', '--iterations', '5', '--verbose', '--save_sigma', 'sigma.nii.gz', '--save_N', 'N.nii.gz'),
    ('nlsam_denoising', 'dwi_crop.nii.gz', 'dwi_nlsam.nii.gz', 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', '-f', '--verbose', '--b0_threshold', '10', '--noise_mask', 'pmask.nii.gz'),
    ('nlsam_denoising', 'dwi_crop.nii', 'dwi_nlsam.nii', 'bvals', 'bvecs', '-m', 'mask_crop.nii', '-f', '--verbose', '-N', '1', '--no_stabilization', '--load_sigma', 'sigma.nii', '--is_symmetric', '--save_difference', 'diff.nii'),
    ('nlsam_denoising', 'dwi_crop.nii', 'dwi_nlsam.nii', 'bvals', 'bvecs', '-m', 'mask_crop.nii', '-f', '--verbose', '--no_denoising', '--save_sigma', 'sigma.nii', '--save_stab', 'stab.nii', '--load_mhat', 'dwi_crop.nii', '--save_eta', 'eta.nii'),
    ('nlsam_denoising', 'dwi_crop.nii.gz', 'dwi_nlsam.nii.gz', 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', '-f', '--verbose', '-N', '1', '--noise_est', 'local_std', '--block_size', '2,2,2', '--save_sigma', 'sigma.nii.gz', '--cores', '1'),
    ('nlsam_denoising', 'dwi_crop.nii.gz', 'dwi_nlsam.nii.gz', 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', '-f', '--verbose', '-N', '1', '--load_sigma', 'sigma.nii.gz', '--no_subsample', '--no_clip_eta'),
    ('nlsam_denoising', 'dwi_crop.nii.gz', 'dwi_nlsam.nii.gz', 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', '-f', '--verbose', '--noise_map', 'noise.nii.gz', '--noise_mask', 'pmask.nii.gz', '--use_f32'),
    ('nlsam_denoising', 'dwi_crop.nii.gz', 'dwi_nlsam.nii.gz', 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', '-f', '--verbose', '-N', '1', '--load_sigma', 'sigma.nii.gz', '--no_stabilization', '--no_denoising'),
    ('nlsam_denoising', 'dwi_crop.nii.gz', 'dwi_nlsam.nii.gz', 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', '-f', '--verbose', '-N', '1', '--load_sigma', 'sigma.nii.gz', '--no_denoising', '--no_clip_eta'),
    ('nlsam_denoising', 'dwi_crop.nii.gz', 'dwi_nlsam.nii.gz', 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', '-f', '--verbose', '-N', '1', '--noise_est', 'local_std', '--no_denoising'),
    ('nlsam_denoising', 'dwi_crop.nii.gz', 'dwi_nlsam.nii.gz', 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', '-f', '--verbose', '--noise_est', 'auto', '--no_denoising', '--cores', '4'),
    ('nlsam_denoising', 'dwi_crop.nii.gz', 'dwi_nlsam.nii.gz', 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', '-f', '--verbose', '--noise_est', 'auto_maxlk', '--no_denoising'),
    ('nlsam_denoising', 'dwi_crop.nii.gz', 'dwi_nlsam.nii.gz', 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', '-f', '--verbose', '--noise_est', 'auto_maxlk', '--gamma', '3'),
    ('nlsam_denoising', 'dwi_crop.nii.gz', 'dwi_nlsam.nii.gz', 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', '-f', '--verbose', '--no_denoising')
    ]


@pytest.mark.parametrize('command', commands)
def test_script(command, workdir):
    subprocess.run(command, cwd=workdir, check=True)


def _cli(workdir, *args):
    """Run nlsam_denoising on the test dataset in workdir, returning the completed process."""
    return subprocess.run(('nlsam_denoising', 'dwi_crop.nii.gz', *args), cwd=workdir, capture_output=True, text=True)


@pytest.mark.parametrize('args, message', [
    (('--noise_maps', 'noise.nii.gz', '-N', '1', '--noise_est', 'local_std'), 'You need to pass -N auto when using noise maps'),
    (('-N', '1', '--noise_est', 'auto'), 'You need to pass -N auto when using --noise_est auto'),
    (('--noise_est', 'local_std'), 'You need to pass --noise_est auto/auto_maxlk when using -N auto'),
    (('-N', 'mask_crop.nii.gz', '--noise_est', 'local_std'), 'You need to pass --load_sigma'),
    (('-N', 'auto', '--load_sigma', 'noise.nii.gz', '--noise_maps', 'noise.nii.gz'), 'You need to pass -N explicitly when using --load_sigma'),
    ])
def test_script_parser_errors(workdir, args, message):
    out = workdir / 'out.nii.gz'
    result = _cli(workdir, str(out), 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', *args)

    assert result.returncode == 2
    assert message in result.stderr
    assert not out.exists()


def test_script_no_overwrite(workdir):
    out = workdir / 'out.nii.gz'
    out.touch()
    result = _cli(workdir, str(out), 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz')

    assert result.returncode == 2
    assert 'already exists' in result.stderr
    assert out.stat().st_size == 0


@pytest.mark.parametrize('args, message', [
    (('--load_mhat', 'mask_crop.nii.gz'), 'm_hat shape'),
    (('--gamma', '0'), 'gamma should be positive'),
    (('--block_size', '3,3'), 'Block shape'),
    ])
def test_script_value_errors(workdir, args, message):
    out = workdir / 'out.nii.gz'
    result = _cli(workdir, str(out), 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', *args)

    assert result.returncode != 0
    assert message in result.stderr


def test_script_sigma_and_N_volumes(workdir):
    # 4D sigma is reduced to 3D, N given as a volume, split options
    sigma = nib.load(workdir / 'noise.nii.gz')
    sigma_4D = workdir / 'sigma_4D.nii.gz'
    N_map = workdir / 'N.nii.gz'
    nib.save(nib.Nifti1Image(np.repeat(sigma.get_fdata()[..., None] + 1, 41, axis=-1), sigma.affine), sigma_4D)
    nib.save(nib.Nifti1Image(np.ones(sigma.shape), sigma.affine), N_map)

    out = workdir / 'out.nii.gz'
    log = workdir / 'log.txt'
    result = _cli(workdir, str(out), 'bvals', 'bvecs', '-m', 'mask_crop.nii.gz', '-N', str(N_map), '--load_sigma', str(sigma_4D),
                  '--split_b0s', '--split_shell', '--cores', '1', '--log', str(log))

    assert result.returncode == 0, result.stderr
    assert nib.load(out).shape == nib.load(workdir / 'dwi_crop.nii.gz').shape
    assert 'was downcasted to 3D' in log.read_text()
    assert 'Data will be split in neighborhoods for each shells separately' in log.read_text()


def test_main_workaround_joblib(monkeypatch):
    from joblib.parallel import get_active_backend
    from joblib._parallel_backends import ThreadingBackend

    import nlsam.script

    backends = []
    monkeypatch.setattr(nlsam.script, 'main', lambda: backends.append(get_active_backend()[0]))

    # regular python, the default backend is used
    nlsam.script.main_workaround_joblib()
    assert not isinstance(backends[-1], ThreadingBackend)

    # pyinstaller frozen binary, threading is forced
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, '_MEIPASS', 'somewhere', raising=False)
    nlsam.script.main_workaround_joblib()
    assert isinstance(backends[-1], ThreadingBackend)
