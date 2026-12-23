# Changelog

## [1.1] - Unreleased

### Changes

- New option `--gamma` to control the inner smoothing factor of the denoising (default 3.0), a lower value reduces the smoothing
- New noise estimation method `--noise_est auto_maxlk`, same as `auto` but using a maximum likelihood estimator
- `--save_stab` is renamed to `--save_stabilization` (the old spelling still works as a shortcut)
- The command line help now shows the default value of each option
- numpy 2.0 or higher and scipy 1.17 or higher are now required
- Prebuilt wheels and standalone binaries for Intel macs are no longer provided
- The documentation is now generated with pdoc and hosted on GitHub Pages instead of readthedocs
- Some internal modernisation of the denoiser and the tests

### Changes made with AI assisted coding (Claude Code)

- Python 3.12 or higher is now required, and python 3.15 is supported
- The compiled parts are built with the Python stable ABI (abi3), so a single wheel per platform works on python 3.12 and every later version
- numpy is no longer needed to build nlsam from source
- The bias correction (stabilization) and the corrected noise estimation are about 25 to 30% faster, with identical results
- Windows wheels are now repaired with delvewheel, following the update of the build tools (cibuildwheel 4)
- The build, documentation and release workflows are merged into a single GitHub workflow, fixing the documentation build and the automatic upload to PyPI and GitHub releases
- The documentation is rebuilt after each change for offline reading (in the `docs` folder, the source archive and the standalone binaries), while the online version is updated with each release
- Type hints for all the python modules, and type stubs for the compiled ones, checked with mypy on each pull request
- Documentation for all functions that were missing it
- Fixed a crash when reporting a wrong `block_size` length in `nlsam_denoise`
- Fixed a crash with `--split_shell` when there are more b0s than blocks to denoise
- Fixed `im2col_nd` and `col2im_nd` accepting a negative overlap, ignoring the overlap of 4D arrays, failing to pad 4D arrays and writing past the end of the output for blocks which do not fit exactly; they now only accept 3D and 4D arrays
- Fixed `cart2sphere` possibly returning uninitialized values for vectors (nearly) aligned with the z axis
- Fixed the number of cores when the operating system cannot report it
- A clear error is now raised when the mask holds too few patches to learn the dictionary, instead of returning NaNs, and patches of zeros inside the mask are no longer used for training (they also produced NaNs)
- Fixed the voxels at the edge of the mask being too dark (by about 40 to 60% on the test data): the blocks mostly outside the mask, which are not reconstructed, were averaged in as zeros
- The denoised output is now 0 outside the mask, where it was previously a partial reconstruction from the blocks overlapping the edge of the mask
- The dictionary is now always learned in float64, also with `--use_f32` (only the training patches are converted): in float32, the dictionary learning left most atoms empty on macOS (arm64), which were then divided by zero into NaN atoms
- New `batchsize` parameter of `nlsam_denoise` and `local_denoise` (default 500) for the dictionary learning, reduced with a warning when fewer patches than one mini batch lie inside the mask, which made spams crash on Windows
- Many new tests, bringing the test coverage of the python modules from 83% to 98%
- The tests now write their outputs in a temporary folder instead of the installed package

## [1.0] - 2025-11-17

- Some internal rework for faster processing by an order of magnitude
	- spams-bin 2.6.12 or higher is now *required* as it fixes a positivity bug needed in the solver
- Some cleanups of old deprecated command line options
- Frozen builds are now using the threading interface
  
## [0.7.3] - 2025-10-06

- Removed `PIESNO` as a noise estimation method. Use `auto` instead, which is the new default since 0.7, as it will automatically estimate `N` for you.
- Support for scipy 1.17 and up

## [0.7.2] - 2024-07-25

- Support for numpy 2.0 and python 3.9 and up
- Fixes for cython 3 and newer scipy

## [0.7.1] - 2023-07-03

- Some speed improvements internally
- Some more functions in parallel
- A new progress bar with tqdm
- New non-frozen builds for the standalone versions
- Mac M1/M2 arm64 binary wheels now available

## [0.7] - 2023-05-20

- **Breaking changes in the command line parser**
    - The previously required options __N__ and __angular_block_size__ are now optional.
    - A mask is now required to be passed with __-m__ or __--mask__ to only sample data. It was previously possible to be unlucky and only sample background noise in the reconstruction process, taking forever to practically do nothing in practice, passing a mask with only the data to sample and reconstruct should prevent this issue.

    - A new call would now looks like

    ~~~bash
    nlsam_denoising input output bvals bvecs -m mask.nii.gz
    ~~~

- New command line arguments, now subclassed into categories.
    + __--load_mhat__ file, to load a volume for initializing the bias correction, the default is to use the data itself.
    + __--save_difference__ file, to save a volume showing the removed signal parts as abs(original_data - denoised_data)
    + __--save_eta__ file, to save the result of the estimated underlying signal value for debugging purposes.
    + Deprecation of options __--implausible_signal_fix__ and __--sh_order__, use __--load_mhat__ instead for initialization.

- Support for non-integer values of N.
- Support for supplying a volume to be loaded as values of N.
- New module nlsam.bias_correction, which contains an easier to use interface to the C functions in nlsam.stabilizer
- New online documentation available at http://nlsam.readthedocs.io/ for the current (and future) versions.
- The dictionary learning part of the algorithm now respects **--cores** instead of ignoring it and always using all available processors.
- joblib is now used for parallel processing.
    - The frozen executable is now using dask and performs a bit slower than the normal version until joblib.loky is fixed to work with pyinstaller.
    - Binary wheels are now available for all platforms instead.
- A new option to estimate automatically the noise distribution (sigma and N) is now available by passing **auto** to both N and **--noise_est**.
    - This option is also the new default now.
- A new option to process each shell separately is now available with **--split_shell**.
- Probably other stuff I forgot.

## [0.6.1] - 2017-11-17
- Fixed a numerical issue in the Marcum Q function when computing probabilities used in the stabilizer framework.
- Scipy >= 0.19.1 is now required.
- nlsam.stabilizer.stabilization now accepts the keyword clip_eta (default True), which can be used to allow returning negatives values for eta.
    - The option __--no_clip_eta__ from nlsam_denoising can be used to activate this feature.
    - The previous versions forced negative values to zero and is still the default behavior.

## [0.6] - 2017-10-22

- PIESNO will now warn if less than 1% of noisy voxels were identified, which might indicate that something has gone wrong during the noise estimation.
- On python >= 3.4, __--mp_method__ [a_valid_start_method](https://docs.python.org/3/library/multiprocessing.html#contexts-and-start-methods) can now be used to control behavior in the multiprocessing loop.
- A new option __--split_b0s__ can be specified to split the b0s equally amongst the training data.
- A new (kind of experimental) option __--use_f32__ can be specified to use the float32 mode of spams and reduce ram usage.
- A new option __--use_threading__ can be specified to disable python multiprocessing and solely rely on threading capabilities of the linear algebra libs during denoising.
- Fixed crash in option __--noise_est__ local_std when __--cores__ 1 was also supplied.
- setup.py and requirements.txt will now fetch spams v2.6, with patches for numpy 1.12 support.
- The GSL library and associated headers are now bundled for all platforms.
- Some deprecation fixes and other performance improvements.

## [0.5.1] - 2016-09-27

- Fixed a bug in local piesno (option __--noise_map__) where the noise would be underestimated.
- Fixed a bug introduced in v0.5 where datasets with multiple b0s would be incorrectly reshaped and dropped some volumes. Thanks to Samuel Deslauriers-Gauthier for reporting.

## [0.5] - 2016-08-30

- Heavy refactor of the library. There is now a single script named nlsam_denoising
to replace both stabilizer and nlsam in one go.
The new usage is now

~~~bash
nlsam_denoising input output N bvals bvecs n_angular_neighbors
~~~

- There is also new cool command line options (such as logging) to discover with nlsam_denoising -h
- Some code from the previous scripts was moved in the library part of nlsam,
so now it is easier to hook in with other python projects.
- (Un)Official python 3 support. You will also need to grab an
[unofficial spams build](https://github.com/samuelstjean/spams-python/releases) which has been patched for python 3 support.

## [0.3.1] - 2016-07-11

- The original header is now saved back as is to prevent potential conflicts
with other processing tools. Thanks to Derek Pisner for reporting.

## [0.3] - 2016-05-13

- sh_smooth now uses order 8 by default and a regularized pseudo-inverse for the fit.
The data is also internally converted to float32 to prevent overflowing on uint dtypes. Thanks to Felix Morency for reporting.
- Updated nibabel min version to 2.0, as older version do not have the cache unload function. Thanks to Rutger Fick for reporting.
- Scripts are now more memory friendly with nibabel uncaching.
- The example was moved to a subfolder with an available test dataset.
- Fix multiprocessing freeze_support in windows binaries.
- Scipy >= 0.14 is now required to efficiently deal with sparse matrices.

## [0.2.1] - 2016-04-26

- Fixed a bug in the nlsam script where .nii would be memmaped and crash with an invalid dimension broadcast. Thanks to Jelle Veraart for reporting.

## [0.2] - 2016-04-19

- stabilization script is now clipping values to zero (Bai et al. 2014) as used in the paper.
The previous release was using the Koay et al. 2009 approach, which could produce negative values in really noisy cases.

- More doc to the readme.
- Added link to the synthetic and in vivo data used in the experiments.
- Removed the source archive and wheel files, as one can grab the source archive from github instead.

## [0.1] - 2016-03-22

- First release.
- Windows and Linux binaries available for download.
