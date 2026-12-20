from setuptools import Extension, setup, find_packages
from Cython.Build import cythonize

# The extensions only use the C standard library and scipy's cython_special (no numpy C-API),
# so they are built against the Python stable ABI (abi3): one wheel per platform works on Python 3.12 and later.
extensions = [Extension(f'nlsam.{name}', [f'nlsam/{name}.pyx'],
                        define_macros=[('Py_LIMITED_API', '0x030C0000')],
                        py_limited_api=True)
              for name in ['stabilizer', 'utils']]

setup(
    packages=find_packages(),
    ext_modules=cythonize(extensions),
    options={'bdist_wheel': {'py_limited_api': 'cp312'}})
