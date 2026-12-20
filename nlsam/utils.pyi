# Type stubs of the compiled nlsam.utils module, see utils.pyx for the documentation
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

type _IntSequence = Sequence[int] | npt.NDArray[np.integer]

def im2col_nd(A: npt.ArrayLike, block_shape: _IntSequence, overlap: _IntSequence) -> npt.NDArray[np.float64]: ...

def col2im_nd(R: npt.ArrayLike,
              block_shape: _IntSequence,
              end_shape: _IntSequence,
              overlap: _IntSequence,
              weights: npt.ArrayLike | None = None) -> npt.NDArray[np.float64]: ...

def padding[T: np.generic](A: npt.NDArray[T], block_shape: _IntSequence, overlap: _IntSequence) -> npt.NDArray[T]: ...

