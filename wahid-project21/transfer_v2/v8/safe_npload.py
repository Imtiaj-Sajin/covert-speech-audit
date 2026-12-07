"""Load a pickled numpy .dat/.npy safely: the unpickler may only build numpy arrays and dtypes."""
import io
import pickle

import numpy as np

ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
           ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
           ("numpy._core.multiarray", "scalar"), ("_codecs", "encode")}


class _U(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        return super().find_class(module, name)


def load(path):
    with open(path, "rb") as f:
        if f.read(6) != np.lib.format.MAGIC_PREFIX:                     # a plain pickle of an array
            f.seek(0)
            return _U(f).load()
        f.seek(0)
        version = np.lib.format.read_magic(f)
        shape, fortran, dtype = np.lib.format._read_array_header(f, version)
        if dtype.hasobject:
            return _U(f).load()
        return np.fromfile(f, dtype=dtype).reshape(shape, order="F" if fortran else "C")
