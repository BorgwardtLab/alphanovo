"""Initialize PrimeNovo's native CuPy kernel before its per-spectrum worker threads.

Cold concurrent initialization segfaults in the native runtime. Compiling the
unchanged kernel on the calling thread preserves native decoding parameters and
forwards every CLI argument to the author entry point.
"""

import runpy

from PrimeNovo.denovo import mass_con

if __name__ == "__main__":
    mass_con.inference_kernel.compile()
    runpy.run_module("PrimeNovo.PrimeNovo", run_name="__main__")
