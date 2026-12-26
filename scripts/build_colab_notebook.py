"""Regenerate notebooks/colab_avx2_bitnet.ipynb from the C++ sources in src/cpp."""

from ternkern.notebook import NOTEBOOK_PATH, write

if __name__ == "__main__":
    path = write()
    print(f"wrote {path.relative_to(NOTEBOOK_PATH.parents[1])}")
