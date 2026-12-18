"""
library_path_with_cuda_runtime puts the directory of the libcudart torch loaded on LD_LIBRARY_PATH, so
processes started under LD_PRELOAD of torch_memory_saver's preload library (SGLang schedulers,
offloaded trainer workers) can load it. A pip-installed CUDA runtime is not on the loader's path.
"""

import os

import pytest

torch = pytest.importorskip("torch")
cuda_runtime = pytest.importorskip("slime.utils.cuda_runtime")


@pytest.mark.skipif(not torch.version.cuda, reason="CPU-only torch build")
def test_prepends_loaded_cuda_runtime_once():
    major = torch.version.cuda.split(".")[0]
    library_path = cuda_runtime.library_path_with_cuda_runtime("/opt/a:/opt/b")
    assert library_path is not None
    directory, rest = library_path.split(":", 1)
    assert os.path.exists(os.path.join(directory, f"libcudart.so.{major}"))
    assert rest == "/opt/a:/opt/b"
    assert cuda_runtime.library_path_with_cuda_runtime(library_path) is None
