import logging
import os

logger = logging.getLogger(__name__)


def library_path_with_cuda_runtime(library_path: str | None) -> str | None:
    """
    Return ``library_path`` (an LD_LIBRARY_PATH value) with the directory of the libcudart this
    process loaded in front, or ``None`` when it cannot be located or is already there.

    torch_memory_saver's preload library needs libcudart.so.<major> and has no RPATH. Torch finds a
    pip-installed CUDA runtime through its own RPATH, so the dynamic loader may not: any process
    started under LD_PRELOAD of that library (SGLang schedulers, offloaded trainer workers) then
    dies before its interpreter starts.
    """
    import torch

    if not torch.version.cuda:
        return None
    name = f"libcudart.so.{torch.version.cuda.split('.')[0]}"
    with open("/proc/self/maps") as maps:
        loaded = {line.split()[-1] for line in maps if line.rstrip().endswith("/" + name)}
    if len(loaded) != 1:
        logger.warning(f"Cannot locate the loaded {name} ({sorted(loaded)}); leaving LD_LIBRARY_PATH unchanged")
        return None
    directory = os.path.dirname(os.path.realpath(loaded.pop()))
    paths = [path for path in (library_path or "").split(":") if path]
    if directory in paths:
        return None
    return ":".join([directory, *paths])
