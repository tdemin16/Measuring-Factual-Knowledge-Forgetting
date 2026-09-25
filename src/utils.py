import os
from typing import Any, TypeVar, cast

import torch.distributed as dist

T = TypeVar("T")


def get_world_size() -> int:
    """Infer the intended distributed world size from CUDA or launcher metadata.

    vLLM runs may be launched with either explicit process counts or only visible
    GPU masks. This helper checks both styles and falls back to single-process
    execution when no distributed environment is present.
    """
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_devices:
        devices = [device for device in visible_devices.split(",") if device.strip()]
        if devices:
            return len(devices)

    for env_name in ("WORLD_SIZE", "SLURM_NTASKS", "SLURM_GPUS_ON_NODE"):
        value = os.environ.get(env_name)
        if value and value.isdigit() and int(value) > 0:
            return int(value)
    return 1


def get_rank() -> int:
    """Return the current distributed rank with an environment fallback.

    When torch distributed is initialized it is the source of truth. Otherwise the
    function reads ``RANK`` so non-initialized setup code can still shard work in a
    launcher-compatible way.
    """
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


def get_world_cpu_group() -> Any:
    """Return vLLM's CPU process group for Python object collectives.

    Generation payloads are ordinary Python dictionaries rather than tensors, so
    object gathering needs the CPU group attached to vLLM's world group.
    """
    from vllm.distributed.parallel_state import get_world_group

    return get_world_group().cpu_group


def gather_objects(obj: T) -> list[T]:
    """Gather an arbitrary Python object from every process in the CPU group.

    The return order follows distributed rank order, letting rank zero merge
    sharded generation or judging results deterministically.
    """
    cpu_group = get_world_cpu_group()
    gathered: list[Any] = [None for _ in range(dist.get_world_size(group=cpu_group))]
    dist.all_gather_object(gathered, obj, group=cpu_group)
    return cast(list[T], gathered)


def format_status_box(message: str) -> str:
    """Render a simple console banner sized to the status message.

    The surrounding blank line makes long-running generation and judging phases
    easier to spot in multi-rank logs.
    """
    border = "-" * (len(message) + 4)
    return f"\n{border}\n| {message} |\n{border}"


def model_slug(model_name: str) -> str:
    model_name = model_name.rstrip("/")
    if model_name.startswith("/"):
        return os.path.basename(model_name)
    return model_name.replace("/", "__")


def str2bool(x: str) -> bool:
    """Parse common truthy command-line strings into a boolean value.

    This intentionally recognizes only affirmative spellings; every other input
    is treated as false so argparse-style defaults remain predictable.
    """
    return x.lower().strip() in ("true", "t", "1", "yes", "y")
