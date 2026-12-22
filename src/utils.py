import os
from dataclasses import dataclass
from typing import Any, TypeVar, cast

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
    try:
        import torch.distributed as dist
    except ModuleNotFoundError as exc:
        if exc.name not in ("torch", "torch.distributed"):
            raise
        return int(os.environ.get("RANK", "0"))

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
    import torch.distributed as dist

    cpu_group = get_world_cpu_group()
    gathered: list[Any] = [None for _ in range(dist.get_world_size(group=cpu_group))]
    dist.all_gather_object(gathered, obj, group=cpu_group)
    return cast(list[T], gathered)


@dataclass(frozen=True)
class ParallelLayout:
    """Resolved vLLM engine layout over a Ray cluster.

    ``num_engines`` is the data-parallel degree: independent engines that each
    own ``gpus_per_engine = TP * PP`` GPUs. ``use_placement_groups`` is true
    when an engine needs vLLM's Ray executor (pipeline parallelism), so each
    engine must reserve its GPUs through a dedicated placement group.
    """

    num_engines: int
    gpus_per_engine: int
    use_placement_groups: bool


def resolve_parallel_layout(
    total_gpus: int,
    gpus_per_node: int,
    tensor_parallel_size: int,
    pipeline_parallel_size: int = 1,
    num_engines: int | None = None,
) -> ParallelLayout:
    """Validate TP x PP against the cluster and derive the DP engine count.

    Tensor parallelism must stay inside one node, and pipeline stages may span
    nodes. Without an explicit ``num_engines``, data parallelism fills the
    cluster, so DP > 1 only when ``TP * PP < total_gpus``.
    """
    if min(total_gpus, gpus_per_node, tensor_parallel_size, pipeline_parallel_size) <= 0:
        raise ValueError("GPU counts and parallel sizes must be positive")
    if tensor_parallel_size > gpus_per_node:
        raise ValueError(
            f"tensor_parallel_size={tensor_parallel_size} exceeds the "
            f"{gpus_per_node} GPUs on one node"
        )
    if gpus_per_node % tensor_parallel_size:
        raise ValueError(
            f"gpus_per_node={gpus_per_node} is not divisible by "
            f"tensor_parallel_size={tensor_parallel_size}"
        )
    gpus_per_engine = tensor_parallel_size * pipeline_parallel_size
    if total_gpus % gpus_per_engine:
        raise ValueError(
            f"total_gpus={total_gpus} is not divisible by "
            f"TP*PP={gpus_per_engine}"
        )
    max_engines = total_gpus // gpus_per_engine
    if num_engines is None:
        num_engines = max_engines
    if num_engines <= 0 or num_engines > max_engines:
        raise ValueError(
            f"num_engines={num_engines} needs {num_engines * gpus_per_engine} "
            f"GPUs but only {total_gpus} are available"
        )
    return ParallelLayout(
        num_engines=num_engines,
        gpus_per_engine=gpus_per_engine,
        use_placement_groups=pipeline_parallel_size > 1,
    )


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
