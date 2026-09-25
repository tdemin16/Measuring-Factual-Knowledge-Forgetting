#!/usr/bin/env python3
"""Add the hybrid RoPE schema required by current Transformers OLMo-3 configs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def normalized_rope_parameters(config: dict) -> dict | None:
    if config.get("model_type") != "olmo3":
        return None

    rope_scaling = config.get("rope_scaling")
    rope_theta = config.get("rope_theta")
    if not isinstance(rope_scaling, dict) or rope_theta is None:
        raise ValueError("OLMo-3 config is missing rope_scaling or rope_theta")

    full_attention = dict(rope_scaling)
    full_attention["rope_theta"] = rope_theta
    return {
        **full_attention,
        "full_attention": full_attention,
        "sliding_attention": {
            "rope_type": "default",
            "rope_theta": rope_theta,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()

    changed = 0
    for path in sorted(args.root.rglob("config.json")):
        config = json.loads(path.read_text())
        rope_parameters = normalized_rope_parameters(config)
        if rope_parameters is None or config.get("rope_parameters") == rope_parameters:
            continue

        backup = path.with_name("config.json.pre-vllm-rope-fix.bak")
        if not backup.exists():
            backup.write_text(path.read_text())

        config["rope_parameters"] = rope_parameters
        temporary = path.with_name("config.json.tmp")
        temporary.write_text(json.dumps(config, indent=2) + "\n")
        temporary.replace(path)
        changed += 1
        print(path)

    print(f"Updated {changed} OLMo-3 config file(s).")


if __name__ == "__main__":
    main()
