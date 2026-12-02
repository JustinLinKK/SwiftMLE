"""Bounded CPU-only capture and inference for the released A10G student.

This process executes trusted library model factories, never generated agent
source. Its graph is explicitly backbone-only and cannot certify script time.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import resource
import sys


def _verified_three_gib_unet_profile(request: dict) -> bool:
    """Only exact UW proxies measured within a 3-GiB hard cgroup."""
    return (
        request.get("hardware") == "A10G"
        and request.get("scope") == "trusted_unet_proxy"
        and (
            request.get("model_name"), request.get("input_shape"), request.get("proxy")
        ) in (
            (
                "trusted_unet_d3_b32_i1_o3", [32, 1, 128, 128],
                {"depth": 3, "base_channels": 32, "in_channels": 1, "out_channels": 3},
            ),
            (
                "trusted_unet_d3_b24_i1_o3", [16, 1, 192, 192],
                {"depth": 3, "base_channels": 24, "in_channels": 1, "out_channels": 3},
            ),
            (
                "trusted_unet_d4_b16_i1_o3", [16, 1, 192, 192],
                {"depth": 4, "base_channels": 16, "in_channels": 1, "out_channels": 3},
            ),
            (
                "trusted_unet_d4_b16_i1_o3", [16, 1, 160, 160],
                {"depth": 4, "base_channels": 16, "in_channels": 1, "out_channels": 3},
            ),
            (
                "trusted_unet_d4_b16_i3_o3", [8, 3, 160, 160],
                {"depth": 4, "base_channels": 16, "in_channels": 3, "out_channels": 3},
            ),
            (
                "trusted_unet_d4_b20_i1_o3", [24, 1, 192, 192],
                {"depth": 4, "base_channels": 20, "in_channels": 1, "out_channels": 3},
            ),
        )
        and request.get("precision") == "fp32_ieee"
    )


def _limit_memory(request: dict | None = None) -> None:
    import psutil

    available = psutil.virtual_memory().available
    minimum_data_limit = 2 * 1024**3
    if available < int(2.5 * 1024**3):
        raise MemoryError("too little available memory for A10G CPU graph capture")
    limit = min(8 * 1024**3, max(minimum_data_limit, int(available * 0.5)))
    try:
        cgroup_max = int(Path("/sys/fs/cgroup/memory.max").read_text().strip())
        cgroup_current = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
    except (OSError, ValueError):
        cgroup_max = 0
        cgroup_current = 0
    if cgroup_max:
        headroom = max(0, cgroup_max - cgroup_current)
        if (
            request is not None
            and _verified_three_gib_unet_profile(request)
            and available >= 4 * 1024**3
            and 2.5 * 1024**3 <= headroom
            and cgroup_max <= 3 * 1024**3
        ):
            # The cgroup itself supplies the hard resident limit.  RLIMIT_DATA
            # counts transient allocations and rejects these exact measured
            # profiles even when they fit the hard cgroup. Other profiles
            # retain the additional limit until separately measured.
            return
        limit = min(limit, int(headroom * 0.75))
    if limit < minimum_data_limit:
        raise MemoryError("too little available memory for A10G CPU graph capture")
    # PyTorch reserves large virtual address ranges that are not resident.
    # RLIMIT_AS rejects them even when the process fits in the memory budget.
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))


def _model_from_request(request: dict, torch):
    name = request["model_name"]
    if request["scope"] == "timm_backbone_only":
        import timm

        model = timm.create_model(
            name, pretrained=False,
            **({"features_only": True} if request["features_only"] else {"num_classes": 0}),
        )
    elif request["scope"] == "torchvision_backbone_only":
        from torchvision import models

        model = models.get_model(name, weights=None)
        if hasattr(model, "classifier"):
            model.classifier = torch.nn.Identity()
        if hasattr(model, "fc"):
            model.fc = torch.nn.Identity()
    elif request["scope"] == "trusted_unet_proxy":
        proxy = request.get("proxy")
        if not isinstance(proxy, dict) or set(proxy) != {
            "depth", "base_channels", "in_channels", "out_channels",
        } or any(type(value) is not int for value in proxy.values()):
            raise ValueError("invalid trusted U-Net proxy")
        depth = proxy["depth"]
        base = proxy["base_channels"]
        in_channels = proxy["in_channels"]
        out_channels = proxy["out_channels"]
        shape = request["input_shape"]
        if (
            depth not in {3, 4} or not 8 <= base <= 64
            or in_channels not in {1, 3} or not 1 <= out_channels <= 8
            or shape[1] != in_channels or any(side % (2**depth) for side in shape[2:])
            or name != f"trusted_unet_d{depth}_b{base}_i{in_channels}_o{out_channels}"
        ):
            raise ValueError("trusted U-Net proxy identity or shape does not match")

        class ConvBlock(torch.nn.Module):
            def __init__(self, input_channels: int, output_channels: int):
                super().__init__()
                self.layers = torch.nn.Sequential(
                    torch.nn.Conv2d(input_channels, output_channels, 3, padding=1),
                    torch.nn.BatchNorm2d(output_channels),
                    torch.nn.ReLU(),
                    torch.nn.Conv2d(output_channels, output_channels, 3, padding=1),
                    torch.nn.BatchNorm2d(output_channels),
                    torch.nn.ReLU(),
                )

            def forward(self, inputs):
                return self.layers(inputs)

        class TrustedUNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                widths = [base * 2**level for level in range(depth + 1)]
                self.down = torch.nn.ModuleList(
                    ConvBlock(in_channels if level == 0 else widths[level - 1], widths[level])
                    for level in range(depth)
                )
                self.pool = torch.nn.MaxPool2d(2)
                self.bottleneck = ConvBlock(widths[depth - 1], widths[depth])
                self.up = torch.nn.ModuleList(
                    torch.nn.ConvTranspose2d(widths[level + 1], widths[level], 2, 2)
                    for level in range(depth - 1, -1, -1)
                )
                self.decode = torch.nn.ModuleList(
                    ConvBlock(widths[level] * 2, widths[level])
                    for level in range(depth - 1, -1, -1)
                )
                self.output = torch.nn.Conv2d(base, out_channels, 1)

            def forward(self, inputs):
                skips = []
                value = inputs
                for block in self.down:
                    value = block(value)
                    skips.append(value)
                    value = self.pool(value)
                value = self.bottleneck(value)
                for up, decode, skip in zip(self.up, self.decode, reversed(skips), strict=True):
                    value = decode(torch.cat((up(value), skip), dim=1))
                return self.output(value)

        model = TrustedUNet()
    else:
        raise ValueError("unsupported trusted backbone library")

    class FeatureLossModel(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, inputs):
            outputs = self.backbone(inputs)
            if isinstance(outputs, torch.Tensor):
                return outputs
            if isinstance(outputs, (list, tuple)) and outputs and all(
                isinstance(item, torch.Tensor) for item in outputs
            ):
                return sum(item.float().square().mean() for item in outputs)
            raise ValueError("backbone emitted unsupported output")

    return FeatureLossModel(model)


def predict(request: dict) -> dict[str, float | str]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("A10G student worker requires an empty CUDA-visible device list")
    if request.get("hardware") != "A10G":
        raise ValueError("A10G model cannot score a different hardware target")
    shape = request["input_shape"]
    if (
        not isinstance(shape, list) or len(shape) != 4
        or any(type(value) is not int or value < 1 for value in shape)
        or math.prod(shape) > 1_500_000
    ):
        raise ValueError("invalid or oversized input shape")
    _limit_memory(request)
    import torch

    torch.set_num_threads(1)
    release = Path(request["release_root"]).resolve(strict=True)
    distribution = release / "distribution"
    sys.path.insert(0, str(distribution))
    from portable.teachers import load_base

    base = load_base()
    from perfseer_v32.capture import capture
    from perfseer_v32.features import build_features
    from perfseer_v3.features import apply_normalization
    from student_training.runtime.student import pack_batch

    model = _model_from_request(request, torch)
    precision = request["precision"]
    training = {
        "version": "perfseer_v31_training_config_v1",
        "microbatch_size": shape[0],
        "gradient_accumulation_steps": 1,
        "precision": "fp32_ieee" if precision == "fp32" else precision,
        "optimizer": {"name": "adam", "learning_rate": 0.001},
        "scheduler": {"name": "none"},
        "backend": "cuda_eager",
        "loss": "mse_to_zero",
        "steps_per_epoch": 1,
        "total_epochs": 1,
        "unavailable_settings": ["whole_script_runtime", "decoder", "data_loading"],
    }
    torch.manual_seed(0)
    inputs = torch.zeros(shape, dtype=torch.float32)
    design, _audit = capture(
        model, (inputs,), None, None, training,
        architecture_key=f"lightning-backbone-{request['model_name']}",
    )
    architecture = torch.load(
        distribution / "portable" / "architecture.pt",
        weights_only=False, map_location="cpu",
    )
    features = apply_normalization(
        build_features(design).training,
        architecture["source_normalization"],
    )
    batch = base.to_batch([features], torch.tensor([0]), "cpu")
    artifact = release / "selected" / "S_A10G" / "student.ts"
    student = torch.jit.load(str(artifact), map_location="cpu").eval()
    with torch.no_grad(), base.deterministic_evaluation():
        output = student(*pack_batch(batch, torch.tensor([1.0])))["prediction"]
    if output.shape != (1, 6) or not torch.isfinite(output).all():
        raise FloatingPointError("A10G student returned invalid targets")
    if torch.cuda.is_initialized():
        raise AssertionError("CPU inference initialized CUDA")
    return {
        **dict(zip(base.TARGET_NAMES, map(float, output[0].tolist()), strict=True)),
        "hardware": "A10G", "scope": request["scope"],
    }


def main() -> None:
    request = json.load(sys.stdin)
    print(json.dumps(predict(request), sort_keys=True))


if __name__ == "__main__":
    main()
