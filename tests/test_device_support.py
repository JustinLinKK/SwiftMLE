"""CPU-only regression checks for HWKD device identity and prompt routing."""
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

if find_spec("hwkg") is not None:  # Standalone component
    from hwkg.device_support import architecture, backend, capability, runtime_label
    from hwkg.exploration_policy import guidance
else:  # SwiftMLE submodule
    from HWKD.hwkg.device_support import architecture, backend, capability, runtime_label
    from HWKD.hwkg.exploration_policy import guidance


@pytest.mark.parametrize("name,major,minor", [
    ("NVIDIA A10", 8, 6), ("NVIDIA A100-SXM4-80GB", 8, 0), ("NVIDIA GeForce RTX 5080", 12, 0),
])
def test_cuda_name_alias_matches_device_without_legacy_field(name, major, minor):
    props = dict(name=name, major=major, minor=minor)
    plain = SimpleNamespace(**props)
    alias = SimpleNamespace(**props, gcnArchName=name)
    runtime = dict(cuda="13.0", backend="cuda", hip=None)
    assert backend(alias) == backend(plain) == "cuda"
    assert backend(alias, runtime) == "cuda"
    assert architecture(alias) == architecture(plain) == f"sm_{major}{minor}"
    assert capability(alias) == f"{major}.{minor}"
    assert runtime_label(alias, runtime) == "CUDA13.0"


def test_a10_draft_uses_real_architecture_and_runtime_gates():
    gpu = SimpleNamespace(name="NVIDIA A10", major=8, minor=6, gcnArchName="NVIDIA A10",
                          total_memory=22640 * 1024**2)
    runtime = dict(backend="cuda", hip=None, cuda="13.0", torch="2.14.1+cu130",
                   amp_api=True, bf16_supported=True, grad_scaler_api=True)
    edges = {name: {"properties": {"verified": True, "support_level": "supported"}}
             for name in ("feat:amp", "feat:bf16")}
    text, meta = guidance("draft", "", gpu, edges, runtime, phase="planner",
                          parent_execution_succeeded=None)
    assert "NVIDIA A10 sm_86" in text and "CUDA13.0" in text and "ROCm" not in text
    assert meta["hardware_fact_values"]["backend"] == "cuda"
    assert "feat:bf16" in meta["selected_feature_ids"]
    assert not meta["measurements_verified"] and not meta["end_to_end_gain_verified"]


@pytest.mark.parametrize("raw,expected", [("gfx1100", "gfx1100"), ("gfx90a:sramecc+:xnack-", "gfx90a")])
def test_genuine_rocm_targets_keep_their_identity(raw, expected):
    gpu = SimpleNamespace(name="AMD GPU", gcnArchName=raw, major=0, minor=0)
    assert backend(gpu) == "rocm"
    assert architecture(gpu) == capability(gpu) == expected
    assert runtime_label(gpu, {"hip": "7.2", "cuda": None}) == "ROCm7.2"


def test_hip_keeps_precedence_with_missing_or_malformed_target():
    for props in ({}, {"gcnArchName": "gfx??"}, {"gcnArchName": "gfx1100 bad"}):
        gpu = SimpleNamespace(name="AMD GPU", **props)
        assert backend(gpu, {"hip": "7.2"}) == "rocm"
        assert architecture(gpu) == "unknown"
    assert backend(SimpleNamespace(), {"backend": "rocm"}) == "rocm"


def test_name_alone_does_not_supply_compute_capability():
    gpu = SimpleNamespace(name="NVIDIA A10", gcnArchName="NVIDIA A10")
    assert architecture(gpu) == "unknown"
