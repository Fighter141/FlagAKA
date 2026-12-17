"""Canonical registry for the 4 target domestic AI chip backends and FlagGems mappings.

Unifies:
  1. FlagGems runtime backend naming (`src/flag_gems/runtime/backend/_<flaggems_vendor>`)
  2. PyTorch device namespaces & optional extension imports (`torch_npu`, `torch_xmlir`, `torch_mlu`, SAIL `cuda`)
  3. Worker hardware-isolation environment variables (eliminating hardcoded `CUDA_VISIBLE_DEVICES`)
  4. AKA `gpu-wiki` vendor/architecture/product addressing
  5. FlagOS-OP device profile names
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class DomesticVendorSpec:
    """Complete hardware, runtime, and repository specification for one domestic chip family."""

    canonical_id: str
    display_name: str
    flaggems_vendor: str
    wiki_vendor: str
    default_arch: str
    supported_archs: Tuple[str, ...]
    products: Tuple[str, ...]
    device_name: str
    torch_import: Optional[str]
    visible_device_envs: Tuple[str, ...]
    device_query_cmd: str
    dispatch_keys: Tuple[str, ...]
    triton_extra_name: Optional[str] = None
    tle_enabled: bool = False
    fp64_enabled: bool = False
    fp8_enabled: bool = False
    flagos_op_profile: str = ""
    arch_family: str = ""
    extra_runtime_envs: Dict[str, str] = field(default_factory=dict)

    @property
    def flaggems_backend_dirname(self) -> str:
        return f"_{self.flaggems_vendor}"


FOUR_DOMESTIC_VENDORS: Dict[str, DomesticVendorSpec] = {
    "ascend": DomesticVendorSpec(
        canonical_id="ascend",
        display_name="Huawei Ascend NPU (昇腾)",
        flaggems_vendor="ascend",
        wiki_vendor="ascend",
        default_arch="ascend910b",
        supported_archs=("ascend910b", "ascend950"),
        products=("ascend910b", "ascend950"),
        device_name="npu",
        torch_import="torch_npu",
        visible_device_envs=("ASCEND_RT_VISIBLE_DEVICES",),
        device_query_cmd="npu-smi info",
        dispatch_keys=("PrivateUse1", "AutogradPrivateUse1"),
        triton_extra_name="ascend",
        tle_enabled=False,
        fp64_enabled=False,
        fp8_enabled=False,
        flagos_op_profile="ascend910",
        arch_family="dsa-cube-vector-ub",
        extra_runtime_envs={"GEMS_VENDOR": "ascend"},
    ),
    "kunlunxin": DomesticVendorSpec(
        canonical_id="kunlunxin",
        display_name="Kunlunxin XPU (昆仑芯 P800)",
        flaggems_vendor="kunlunxin",
        wiki_vendor="kunlunxin",
        default_arch="xpu-p800",
        supported_archs=("xpu-p800",),
        products=("p800",),
        device_name="cuda",
        torch_import="torch_xmlir",
        visible_device_envs=("XPU_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"),
        device_query_cmd="xpu-smi",
        dispatch_keys=("CUDA", "AutogradCUDA"),
        triton_extra_name="xpu",
        tle_enabled=False,
        fp64_enabled=False,
        fp8_enabled=False,
        flagos_op_profile="p800-kunlunxin",
        arch_family="xpu-cluster-xmlir",
        extra_runtime_envs={"GEMS_VENDOR": "kunlunxin"},
    ),
    "cambricon": DomesticVendorSpec(
        canonical_id="cambricon",
        display_name="Cambricon MLU (寒武纪 MLU590)",
        flaggems_vendor="cambricon",
        wiki_vendor="cambricon",
        default_arch="mlu590",
        supported_archs=("mlu590",),
        products=("mlu590",),
        device_name="mlu",
        torch_import="torch_mlu",
        visible_device_envs=("MLU_VISIBLE_DEVICES",),
        device_query_cmd="cnmon",
        dispatch_keys=("PrivateUse1", "AutogradPrivateUse1"),
        triton_extra_name=None,
        tle_enabled=False,
        fp64_enabled=False,
        fp8_enabled=False,
        flagos_op_profile="mlu590",
        arch_family="simd-cluster-nram",
        extra_runtime_envs={"GEMS_VENDOR": "cambricon"},
    ),
    "thead": DomesticVendorSpec(
        canonical_id="thead",
        display_name="T-Head Zhenwu PPU (平头哥真武 PPU)",
        flaggems_vendor="thead",
        wiki_vendor="ppu",
        default_arch="zw810e",
        supported_archs=("zw810e", "zwm890p"),
        products=("zw810e", "zwm890p"),
        device_name="cuda",
        torch_import=None,
        visible_device_envs=("CUDA_VISIBLE_DEVICES",),
        device_query_cmd="ppu-smi",
        dispatch_keys=("CUDA", "AutogradCUDA"),
        triton_extra_name=None,
        tle_enabled=True,
        fp64_enabled=True,
        fp8_enabled=True,
        flagos_op_profile="thead-ppu",
        arch_family="simt-sail-ppu",
        extra_runtime_envs={"GEMS_VENDOR": "thead", "PPU_SDK": "1"},
    ),
}

VENDOR_ALIASES: Dict[str, str] = {
    "ascend": "ascend",
    "_ascend": "ascend",
    "npu": "ascend",
    "huawei": "ascend",
    "cann": "ascend",
    "ascend910": "ascend",
    "ascend910b": "ascend",
    "ascend950": "ascend",
    "kunlunxin": "kunlunxin",
    "_kunlunxin": "kunlunxin",
    "xpu": "kunlunxin",
    "p800": "kunlunxin",
    "p800-kunlunxin": "kunlunxin",
    "xmlir": "kunlunxin",
    "cambricon": "cambricon",
    "_cambricon": "cambricon",
    "mlu": "cambricon",
    "mlu590": "cambricon",
    "thead": "thead",
    "_thead": "thead",
    "ppu": "thead",
    "t-head": "thead",
    "thead-ppu": "thead",
    "zw810e": "thead",
    "zwm890p": "thead",
    "zhenwu": "thead",
}


def resolve_vendor(name: str) -> DomesticVendorSpec:
    """Resolve any vendor, device, or product alias to its canonical DomesticVendorSpec."""
    key = name.strip().lower().replace("_", "-")
    raw_key = name.strip().lower()
    canonical = VENDOR_ALIASES.get(raw_key) or VENDOR_ALIASES.get(key)
    if not canonical or canonical not in FOUR_DOMESTIC_VENDORS:
        supported = ", ".join(sorted(FOUR_DOMESTIC_VENDORS))
        raise KeyError(f"Unsupported vendor alias {name!r}; primary 4 domestic targets: {supported}")
    return FOUR_DOMESTIC_VENDORS[canonical]


def list_target_vendors() -> Tuple[DomesticVendorSpec, ...]:
    """Return the 4 primary domestic hardware specifications in deterministic order."""
    return tuple(FOUR_DOMESTIC_VENDORS[k] for k in ("ascend", "kunlunxin", "cambricon", "thead"))
