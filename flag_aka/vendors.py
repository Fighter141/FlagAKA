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
        display_name="Huawei Ascend NPU (昇腾 910B / 910C / 950)",
        flaggems_vendor="ascend",
        wiki_vendor="ascend",
        default_arch="ascend910c",
        supported_archs=("ascend910b", "ascend910c", "ascend950", "ascend310p"),
        products=("ascend910c", "ascend910b", "ascend950", "ascend950dt", "ascend310p"),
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
    "ascend910b1": "ascend",
    "ascend910b2": "ascend",
    "ascend910b2c": "ascend",
    "ascend910b3": "ascend",
    "ascend910b4": "ascend",
    "910b": "ascend",
    "atlas-a2": "ascend",
    "atlasa2": "ascend",
    "ascend910c": "ascend",
    "910c": "ascend",
    "atlas-a3": "ascend",
    "atlasa3": "ascend",
    "ascend910-9392": "ascend",
    "ascend910-9391": "ascend",
    "ascend910-9382": "ascend",
    "ascend910-9381": "ascend",
    "ascend910-9372": "ascend",
    "ascend910-9362": "ascend",
    "ascend950": "ascend",
    "ascend950pr": "ascend",
    "ascend950dt": "ascend",
    "950": "ascend",
    "950pr": "ascend",
    "950dt": "ascend",
    "atlas-a5": "ascend",
    "atlasa5": "ascend",
    "ascend310p": "ascend",
    "ascend310p3": "ascend",
    "310p": "ascend",
    "atlas-300i-duo": "ascend",
    "kunlunxin": "kunlunxin",
    "_kunlunxin": "kunlunxin",
    "xpu": "kunlunxin",
    "xpu-p800": "kunlunxin",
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
    "zw890": "thead",
    "zhenwu": "thead",
}


def resolve_ascend_arch(soc_or_alias: Optional[str]) -> Tuple[str, str]:
    """Resolve an Ascend SoC string (`Ascend910_9391`, `Ascend910B3`, `Ascend950DT_9582`, `310P`) to `(arch, product)`."""
    if not soc_or_alias:
        spec = FOUR_DOMESTIC_VENDORS["ascend"]
        return spec.default_arch, spec.products[0]
    tok = soc_or_alias.strip().lower().replace("_", "-")
    compact = tok.replace("-", "")
    if any(k in compact for k in ("91093", "910c", "atlasa3", "800ta3", "d803")) or tok == "a3":
        return "ascend910c", "ascend910c"
    if any(k in compact for k in ("910b", "atlasa2", "800ta2", "d802")) or tok in ("a2", "ascend910"):
        return "ascend910b", "ascend910b"
    if "950dt" in compact:
        return "ascend950", "ascend950dt"
    if any(k in compact for k in ("950", "91095", "atlasa5", "dav3510", "arch35")) or tok == "a5":
        return "ascend950", "ascend950"
    if any(k in compact for k in ("310p", "300iduo", "dav2002", "davm200", "d500")):
        return "ascend310p", "ascend310p"
    spec = FOUR_DOMESTIC_VENDORS["ascend"]
    return spec.default_arch, spec.products[0]


def resolve_vendor(name: str) -> DomesticVendorSpec:
    """Resolve any vendor, device, SoC string, or product alias to its canonical DomesticVendorSpec."""
    key = name.strip().lower().replace("_", "-")
    raw_key = name.strip().lower()
    canonical = VENDOR_ALIASES.get(raw_key) or VENDOR_ALIASES.get(key)
    if not canonical:
        if key.startswith(("ascend910-93", "ascend910b", "ascend950", "ascend310p")):
            canonical = "ascend"
    if not canonical or canonical not in FOUR_DOMESTIC_VENDORS:
        supported = ", ".join(sorted(FOUR_DOMESTIC_VENDORS))
        raise KeyError(f"Unsupported vendor alias {name!r}; primary 4 domestic targets: {supported}")
    return FOUR_DOMESTIC_VENDORS[canonical]


def resolve_vendor_arch(vendor_or_alias: str, arch: Optional[str] = None) -> Tuple[DomesticVendorSpec, str, str]:
    """Resolve `(vendor_or_alias, optional_arch)` into `(DomesticVendorSpec, canonical_arch, canonical_product)`."""
    spec = resolve_vendor(vendor_or_alias)
    target_token = arch or vendor_or_alias
    if spec.canonical_id == "ascend":
        arch_id, prod_id = resolve_ascend_arch(target_token)
        return spec, arch_id, prod_id
    tok = target_token.strip().lower().replace("_", "-")
    if spec.canonical_id == "thead":
        if tok in ("zwm890p", "zw890"):
            return spec, "zwm890p", "zwm890p"
        return spec, "zw810e", "zw810e"
    if spec.canonical_id == "kunlunxin":
        return spec, "xpu-p800", "p800"
    if spec.canonical_id == "cambricon":
        return spec, "mlu590", "mlu590"
    return spec, spec.default_arch, spec.products[0]


def list_target_vendors() -> Tuple[DomesticVendorSpec, ...]:
    """Return the 4 primary domestic hardware specifications in deterministic order."""
    return tuple(FOUR_DOMESTIC_VENDORS[k] for k in ("ascend", "kunlunxin", "cambricon", "thead"))
