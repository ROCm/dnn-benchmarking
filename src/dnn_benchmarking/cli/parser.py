# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""CLI argument parsing for dnn-benchmarking."""

import argparse
import importlib.metadata
import math
import re
from dataclasses import dataclass, fields
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, NoReturn, Optional

from ..common.engine_ids import engine_name_id
from ..config.benchmark_config import (
    CACHE_MODE_CHOICES,
    INPUT_RECIPE_CHOICES,
    PMC_SET_CHOICES,
    RUNTIME_VARIANTS,
    MetricsConfig,
    PyTorchSdpaBackendName,
    ReferencePrecision,
    ReferenceProviderName,
    RuntimeName,
    SuiteConfig,
    ValidationConfig,
    parse_runtimes,
)


class ConfigKind(str, Enum):
    """Config-file value normalization strategies."""

    SCALAR = "scalar"
    CHOICE = "choice"
    PATH = "path"
    PATH_LIST = "path_list"
    PATH_OR_PATH_LIST = "path_or_path_list"
    STRING_LIST = "string_list"


@dataclass(frozen=True)
class CliOption:
    """Single source of truth for one public CLI option."""

    flags: tuple[str, ...]
    help: str
    dest: str
    group: str
    default: Any = None
    parser_type: Optional[Callable[[Any], Any]] = None
    action: Any = None
    nargs: Any = None
    metavar: Optional[str] = None
    choices: Optional[tuple[str, ...]] = None
    config_key: Optional[str] = None
    config_kind: Optional[ConfigKind] = None
    config_type: Optional[type] = None
    config_optional: bool = False

    def __post_init__(self) -> None:
        if (self.config_key is None) != (self.config_kind is None):
            raise ValueError(
                f"{self.dest}: config_key and config_kind must be set together"
            )
        if self.config_kind in {ConfigKind.SCALAR, ConfigKind.CHOICE}:
            if self.config_type is None:
                raise ValueError(
                    f"{self.dest}: {self.config_kind.value} requires config_type"
                )
        if self.config_kind is ConfigKind.CHOICE and self.choices is None:
            raise ValueError(f"{self.dest}: choice config fields require choices")

    @property
    def is_configurable(self) -> bool:
        return self.config_key is not None


def _default(cls: type, name: str) -> Any:
    """Return a dataclass field default (enum members as their string value)."""
    value = next(f for f in fields(cls) if f.name == name).default
    return value.value if isinstance(value, Enum) else value


def _values(enum_cls: type[Enum]) -> tuple[str, ...]:
    return tuple(member.value for member in enum_cls)


def _at_least(kind: type, minimum: float) -> Callable[[Any], Any]:
    """argparse ``type=`` converter that rejects values below ``minimum``.

    NaN and inf are rejected too: ``diff > nan`` is never true, so a NaN
    tolerance would pass every comparison.
    """

    def convert(text: Any) -> Any:
        try:
            value = kind(text)
        except (TypeError, ValueError):
            raise argparse.ArgumentTypeError(
                f"expected {kind.__name__}, got {text!r}"
            ) from None
        if not (math.isfinite(value) and value >= minimum):
            raise argparse.ArgumentTypeError(f"must be >= {minimum}, got {value}")
        return value

    return convert


_UINT64 = 1 << 64
_INT64_MIN = -(1 << 63)


def _signed64(value: int, token: str) -> int:
    """Wrap an unsigned 64-bit engine ID to the signed int64 hipDNN uses."""
    if not _INT64_MIN <= value < _UINT64:
        raise argparse.ArgumentTypeError(f"engine ID {token!r} is outside 64 bits")
    return value - _UINT64 if value >= 1 << 63 else value


#: Engine names parse_engine_id hashed, by ID, so an error about an engine no
#: plugin provides can show the name the user typed.
TYPED_ENGINE_NAMES: Dict[int, str] = {}


def parse_engine_id(token: str) -> int:
    """Parse one engine as a decimal ID, a 0x hex ID, or an engine name.

    Any other token is a name, as in hipDNN's engineNameOrIdToId (names such
    as ``hipkernel:ConvFwd`` contain ``:``). Names resolve to FNV-1a-64 of the
    exact (case-sensitive) name. Hex and names above 2**63 wrap to signed
    int64, matching hipDNN's engine IDs.
    """
    text = token.strip()
    if re.fullmatch(r"[+-]?\d+", text):
        return _signed64(int(text), token)
    if re.fullmatch(r"0[xX][0-9a-fA-F]+", text):
        return _signed64(int(text, 16), token)
    engine_id = engine_name_id(text)
    TYPED_ENGINE_NAMES[engine_id] = text
    return engine_id


def parse_engine_selector(token: str) -> int | str:
    """Parse an exact engine ID or preserve a case-sensitive glob."""
    text = token.strip()
    if not text:
        raise argparse.ArgumentTypeError("requires a non-empty engine selector")
    if not any(char in text for char in "*?["):
        return parse_engine_id(text)

    start = text.find("[")
    while start != -1:
        first = start + 1
        if text[first : first + 1] == "!":
            first += 1
        if text[first : first + 1] == "]":
            first += 1
        end = text.find("]", first)
        if end == -1:
            raise argparse.ArgumentTypeError(f"invalid engine glob {text!r}")
        start = text.find("[", end + 1)
    return text


def _parse_engine_list(s: str) -> List[int | str]:
    """Parse an ordered comma list of engine selectors."""
    parts = [p for p in (p.strip() for p in s.split(",")) if p]
    if not parts:
        raise argparse.ArgumentTypeError("requires at least one engine")
    return [parse_engine_selector(p) for p in parts]


def _parse_plugin_path_list(s: str) -> List[Path]:
    """Parse --plugin-path as a comma list of plugin directories or library files."""
    parts = [p for p in (p.strip() for p in s.split(",")) if p]
    if not parts:
        raise argparse.ArgumentTypeError("requires at least one path")
    return [Path(p) for p in parts]


def _parse_runtime_list(s: str) -> str:
    """Validate ``--runtime`` (one runtime or a comma list); keep the text."""
    try:
        parse_runtimes(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return s


def _synthetic_filter(text: str, *, kind: str) -> tuple[str, ...]:
    from ..execution.synthetic_kernels import OPERATIONS, SIZES, parse_filter

    try:
        return parse_filter(text, OPERATIONS if kind == "op" else SIZES)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _parse_tag(s: str) -> str:
    """Validate one ``--tag KEY=VALUE`` term; return it as lowercase ``key=value``."""
    from ..graph.store import parse_tag

    try:
        key, value = parse_tag(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return f"{key}={value}"


def _parse_knob_value(raw: str) -> Any:
    """Parse a knob value string as int, float, or str."""
    text = raw.strip()
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    try:
        value = float(text)
        if math.isfinite(value):
            return value
    except ValueError:
        pass
    return text


def parse_knob_list(s: str) -> Dict[str, Any]:
    """Parse ``--knob`` as a comma list of ``KEY=VALUE`` pairs."""
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("requires at least one KEY=VALUE pair")
    knobs: Dict[str, Any] = {}
    for part in parts:
        if "=" not in part:
            raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {part!r}")
        key, raw = part.split("=", 1)
        key = key.strip()
        if not key:
            raise argparse.ArgumentTypeError(f"empty knob name in {part!r}")
        knobs[key] = _parse_knob_value(raw)
    return knobs


def _bool_option(
    flags: tuple[str, ...], dest: str, group: str, cls: type, field: str, help: str
) -> CliOption:
    return CliOption(
        flags=flags,
        dest=dest,
        group=group,
        action=argparse.BooleanOptionalAction,
        default=_default(cls, field),
        help=help,
        config_key=dest,
        config_kind=ConfigKind.SCALAR,
        config_type=bool,
    )


def _choice_option(
    flags: tuple[str, ...],
    dest: str,
    group: str,
    choices: tuple[str, ...],
    default: Any,
    help: str,
    *,
    optional: bool = False,
) -> CliOption:
    return CliOption(
        flags=flags,
        dest=dest,
        group=group,
        parser_type=str,
        choices=choices,
        default=default,
        help=help,
        config_key=dest,
        config_kind=ConfigKind.CHOICE,
        config_type=str,
        config_optional=optional,
    )


CLI_OPTIONS: tuple[CliOption, ...] = (
    # Input
    CliOption(
        flags=("--graph", "-g"),
        dest="graph",
        group="Input",
        nargs="+",
        metavar="PATH",
        help="graph JSON files, directories, globs, tarballs "
        "(.tar, .tar.gz, .tgz, .tar.bz2, .tar.xz) or graph store prefixes "
        "(s3://BUCKET/PREFIX/, copied to a local cache)",
        config_key="graphs",
        config_kind=ConfigKind.PATH_LIST,
    ),
    CliOption(
        flags=("--tag",),
        dest="tag",
        group="Input",
        parser_type=_parse_tag,
        action="append",
        metavar="KEY=VALUE",
        help="run only graphs whose metadata has this tag; repeatable: "
        "AND across keys, OR within a key",
        config_key="tags",
        config_kind=ConfigKind.STRING_LIST,
    ),
    CliOption(
        flags=("--config",),
        dest="config",
        group="Input",
        parser_type=Path,
        metavar="PATH",
        help="TOML recipe; explicit CLI flags override its values",
    ),
    # Run
    CliOption(
        flags=("--warmup", "-w"),
        dest="warmup",
        group="Run",
        parser_type=_at_least(int, 0),
        default=_default(SuiteConfig, "warmup_iters"),
        metavar="N",
        help="untimed warmup launches per engine",
        config_key="warmup",
        config_kind=ConfigKind.SCALAR,
        config_type=int,
    ),
    CliOption(
        flags=("--iters", "-i"),
        dest="iters",
        group="Run",
        parser_type=_at_least(int, 1),
        default=_default(SuiteConfig, "benchmark_iters"),
        metavar="N",
        help="minimum timed iterations unless --iteration-budget-ms shortens the loop",
        config_key="iters",
        config_kind=ConfigKind.SCALAR,
        config_type=int,
    ),
    CliOption(
        flags=("--min-time-ms",),
        dest="min_time_ms",
        group="Run",
        parser_type=_at_least(float, 0),
        default=_default(SuiteConfig, "min_time_ms"),
        metavar="MS",
        help="keep timing until summed kernel time reaches MS (0 = no minimum time)",
        config_key="min_time_ms",
        config_kind=ConfigKind.SCALAR,
        config_type=float,
    ),
    CliOption(
        flags=("--iteration-budget-ms",),
        dest="iteration_budget_ms",
        group="Run",
        parser_type=_at_least(int, 0),
        default=_default(SuiteConfig, "iteration_budget_ms"),
        metavar="MS",
        help="shorten long warmup and sampling phases separately after MS of GPU "
        "time (0 = off; early stop after at least 10 warmups or 30 samples, block 1)",
        config_key="iteration_budget_ms",
        config_kind=ConfigKind.SCALAR,
        config_type=int,
    ),
    _choice_option(
        ("--cache-mode",),
        "cache_mode",
        "Run",
        CACHE_MODE_CHOICES,
        _default(SuiteConfig, "cache_mode"),
        "GPU L2/MALL: warm keeps them; cold runs a read-only capacity sweep "
        "before each timed iteration; rotate cycles independent I/O buffer sets "
        "(works with --timing-block)",
    ),
    CliOption(
        flags=("--rotate-buffers",),
        dest="rotate_buffers",
        group="Run",
        parser_type=_at_least(int, 0),
        default=_default(SuiteConfig, "rotate_buffers"),
        metavar="N",
        help="number of rotated I/O buffer sets for --cache-mode rotate "
        "(0 = auto-size from LLC capacity, or >= 2)",
        config_key="rotate_buffers",
        config_kind=ConfigKind.SCALAR,
        config_type=int,
    ),
    CliOption(
        flags=("--timing-block",),
        dest="timing_block",
        group="Run",
        parser_type=_at_least(int, 1),
        default=_default(SuiteConfig, "timing_block"),
        metavar="N",
        help="time N back-to-back launches per sample (rocKE block timing; 1 = per launch)",
        config_key="timing_block",
        config_kind=ConfigKind.SCALAR,
        config_type=int,
    ),
    CliOption(
        flags=("--seed", "-s"),
        dest="seed",
        group="Run",
        parser_type=int,
        default=_default(SuiteConfig, "seed"),
        metavar="SEED",
        help="random seed for input data",
        config_key="seed",
        config_kind=ConfigKind.SCALAR,
        config_type=int,
    ),
    _choice_option(
        ("--input-recipe",),
        "input_recipe",
        "Run",
        INPUT_RECIPE_CHOICES,
        _default(SuiteConfig, "input_recipe"),
        "input value distribution: centered (seeded N(0,1), signed conv, "
        "positive norm scales/variances), llm (fitted heavy-tail model-like), "
        "heavy_tail (outlier mixture), legacy (U[0,1)), zeros (diagnostic)",
    ),
    # Runtime/Selection
    CliOption(
        flags=("--runtime", "-r"),
        dest="runtime",
        group="Runtime/Selection",
        parser_type=_parse_runtime_list,
        default=_default(SuiteConfig, "runtime"),
        metavar="RUNTIMES",
        help="comma list of "
        + ", ".join([*_values(RuntimeName), *RUNTIME_VARIANTS])
        + ": hipdnn runs engine plugins; pytorch runs the graph through PyTorch; "
        "cudnn runs one cuDNN Frontend plan on NVIDIA CUDA; "
        "rocke launches rocKE kernels directly (SDPA forward today); "
        "aiter launches AITER SDPA kernels directly: the aiter:auto row "
        "(AITER's own backend selection) and one row per backend (training "
        "graphs: aiter:ck only); aiter:auto "
        "runs only the aiter:auto row. Several runtimes add their rows to each "
        "graph, for example hipdnn,rocke. synthetic runs built-in FP32 kernels "
        "without graph files and cannot be combined with other runtimes",
        config_key="runtime",
        config_kind=ConfigKind.SCALAR,
        config_type=str,
    ),
    CliOption(
        flags=("--synthetic-op",),
        dest="synthetic_op",
        group="Runtime/Selection",
        action="extend",
        parser_type=partial(_synthetic_filter, kind="op"),
        metavar="OP",
        help="select conv, matmul, sdpa, norm or batchnorm; repeat or separate with commas",
        config_key="synthetic_op",
        config_kind=ConfigKind.STRING_LIST,
    ),
    CliOption(
        flags=("--synthetic-size",),
        dest="synthetic_size",
        group="Runtime/Selection",
        action="extend",
        parser_type=partial(_synthetic_filter, kind="size"),
        metavar="SIZE",
        help="select small or large synthetic kernels; repeat or separate with commas",
        config_key="synthetic_size",
        config_kind=ConfigKind.STRING_LIST,
    ),
    CliOption(
        flags=("--engine", "-e"),
        dest="engine",
        group="Runtime/Selection",
        parser_type=_parse_engine_list,
        default=_default(SuiteConfig, "engine_filter"),
        metavar="ENGINES",
        help="comma list of engine names, decimal or 0x hex IDs, or case-sensitive "
        "globs (* and ?), run in order (default: all discovered)",
    ),
    CliOption(
        flags=("--exclude-engine",),
        dest="exclude_engine",
        group="Runtime/Selection",
        parser_type=_parse_engine_list,
        action="extend",
        default=_default(SuiteConfig, "excluded_engines"),
        metavar="ENGINES",
        help="comma list of engine names, decimal or 0x hex IDs, or case-sensitive "
        "globs (* and ?) to exclude; repeatable",
        config_key="exclude_engine",
        config_kind=ConfigKind.STRING_LIST,
    ),
    CliOption(
        flags=("--knob",),
        dest="knob",
        group="Runtime/Selection",
        parser_type=parse_knob_list,
        default=None,
        metavar="KEY=VAL[,...]",
        help="comma list of explicit hipDNN knob settings (requires --engine); "
        "validated strictly against the engine's exposed knobs",
    ),
    _bool_option(
        ("--sweep-knobs",),
        "sweep_knobs",
        "Runtime/Selection",
        SuiteConfig,
        "sweep_knobs",
        "benchmark the unpinned baseline plus every exact candidate knob tuple "
        "for each --engine (requires --engine; uses candidate enumeration or "
        "--knob-candidates)",
    ),
    CliOption(
        flags=("--knob-candidates",),
        dest="knob_candidates",
        group="Runtime/Selection",
        parser_type=Path,
        metavar="PATH",
        help="JSON file listing exact candidate knob-tuple objects for --sweep-knobs",
        config_key="knob_candidates",
        config_kind=ConfigKind.PATH,
    ),
    CliOption(
        flags=("--plugin-path",),
        dest="plugin_path",
        group="Runtime/Selection",
        parser_type=_parse_plugin_path_list,
        metavar="PATHS",
        help="plugin dir or plugin library file, or comma list matching --engine "
        "order (default: $ROCM_PATH/lib/hipdnn_plugins/engines, else the pip ROCm SDK)",
        config_key="plugin_path",
        config_kind=ConfigKind.PATH_OR_PATH_LIST,
    ),
    _bool_option(
        ("--hipdnn-default",),
        "hipdnn_default",
        "Runtime/Selection",
        SuiteConfig,
        "hipdnn_default",
        "run one backend-selected hipDNN plan instead of forcing each ranked engine",
    ),
    _bool_option(
        ("--autotune",),
        "autotune",
        "Runtime/Selection",
        SuiteConfig,
        "autotune",
        "benchmark candidate kernels on first execute and cache the winner "
        "(HIPDNN_FORCE_BENCHMARKING=1), in the tuned state of the work dir",
    ),
    CliOption(
        flags=("--benchmark-work-dir",),
        dest="benchmark_work_dir",
        group="Runtime/Selection",
        parser_type=Path,
        metavar="PATH",
        help="work dir: cache/ (compile caches), ootb/ (hipDNN cache and MIOpen "
        "user DB for untuned rows that reuse selection state) and tuned/ (the "
        "same for --autotune and --oracle tuned runs), all kept (default: "
        "$DNN_BENCH_WORKSPACE/work, else $XDG_CACHE_HOME/dnn-benchmark/work, "
        "else <tmp>/dnn-benchmark-<user>/work)",
        config_key="benchmark_work_dir",
        config_kind=ConfigKind.PATH,
    ),
    _bool_option(
        ("--raw-samples",),
        "raw_samples",
        "Runtime/Selection",
        SuiteConfig,
        "raw_samples",
        "include ordered kernel and host samples in result JSON",
    ),
    _bool_option(
        ("--pytorch-stock-env",),
        "pytorch_stock_env",
        "Runtime/Selection",
        SuiteConfig,
        "pytorch_stock_env",
        "leave PyTorch layout and experimental AOTriton switches unset",
    ),
    _bool_option(
        ("--fresh-state",),
        "fresh_state",
        "Runtime/Selection",
        SuiteConfig,
        "fresh_state",
        "start this command on a new, empty hipDNN cache and MIOpen user DB in "
        "the system temp dir, removed at exit (cold first-run numbers); "
        "--oracle tuned runs also get fresh state",
    ),
    _bool_option(
        ("--fast",),
        "fast",
        "Runtime/Selection",
        SuiteConfig,
        "fast",
        "benchmark one hipDNN engine with a warm handle, without kernel "
        "capture (requires one -e and --plugin-path naming the plugin library file)",
    ),
    _choice_option(
        ("--pytorch-sdpa-backend",),
        "pytorch_sdpa_backend",
        "Runtime/Selection",
        _values(PyTorchSdpaBackendName),
        _default(SuiteConfig, "pytorch_sdpa_backend"),
        "PyTorch SDPA category; non-default categories are strict (no fallback)",
    ),
    CliOption(
        flags=("--pytorch-rocm-fa-library",),
        dest="pytorch_rocm_fa_library",
        group="Runtime/Selection",
        parser_type=str,
        default=_default(SuiteConfig, "pytorch_rocm_fa_library"),
        metavar="LIBRARY",
        help="ROCm Flash Attention implementation passed to PyTorch "
        "(e.g. ck); accepts SDPA backends default, flash, and efficient",
        config_key="pytorch_rocm_fa_library",
        config_kind=ConfigKind.SCALAR,
        config_type=str,
    ),
    CliOption(
        flags=("--pytorch-dispatch",),
        dest="pytorch_dispatch",
        group="Runtime/Selection",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="accepted for compatibility; PyTorch dispatch is always recorded",
        config_key="pytorch_dispatch",
        config_kind=ConfigKind.SCALAR,
        config_type=bool,
    ),
    # Validation
    _choice_option(
        ("--validate",),
        "validate",
        "Validation",
        _values(ReferenceProviderName),
        _default(ValidationConfig, "provider"),
        "reference runtime for correctness checks; pytorch adds a timed "
        "reference row",
    ),
    CliOption(
        flags=("--rtol",),
        dest="rtol",
        group="Validation",
        parser_type=_at_least(float, 0),
        default=_default(ValidationConfig, "rtol"),
        metavar="TOL",
        help="relative tolerance (default: dtype-aware; alone it sets both)",
        config_key="rtol",
        config_kind=ConfigKind.SCALAR,
        config_type=float,
        config_optional=True,
    ),
    CliOption(
        flags=("--atol",),
        dest="atol",
        group="Validation",
        parser_type=_at_least(float, 0),
        default=_default(ValidationConfig, "atol"),
        metavar="TOL",
        help="absolute tolerance (default: dtype-aware; alone it sets both)",
        config_key="atol",
        config_kind=ConfigKind.SCALAR,
        config_type=float,
        config_optional=True,
    ),
    _choice_option(
        ("--reference-precision",),
        "reference_precision",
        "Validation",
        _values(ReferencePrecision),
        _default(ValidationConfig, "precision"),
        "float64 computes convolution references in float64; native uses the "
        "graph data types (the same library kernels as the engines)",
    ),
    # Comparison
    _bool_option(
        ("--oracle",),
        "oracle",
        "Comparison",
        SuiteConfig,
        "oracle",
        "also time tuned hipDNN, cuDNN and PyTorch plans in separate child "
        "processes (much slower; not with --autotune)",
    ),
    CliOption(
        flags=("--oracle-timeout",),
        dest="oracle_timeout",
        group="Comparison",
        parser_type=_at_least(int, 0),
        default=_default(SuiteConfig, "oracle_timeout_s"),
        metavar="SECONDS",
        help="timeout per tuned child or OOTB PyTorch worker request; 0 disables",
        config_key="oracle_timeout",
        config_kind=ConfigKind.SCALAR,
        config_type=int,
    ),
    # Output
    CliOption(
        flags=("--output", "-o"),
        dest="output",
        group="Output",
        parser_type=Path,
        metavar="PATH",
        help="write results to PATH (CSV when PATH ends in .csv, else JSON)",
        config_key="output",
        config_kind=ConfigKind.PATH,
    ),
    _bool_option(
        ("--compact-json",),
        "compact_json",
        "Output",
        SuiteConfig,
        "compact_json",
        "write the JSON result without whitespace (default: one-space indent)",
    ),
    _bool_option(
        ("-v", "--verbose"),
        "verbose",
        "Output",
        SuiteConfig,
        "verbose",
        "add a per-engine detail block under each graph table",
    ),
    _bool_option(
        ("-q", "--quiet"),
        "quiet",
        "Output",
        SuiteConfig,
        "quiet",
        "suppress progress lines; tables and the summary still print",
    ),
    _bool_option(
        ("--metrics",),
        "metrics",
        "Output",
        MetricsConfig,
        "basic",
        "FLOPs/IO, workspace, host and GPU snapshots at no timing cost "
        "(default: on)",
    ),
    # Profiling
    _choice_option(
        ("--pmc",),
        "pmc",
        "Profiling",
        PMC_SET_CHOICES,
        _default(MetricsConfig, "pmc_set"),
        "re-run under rocprofv3 with this counter set (~30%% extra wall time)",
        optional=True,
    ),
    _bool_option(
        ("--pmc-allow-multipass",),
        "pmc_allow_multipass",
        "Profiling",
        MetricsConfig,
        "pmc_allow_multipass",
        "allow --pmc all (multi-pass replay; can hang for minutes)",
    ),
    _bool_option(
        ("--trace",),
        "trace",
        "Profiling",
        MetricsConfig,
        "trace",
        "re-run under rocprofv3 and write a Perfetto kernel/memcpy trace",
    ),
    _bool_option(
        ("--perf",),
        "perf",
        "Profiling",
        MetricsConfig,
        "perf",
        "re-run under 'perf stat' for CPU cycles, instructions and IPC",
    ),
    _bool_option(
        ("--roofline",),
        "roofline",
        "Profiling",
        MetricsConfig,
        "roofline",
        "re-run under 'rocprof-compute --roof-only' for HBM/compute ceilings "
        "(~3 extra runs)",
    ),
    CliOption(
        flags=("--profiling-output-dir",),
        dest="profiling_output_dir",
        group="Profiling",
        parser_type=Path,
        default=_default(MetricsConfig, "profiling_output_dir"),
        metavar="DIR",
        help="profiling artefact root (default: ./profiling-output/<utc-timestamp>/)",
        config_key="profiling_output_dir",
        config_kind=ConfigKind.PATH,
    ),
    CliOption(
        flags=("--profiling-timeout",),
        dest="profiling_timeout",
        group="Profiling",
        parser_type=_at_least(int, 0),
        default=_default(MetricsConfig, "profiling_timeout_s"),
        metavar="SECONDS",
        help="timeout per profiler subprocess; 0 disables",
        config_key="profiling_timeout",
        config_kind=ConfigKind.SCALAR,
        config_type=int,
    ),
)

CONFIG_OPTIONS: tuple[CliOption, ...] = tuple(
    option for option in CLI_OPTIONS if option.is_configurable
)

OPTION_DEFAULTS: dict[str, Any] = {
    option.dest: option.default for option in CLI_OPTIONS
}

_EPILOG = """\
examples:
  dnn-benchmark -g graphs/sample_conv_fwd.json
  dnn-benchmark -g graphs/sample_conv_fwd.json -w 20 -i 200 --cache-mode cold
  dnn-benchmark -g graphs/sample_conv_fwd.json -e MIOPEN_ENGINE -v
  dnn-benchmark -g graphs/sample_conv_fwd.json -e MIOPEN_ENGINE,MIOPEN_ENGINE \\
      --plugin-path /path/to/build_a/engines,/path/to/build_b/engines
  dnn-benchmark -g 'graphs/*.json' --validate pytorch -o results.json
  dnn-benchmark -g graphs/sample_sdpa.json --runtime pytorch --pytorch-sdpa-backend flash
  dnn-benchmark -g s3://therock-dvc/dnn-benchmarking-graphs/ --tag source=rocke \\
      --tag operation=sdpa --runtime hipdnn,rocke --timing-block 50
  dnn-benchmark -g graphs/sample_sdpa.json --runtime hipdnn,aiter --validate pytorch
  dnn-benchmark --config sample_configs/basic.toml.example -g graphs/sample_conv_fwd.json

engines:
  hipdnn_list_engines --plugin-dir <plugin dir> lists engine names and IDs.

compare two result files:
  dnn-benchmark compare --help

exit codes:
  0 ok; 1 error (error row, graph error or write failure); 2 usage or config error;
  3 correctness mismatch; 130/143 interrupted by SIGINT/SIGTERM
"""


def _version() -> str:
    try:
        return importlib.metadata.version("dnn-benchmarking")
    except importlib.metadata.PackageNotFoundError:
        return "0+unknown"


def _add_cli_option(
    groups: dict[str, Any], option: CliOption, *, suppress_defaults: bool
) -> None:
    help_text = option.help
    if option.default is not None and not isinstance(option.default, bool):
        help_text += f" (default: {option.default})"
    kwargs: dict[str, Any] = {
        "dest": option.dest,
        "default": argparse.SUPPRESS if suppress_defaults else option.default,
        "help": help_text,
    }
    for name in ("action", "nargs", "metavar", "choices"):
        value = getattr(option, name)
        if value is not None:
            kwargs[name] = value
    if option.parser_type is not None:
        kwargs["type"] = option.parser_type
    groups[option.group].add_argument(*option.flags, **kwargs)


#: Flags that the result schema v2 overhaul renamed or removed.
_RENAMED_FLAGS = {
    "--backend": "use --runtime/-r",
    "-b": "use --runtime/-r",
    "--emit-trace": "use --trace",
    "--metrics-tier": "use --metrics or --no-metrics",
    "--cache-dir": "use --benchmark-work-dir",
    "--hipdnn-cache-dir": "use --benchmark-work-dir",
    "--oracle-mode": "use --oracle; the plan and exhaustive modes are removed",
}
_UNRECOGNIZED = "unrecognized arguments: "


class _Parser(argparse.ArgumentParser):
    """Adds a hint to the usage error for each renamed flag."""

    def error(self, message: str) -> NoReturn:
        if message.startswith(_UNRECOGNIZED):
            tokens = message[len(_UNRECOGNIZED) :].split()
            for flag in dict.fromkeys(t.split("=", 1)[0] for t in tokens):
                if flag in _RENAMED_FLAGS:
                    message += f"\n  {flag} was renamed: {_RENAMED_FLAGS[flag]}"
        super().error(message)


def create_parser(*, suppress_defaults: bool = False) -> argparse.ArgumentParser:
    """Create the argument parser for dnn-benchmark CLI.

    Args:
        suppress_defaults: When True, absent public options are omitted from
            the parsed namespace. The CLI entry point uses this so config-file
            values can be merged as ``defaults < config < explicit CLI``.
    """
    parser = _Parser(
        prog="dnn-benchmark",
        usage="%(prog)s -g PATH [PATH ...] [options]\n"
        "       %(prog)s --runtime synthetic [options]\n"
        "       %(prog)s --config FILE [options]\n"
        "       %(prog)s compare ...",
        description="Benchmark and validate hipDNN graphs "
        "(early development; not for build workflows or CI gating).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EPILOG,
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {_version()}")
    # Help groups appear in the order CLI_OPTIONS first uses them.
    groups = {
        name: parser.add_argument_group(name)
        for name in dict.fromkeys(o.group for o in CLI_OPTIONS)
    }
    for option in CLI_OPTIONS:
        _add_cli_option(groups, option, suppress_defaults=suppress_defaults)

    # Hidden re-exec mode used by the profiling orchestrator:
    #   --internal-profiling-run --graph G --engine E --warmup W --iters I --seed S
    parser.add_argument(
        "--internal-profiling-run",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--internal-input-spec", type=Path, help=argparse.SUPPRESS)
    # Hidden: typed knob dict passed as JSON to --internal-profiling-run so
    # string/bool/int/float types never mutate through K=V text re-parsing.
    parser.add_argument(
        "--knobs-json",
        dest="knobs_json",
        default=None,
        help=argparse.SUPPRESS,
    )
    # Hidden: the --oracle tuned-PyTorch child of a graph that the parent
    # remeasured after a stall-gate failure times unstalled too.
    parser.add_argument(
        "--no-stall-gate",
        dest="stall_gate",
        action="store_false",
        default=True,
        help=argparse.SUPPRESS,
    )
    return parser
