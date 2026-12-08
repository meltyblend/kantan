"""Shared Pydantic contracts for hardware profiling, local discovery, and /bestfit."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

GIB = 1024**3
MIB_PER_GIB = 1024.0


class RuntimeBackend(str, Enum):
    """Preferred local inference runtime backend."""

    AUTO = "auto"
    OLLAMA = "ollama"
    GGUF = "gguf"


class FitTier(str, Enum):
    """How comfortably a model fits on the user's detected hardware."""

    PERFECT = "PERFECT"
    GOOD = "GOOD"
    TIGHT = "TIGHT"
    TOO_BIG = "TOO_BIG"


class RunMode(str, Enum):
    """Hardware execution placement strategy for a candidate model."""

    GPU_FULL = "GPU_FULL"
    MOE_CPU_OFFLOAD = "MOE_CPU_OFFLOAD"
    HYBRID_OFFLOAD = "HYBRID_OFFLOAD"
    CPU_ONLY = "CPU_ONLY"
    UNSUPPORTED = "UNSUPPORTED"


class ModelSource(str, Enum):
    """Provenance tier of a model candidate."""

    CURATED = "CURATED"
    HF_COMMUNITY = "HF_COMMUNITY"
    LOCAL_ONLY = "LOCAL_ONLY"


class LocalSourceKind(str, Enum):
    """Where an already-installed local model was discovered."""

    OLLAMA = "ollama"
    KANTAN = "kantan"
    LLAMA_CPP = "llama_cpp"
    LM_STUDIO = "lm_studio"
    HF_CACHE = "hf_cache"
    CUSTOM_DIR = "custom_dir"
    RUNNING_ENDPOINT = "running_endpoint"


class GPUInfo(BaseModel):
    """Detected GPU adapter and VRAM capacity."""

    index: int = 0
    name: str
    vendor: Literal["nvidia", "amd", "intel", "apple", "unknown"] = "unknown"
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    driver_version: str | None = None
    is_unified: bool = False

    @property
    def vram_total_gb(self) -> float:
        """Total GPU VRAM in GiB."""
        return round(self.vram_total_mb / MIB_PER_GIB, 2)

    @property
    def vram_free_gb(self) -> float:
        """Currently free GPU VRAM in GiB."""
        return round(self.vram_free_mb / MIB_PER_GIB, 2)


class RuntimeInfo(BaseModel):
    """Availability and live status of a local inference runtime."""

    name: Literal["ollama", "llama_server", "lm_studio", "custom"]
    installed: bool = False
    running: bool = False
    executable: str | None = None
    endpoint_url: str | None = None
    running_models: list[str] = Field(default_factory=list)
    detail: str = ""


class HardwareProfile(BaseModel):
    """Snapshot of the local machine's compute, memory, disk, and inference runtimes."""

    platform: str
    cpu_cores: int = 1
    ram_total_mb: int = 0
    ram_available_mb: int = 0
    gpus: list[GPUInfo] = Field(default_factory=list)
    is_unified_memory: bool = False
    disk_free_bytes: int = 0
    disk_path: str = ""
    runtimes: dict[str, RuntimeInfo] = Field(default_factory=dict)

    @property
    def has_gpu(self) -> bool:
        """Return True if at least one usable GPU with VRAM was detected."""
        return any(g.vram_total_mb > 0 for g in self.gpus)

    @property
    def total_vram_gb(self) -> float:
        """Aggregated total VRAM across detected GPUs in GiB."""
        return round(sum(g.vram_total_mb for g in self.gpus) / MIB_PER_GIB, 2)

    @property
    def free_vram_gb(self) -> float:
        """Aggregated free VRAM across detected GPUs in GiB."""
        return round(sum(g.vram_free_mb for g in self.gpus) / MIB_PER_GIB, 2)

    @property
    def ram_total_gb(self) -> float:
        """Total physical system RAM in GiB."""
        return round(self.ram_total_mb / MIB_PER_GIB, 2)

    @property
    def ram_available_gb(self) -> float:
        """Currently available system RAM in GiB."""
        return round(self.ram_available_mb / MIB_PER_GIB, 2)

    @property
    def disk_free_gb(self) -> float:
        """Free disk space at the model storage path in GiB."""
        return round(self.disk_free_bytes / GIB, 2)

    @property
    def unified_wired_budget_gb(self) -> float:
        """Usable GPU wired memory budget for Apple Silicon unified memory (spec §6)."""
        if not self.is_unified_memory:
            return 0.0
        ratio = 0.66 if self.ram_total_gb <= 36.0 else 0.75
        return round(self.ram_total_gb * ratio, 2)

    @property
    def primary_gpu_name(self) -> str:
        """Human-readable label for primary GPU or CPU-only fallback."""
        if not self.gpus:
            return "CPU only (no discrete GPU detected)"
        if len(self.gpus) == 1:
            return self.gpus[0].name
        return f"{self.gpus[0].name} (+{len(self.gpus) - 1} more)"


class GGUFMetadata(BaseModel):
    """Lightweight metadata extracted from a GGUF file header without loading tensor weights."""

    path: str
    size_bytes: int
    version: int | None = None
    architecture: str | None = None
    name: str | None = None
    basename: str | None = None
    quantization: str | None = None
    size_label: str | None = None
    context_length: int | None = None
    block_count: int | None = None
    kv_head_count: int | None = None
    is_mmproj: bool = False
    parsed_from_header: bool = False


class InstalledModel(BaseModel):
    """A model already present on the user's machine across Ollama, Kantan, or GGUF caches."""

    id: str
    display_name: str
    backend: Literal["ollama", "gguf", "endpoint"]
    source: LocalSourceKind
    ollama_tag: str | None = None
    gguf_path: str | None = None
    mmproj_path: str | None = None
    endpoint_url: str | None = None
    model_api_id: str | None = None
    quantization: str | None = None
    params_b: float | None = None
    size_bytes: int = 0
    mmproj_size_bytes: int = 0
    has_vision: bool = False
    is_running: bool = False
    in_vram: bool = False
    sha256: str | None = None
    hf_repo: str | None = None
    family: str | None = None
    context_length: int | None = None

    @property
    def total_size_gb(self) -> float:
        """Total on-disk size (weights + mmproj) in GiB."""
        return round((self.size_bytes + self.mmproj_size_bytes) / GIB, 2)


class QuantVariant(BaseModel):
    """One quantized build of a catalog or remote model."""

    quant: str
    weights_gb: float
    bits_per_weight: float = 4.5
    gguf_filename: str | None = None
    gguf_sha256: str | None = None
    ollama_tag: str | None = None
    size_bytes: int | None = None


class CatalogModel(BaseModel):
    """Metadata describing a VLM or LLM entry from the curated catalog, HF, or local disk."""

    id: str
    name: str
    family: str
    aliases: list[str] = Field(default_factory=list)
    params_b: float
    active_params_b: float | None = None
    is_moe: bool = False
    has_vision: bool = True
    cua_quality: int = 75
    default_context: int = 16384
    max_context: int = 32768
    num_layers: int = 28
    kv_heads: int = 4
    head_dim: int = 128
    mmproj_gb: float = 0.7
    mmproj_filename: str | None = None
    mmproj_sha256: str | None = None
    ollama_tag: str | None = None
    hf_repo: str | None = None
    license: str = "Apache-2.0"
    tags: list[str] = Field(default_factory=list)
    description: str = ""
    source: ModelSource = ModelSource.CURATED
    variants: list[QuantVariant] = Field(default_factory=list)


class MemoryBreakdown(BaseModel):
    """Estimated runtime memory breakdown for a candidate model on target hardware."""

    weights_gb: float
    mmproj_gb: float
    kv_cache_gb: float
    overhead_gb: float
    total_gb: float
    vram_used_gb: float
    ram_used_gb: float
    context_tokens: int


class FitCandidate(BaseModel):
    """A hardware-evaluated model ready for display in the /bestfit picker."""

    model: CatalogModel
    selected_variant: QuantVariant
    fit_tier: FitTier
    run_mode: RunMode
    score: int
    memory: MemoryBreakdown
    download_gb: float
    est_tok_s: float
    est_step_latency: str
    gpu_layers: int = -1
    use_cpu_moe: bool = False
    recommended_backend: Literal["ollama", "gguf"] = "ollama"
    available_backends: list[Literal["ollama", "gguf"]] = Field(default_factory=list)
    installed: InstalledModel | None = None
    is_similar_suggestion: bool = False
    match_reason: str = ""
    fit_reason: str = ""
    warnings: list[str] = Field(default_factory=list)

    @property
    def is_installed(self) -> bool:
        """True if this model is already available locally."""
        return self.installed is not None

    @property
    def is_running(self) -> bool:
        """True if this model is already actively served on a local endpoint."""
        return self.installed is not None and self.installed.is_running

    @property
    def fits(self) -> bool:
        """True if this candidate is runnable on the detected hardware."""
        return self.fit_tier != FitTier.TOO_BIG


class DownloadFileSpec(BaseModel):
    """One verified remote artifact to fetch for a GGUF download."""

    role: Literal["model", "mmproj"]
    url: str
    filename: str
    expected_bytes: int | None = None
    expected_sha256: str | None = None


class DownloadPlan(BaseModel):
    """Pre-flight download plan displayed to the user for explicit confirmation."""

    model_id: str
    display_name: str
    backend: Literal["ollama", "gguf"]
    ollama_tag: str | None = None
    hf_repo: str | None = None
    quant: str
    files: list[DownloadFileSpec] = Field(default_factory=list)
    total_bytes: int = 0
    destination_dir: str = ""
    disk_free_bytes: int = 0
    disk_ok: bool = True
    source_badge: str = "Curated"
    warnings: list[str] = Field(default_factory=list)

    @property
    def total_gb(self) -> float:
        """Total download size in GiB."""
        return round(self.total_bytes / GIB, 2)

    @property
    def disk_free_gb(self) -> float:
        """Available disk space before download in GiB."""
        return round(self.disk_free_bytes / GIB, 2)


class DownloadResult(BaseModel):
    """Outcome of an Ollama pull or verified Hugging Face GGUF download."""

    ok: bool
    backend: Literal["ollama", "gguf"]
    model_id: str
    ollama_tag: str | None = None
    gguf_path: str | None = None
    mmproj_path: str | None = None
    manifest_path: str | None = None
    bytes_downloaded: int = 0
    cancelled: bool = False
    error: str | None = None


class ActivationResult(BaseModel):
    """Outcome of activating a downloaded or local model for the Kantan session."""

    ok: bool
    backend: Literal["ollama", "gguf", "endpoint"]
    base_url: str
    model_name: str
    managed_server_pid: int | None = None
    launch_command: list[str] = Field(default_factory=list)
    saved_env_path: str | None = None
    detail: str = ""


class RegisteredModel(BaseModel):
    """A user-named local model stored in Kantan's model registry for `/load <name>`."""

    name: str
    backend: Literal["ollama", "gguf", "endpoint"]
    model_id: str
    display_name: str
    ollama_tag: str | None = None
    gguf_path: str | None = None
    mmproj_path: str | None = None
    endpoint_url: str | None = None
    quantization: str | None = None
    context_tokens: int = 16384
    gpu_layers: int = -1
    use_cpu_moe: bool = False
    has_vision: bool = True
    created_at: str = ""
    last_loaded_at: str | None = None


class ModelRegistryData(BaseModel):
    """Persisted JSON structure for `~/.kantan/model_registry.json`."""

    version: int = 1
    default_model: str | None = None
    models: list[RegisteredModel] = Field(default_factory=list)
