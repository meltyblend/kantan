"""Configuration settings for Kantan CLI."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


class KantanConfig(BaseSettings):
    """Runtime configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="KANTAN_",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Safely load readable ~/.kantan/.env and ./.env without failing on restricted dirs."""
        readable_env_files: list[Path] = []
        for candidate in (Path.home() / ".kantan" / ".env", Path(".env")):
            try:
                if candidate.is_file():
                    with candidate.open("rb"):
                        pass
                    readable_env_files.append(candidate)
            except OSError:
                continue
        return (
            init_settings,
            env_settings,
            DotEnvSettingsSource(settings_cls, env_file=readable_env_files or None),
            file_secret_settings,
        )

    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "local-vlm"
    api_key: str = "not-needed"
    timeout_seconds: float = 60.0
    max_image_edge: int = 840
    jpeg_quality: int = 75
    max_temp_shots: int = 6
    data_dir: Path = Field(default_factory=lambda: Path(".kantan"))
    workspace_dir: Path = Field(default_factory=Path.cwd)
    max_steps: int = 30
    shift_token_limit: int = 24000
    shift_reset_ratio: float = 0.70
    headless_browser: bool = False
    logo_path: Path | None = None
    show_logo: bool = True
    models_dir: Path | None = None
    extra_model_dirs: list[Path] = Field(default_factory=list)
    preferred_backend: Literal["auto", "ollama", "gguf"] = "auto"
    allow_hf_search: bool = True
    active_alias: str | None = None
    effort: Literal["low", "medium", "high", "xhigh"] = "medium"
    verbose: bool = False

    @property
    def ledger_db_path(self) -> Path:
        """Return the path to the SQLite Task Ledger database."""
        return self.data_dir / "ledger.db"

    @property
    def temp_shots_root(self) -> Path:
        """Return the root directory for rolling ephemeral screenshots."""
        return self.data_dir / "tmp_shots"

    @property
    def resolved_models_dir(self) -> Path:
        """Return the directory for Kantan-managed GGUF models with safe home fallback."""
        if self.models_dir is not None:
            return self.models_dir.expanduser()
        try:
            return Path.home() / ".kantan" / "models"
        except OSError:
            return self.data_dir / "models"

    @property
    def resolved_registry_path(self) -> Path:
        """Return path to ~/.kantan/model_registry.json with safe fallback."""
        try:
            return Path.home() / ".kantan" / "model_registry.json"
        except OSError:
            return self.data_dir / "model_registry.json"

    @property
    def resolved_history_path(self) -> Path:
        """Return path to ~/.kantan/history with safe fallback."""
        try:
            return Path.home() / ".kantan" / "history"
        except OSError:
            return self.data_dir / "history"
