from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_settings(path: str | Path | None = None) -> dict:
    config_path = Path(path) if path else ROOT / "configs" / "default.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Config não encontrada: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        settings = yaml.safe_load(handle)
    settings["_root"] = str(ROOT)
    settings["_config"] = str(config_path)
    return settings


def project_path(settings: dict, relative: str | Path) -> Path:
    path = Path(relative)
    if path.is_absolute():
        return path
    return Path(settings["_root"]) / path
