import json
from pathlib import Path


def empty_cache(primary_model: str, second_model: str) -> dict:
    return {
        "primary_model": primary_model,
        "second_model": second_model,
        "cases": {},
    }


def load_cache(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(cache, handle, ensure_ascii=False)
    temporary.replace(path)


def require_cache(path: Path, primary_model: str, second_model: str) -> dict:
    cache = load_cache(path)
    if cache is None:
        raise FileNotFoundError(
            f"Não há cache em {path}. Corre python scripts/build_cache.py antes das experiências."
        )
    if cache.get("primary_model") != primary_model or cache.get("second_model") != second_model:
        raise RuntimeError(
            "O cache foi gerado com outros modelos "
            f"({cache.get('primary_model')}, {cache.get('second_model')}). "
            "Apaga o ficheiro e volta a correr scripts/build_cache.py."
        )
    return cache
