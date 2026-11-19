import random
from pathlib import Path

import pandas as pd
from PIL import Image

REQUIRED_COLUMNS = ("lesion_id", "image_id", "dx")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_metadata(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Metadata não encontrado em {path}. Corre scripts/download_ham10000.py --accept-cc-by-nc."
        )
    separator = "\t" if path.suffix.lower() in {".tab", ".tsv"} else ","
    frame = pd.read_csv(path, sep=separator)
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Metadata sem as colunas {missing}.")
    frame = frame.dropna(subset=list(REQUIRED_COLUMNS)).copy()
    for column in REQUIRED_COLUMNS:
        frame[column] = frame[column].astype(str).str.strip().str.strip('"')
    frame["dx"] = frame["dx"].str.lower()
    frame = frame.drop_duplicates(subset=["image_id"])
    if frame.empty:
        raise ValueError("Metadata vazio.")
    return frame.reset_index(drop=True)


def index_images(images_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    if not images_dir.is_dir():
        return index
    for path in images_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            index.setdefault(path.stem, path)
    return index


def average_hash(path: Path, size: int = 8) -> str:
    with Image.open(path) as image:
        gray = image.convert("L").resize((size, size), Image.Resampling.BOX)
        pixels = [gray.getpixel((x, y)) for y in range(size) for x in range(size)]
    average = sum(pixels) / len(pixels)
    bits = 0
    for pixel in pixels:
        bits = (bits << 1) | int(pixel >= average)
    width = size * size // 4
    return f"{bits:0{width}x}"


def deduplicate(frame: pd.DataFrame, images_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Remove imagens com o mesmo hash perceptual, ficando o image_id menor."""
    index = index_images(images_dir)
    seen: dict[str, str] = {}
    dropped = []
    missing = []
    hashes: dict[str, str] = {}
    keep = []
    ordered = frame.sort_values("image_id")
    for row in ordered.to_dict(orient="records"):
        path = index.get(row["image_id"])
        if path is None:
            missing.append(row["image_id"])
            keep.append(row["image_id"])
            continue
        digest = average_hash(path)
        previous = seen.get(digest)
        if previous is not None:
            dropped.append({"image_id": row["image_id"], "duplicate_of": previous, "hash": digest})
            continue
        seen[digest] = row["image_id"]
        hashes[row["image_id"]] = digest
        keep.append(row["image_id"])
    kept = frame[frame["image_id"].isin(keep)].copy()
    kept["phash"] = kept["image_id"].map(hashes)
    report = {
        "dropped": dropped,
        "n_dropped": len(dropped),
        "n_missing_images": len(missing),
        "n_hashed": len(hashes),
        "perceptual_dedup": len(hashes) > 0,
    }
    return kept.reset_index(drop=True), report


def split_by_lesion(
    frame: pd.DataFrame, policy_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    lesions = sorted(frame["lesion_id"].unique())
    if len(lesions) < 2:
        raise ValueError("São precisas pelo menos duas lesões para separar política e relatório.")
    if not 0 < policy_fraction < 1:
        raise ValueError("policy_fraction tem de estar entre 0 e 1.")
    rng = random.Random(seed)
    rng.shuffle(lesions)
    n_policy = int(round(len(lesions) * policy_fraction))
    n_policy = min(max(n_policy, 1), len(lesions) - 1)
    policy_ids = set(lesions[:n_policy])
    policy = frame[frame["lesion_id"].isin(policy_ids)].copy()
    report = frame[~frame["lesion_id"].isin(policy_ids)].copy()
    policy["split"] = "policy"
    report["split"] = "report"
    return policy.reset_index(drop=True), report.reset_index(drop=True)


def assert_no_leak(policy: pd.DataFrame, report: pd.DataFrame) -> None:
    shared_lesions = set(policy["lesion_id"]) & set(report["lesion_id"])
    shared_images = set(policy["image_id"]) & set(report["image_id"])
    if shared_lesions or shared_images:
        raise RuntimeError(
            f"Fuga entre partições: {len(shared_lesions)} lesões e {len(shared_images)} imagens em comum."
        )
    if "phash" in policy.columns and "phash" in report.columns:
        policy_hashes = {value for value in policy["phash"].dropna() if value}
        report_hashes = {value for value in report["phash"].dropna() if value}
        shared_hashes = policy_hashes & report_hashes
        if shared_hashes:
            raise RuntimeError(
                f"Hash perceptual repetido entre partições: {len(shared_hashes)} hashes."
            )


def dx_counts(frame: pd.DataFrame) -> dict[str, int]:
    return {str(key): int(value) for key, value in frame["dx"].value_counts().to_dict().items()}
