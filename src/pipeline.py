from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from data.dataset import assert_no_leak, deduplicate, dx_counts, load_metadata, split_by_lesion
from data.records import CaseRecord
from settings import project_path
from tools.cache import require_cache
from tools.scores import order_probs


def locate(settings: dict) -> dict[str, Path]:
    return {
        "metadata": project_path(settings, settings["data"]["metadata"]),
        "images": project_path(settings, settings["data"]["images_dir"]),
        "cache": project_path(settings, settings["data"]["cache"]),
        "results": project_path(settings, settings["results_dir"]),
    }


@dataclass
class Prepared:
    policy_frame: pd.DataFrame
    report_frame: pd.DataFrame
    policy_records: list[CaseRecord]
    report_records: list[CaseRecord]
    cache: dict
    split_report: dict


def prepare(settings: dict, metadata_path: Path, images_dir: Path, cache_path: Path) -> Prepared:
    frame = load_metadata(metadata_path)
    kept, dedup_report = deduplicate(frame, images_dir)
    policy, report = split_by_lesion(
        kept, float(settings["split"]["policy_fraction"]), int(settings["seed"])
    )
    assert_no_leak(policy, report)
    cache = require_cache(cache_path, settings["models"]["primary"], settings["models"]["second"])
    split_report = {
        "n_metadata": int(len(frame)),
        "n_after_dedup": int(len(kept)),
        "n_policy_lesions": int(policy["lesion_id"].nunique()),
        "n_report_lesions": int(report["lesion_id"].nunique()),
        "n_policy_images": int(len(policy)),
        "n_report_images": int(len(report)),
        "policy_dx": dx_counts(policy),
        "report_dx": dx_counts(report),
        **dedup_report,
    }
    return Prepared(
        policy_frame=policy,
        report_frame=report,
        policy_records=records_from_frame(policy, cache),
        report_records=records_from_frame(report, cache),
        cache=cache,
        split_report=split_report,
    )


def records_from_frame(frame, cache: dict) -> list[CaseRecord]:
    missing = []
    mismatched = []
    records = []
    cases = cache.get("cases", {})
    for row in frame.to_dict(orient="records"):
        item = cases.get(row["image_id"])
        if not item or "probs_primary" not in item:
            missing.append(row["image_id"])
            continue
        if item.get("dx") and item["dx"] != row["dx"]:
            mismatched.append(row["image_id"])
            continue
        if item.get("lesion_id") and item["lesion_id"] != row["lesion_id"]:
            mismatched.append(row["image_id"])
            continue
        records.append(
            CaseRecord(
                image_id=row["image_id"],
                lesion_id=row["lesion_id"],
                dx=row["dx"],
                probs_primary=order_probs(item["probs_primary"]),
                sharpness=float(item["sharpness"]),
                brightness=float(item["brightness"]),
                contrast=float(item["contrast"]),
            )
        )
    if missing:
        raise RuntimeError(
            f"Cache sem o classificador principal para {len(missing)} imagens. "
            f"Exemplo: {missing[0]}. Corre python scripts/build_cache.py."
        )
    if mismatched:
        raise RuntimeError(
            f"O cache não coincide com o metadata em {len(mismatched)} imagens. Exemplo: {mismatched[0]}."
        )
    return records
