import json
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from pipeline import prepare
from data.dataset import (
    assert_no_leak,
    average_hash,
    deduplicate,
    load_metadata,
    split_by_lesion,
)
from data.sources import parse_dataverse_files, select_ham_files


def _checker(path: Path, invert: bool = False) -> None:
    image = Image.new("L", (32, 32), color=0)
    for y in range(32):
        for x in range(32):
            on = (x + y) % 2 == 0
            if invert:
                on = not on
            image.putpixel((x, y), 255 if on else 0)
    image.save(path)


def test_load_metadata_reads_quoted_tab_file(tmp_path: Path):
    path = tmp_path / "HAM10000_metadata.tab"
    path.write_text(
        "lesion_id\timage_id\tdx\tdx_type\tage\tsex\tlocalization\n"
        '"HAM_0000118"\t"ISIC_0027419"\t"bkl"\t"histo"\t80.0\t"male"\t"scalp"\n'
        '"HAM_0000118"\t"ISIC_0025030"\t"mel"\t"histo"\t80.0\t"male"\t"scalp"\n',
        encoding="utf-8",
    )
    frame = load_metadata(path)
    assert list(frame["dx"]) == ["bkl", "mel"]
    assert frame.iloc[0]["lesion_id"] == "HAM_0000118"
    assert frame.iloc[1]["image_id"] == "ISIC_0025030"


def test_split_keeps_lesion_together_and_is_stable(tmp_path: Path):
    rows = []
    for lesion in range(10):
        for copy in range(2):
            rows.append(
                {
                    "lesion_id": f"L{lesion}",
                    "image_id": f"I{lesion}_{copy}",
                    "dx": "mel" if lesion == 0 else "nv",
                }
            )
    frame = pd.DataFrame(rows)
    first_policy, first_report = split_by_lesion(frame, 0.3, seed=7)
    second_policy, second_report = split_by_lesion(frame, 0.3, seed=7)
    assert_no_leak(first_policy, first_report)
    assert set(first_policy["lesion_id"]) == set(second_policy["lesion_id"])
    assert set(first_policy["lesion_id"]).isdisjoint(first_report["lesion_id"])
    for lesion, group in first_policy.groupby("lesion_id"):
        assert len(group) == 2
    assert first_policy["lesion_id"].nunique() == 3
    assert set(first_report["image_id"]).isdisjoint(second_policy["image_id"])


def test_perceptual_dedup_drops_identical_images_only(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    _checker(images / "ISIC_A.jpg")
    _checker(images / "ISIC_B.jpg")
    _checker(images / "ISIC_C.jpg", invert=True)
    frame = pd.DataFrame(
        [
            {"lesion_id": "L1", "image_id": "ISIC_A", "dx": "nv"},
            {"lesion_id": "L2", "image_id": "ISIC_B", "dx": "mel"},
            {"lesion_id": "L3", "image_id": "ISIC_C", "dx": "nv"},
        ]
    )
    assert average_hash(images / "ISIC_A.jpg") == average_hash(images / "ISIC_B.jpg")
    assert average_hash(images / "ISIC_A.jpg") != average_hash(images / "ISIC_C.jpg")
    kept, report = deduplicate(frame, images)
    assert report["n_dropped"] == 1
    assert report["dropped"][0]["image_id"] == "ISIC_B"
    assert report["dropped"][0]["duplicate_of"] == "ISIC_A"
    assert set(kept["image_id"]) == {"ISIC_A", "ISIC_C"}


def test_assert_no_leak_rejects_shared_lesion():
    policy = pd.DataFrame([{"lesion_id": "L1", "image_id": "A", "phash": "aa"}])
    report = pd.DataFrame([{"lesion_id": "L1", "image_id": "B", "phash": "bb"}])
    with pytest.raises(RuntimeError, match="Fuga"):
        assert_no_leak(policy, report)


def test_select_ham_files_keeps_metadata_and_the_two_image_zips():
    entries = [
        {"name": "HAM10000_metadata.tab", "id": 1, "size": 10},
        {"name": "HAM10000_images_part_1.zip", "id": 2, "size": 20},
        {"name": "HAM10000_images_part_2.zip", "id": 3, "size": 30},
        {"name": "HAM10000_segmentations_lesion_tschandl.zip", "id": 4, "size": 40},
        {"name": "ISIC2018_Task3_Test_Images.zip", "id": 5, "size": 50},
    ]
    metadata_only = select_ham_files(entries, include_images=False)
    assert [item["name"] for item in metadata_only] == ["HAM10000_metadata.tab"]
    with_images = select_ham_files(entries, include_images=True)
    assert [item["name"] for item in with_images] == [
        "HAM10000_metadata.tab",
        "HAM10000_images_part_1.zip",
        "HAM10000_images_part_2.zip",
    ]


def test_prepare_joins_the_cache_without_sharing_lesions(tmp_path: Path):
    metadata = tmp_path / "meta.csv"
    metadata.write_text(
        "lesion_id,image_id,dx\nL1,A,mel\nL2,B,nv\nL3,C,mel\nL4,D,bkl\n",
        encoding="utf-8",
    )
    cases = {}
    for image_id, lesion_id, dx, p_mel in (
        ("A", "L1", "mel", 0.8),
        ("B", "L2", "nv", 0.1),
        ("C", "L3", "mel", 0.7),
        ("D", "L4", "bkl", 0.2),
    ):
        rest = (1 - p_mel) / 6
        cases[image_id] = {
            "lesion_id": lesion_id,
            "dx": dx,
            "probs_primary": {
                label: (p_mel if label == "mel" else rest)
                for label in ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
            },
            "sharpness": 100,
            "brightness": 120,
            "contrast": 30,
        }
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(
        json.dumps({"primary_model": "vit", "second_model": "eff", "cases": cases}),
        encoding="utf-8",
    )
    prepared = prepare(
        {"seed": 1, "split": {"policy_fraction": 0.5}, "models": {"primary": "vit", "second": "eff"}},
        metadata,
        tmp_path / "images",
        cache_path,
    )
    policy_lesions = {record.lesion_id for record in prepared.policy_records}
    report_lesions = {record.lesion_id for record in prepared.report_records}
    assert policy_lesions.isdisjoint(report_lesions)
    assert len(policy_lesions) == 2
    assert len(prepared.policy_records) + len(prepared.report_records) == 4


def test_parse_dataverse_files_reads_the_published_shape():
    payload = {
        "data": {
            "latestVersion": {
                "files": [
                    {"label": "ignored", "dataFile": {"filename": "HAM10000_metadata.tab", "id": 9, "filesize": 4}},
                    {"label": "sem id"},
                ]
            }
        }
    }
    parsed = parse_dataverse_files(payload)
    assert parsed == [{"name": "HAM10000_metadata.tab", "id": 9, "size": 4}]
