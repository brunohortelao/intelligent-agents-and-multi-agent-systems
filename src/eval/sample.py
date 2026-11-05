import random

from data.records import CaseRecord
from tools.scores import confidence


def stratified_records(records: list[CaseRecord], limit: int | None, seed: int) -> list[CaseRecord]:
    if limit is None or limit <= 0 or limit >= len(records):
        return sorted(records, key=lambda record: record.image_id)
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[CaseRecord]] = {}
    for record in records:
        label = "mel" if record.dx == "mel" else "other"
        band = "high" if confidence(record.p_mel) >= 0.8 else "low"
        buckets.setdefault((label, band), []).append(record)
    for items in buckets.values():
        rng.shuffle(items)
    total = len(records)
    raw = {key: len(items) / total * limit for key, items in buckets.items()}
    counts = {key: min(len(buckets[key]), int(raw[key])) for key in buckets}
    remainder = limit - sum(counts.values())
    order = sorted(buckets, key=lambda key: raw[key] - int(raw[key]), reverse=True)
    for key in order:
        if remainder <= 0:
            break
        if counts[key] >= len(buckets[key]):
            continue
        counts[key] += 1
        remainder -= 1
    chosen: list[CaseRecord] = []
    for key, count in counts.items():
        chosen.extend(buckets[key][:count])
    if len(chosen) < limit:
        selected = {record.image_id for record in chosen}
        spare = [record for record in records if record.image_id not in selected]
        rng.shuffle(spare)
        chosen.extend(spare[: limit - len(chosen)])
    return sorted(chosen, key=lambda record: record.image_id)
