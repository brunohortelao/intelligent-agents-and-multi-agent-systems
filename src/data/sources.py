METADATA_NAMES = ("HAM10000_metadata.tab", "HAM10000_metadata.csv")
IMAGE_ZIPS = ("HAM10000_images_part_1.zip", "HAM10000_images_part_2.zip")
DATAVERSE_DOI = "doi:10.7910/DVN/DBW86T"
DATAVERSE_API = (
    "https://dataverse.harvard.edu/api/datasets/:persistentId/"
    "?persistentId=doi:10.7910/DVN/DBW86T"
)
LICENSE = "CC BY-NC 4.0"


def parse_dataverse_files(payload: dict) -> list[dict]:
    version = payload.get("data", {}).get("latestVersion", {})
    parsed = []
    for item in version.get("files") or []:
        data_file = item.get("dataFile") or {}
        name = data_file.get("filename") or item.get("label") or item.get("filename")
        file_id = data_file.get("id") or item.get("dataFileId")
        if not name or file_id is None:
            continue
        parsed.append(
            {
                "name": name,
                "id": file_id,
                "size": data_file.get("filesize") or data_file.get("size") or 0,
            }
        )
    return parsed


def select_ham_files(entries: list[dict], include_images: bool) -> list[dict]:
    by_name = {}
    for entry in entries:
        by_name[str(entry["name"]).split("/")[-1]] = entry
    metadata = next((by_name[name] for name in METADATA_NAMES if name in by_name), None)
    if metadata is None:
        raise RuntimeError("O Dataverse não devolveu HAM10000_metadata.tab nem HAM10000_metadata.csv.")
    selected = [metadata]
    if include_images:
        missing = [name for name in IMAGE_ZIPS if name not in by_name]
        if missing:
            raise RuntimeError(f"Faltam zips de imagens no Dataverse: {', '.join(missing)}.")
        selected.extend(by_name[name] for name in IMAGE_ZIPS)
    return selected
