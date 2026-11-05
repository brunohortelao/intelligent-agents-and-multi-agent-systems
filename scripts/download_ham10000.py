import argparse
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.sources import DATAVERSE_API, DATAVERSE_DOI, LICENSE, parse_dataverse_files, select_ham_files  # noqa: E402


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "SkinGuardAI-course-project"})
    with urllib.request.urlopen(request) as response, temporary.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    temporary.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarrega o HAM10000 a partir do Harvard Dataverse.")
    parser.add_argument("--accept-cc-by-nc", action="store_true")
    parser.add_argument("--images", action="store_true", help="Descarrega e extrai também os dois zips de imagens.")
    parser.add_argument("--output", default=str(ROOT / "data"))
    args = parser.parse_args()
    print(f"HAM10000, {DATAVERSE_DOI}, licença {LICENSE}. Uso não comercial.")
    if not args.accept_cc_by_nc:
        raise SystemExit("Confirma a licença com --accept-cc-by-nc antes de descarregar.")

    with urllib.request.urlopen(urllib.request.Request(DATAVERSE_API, headers={"User-Agent": "SkinGuardAI"})) as response:
        payload = json.load(response)
    selected = select_ham_files(parse_dataverse_files(payload), include_images=args.images)
    output = Path(args.output)
    images_dir = output / "images"
    for entry in selected:
        dest = output / Path(entry["name"]).name
        expected = int(entry.get("size") or 0)
        if dest.is_file() and expected and dest.stat().st_size == expected:
            print(f"Já existe {dest.name}")
        else:
            url = f"https://dataverse.harvard.edu/api/access/datafile/{entry['id']}"
            print(f"A descarregar {dest.name} ({expected} bytes)")
            download_file(url, dest)
        if dest.suffix == ".zip":
            print(f"A extrair {dest.name}")
            with zipfile.ZipFile(dest) as archive:
                archive.extractall(images_dir)
    print(f"Ficheiros em {output}. As imagens não devem ir para o Git.")


if __name__ == "__main__":
    main()
