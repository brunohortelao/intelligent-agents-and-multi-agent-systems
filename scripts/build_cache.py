import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.dataset import deduplicate, index_images, load_metadata  # noqa: E402
from pipeline import locate  # noqa: E402
from settings import load_settings  # noqa: E402
from tools.classifiers import build_primary_cache  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera o cache de inferência do classificador principal.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=None, help="Só as primeiras imagens, para um ensaio.")
    args = parser.parse_args()
    settings = load_settings(args.config)
    paths = locate(settings)
    frame = load_metadata(paths["metadata"])
    kept, report = deduplicate(frame, paths["images"])
    print(
        f"Imagens no metadata: {len(frame)}. Depois da deduplicação: {len(kept)}. "
        f"Duplicados removidos: {report['n_dropped']}. Sem ficheiro: {report['n_missing_images']}."
    )
    rows = kept.sort_values("image_id").to_dict(orient="records")
    build_primary_cache(
        rows=rows,
        image_index=index_images(paths["images"]),
        cache_path=paths["cache"],
        primary_model=settings["models"]["primary"],
        second_model=settings["models"]["second"],
        batch_size=int(settings["cache"]["batch_size"]),
        flush_every=int(settings["cache"]["flush_every"]),
        limit=args.limit,
    )
    print(f"Cache escrito em {paths['cache']}. O segundo modelo só corre se o coordenador escalar.")


if __name__ == "__main__":
    main()
