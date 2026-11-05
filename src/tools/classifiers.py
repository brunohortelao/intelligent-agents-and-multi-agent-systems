from pathlib import Path

from tqdm import tqdm

from tools.cache import empty_cache, load_cache, save_cache
from tools.quality import measure_quality
from tools.scores import order_probs


def pick_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PrimaryClassifier:
    """ViT publicado. Só inferência: não há treino nem gravação de pesos."""

    def __init__(self, model_id: str, device=None):
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.model_id = model_id
        self.device = device or pick_device()
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageClassification.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = {int(key): value for key, value in self.model.config.id2label.items()}

    def predict_images(self, images) -> list[dict[str, float]]:
        import torch

        inputs = self.processor(images=list(images), return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probabilities = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        rows = []
        for row in probabilities:
            raw = {self.id2label[index].lower(): float(score) for index, score in enumerate(row)}
            rows.append(order_probs(raw))
        return rows

    def predict_path(self, path: Path) -> dict[str, float]:
        from PIL import Image

        with Image.open(path) as image:
            return self.predict_images([image.convert("RGB")])[0]


class SecondClassifier:
    """EfficientNet-B2 publicado pelo repositório kokulan123. Só inferência."""

    def __init__(self, model_id: str, device=None):
        import torch
        import timm
        from huggingface_hub import snapshot_download

        self.model_id = model_id
        self.device = device or pick_device()
        folder = Path(snapshot_download(model_id))
        config_path = folder / "config.json"
        weights_path = folder / "best_model_final.pth"
        if not config_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(
                f"O repositório {model_id} não tem config.json e best_model_final.pth."
            )
        import json

        with config_path.open(encoding="utf-8") as handle:
            config = json.load(handle)
        self.classes = [str(label).lower() for label in config["classes"]]
        self.image_size = int(config["image_size"])
        self.mean = [float(value) for value in config["normalization"]["mean"]]
        self.std = [float(value) for value in config["normalization"]["std"]]
        self.model = timm.create_model(
            config["model_name"],
            pretrained=False,
            num_classes=int(config["num_classes"]),
        )
        state = _load_state_dict(weights_path, self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    def predict_path(self, path: Path) -> dict[str, float]:
        import torch
        from PIL import Image

        with Image.open(path) as image:
            tensor = _preprocess(image, self.image_size, self.mean, self.std).to(self.device)
        with torch.no_grad():
            probabilities = torch.softmax(self.model(tensor).float(), dim=-1)[0].cpu().tolist()
        raw = {label: float(score) for label, score in zip(self.classes, probabilities)}
        return order_probs(raw)


def _load_state_dict(path: Path, device):
    import torch

    try:
        obj = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        obj = torch.load(path, map_location=device)
    except Exception:
        obj = torch.load(path, map_location=device, weights_only=False)
    if hasattr(obj, "state_dict"):
        obj = obj.state_dict()
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        obj = obj["state_dict"]
    if any(str(key).startswith("module.") for key in obj):
        obj = {str(key).removeprefix("module."): value for key, value in obj.items()}
    return obj


def _preprocess(image, size: int, mean: list[float], std: list[float]):
    import torch
    import numpy as np
    from PIL import Image

    resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(resized).astype("float32") / 255.0
    array = (array - np.array(mean, dtype="float32")) / np.array(std, dtype="float32")
    array = np.transpose(array, (2, 0, 1))
    return torch.from_numpy(array).unsqueeze(0)


def build_primary_cache(
    rows: list[dict],
    image_index: dict[str, Path],
    cache_path: Path,
    primary_model: str,
    second_model: str,
    batch_size: int = 1,
    flush_every: int = 25,
    limit: int | None = None,
) -> dict:
    """Corre o classificador principal uma vez e guarda probabilidades e qualidade."""
    from PIL import Image

    cache = load_cache(cache_path) or empty_cache(primary_model, second_model)
    if cache.get("cases") and (
        cache.get("primary_model") != primary_model or cache.get("second_model") != second_model
    ):
        raise RuntimeError("Já existe um cache de outros modelos. Apaga-o antes de gerar um novo.")
    cache["primary_model"] = primary_model
    cache["second_model"] = second_model
    selected = rows if limit is None else rows[:limit]
    pending = [row for row in selected if "probs_primary" not in cache["cases"].get(row["image_id"], {})]
    missing = [row["image_id"] for row in pending if row["image_id"] not in image_index]
    if missing:
        raise FileNotFoundError(
            f"Faltam {len(missing)} imagens em disco. Exemplo: {missing[0]}. "
            "Descarrega o HAM10000 com scripts/download_ham10000.py --accept-cc-by-nc --images."
        )
    if not pending:
        save_cache(cache_path, cache)
        return cache

    classifier = PrimaryClassifier(primary_model)
    print(f"Classificador principal em inferência no dispositivo {classifier.device}.", flush=True)
    batch_size = max(1, int(batch_size))
    progress = tqdm(total=len(pending), desc="Cache do classificador principal")
    since_flush = 0
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        images = []
        opened = []
        for row in batch:
            handle = Image.open(image_index[row["image_id"]])
            opened.append(handle)
            images.append(handle.convert("RGB"))
        try:
            probabilities = classifier.predict_images(images)
            for row, image, probs in zip(batch, images, probabilities):
                quality = measure_quality(image)
                cache["cases"][row["image_id"]] = {
                    "image_id": row["image_id"],
                    "lesion_id": row["lesion_id"],
                    "dx": row["dx"],
                    "probs_primary": probs,
                    "sharpness": round(quality["sharpness"], 4),
                    "brightness": round(quality["brightness"], 4),
                    "contrast": round(quality["contrast"], 4),
                }
        finally:
            for handle in opened:
                handle.close()
        since_flush += len(batch)
        progress.update(len(batch))
        if since_flush >= flush_every:
            save_cache(cache_path, cache)
            since_flush = 0
    progress.close()
    save_cache(cache_path, cache)
    return cache
