"""Deterministic driving segmentation manifests, integrity checks, and PyTorch datasets."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

from .taxonomy import (
    CLASS_NAMES,
    IGNORE_INDEX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    map_mask_to_train_ids,
)

SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "locked_eval", "zero_shot_eval")
IMAGE_EXTENSIONS: set[str] = {".png", ".jpg", ".jpeg"}


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_image_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit perceptual difference hash (dHash) for cross-split leakage detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for bit in diff.reshape(-1):
        bits = (bits << 1) | int(bool(bit))
    return bits


def check_cross_split_dhash_leakage(
    manifest: Mapping[str, Any],
    dataset_root: str | Path,
    *,
    max_hamming: int = 2,
    splits: tuple[str, ...] = ("train", "validation", "locked_eval"),
) -> dict[str, Any]:
    """Detect near-duplicate image leakage across train / validation / locked_eval splits."""
    root = Path(dataset_root)
    split_hashes: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for rec in manifest.get("records", []):
        sp = rec.get("split")
        if sp not in splits:
            continue
        p = safe_dataset_path(root, rec["image_path"])
        with Image.open(p) as im:
            split_hashes[sp].append((rec["id"], compute_image_dhash(im)))

    leaks: list[dict[str, Any]] = []
    present = [s for s in splits if split_hashes[s]]
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            s1, s2 = present[i], present[j]
            for id1, h1 in split_hashes[s1]:
                for id2, h2 in split_hashes[s2]:
                    dist = (h1 ^ h2).bit_count()
                    if dist <= int(max_hamming):
                        leaks.append({"split_a": s1, "id_a": id1, "split_b": s2, "id_b": id2, "hamming": dist})
    return {"passed": len(leaks) == 0, "leak_count": len(leaks), "leaks": leaks[:25]}


def build_cityscapes_hf_group_manifest(
    dataset_root: str | Path,
    *,
    group_by_stem: Mapping[str, str] | None = None,
    num_sequence_groups: int = 18,
    seed: int = 378,
    val_groups: int = 3,
    hash_files: bool = False,
) -> dict[str, Any]:
    """Build a group-disjoint Cityscapes manifest from HuggingFace mirror exports (no frame leakage).

    If original city names are available in ``group_by_stem`` (stem -> city), partitions whole
    cities (15 train / 3 val). Otherwise partitions contiguous index blocks into ``num_sequence_groups``
    pseudo-city clusters so adjacent video frames never cross train/validation boundaries.
    """
    root = Path(dataset_root).resolve()
    train_img_dir, train_mask_dir = _find_bdd100k_dirs(root, "train")
    val_img_dir, val_mask_dir = _find_bdd100k_dirs(root, "val")

    def _collect(img_dir: Path, mask_dir: Path, official_split: str) -> list[dict[str, Any]]:
        mask_lookup = {_canonical_bdd_stem(m): m for m in sorted(mask_dir.glob("*.png")) if "color" not in m.name.lower()}
        items: list[dict[str, Any]] = []
        imgs = [p for p in sorted(img_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        n_total = max(1, len(imgs))
        for idx, img in enumerate(imgs):
            mask = mask_lookup.get(img.stem)
            if mask is None:
                continue
            if group_by_stem and img.stem in group_by_stem:
                grp = f"city:{group_by_stem[img.stem]}"
                city_attr = str(group_by_stem[img.stem])
            else:
                cluster_id = min(num_sequence_groups - 1, int((idx * num_sequence_groups) // n_total))
                grp = f"seq_cluster:{official_split}:{cluster_id:02d}"
                city_attr = f"cluster_{cluster_id:02d}"
            rec: dict[str, Any] = {
                "id": f"cityscapes_hf:{official_split}:{img.stem}",
                "image_path": img.relative_to(root).as_posix(),
                "mask_path": mask.relative_to(root).as_posix(),
                "label_format": "train_id",
                "group_id": grp,
                "official_split": official_split,
                "attributes": {"city": city_attr, "weather": "clear", "timeofday": "daytime", "scene": "city_street"},
                "image_bytes": img.stat().st_size,
                "mask_bytes": mask.stat().st_size,
            }
            if hash_files:
                rec["image_sha256"] = file_sha256(img)
                rec["mask_sha256"] = file_sha256(mask)
            items.append(rec)
        if not items:
            raise ValueError(f"No matched Cityscapes HF pairs found in {official_split}")
        return items

    train_items = _collect(train_img_dir, train_mask_dir, "train")
    val_items = _collect(val_img_dir, val_mask_dir, "val")

    groups = sorted({r["group_id"] for r in train_items})
    if len(groups) < 2:
        raise ValueError("Group-disjoint split requires at least 2 training groups")
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_val = max(1, min(len(groups) - 1, int(val_groups)))
    chosen_val = set(groups[:n_val])

    records: list[dict[str, Any]] = []
    for rec in train_items:
        records.append({**rec, "split": "validation" if rec["group_id"] in chosen_val else "train"})
    for rec in val_items:
        records.append({**rec, "split": "locked_eval"})

    policy = (
        "City-disjoint 15/3 partition of official train; official val locked as locked_eval."
        if group_by_stem
        else f"Group-disjoint {len(groups)-n_val}/{n_val} contiguous-sequence partition of official train; official val locked as locked_eval."
    )
    return _finalize_manifest(
        dataset_name="cityscapes_hf_group_disjoint",
        split_policy=policy,
        seed=seed,
        records=records,
        hash_files=hash_files,
        enforce_group_disjoint=True,
    )


def build_bdd100k_zeroshot_manifest(
    dataset_root: str | Path,
    *,
    hash_files: bool = False,
) -> dict[str, Any]:
    """Reserve BDD100K official val (1,000 real-world night/rain/day frames) strictly for zero_shot_eval."""
    root = Path(dataset_root).resolve()
    attrs_by_stem = _load_bdd100k_attributes(root)
    img_dir, mask_dir = _find_bdd100k_dirs(root, "val")
    mask_lookup = {_canonical_bdd_stem(m): m for m in sorted(mask_dir.glob("*.png")) if "color" not in m.name.lower()}
    records: list[dict[str, Any]] = []
    for img in sorted(img_dir.iterdir()):
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        mask = mask_lookup.get(img.stem)
        if mask is None:
            continue
        attr = attrs_by_stem.get(img.stem, {"weather": "unknown", "timeofday": "unknown", "scene": "unknown"})
        rec: dict[str, Any] = {
            "id": f"bdd100k_zs:val:{img.stem}",
            "image_path": img.relative_to(root).as_posix(),
            "mask_path": mask.relative_to(root).as_posix(),
            "label_format": "train_id",
            "group_id": f"bdd100k_zs:{img.stem}",
            "official_split": "val",
            "attributes": attr,
            "image_bytes": img.stat().st_size,
            "mask_bytes": mask.stat().st_size,
            "split": "zero_shot_eval",
        }
        if hash_files:
            rec["image_sha256"] = file_sha256(img)
            rec["mask_sha256"] = file_sha256(mask)
        records.append(rec)
    if not records:
        raise ValueError(f"No matched BDD100K val pairs found under {root}")
    return _finalize_manifest(
        dataset_name="bdd100k_val_zeroshot",
        split_policy="All BDD100K official val frames reserved exclusively for zero_shot_eval (never trained).",
        seed=0,
        records=records,
        hash_files=hash_files,
    )


def safe_dataset_path(dataset_root: str | Path, relative_path: str) -> Path:
    normalized = relative_path.replace("\\", "/")
    rel = PurePosixPath(normalized)
    if rel.is_absolute() or not rel.parts or any(part in {"..", "."} for part in rel.parts):
        raise ValueError(f"Unsafe relative path: {relative_path!r}")
    if ":" in normalized:
        raise ValueError(f"Drive-qualified relative path is forbidden: {relative_path!r}")
    root = Path(dataset_root).resolve()
    resolved = root.joinpath(*rel.parts).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes dataset root: {relative_path!r}")
    return resolved


def _load_bdd100k_attributes(root: Path) -> dict[str, dict[str, str]]:
    """Optionally read BDD100K image attribute JSONs for weather/timeofday slicing."""
    attrs: dict[str, dict[str, str]] = {}
    candidate_jsons = [
        root / "labels" / "bdd100k_labels_images_train.json",
        root / "labels" / "bdd100k_labels_images_val.json",
        root / "labels" / "det_20" / "det_train.json",
        root / "labels" / "det_20" / "det_val.json",
        root / "labels" / "sem_seg" / "polygons" / "sem_seg_train.json",
        root / "labels" / "sem_seg" / "polygons" / "sem_seg_val.json",
    ]
    for path in candidate_jsons:
        if not path.is_file():
            continue
        try:
            items = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(items, list):
            continue
        for item in items:
            name = item.get("name")
            raw_attr = item.get("attributes")
            if isinstance(name, str) and isinstance(raw_attr, dict):
                stem = Path(name).stem
                attrs[stem] = {
                    "weather": str(raw_attr.get("weather", "unknown")).lower(),
                    "timeofday": str(raw_attr.get("timeofday", "unknown")).lower(),
                    "scene": str(raw_attr.get("scene", "unknown")).lower(),
                }
    return attrs


def _is_grayscale_mask_file(path: Path) -> bool:
    name = path.name.lower()
    if "color" in name or "colormaps" in str(path.parent).lower() or "color_labels" in str(path.parent).lower():
        return False
    try:
        with Image.open(path) as im:
            return im.mode in {"L", "P", "I", "I;16"}
    except Exception:
        return False


def _canonical_bdd_stem(path: Path) -> str:
    stem = path.stem
    for suffix in ("_train_id", "_trainid", "_mask", "_label"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _find_bdd100k_dirs(root: Path, split: str) -> tuple[Path, Path]:
    image_candidates = [
        root / "images" / "10k" / split,
        root / "bdd100k" / "images" / "10k" / split,
        root / "data" / "images_10k" / "10k" / split,
        root / "data" / "images_10k" / split,
        root / "images_10k" / "10k" / split,
        root / "images_10k" / split,
        root / "seg" / "images" / split,
        root / "images" / split,
    ]
    mask_candidates = [
        root / "labels" / "sem_seg" / "masks" / split,
        root / "bdd100k" / "labels" / "sem_seg" / "masks" / split,
        root / "data" / "labels_10k" / "10k" / split,
        root / "data" / "labels_10k" / split,
        root / "data" / "sem_seg" / "masks" / split,
        root / "labels" / "10k" / split,
        root / "labels_10k" / "10k" / split,
        root / "labels_10k" / split,
        root / "masks" / split,
        root / "seg" / "labels" / split,
        root / "labels" / split,
    ]
    img_dir = next((p for p in image_candidates if p.is_dir()), None)
    mask_dir = next((p for p in mask_candidates if p.is_dir()), None)

    if img_dir is None or mask_dir is None:
        # Fallback: scan subdirectories named <split> and pair RGB images with grayscale masks.
        split_dirs = [p for p in sorted(root.rglob(split)) if p.is_dir()]
        jpg_dirs = [d for d in split_dirs if any(f.suffix.lower() in {".jpg", ".jpeg"} for f in d.iterdir() if f.is_file())]
        png_mask_dirs = []
        for d in split_dirs:
            if "color" in str(d).lower():
                continue
            pngs = [f for f in sorted(d.glob("*.png")) if "color" not in f.name.lower()]
            if pngs and _is_grayscale_mask_file(pngs[0]):
                png_mask_dirs.append(d)
        if img_dir is None and jpg_dirs:
            img_dir = jpg_dirs[0]
        if img_dir is None:
            # Support PNG RGB image directories if JPGs are not present.
            for d in split_dirs:
                if d not in png_mask_dirs and any(f.suffix.lower() == ".png" for f in d.iterdir() if f.is_file()):
                    img_dir = d
                    break
        if mask_dir is None and png_mask_dirs:
            mask_dir = png_mask_dirs[0]

    if img_dir is None or mask_dir is None:
        raise FileNotFoundError(
            f"Could not find BDD100K {split} images/masks under {root}. "
            "Expected images/10k/<split> and labels/sem_seg/masks/<split> (or HuggingFace mirror layout)."
        )
    return img_dir, mask_dir


def build_bdd100k_manifest(
    dataset_root: str | Path,
    *,
    seed: int = 378,
    val_ratio: float = 0.15,
    hash_files: bool = True,
) -> dict[str, Any]:
    """Build a deterministic manifest for BDD100K semantic segmentation (19 classes).

    Official ``train`` (7,000 images) is stratified by timeofday/weather into
    ``train`` and ``validation`` for hyperparameter/model selection.
    Official ``val`` (1,000 images) is preserved untouched as ``locked_eval``.
    """
    if not 0.0 < val_ratio < 0.5:
        raise ValueError("val_ratio must lie in (0, 0.5)")
    root = Path(dataset_root).resolve()
    attrs_by_stem = _load_bdd100k_attributes(root)

    def collect_pairs(official_split: str) -> list[dict[str, Any]]:
        img_dir, mask_dir = _find_bdd100k_dirs(root, official_split)
        mask_lookup: dict[str, Path] = {}
        for m in sorted(mask_dir.glob("*.png")):
            if "color" in m.name.lower():
                continue
            stem = _canonical_bdd_stem(m)
            mask_lookup[stem] = m
        items: list[dict[str, Any]] = []
        for img in sorted(img_dir.iterdir()):
            if not img.is_file() or img.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            mask = mask_lookup.get(img.stem)
            if mask is None:
                continue
            attr = attrs_by_stem.get(
                img.stem, {"weather": "unknown", "timeofday": "unknown", "scene": "unknown"}
            )
            rel_img = img.relative_to(root).as_posix()
            rel_mask = mask.relative_to(root).as_posix()
            rec: dict[str, Any] = {
                "id": f"bdd100k:{official_split}:{img.stem}",
                "image_path": rel_img,
                "mask_path": rel_mask,
                "label_format": "train_id",
                "group_id": f"bdd100k:{img.stem}",
                "official_split": official_split,
                "attributes": attr,
                "image_bytes": img.stat().st_size,
                "mask_bytes": mask.stat().st_size,
            }
            if hash_files:
                rec["image_sha256"] = file_sha256(img)
                rec["mask_sha256"] = file_sha256(mask)
            items.append(rec)
        if not items:
            raise ValueError(f"No matched BDD100K image/mask pairs found for split {official_split!r}")
        return items

    official_train = collect_pairs("train")
    official_val = collect_pairs("val")

    # Stratified split of official train into train + validation by (timeofday, weather).
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in official_train:
        key = (rec["attributes"]["timeofday"], rec["attributes"]["weather"])
        buckets[key].append(rec)

    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    for key in sorted(buckets):
        bucket = sorted(buckets[key], key=lambda r: r["id"])
        rng.shuffle(bucket)
        n_val = max(1, round(len(bucket) * val_ratio)) if len(bucket) >= 2 else 0
        for idx, rec in enumerate(bucket):
            split = "validation" if idx < n_val else "train"
            records.append({**rec, "split": split})

    for rec in official_val:
        records.append({**rec, "split": "locked_eval"})

    return _finalize_manifest(
        dataset_name="bdd100k_sem_seg",
        split_policy="Official train stratified into train/validation by (timeofday, weather); official val locked as locked_eval.",
        seed=seed,
        records=records,
        hash_files=hash_files,
    )


def build_cityscapes_manifest(
    dataset_root: str | Path,
    *,
    seed: int = 378,
    val_ratio: float = 0.17,
    hash_files: bool = True,
) -> dict[str, Any]:
    """Build a city-disjoint manifest for Cityscapes (19 classes).

    Official ``train`` cities (18 cities) are partitioned by whole city into
    ``train`` and ``validation`` so no two frames from the same city cross
    the train/validation boundary. Official ``val`` (3 cities, 500 images) is
    preserved untouched as ``locked_eval``.
    """
    root = Path(dataset_root).resolve()
    img_root = root / "leftImg8bit"
    gt_root = root / "gtFine"
    if not img_root.is_dir() or not gt_root.is_dir():
        raise FileNotFoundError(
            f"Expected leftImg8bit/ and gtFine/ under {root}."
        )

    def collect_city_split(official_split: str) -> dict[str, list[dict[str, Any]]]:
        split_img = img_root / official_split
        split_gt = gt_root / official_split
        if not split_img.is_dir() or not split_gt.is_dir():
            raise FileNotFoundError(f"Missing Cityscapes {official_split} directories under {root}")
        by_city: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for img in sorted(split_img.rglob("*_leftImg8bit.png")):
            city = img.parent.name
            prefix = img.name[: -len("_leftImg8bit.png")]
            train_id_mask = split_gt / city / f"{prefix}_gtFine_labelTrainIds.png"
            raw_id_mask = split_gt / city / f"{prefix}_gtFine_labelIds.png"
            if train_id_mask.is_file():
                mask, label_format = train_id_mask, "train_id"
            elif raw_id_mask.is_file():
                mask, label_format = raw_id_mask, "label_id"
            else:
                continue
            rec: dict[str, Any] = {
                "id": f"cityscapes:{official_split}:{prefix}",
                "image_path": img.relative_to(root).as_posix(),
                "mask_path": mask.relative_to(root).as_posix(),
                "label_format": label_format,
                "group_id": f"city:{city}",
                "official_split": official_split,
                "attributes": {"city": city, "weather": "clear", "timeofday": "daytime", "scene": "city_street"},
                "image_bytes": img.stat().st_size,
                "mask_bytes": mask.stat().st_size,
            }
            if hash_files:
                rec["image_sha256"] = file_sha256(img)
                rec["mask_sha256"] = file_sha256(mask)
            by_city[city].append(rec)
        if not by_city:
            raise ValueError(f"No matched Cityscapes image/mask pairs found in {official_split}")
        return by_city

    train_cities_map = collect_city_split("train")
    val_cities_map = collect_city_split("val")
    cities = sorted(train_cities_map)
    if len(cities) < 2:
        raise ValueError("City-disjoint split requires at least two training cities")
    rng = random.Random(seed)
    rng.shuffle(cities)
    n_val_cities = max(1, min(len(cities) - 1, round(len(cities) * val_ratio)))
    val_cities = set(cities[:n_val_cities])

    records: list[dict[str, Any]] = []
    for city, items in sorted(train_cities_map.items()):
        split = "validation" if city in val_cities else "train"
        for rec in items:
            records.append({**rec, "split": split})
    for city, items in sorted(val_cities_map.items()):
        for rec in items:
            records.append({**rec, "split": "locked_eval"})

    return _finalize_manifest(
        dataset_name="cityscapes",
        split_policy="City-disjoint partition of official train into train/validation; official val locked as locked_eval.",
        seed=seed,
        records=records,
        hash_files=hash_files,
        enforce_group_disjoint=True,
    )


def build_kitti_manifest(
    dataset_root: str | Path,
    *,
    hash_files: bool = True,
) -> dict[str, Any]:
    """Build a zero-shot cross-dataset evaluation manifest for KITTI Semantics (200 images)."""
    root = Path(dataset_root).resolve()
    img_dir = root / "training" / "image_2"
    mask_dir = root / "training" / "semantic"
    if not img_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(
            f"Expected training/image_2 and training/semantic under {root}."
        )
    records: list[dict[str, Any]] = []
    for img in sorted(img_dir.glob("*.png")):
        mask = mask_dir / img.name
        if not mask.is_file():
            continue
        rec: dict[str, Any] = {
            "id": f"kitti:{img.stem}",
            "image_path": img.relative_to(root).as_posix(),
            "mask_path": mask.relative_to(root).as_posix(),
            "label_format": "label_id",
            "group_id": f"kitti:{img.stem}",
            "official_split": "training",
            "attributes": {"weather": "clear", "timeofday": "daytime", "scene": "road"},
            "image_bytes": img.stat().st_size,
            "mask_bytes": mask.stat().st_size,
            "split": "zero_shot_eval",
        }
        if hash_files:
            rec["image_sha256"] = file_sha256(img)
            rec["mask_sha256"] = file_sha256(mask)
        records.append(rec)
    if not records:
        raise ValueError(f"No matched KITTI Semantics pairs found under {root}")
    return _finalize_manifest(
        dataset_name="kitti_semantics",
        split_policy="All 200 KITTI Semantics labeled frames reserved exclusively for zero_shot_eval.",
        seed=0,
        records=records,
        hash_files=hash_files,
    )


def create_synthetic_dataset(
    output_dir: str | Path,
    *,
    num_train: int = 12,
    num_val: int = 4,
    num_eval: int = 4,
    image_size: tuple[int, int] = (128, 256),
    seed: int = 378,
) -> dict[str, Any]:
    """Generate a deterministic synthetic driving-scene dataset for CPU smoke tests."""
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    height, width = image_size
    records: list[dict[str, Any]] = []

    splits = [("train", num_train), ("validation", num_val), ("locked_eval", num_eval)]
    time_choices = ("daytime", "night")
    weather_choices = ("clear", "rainy")

    for split, count in splits:
        img_dir = root / "images" / split
        mask_dir = root / "masks" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            mask = np.full((height, width), 10, dtype=np.uint8)  # sky

            horizon = height // 2 + int(rng.integers(-6, 7))
            # Sky & lighting variation
            timeofday = time_choices[i % len(time_choices)]
            weather = weather_choices[(i // 2) % len(weather_choices)]
            sky_base = np.array([135, 180, 225] if timeofday == "daytime" else [25, 32, 55], dtype=np.int32)
            img[:horizon, :] = np.clip(sky_base + rng.integers(-12, 13, size=(horizon, width, 3)), 0, 255)

            # Buildings on upper-left / right
            b_h = max(8, horizon // 2)
            mask[horizon - b_h : horizon, : width // 3] = 2  # building
            img[horizon - b_h : horizon, : width // 3] = [80, 82, 90]
            mask[horizon - b_h : horizon, 2 * width // 3 :] = 8  # vegetation
            img[horizon - b_h : horizon, 2 * width // 3 :] = [55, 110, 48]

            # Road & sidewalks
            mask[horizon:, :] = 0  # road
            road_color = np.array([65, 65, 72] if timeofday == "daytime" else [28, 28, 34], dtype=np.int32)
            img[horizon:, :] = np.clip(road_color + rng.integers(-8, 9, size=(height - horizon, width, 3)), 0, 255)
            mask[horizon:, : width // 8] = 1  # sidewalk
            img[horizon:, : width // 8] = [160, 150, 165]

            # Safety-critical objects: car(13), person(11), traffic_sign(7), traffic_light(6)
            car_x = int(rng.integers(width // 4, width // 2))
            car_y = min(height - 20, horizon + 6)
            mask[car_y : car_y + 18, car_x : car_x + 34] = 13
            img[car_y : car_y + 18, car_x : car_x + 34] = [30, 50, 175]

            px = int(rng.integers(width // 8 + 4, width // 4))
            py = min(height - 22, horizon + 2)
            mask[py : py + 20, px : px + 10] = 11
            img[py : py + 20, px : px + 10] = [210, 45, 55]

            sx = min(width - 18, 2 * width // 3 + int(rng.integers(0, 14)))
            sy = max(4, horizon - 20)
            mask[sy : sy + 12, sx : sx + 12] = 7
            img[sy : sy + 12, sx : sx + 12] = [230, 210, 30]

            lx = max(4, width // 3 + int(rng.integers(0, 14)))
            ly = max(4, horizon - 22)
            mask[ly : ly + 12, lx : lx + 8] = 6
            img[ly : ly + 12, lx : lx + 8] = [245, 140, 25]

            # Ignore border (tests ignore_index=255 handling!)
            mask[:2, :] = IGNORE_INDEX
            mask[-2:, :] = IGNORE_INDEX

            stem = f"{split}_{i:04d}"
            img_path = img_dir / f"{stem}.png"
            mask_path = mask_dir / f"{stem}.png"
            Image.fromarray(img, mode="RGB").save(img_path)
            Image.fromarray(mask, mode="L").save(mask_path)

            records.append(
                {
                    "id": f"synthetic:{split}:{stem}",
                    "image_path": img_path.relative_to(root).as_posix(),
                    "mask_path": mask_path.relative_to(root).as_posix(),
                    "label_format": "train_id",
                    "group_id": f"synthetic:{split}:{i:04d}",
                    "official_split": split,
                    "attributes": {"weather": weather, "timeofday": timeofday, "scene": "synthetic_road"},
                    "image_bytes": img_path.stat().st_size,
                    "mask_bytes": mask_path.stat().st_size,
                    "image_sha256": file_sha256(img_path),
                    "mask_sha256": file_sha256(mask_path),
                    "split": split,
                }
            )

    manifest = _finalize_manifest(
        dataset_name="synthetic_driving_smoke",
        split_policy="Deterministic synthetic 19-class road scenes for CPU verification only.",
        seed=seed,
        records=records,
        hash_files=True,
        enforce_group_disjoint=True,
    )
    save_manifest(manifest, root / "manifest.json")
    return manifest


def _finalize_manifest(
    *,
    dataset_name: str,
    split_policy: str,
    seed: int,
    records: list[dict[str, Any]],
    hash_files: bool,
    enforce_group_disjoint: bool = False,
) -> dict[str, Any]:
    ordered = sorted(records, key=lambda r: r["id"])
    inventory = [{k: v for k, v in rec.items() if k != "split"} for rec in ordered]
    present_splits = [name for name in SPLIT_NAMES if any(r["split"] == name for r in ordered)]
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "task": "driving_semantic_segmentation",
        "dataset": dataset_name,
        "seed": seed,
        "split_policy": split_policy,
        "enforce_group_disjoint": enforce_group_disjoint,
        "files_hashed": hash_files,
        "num_classes": NUM_CLASSES,
        "ignore_index": IGNORE_INDEX,
        "class_names": list(CLASS_NAMES),
        "records": ordered,
        "inventory_sha256": canonical_sha256(inventory),
        "counts": {name: sum(r["split"] == name for r in ordered) for name in present_splits},
        "group_counts": {
            name: len({r["group_id"] for r in ordered if r["split"] == name})
            for name in present_splits
        },
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    validate_manifest(manifest)
    return manifest


def validate_manifest(
    manifest: Mapping[str, Any],
    dataset_root: str | Path | None = None,
    *,
    verify_files: bool = False,
) -> None:
    if manifest.get("schema_version") != 2:
        raise ValueError("Unsupported manifest schema_version (expected 2)")
    expected_sha = canonical_sha256({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    if manifest.get("manifest_sha256") != expected_sha:
        raise ValueError("Manifest checksum mismatch")
    records = list(manifest.get("records", []))
    if not records:
        raise ValueError("Manifest contains no records")
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate record IDs in manifest")
    if len({r["image_path"] for r in records}) != len(records):
        raise ValueError("Duplicate image_path entries in manifest")
    inventory = [{k: v for k, v in rec.items() if k != "split"} for rec in records]
    if manifest.get("inventory_sha256") != canonical_sha256(inventory):
        raise ValueError("Inventory checksum mismatch")
    if verify_files and dataset_root is None:
        raise ValueError("dataset_root is required when verify_files=True")

    group_splits: dict[str, str] = {}
    enforce_groups = bool(manifest.get("enforce_group_disjoint", False))
    for rec in records:
        split = rec.get("split")
        if split not in SPLIT_NAMES:
            raise ValueError(f"Unknown split name: {split!r}")
        if rec.get("label_format") not in {"train_id", "label_id"}:
            raise ValueError(f"Unsupported label_format: {rec.get('label_format')!r}")
        group_id = rec["group_id"]
        if enforce_groups and group_id in group_splits and group_splits[group_id] != split:
            raise ValueError(f"Group {group_id!r} crosses split boundary ({group_splits[group_id]} vs {split})")
        group_splits[group_id] = split
        if verify_files and dataset_root is not None:
            img_path = safe_dataset_path(dataset_root, rec["image_path"])
            mask_path = safe_dataset_path(dataset_root, rec["mask_path"])
            if not img_path.is_file() or not mask_path.is_file():
                raise ValueError(f"Missing image or mask for record {rec['id']}")
            if img_path.stat().st_size != rec["image_bytes"] or mask_path.stat().st_size != rec["mask_bytes"]:
                raise ValueError(f"File size mismatch for record {rec['id']}")
            if "image_sha256" in rec and file_sha256(img_path) != rec["image_sha256"]:
                raise ValueError(f"Image SHA-256 mismatch for record {rec['id']}")
            if "mask_sha256" in rec and file_sha256(mask_path) != rec["mask_sha256"]:
                raise ValueError(f"Mask SHA-256 mismatch for record {rec['id']}")


def save_manifest(manifest: Mapping[str, Any], path: str | Path) -> Path:
    validate_manifest(manifest)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest


def load_manifest(path: str | Path, dataset_root: str | Path | None = None, *, verify_files: bool = False) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_manifest(manifest, dataset_root=dataset_root, verify_files=verify_files)
    return manifest


def records_for_split(manifest: Mapping[str, Any], split: str) -> list[dict[str, Any]]:
    if split not in SPLIT_NAMES:
        raise ValueError(f"Unknown split: {split!r}")
    return [dict(r) for r in manifest["records"] if r["split"] == split]


class DrivingSegDataset(Dataset):
    """Paired RGB image and 19-class semantic mask dataset with driving augmentations."""

    def __init__(
        self,
        records: Iterable[Mapping[str, Any]],
        dataset_root: str | Path,
        *,
        image_size: tuple[int, int] = (512, 1024),
        training: bool = False,
        scale_range: tuple[float, float] = (0.5, 1.5),
        hflip_prob: float = 0.5,
        color_jitter: bool = True,
        adverse_aug_prob: float = 0.15,
        gpu_photometric: bool = False,
        teacher_cache_dir: str | Path | None = None,
    ) -> None:
        self.records = [dict(r) for r in records]
        if not self.records:
            raise ValueError("DrivingSegDataset requires at least one record")
        self.dataset_root = Path(dataset_root).resolve()
        self.image_size = (int(image_size[0]), int(image_size[1]))  # (H, W)
        self.training = bool(training)
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self.hflip_prob = float(hflip_prob)
        self.color_jitter = bool(color_jitter) and not bool(gpu_photometric)
        self.adverse_aug_prob = float(adverse_aug_prob)
        self.gpu_photometric = bool(gpu_photometric)
        self.teacher_cache_dir = Path(teacher_cache_dir).resolve() if teacher_cache_dir is not None else None

    def __len__(self) -> int:
        return len(self.records)

    def _sample_crop_params(self, orig_w: int, orig_h: int) -> tuple[float, int, int, int, int, int, int]:
        target_h, target_w = self.image_size
        scale = random.uniform(self.scale_range[0], self.scale_range[1])
        base_scale = max(target_h / max(orig_h, 1), target_w / max(orig_w, 1))
        eff_scale = base_scale * scale
        new_h = max(16, int(round(orig_h * eff_scale)))
        new_w = max(16, int(round(orig_w * eff_scale)))
        pad_h = max(0, target_h - new_h)
        pad_w = max(0, target_w - new_w)
        top = random.randint(0, max(0, new_h + pad_h - target_h))
        left = random.randint(0, max(0, new_w + pad_w - target_w))
        return scale, new_h, new_w, pad_h, pad_w, top, left

    def _apply_scale_crop_pil(
        self,
        img: Image.Image,
        mask: Image.Image,
        params: tuple[float, int, int, int, int, int, int],
    ) -> tuple[Image.Image, Image.Image]:
        target_h, target_w = self.image_size
        _, new_h, new_w, pad_h, pad_w, top, left = params
        img = img.resize((new_w, new_h), Image.BILINEAR)
        mask = mask.resize((new_w, new_h), Image.NEAREST)
        if pad_h > 0 or pad_w > 0:
            padded_img = Image.new("RGB", (new_w + pad_w, new_h + pad_h), (0, 0, 0))
            padded_img.paste(img, (0, 0))
            padded_mask = Image.new("L", (new_w + pad_w, new_h + pad_h), IGNORE_INDEX)
            padded_mask.paste(mask, (0, 0))
            img, mask = padded_img, padded_mask
        img = img.crop((left, top, left + target_w, top + target_h))
        mask = mask.crop((left, top, left + target_w, top + target_h))
        return img, mask

    def _transform_cached_s4_logits(
        self,
        t_s4: torch.Tensor,
        *,
        params: tuple[float, int, int, int, int, int, int] | None,
        flipped: bool,
    ) -> torch.Tensor:
        """Synchronize offline FP16 s4 teacher log-logits [C, H/4, W/4] with exact image crop/flip."""
        import torch.nn.functional as F

        target_h, target_w = self.image_size
        out_h, out_w = max(1, target_h // 4), max(1, target_w // 4)
        x = t_s4.float().unsqueeze(0)  # [1, C, h0, w0]
        if params is None:
            x = F.interpolate(x, size=(out_h, out_w), mode="bilinear", align_corners=False)
        else:
            _, new_h, new_w, pad_h, pad_w, top, left = params
            s4_h = max(1, int(round(new_h / 4.0)))
            s4_w = max(1, int(round(new_w / 4.0)))
            x = F.interpolate(x, size=(s4_h, s4_w), mode="bilinear", align_corners=False)
            p_h = max(0, out_h - s4_h)
            p_w = max(0, out_w - s4_w)
            if p_h > 0 or p_w > 0:
                x = F.pad(x, (0, p_w, 0, p_h), mode="replicate")
            t_s4_top = min(max(0, int(round(top / 4.0))), max(0, x.shape[-2] - out_h))
            t_s4_left = min(max(0, int(round(left / 4.0))), max(0, x.shape[-1] - out_w))
            x = x[:, :, t_s4_top : t_s4_top + out_h, t_s4_left : t_s4_left + out_w]
            if x.shape[-2:] != (out_h, out_w):
                x = F.interpolate(x, size=(out_h, out_w), mode="bilinear", align_corners=False)
        if flipped:
            x = torch.flip(x, dims=[-1])
        return x.squeeze(0).to(torch.float16)

    def _random_scale_crop(self, img: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        orig_w, orig_h = img.size
        params = self._sample_crop_params(orig_w, orig_h)
        return self._apply_scale_crop_pil(img, mask, params)

    def _photometric_augment(self, img: Image.Image) -> Image.Image:
        if self.color_jitter:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.75, 1.25))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.75, 1.25))
            img = ImageEnhance.Color(img).enhance(random.uniform(0.75, 1.25))
        if self.adverse_aug_prob > 0 and random.random() < self.adverse_aug_prob:
            # Mild camera defocus / night dimness simulation for driving robustness.
            if random.random() < 0.5:
                img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
            else:
                img = ImageEnhance.Brightness(img).enhance(random.uniform(0.45, 0.70))
        return img

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        img_path = safe_dataset_path(self.dataset_root, rec["image_path"])
        mask_path = safe_dataset_path(self.dataset_root, rec["mask_path"])
        with Image.open(img_path) as raw_img:
            img = raw_img.convert("RGB")
        with Image.open(mask_path) as raw_mask:
            mask_np = map_mask_to_train_ids(np.asarray(raw_mask), rec.get("label_format", "train_id"))
        mask = Image.fromarray(mask_np, mode="L")

        crop_params = None
        crop_scale = 1.0
        flipped = False
        if self.training:
            orig_w, orig_h = img.size
            crop_params = self._sample_crop_params(orig_w, orig_h)
            crop_scale = crop_params[0]
            img, mask = self._apply_scale_crop_pil(img, mask, crop_params)
            if random.random() < self.hflip_prob:
                flipped = True
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            img = self._photometric_augment(img)
        else:
            target_h, target_w = self.image_size
            img = img.resize((target_w, target_h), Image.BILINEAR)
            mask = mask.resize((target_w, target_h), Image.NEAREST)

        image_tensor = TF.to_tensor(img)  # [3, H, W] in [0, 1]
        image_tensor = TF.normalize(image_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.int64))
        attrs = rec.get("attributes", {})
        sample: dict[str, Any] = {
            "image": image_tensor,
            "mask": mask_tensor,
            "id": rec["id"],
            "crop_scale": float(crop_scale),
            "weather": str(attrs.get("weather", "unknown")),
            "timeofday": str(attrs.get("timeofday", "unknown")),
            "scene": str(attrs.get("scene", "unknown")),
        }
        if self.teacher_cache_dir is not None:
            safe_key = rec["id"].replace(":", "__").replace("/", "_")
            cache_file = self.teacher_cache_dir / f"{safe_key}.pt"
            if cache_file.is_file():
                cached_s4 = torch.load(cache_file, map_location="cpu", weights_only=True)
                sample["teacher_s4"] = self._transform_cached_s4_logits(
                    cached_s4, params=crop_params, flipped=flipped
                )
        return sample


def compute_rcs_sample_weights(
    records: Sequence[Mapping[str, Any]],
    dataset_root: str | Path,
    *,
    temperature: float = 0.03,
    min_pixels: int = 32,
) -> list[float]:
    """Compute DAFormer-style Rare-Class Sampling (RCS) per-image sampling weights."""
    root = Path(dataset_root)
    class_pixel_counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    img_present_classes: list[list[int]] = []
    for rec in records:
        p = safe_dataset_path(root, rec["mask_path"])
        with Image.open(p) as raw_m:
            arr = map_mask_to_train_ids(np.asarray(raw_m), rec.get("label_format", "train_id"))
        valid = (arr >= 0) & (arr < NUM_CLASSES)
        counts = np.bincount(arr[valid].reshape(-1), minlength=NUM_CLASSES) if np.any(valid) else np.zeros(NUM_CLASSES)
        class_pixel_counts += counts
        present = [int(c) for c in range(NUM_CLASSES) if counts[c] >= min_pixels]
        img_present_classes.append(present)

    total = max(float(class_pixel_counts.sum()), 1.0)
    freqs = class_pixel_counts / total
    logits = (1.0 - freqs) / max(float(temperature), 1e-4)
    logits = logits - logits.max()
    class_probs = np.exp(logits)
    class_probs[class_pixel_counts <= 0] = 0.0
    if float(class_probs.sum()) > 0:
        class_probs = class_probs / float(class_probs.sum())
    else:
        class_probs = np.ones(NUM_CLASSES, dtype=np.float64) / NUM_CLASSES

    weights: list[float] = []
    for present in img_present_classes:
        if not present:
            weights.append(1e-3)
        else:
            weights.append(float(max(class_probs[c] for c in present)))
    mean_w = max(float(np.mean(weights)), 1e-9)
    return [round(w / mean_w, 6) for w in weights]


def apply_classmix_batch(
    images: torch.Tensor,
    masks: torch.Tensor,
    *,
    teacher_s4: torch.Tensor | None = None,
    prob: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """DACS-style ClassMix: copy half of present classes from a partner frame synchronously."""
    import torch.nn.functional as F

    b = int(images.shape[0])
    is_mixed = torch.zeros(b, dtype=torch.bool, device=images.device)
    if b < 2 or prob <= 0.0:
        return images, masks, teacher_s4, is_mixed

    out_img = images.clone()
    out_msk = masks.clone()
    out_ts4 = teacher_s4.clone() if teacher_s4 is not None else None

    for i in range(b):
        if random.random() >= prob:
            continue
        j = (i + random.randint(1, b - 1)) % b
        donor_m = masks[j]
        classes = [int(c) for c in donor_m.unique().tolist() if 0 <= int(c) < NUM_CLASSES]
        if len(classes) < 2:
            continue
        pick = random.sample(classes, k=max(1, len(classes) // 2))
        sel = torch.zeros_like(donor_m, dtype=torch.bool)
        for c in pick:
            sel |= donor_m == c
        if not bool(sel.any()):
            continue
        out_img[i] = torch.where(sel.unsqueeze(0), images[j], out_img[i])
        out_msk[i] = torch.where(sel, donor_m, out_msk[i])
        if out_ts4 is not None and teacher_s4 is not None:
            sel_s4 = F.interpolate(sel.float().unsqueeze(0).unsqueeze(0), size=out_ts4.shape[-2:], mode="nearest").squeeze(0) > 0.5
            out_ts4[i] = torch.where(sel_s4, teacher_s4[j], out_ts4[i])
        is_mixed[i] = True
    return out_img, out_msk, out_ts4, is_mixed


def apply_cc_rare_copy_paste(
    images: torch.Tensor,
    masks: torch.Tensor,
    *,
    rare_classes: tuple[int, ...] = (12, 14, 15, 16, 17, 18),
    teacher_s4: torch.Tensor | None = None,
    prob: float = 0.35,
    min_component_px: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Connected-Component Rare Copy-Paste without requiring instance IDs (preserves horizon y)."""
    import torch.nn.functional as F
    from scipy import ndimage

    b, _, h, w = images.shape
    is_mixed = torch.zeros(b, dtype=torch.bool, device=images.device)
    if b < 2 or prob <= 0.0:
        return images, masks, teacher_s4, is_mixed

    out_img = images.clone()
    out_msk = masks.clone()
    out_ts4 = teacher_s4.clone() if teacher_s4 is not None else None
    rare_set = set(rare_classes)
    masks_cpu = masks.detach().cpu().numpy()

    for i in range(b):
        if random.random() >= prob:
            continue
        j = (i + random.randint(1, b - 1)) % b
        donor_np = masks_cpu[j]
        rare_bin = np.isin(donor_np, list(rare_set))
        if int(rare_bin.sum()) < min_component_px:
            continue
        labeled, n_comp = ndimage.label(rare_bin, structure=np.ones((3, 3), dtype=np.int32))
        if n_comp == 0:
            continue
        valid_comps = [c for c in range(1, n_comp + 1) if int((labeled == c).sum()) >= min_component_px]
        if not valid_comps:
            continue
        chosen_c = random.choice(valid_comps)
        comp_mask_np = labeled == chosen_c
        # Apply small horizontal jitter only (preserve vertical horizon y coordinate).
        shift_x = random.randint(-max(1, w // 12), max(1, w // 12))
        if shift_x != 0:
            comp_shifted = np.roll(comp_mask_np, shift=shift_x, axis=1)
            if shift_x > 0:
                comp_shifted[:, :shift_x] = False
            else:
                comp_shifted[:, shift_x:] = False
            src_img = torch.roll(images[j], shifts=shift_x, dims=-1)
            src_msk = torch.roll(masks[j], shifts=shift_x, dims=-1)
            src_ts4 = (
                torch.roll(teacher_s4[j], shifts=int(round(shift_x / 4.0)), dims=-1)
                if teacher_s4 is not None
                else None
            )
            sel = torch.from_numpy(comp_shifted).to(device=images.device)
        else:
            src_img = images[j]
            src_msk = masks[j]
            src_ts4 = teacher_s4[j] if teacher_s4 is not None else None
            sel = torch.from_numpy(comp_mask_np).to(device=images.device)

        out_img[i] = torch.where(sel.unsqueeze(0), src_img, out_img[i])
        out_msk[i] = torch.where(sel, src_msk, out_msk[i])
        if out_ts4 is not None and src_ts4 is not None:
            sel_s4 = F.interpolate(sel.float().unsqueeze(0).unsqueeze(0), size=out_ts4.shape[-2:], mode="nearest").squeeze(0) > 0.5
            out_ts4[i] = torch.where(sel_s4, src_ts4, out_ts4[i])
        is_mixed[i] = True
    return out_img, out_msk, out_ts4, is_mixed


def make_dataloader(
    records: Iterable[Mapping[str, Any]],
    dataset_root: str | Path,
    *,
    image_size: tuple[int, int] = (512, 1024),
    batch_size: int = 8,
    training: bool = False,
    seed: int = 378,
    num_workers: int = 4,
    pin_memory: bool = False,
    drop_last: bool = False,
    adverse_aug_prob: float = 0.15,
    gpu_photometric: bool = False,
    teacher_cache_dir: str | Path | None = None,
    sample_weights: Sequence[float] | None = None,
) -> DataLoader:
    dataset = DrivingSegDataset(
        records,
        dataset_root,
        image_size=image_size,
        training=training,
        adverse_aug_prob=adverse_aug_prob,
        gpu_photometric=gpu_photometric,
        teacher_cache_dir=teacher_cache_dir,
    )

    def _seed_worker(worker_id: int) -> None:
        worker_seed = (seed + worker_id) % (2**32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    generator = torch.Generator()
    generator.manual_seed(seed)
    sampler = None
    if training and sample_weights is not None:
        from torch.utils.data import WeightedRandomSampler

        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(list(sample_weights), dtype=torch.double),
            num_samples=len(dataset),
            replacement=True,
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(training and sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        drop_last=drop_last and training and len(dataset) >= batch_size,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        generator=generator,
    )
