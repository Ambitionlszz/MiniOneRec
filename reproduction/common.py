import ast
import csv
import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "reproduction"
DATA = ROOT / "data" / "Amazon"
SUFFIX = "_5_2016-10-2018-11"
CATEGORIES = ("Industrial_and_Scientific", "Office_Products")


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(category, split, data=DATA):
    with (Path(data) / split / f"{category}{SUFFIX}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def clean_sid(value):
    if isinstance(value, list):
        value = value[0]
    return value.strip(' \n"')


def score(samples, catalog):
    if not samples:
        raise ValueError("No predictions to evaluate")
    width = len(samples[0]["predict"])
    if width < 1:
        raise ValueError("No candidates")
    ks = [k for k in (1, 3, 5, 10, 20, 50) if k <= width]
    metrics = {"samples": len(samples), "beam_width": width,
               "invalid_candidates": 0, "duplicate_candidates": 0}
    for k in ks:
        metrics[f"HR@{k}"] = 0.0
        metrics[f"NDCG@{k}"] = 0.0
    recommended = set()
    for sample in samples:
        candidates = [clean_sid(x) for x in sample["predict"]]
        target = clean_sid(sample["output"])
        if len(candidates) != width:
            raise ValueError("Inconsistent candidate counts")
        metrics["invalid_candidates"] += sum(x not in catalog for x in candidates)
        metrics["duplicate_candidates"] += width - len(set(candidates))
        recommended.update(candidates[:10])
        rank = candidates.index(target) + 1 if target in candidates else math.inf
        for k in ks:
            if rank <= k:
                metrics[f"HR@{k}"] += 1 / len(samples)
                metrics[f"NDCG@{k}"] += 1 / (math.log2(rank + 1) * len(samples))
    metrics["catalog_coverage@10"] = len(recommended & catalog) / len(catalog)
    return metrics


def audit(category, data=DATA):
    data = Path(data)
    index_path = data / "index" / f"{category}.index.json"
    index = read_json(index_path)
    catalog = {"".join(x) for x in index.values()}
    info = data / "info" / f"{category}{SUFFIX}.txt"
    if catalog != {x.split("\t")[0].strip() for x in info.read_text().splitlines()}:
        raise ValueError("Index/decoding catalog mismatch")
    report = {"category": category, "items": len(index), "unique_sids": len(catalog),
              "colliding_items": len(index) - len(catalog), "splits": {}, "files": {}}
    for split in ("train", "valid", "test"):
        samples = rows(category, split, data)
        for row in samples:
            history = ast.literal_eval(row["history_item_id"])
            sids = ast.literal_eval(row["history_item_sid"])
            if len(history) != len(sids) or any("".join(index[str(i)]) != s for i, s in zip(history, sids)):
                raise ValueError(f"History/SID mismatch: {split}")
            if row["item_sid"] != "".join(index[row["item_id"]]):
                raise ValueError(f"Target/SID mismatch: {split}")
        report["splits"][split] = {"rows": len(samples), "users": len({x["user_id"] for x in samples})}
    for path in sorted(data.rglob(f"{category}*")):
        if path.is_file():
            report["files"][str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = {
                "bytes": path.stat().st_size, "sha256": sha256(path)}
    return report
