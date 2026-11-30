"""Build deterministic, source-prefix-balanced MIST pilot train/dev caches."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import random
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_caches(source, output, dev_pairs, seed, *, dev_prefixes=None, exclude_dev_ids=()):
    source = Path(source)
    output = Path(output)
    source_index_path = source / "index.json"
    payload = json.loads(source_index_path.read_text(encoding="utf-8"))
    if payload.get("format") != 4:
        raise ValueError("Expected the verified format 4 MIST cache")
    entries = [entry for entry in payload["entries"]
               if entry.get("split") == "train"
               and entry.get("source_cohort", "official_train") == "official_train"]
    if len(entries) != 4642:
        raise ValueError(f"Expected 4,642 official training pairs, found {len(entries)}")
    groups = defaultdict(list)
    for entry in entries:
        groups[entry["pair_id"].split("/", 1)[0]].append(entry)
    excluded = set(exclude_dev_ids)
    eligible = {
        prefix: sorted((row for row in rows if row["pair_id"] not in excluded),
                       key=lambda row: row["pair_id"])
        for prefix, rows in groups.items()
    }
    prefixes = sorted(prefix for prefix, rows in eligible.items() if rows)
    rng = random.Random(seed)
    for prefix in prefixes:
        rng.shuffle(eligible[prefix])
    rng.shuffle(prefixes)
    if dev_prefixes is not None:
        if not 1 <= dev_prefixes < len(prefixes):
            raise ValueError("Reserve at least one development prefix and leave training prefixes")
        prefixes = prefixes[:dev_prefixes]
    if not len(prefixes) <= dev_pairs < len(entries) or (dev_prefixes is None and dev_pairs == len(prefixes)):
        raise ValueError("Development pair count must cover selected prefixes and leave training pairs")
    selected = []
    depth = 0
    while len(selected) < dev_pairs:
        advanced = False
        for prefix in prefixes:
            if depth < len(eligible[prefix]) and len(selected) < dev_pairs:
                selected.append(eligible[prefix][depth])
                advanced = True
        if not advanced:
            raise ValueError("Could not fill the requested balanced development split")
        depth += 1
    dev_ids = {row["pair_id"] for row in selected}
    reserved = set(prefixes) if dev_prefixes is not None else set()
    train = [row for row in entries if row["pair_id"] not in dev_ids
             and row["pair_id"].split("/", 1)[0] not in reserved]
    if not train:
        raise ValueError("The frozen development split leaves no training pairs")
    dev_counts = Counter(row["pair_id"].split("/", 1)[0] for row in selected)

    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing pilot output: {output}")
    output.mkdir(parents=True)
    for subset, subset_entries in (("pilot_train_cache", train), ("pilot_dev_cache", selected)):
        relative_files = {row[key] for row in subset_entries for key in ("he_file", "ihc_file")}
        for relative in relative_files:
            source_file = source / relative
            target_file = output / subset / relative
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.hardlink_to(source_file)

    cache_root_index = {
        "format": 4,
        "settings": payload["settings"],
        "manifest_sha256": payload.get("manifest_sha256"),
        "entries": [],
        "source_cohort_split_counts": {},
    }
    for name, rows in (("pilot_train_cache", train), ("pilot_dev_cache", selected)):
        subset_rows = [dict(row, split="train") for row in rows]
        index = dict(cache_root_index, entries=subset_rows,
                     source_cohort_split_counts={"official_train": {"train": len(rows), "val": 0, "test": 0}})
        index_path = output / name / "index.json"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")

    split = {
        "seed": seed,
        "source_cache_index_sha256": sha256(source_index_path),
        "source_cache_manifest_sha256": payload.get("manifest_sha256"),
        "source_train_pair_count": len(entries),
        "source_prefix_count": len(groups),
        "grouping": "first path component of pair_id; source prefix only, not asserted patient identity",
        "pilot_dev_pair_count": len(selected),
        "pilot_dev_prefix_count": len(dev_counts),
        "pilot_dev_prefix_counts": dict(sorted(dev_counts.items())),
        "pilot_dev_pair_ids": sorted(dev_ids),
        "reserved_dev_prefixes": sorted(reserved),
        "dev_excluded_pair_count": len(excluded),
        "pilot_train_pair_count": len(train),
        "pilot_train_cache_index_sha256": sha256(output / "pilot_train_cache" / "index.json"),
        "pilot_dev_cache_index_sha256": sha256(output / "pilot_dev_cache" / "index.json"),
    }
    (output / "pilot_split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in split.items() if key != "pilot_dev_pair_ids"}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dev-pairs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--dev-prefixes", type=int,
                        help="Reserve this many source prefixes and exclude them entirely from training")
    parser.add_argument("--exclude-dev-split", type=Path, action="append", default=[],
                        help="Prior pilot_split.json or measurements.json with cases to exclude (repeatable)")
    args = parser.parse_args()
    excluded = set()
    for previous in args.exclude_dev_split:
        record = json.loads(previous.read_text(encoding="utf-8-sig"))
        if "pilot_dev_pair_ids" in record:
            excluded.update(record["pilot_dev_pair_ids"])
        else:
            excluded.update(row["pair_id"] for row in record["manifest_rows"] if row["split"] in {"val", "test"})
    make_caches(args.source_cache, args.output, args.dev_pairs, args.seed,
                dev_prefixes=args.dev_prefixes, exclude_dev_ids=excluded)


if __name__ == "__main__":
    main()
