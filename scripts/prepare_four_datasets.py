# encoding: utf-8
"""Prepare Dataset/* annotations for FGVLA.

The output lives in prepared_data/finetune/. Images are never copied; the
runner points image_root directly to ../../../Dataset/<dataset>/images/.
"""

from __future__ import print_function

import argparse
import json
import os
import random
import re
from collections import Counter, OrderedDict


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "..", "..", "Dataset"))
OUT_DIR = os.path.join(PROJECT_ROOT, "prepared_data", "finetune")
NOISY_JSON_DIR = os.path.join(PROJECT_ROOT, "prepared_data", "noisy_json")
DATASETS = ("rsicd", "rsitmd", "ucm", "nwpu")
NOISE_LEVELS = tuple(range(10))
STOPWORDS = set("""
a an the is are was were be been being and or of in on at to for from with by near
it this that there here has have had very many much several some two three four five
""".split())


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare FGVLA four-dataset annotations.")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS),
                        choices=DATASETS, help="Datasets to prepare.")
    parser.add_argument("--label-count", type=int, default=40,
                        help="Number of scene/text labels kept per dataset.")
    parser.add_argument("--noise-levels", nargs="+", type=int, default=list(NOISE_LEVELS),
                        help="Noisy train levels 0..9, meaning 0%%..90%% shuffled captions.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for noisy train correspondence.")
    return parser.parse_args()


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def read_json(dataset, split):
    path = os.path.join(DATASET_ROOT, dataset, "annotations", split + ".json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def captions_from_record(record):
    captions = record["caption"]
    if isinstance(captions, list):
        return [str(caption).strip() for caption in captions]
    return [str(captions).strip()]


def normalize_token(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9_ -]+", " ", text)
    return [w for w in re.split(r"[\s_-]+", text) if w and w not in STOPWORDS]


def image_scene(image_name):
    stem = os.path.splitext(os.path.basename(image_name))[0].lower()
    stem = re.sub(r"[_-]?\d+$", "", stem)
    return stem or os.path.splitext(os.path.basename(image_name))[0].lower()


def tag_words(record):
    tag = str(record.get("tag", ""))
    words = []
    for item in tag.split():
        words.extend(normalize_token(item.split(":", 1)[0]))
    return words


def label_source(record):
    scene = image_scene(record["image"])
    if not scene.isdigit():
        return scene
    words = tag_words(record)
    if words:
        return words[0]
    caption_words = normalize_token(" ".join(captions_from_record(record)))
    return caption_words[0] if caption_words else "unknown"


def build_label_map(dataset, label_count):
    counter = Counter()
    for split in ("train", "val", "test"):
        for record in read_json(dataset, split):
            counter.update([label_source(record)])
    labels = [label for label, _ in counter.most_common(label_count)]
    if "unknown" not in labels:
        labels.append("unknown")
    return {label: idx for idx, label in enumerate(labels)}


def group_eval_records(records):
    grouped = OrderedDict()
    for record in records:
        image = record["image"]
        if image not in grouped:
            grouped[image] = []
        grouped[image].extend(captions_from_record(record))
    return grouped


def write_noisy_train_files(dataset, train_out, noise_levels, seed):
    ensure_dir(NOISY_JSON_DIR)
    for level in noise_levels:
        if level == 0:
            continue
        if level < 0 or level > 9:
            raise ValueError("noise level must be 0..9, got {}".format(level))

        ratio = level / 10.0
        rng = random.Random(seed + level * 1009 + sum(ord(c) for c in dataset))
        noisy_out = [dict(item) for item in train_out]
        n_noisy = int(round(len(noisy_out) * ratio))
        selected = rng.sample(range(len(noisy_out)), min(n_noisy, len(noisy_out)))
        captions = [noisy_out[i]["caption"] for i in selected]
        shuffled = captions[:]
        rng.shuffle(shuffled)
        if len(shuffled) > 1 and shuffled == captions:
            shuffled = shuffled[1:] + shuffled[:1]
        for idx, caption in zip(selected, shuffled):
            noisy_out[idx]["caption"] = caption

        out_name = "{}_nc{:02d}_train.json".format(dataset, level)
        write_json(os.path.join(OUT_DIR, out_name), noisy_out)
        write_json(os.path.join(NOISY_JSON_DIR, out_name), {
            "dataset": dataset,
            "noise_level": level,
            "noise_ratio": ratio,
            "seed": seed,
            "selected_indices": selected,
            "records": noisy_out,
        })
        print("{} nc{:02d} train: {} samples, shuffled {} captions".format(
            dataset, level, len(noisy_out), len(selected)
        ))


def write_dataset(dataset, label_count, noise_levels, seed):
    ensure_dir(OUT_DIR)
    label_map = build_label_map(dataset, label_count)

    train_out = []
    for record in read_json(dataset, "train"):
        label_name = label_source(record)
        label = label_map.get(label_name, label_map["unknown"])
        for caption in captions_from_record(record):
            train_out.append({
                "caption": caption,
                "image": record["image"],
                "image_id": record.get("image_id", record["image"]),
                "label_name": label_name,
                "label": label,
            })

    for split in ("val", "test"):
        grouped = group_eval_records(read_json(dataset, split))
        eval_out = [
            {"image": image, "caption": captions}
            for image, captions in grouped.items()
        ]
        write_json(os.path.join(OUT_DIR, "{}_{}.json".format(dataset, split)), eval_out)
        print("{} {}: {} images, {} captions".format(
            dataset, split, len(eval_out), sum(len(item["caption"]) for item in eval_out)
        ))

    write_json(os.path.join(OUT_DIR, "{}_train.json".format(dataset)), train_out)
    write_noisy_train_files(dataset, train_out, noise_levels, seed)
    write_json(os.path.join(OUT_DIR, "{}_label_map.json".format(dataset)), label_map)
    print("{} train: {} samples, {} labels".format(dataset, len(train_out), len(label_map)))


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    args = parse_args()
    for dataset in args.datasets:
        write_dataset(dataset, args.label_count, args.noise_levels, args.seed)
    print("Prepared annotation root: {}".format(os.path.relpath(OUT_DIR, PROJECT_ROOT).replace("\\", "/")))


if __name__ == "__main__":
    main()
