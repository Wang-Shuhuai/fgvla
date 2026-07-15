#!/usr/bin/env python
"""FGVLA evaluation suite for the four remote-sensing retrieval datasets."""

import argparse
import csv
import datetime
import html
import json
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

COMMON_ROOT = Path(__file__).resolve().parents[3]
if str(COMMON_ROOT) not in sys.path:
    sys.path.insert(0, str(COMMON_ROOT))

from asp_cider import compute_cider_asp

import numpy as np
import torch
from PIL import Image
from alisuretool.Tools import Tools

import pipeline

pipeline.nltk.data.path.append(str(PROJECT_ROOT / "nltk_data"))

DATASETS = ("rsicd", "rsitmd", "ucm", "nwpu")
METHOD = "2024_FGVLA"
CSV_HEADERS = {
    "main": [
        "method", "dataset", "split", "i2t_r1", "i2t_r5", "i2t_r10",
        "i2t_ASP", "t2i_r1", "t2i_r5", "t2i_r10", "t2i_ASP",
        "rsum", "i2t_mR", "t2i_mR", "mR", "mASP",
        "checkpoint", "log_file", "notes",
    ],
    "train_noise": [
        "method", "dataset", "train_noise_level", "split", "i2t_r1", "i2t_r5",
        "i2t_r10", "i2t_ASP", "t2i_r1", "t2i_r5", "t2i_r10",
        "t2i_ASP", "rsum", "i2t_mR", "t2i_mR", "mR", "mASP",
        "checkpoint", "log_file", "notes",
    ],
    "zero": [
        "method", "source_dataset", "target_dataset", "i2t_r1", "i2t_r5",
        "i2t_r10", "i2t_ASP", "t2i_r1", "t2i_r5", "t2i_r10",
        "t2i_ASP", "rsum", "i2t_mR", "t2i_mR", "mR", "mASP",
        "checkpoint", "log_file", "notes",
    ],
    "scene": [
        "method", "dataset", "scene", "num_queries_i2t", "i2t_recall_at5",
        "i2t_error_rate", "num_queries_t2i", "t2i_recall_at5",
        "t2i_error_rate", "checkpoint", "log_file", "notes",
    ],
    "visual": [
        "method", "dataset", "direction", "scene", "rank_group", "query_id",
        "query_path", "query_text", "result_rank", "result_id",
        "result_path", "result_text", "is_ground_truth", "is_error",
        "html_path", "notes",
    ],
}



VISUAL_DEGRADATION_HEADER = [
    "method", "dataset", "variant", "corruption", "severity", "image_root",
    "i2t_r1", "i2t_r5", "i2t_r10", "i2t_ASP", "t2i_r1", "t2i_r5",
    "t2i_r10", "t2i_ASP", "rsum", "i2t_mR", "t2i_mR", "mR", "mASP",
    "checkpoint", "log_file", "notes",
]


def visual_degradation_variants(args):
    summary_path = args.rsicd_visual_degradation_root / "annotations" / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"missing visual degradation summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    variants = []
    for item in summary.get("gallery_roots", []):
        rel_path = item.get("path")
        name = item.get("name") or Path(str(rel_path)).name
        image_root = (args.rsicd_visual_degradation_root / rel_path).resolve()
        if not image_root.is_dir():
            raise FileNotFoundError(f"missing visual degradation image root: {image_root}")
        variants.append({
            "name": name,
            "corruption": item.get("corruption", "clean"),
            "severity": item.get("severity", 0),
            "image_root": image_root,
        })
    return variants


def append_visual_degradation_result(args, variant, metrics, checkpoint, log_file, elapsed):
    row = {
        "method": METHOD,
        "dataset": "rsicd",
        "variant": variant["name"],
        "corruption": variant["corruption"],
        "severity": variant["severity"],
        "image_root": str(variant["image_root"]),
        "checkpoint": checkpoint,
        "log_file": log_file,
        "notes": f"RSICD test images replaced by visual degradation root; matrix evaluation in {elapsed:.1f}s",
    }
    row.update(strip_private(metrics))
    append_csv(args.record_root / "visual_degradation_results.csv", VISUAL_DEGRADATION_HEADER, row)


RS5M_DISTRACTOR_HEADER = [
    "method", "dataset", "distractor_source", "gallery_size", "num_query_images",
    "num_query_texts", "num_gallery_images", "num_gallery_texts", "i2t_r1",
    "i2t_r5", "i2t_r10", "t2i_r1", "t2i_r5", "t2i_r10", "rsum",
    "i2t_mR", "t2i_mR", "mR", "i2t_score_file", "t2i_score_file",
    "checkpoint", "time_seconds", "status", "error", "notes",
]


def append_rs5m_result(args, row):
    append_csv(args.record_root / "rs5m_distractor_results.csv", RS5M_DISTRACTOR_HEADER, row)


def rs5m_expanded_records(args, size):
    ann_root = args.rs5m_distractor_root / "annotations"
    image_gallery = json.loads((ann_root / f"rsicd_t2i_gallery_original_plus_{size}_rs5m.json").read_text(encoding="utf-8"))
    text_gallery = json.loads((ann_root / f"rsicd_i2t_gallery_original_plus_{size}_rs5m.json").read_text(encoding="utf-8"))
    image_paths = [(args.rs5m_distractor_root / Path(item["image"])).resolve() for item in image_gallery]
    captions = [str(item["caption"]) for item in text_gallery]
    return image_gallery, text_gallery, image_paths, captions


def rs5m_recall_from_ranks(ranks):
    return [round(100.0 * float(np.mean(ranks < k)), 2) for k in (1, 5, 10)]


def encode_fgvla_images(model, transform, image_paths, batch_size, device):
    patch_list, global_list = [], []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            end = min(start + batch_size, len(image_paths))
            if start == 0 or end == len(image_paths) or (start // max(1, batch_size)) % 50 == 0:
                print(f"[RS5M][FGVLA] encode images {start}:{end}/{len(image_paths)}", flush=True)
            images = []
            for path in image_paths[start:end]:
                with Image.open(path) as image:
                    images.append(transform(image.convert("RGB")))
            patch, glob = model.get_vis_emb(torch.stack(images, 0).to(device))
            patch_list.append(patch.detach().cpu() if patch is not None else None)
            global_list.append(glob.detach().cpu())
    patch_embs = torch.cat([x for x in patch_list if x is not None], dim=0) if patch_list and patch_list[0] is not None else None
    return patch_embs, torch.cat(global_list, dim=0)


def encode_fgvla_texts(model, captions, batch_size, device):
    word_list, global_list, noun_feats = [], [], []
    with torch.no_grad():
        for start in range(0, len(captions), batch_size):
            end = min(start + batch_size, len(captions))
            if start == 0 or end == len(captions) or (start // max(1, batch_size)) % 50 == 0:
                print(f"[RS5M][FGVLA] encode texts {start}:{end}/{len(captions)}", flush=True)
            batch_text = captions[start:end]
            text_input = model.tokenize(batch_text).to(device)
            word, glob = model.get_txt_emb(text_input, return_word_feats=True)
            word_list.append(word.detach().cpu())
            global_list.append(glob.detach().cpu())
            for j, text in enumerate(batch_text):
                nouns = model.extract_nouns(text)
                token_count = word.shape[1]
                indices = [
                    k for k, word_text in enumerate(text.split())
                    if k < token_count and word_text in nouns
                ]
                noun_feats.append((word[j, indices] if indices else word[j, :1]).detach().cpu())
    return torch.cat(word_list, dim=0), torch.cat(global_list, dim=0), noun_feats


def fgvla_local_scores(
    runner,
    image_patch,
    text_noun_feats,
    out,
    transpose=False,
    image_chunk=4,
    text_chunk=512,
):
    if image_patch is None:
        return
    device = next(runner.model.parameters()).device
    image_chunk = int(os.environ.get("FGVLA_RS5M_IMAGE_CHUNK", image_chunk))
    text_chunk = int(os.environ.get("FGVLA_RS5M_TEXT_CHUNK", text_chunk))
    for t0 in range(0, len(text_noun_feats), text_chunk):
        text_slice = text_noun_feats[t0:t0 + text_chunk]
        max_nouns = max(feat.shape[0] for feat in text_slice)
        dim = text_slice[0].shape[-1]
        padded = torch.zeros(len(text_slice), max_nouns, dim, device=device, dtype=text_slice[0].dtype)
        mask = torch.zeros(len(text_slice), max_nouns, dtype=torch.bool, device=device)
        for idx, feat in enumerate(text_slice):
            feat = feat.to(device)
            padded[idx, :feat.shape[0], :] = feat
            mask[idx, :feat.shape[0]] = True
        for i in range(0, image_patch.shape[0], image_chunk):
            patch = image_patch[i:i + image_chunk].to(device)
            sim = torch.einsum("cpd,tnd->cptn", patch, padded).permute(0, 2, 1, 3)
            flat = sim.reshape(sim.shape[0] * sim.shape[1], sim.shape[2], sim.shape[3])
            flat_mask = mask.unsqueeze(0).expand(sim.shape[0], -1, -1).reshape(flat.shape[0], max_nouns)
            agg = runner.batched_aggregate_similarity(
                flat, method="mean", mask=flat_mask, temperature=0.07, top_k=5
            ).reshape(patch.shape[0], len(text_slice)).cpu().numpy()
            if transpose:
                out[t0:t0 + len(text_slice), i:i + patch.shape[0]] = agg.T
            else:
                out[i:i + patch.shape[0], t0:t0 + len(text_slice)] = agg


def run_fgvla_rs5m_size(args, checkpoint, size):
    start = time.time()
    matrix_dir = args.record_root / "matrices" / "rs5m_distractor"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    tag = f"rsicd_plus_{size}_rs5m"
    runner = build_runner(args, "rsicd", checkpoint, tag)
    model = runner.model
    device = next(model.parameters()).device
    transform = runner.create_dataset.test_transform
    batch_size = int(args.batch_size or pipeline.config.batch_size_test)
    image_gallery, text_gallery, image_paths, captions = rs5m_expanded_records(args, size)
    image_patch, image_global = encode_fgvla_images(model, transform, image_paths, batch_size, device)
    text_word, text_global, text_noun_feats = encode_fgvla_texts(model, captions, batch_size, device)
    num_query_images = 1093
    num_query_texts = 5465
    alpha = 0.9
    i2t_path = matrix_dir / f"{tag}_score_i2t.npy"
    t2i_path = matrix_dir / f"{tag}_score_t2i.npy"
    score_i2t = np.lib.format.open_memmap(i2t_path, mode="w+", dtype=np.float32, shape=(num_query_images, text_global.shape[0]))
    score_t2i = np.lib.format.open_memmap(t2i_path, mode="w+", dtype=np.float32, shape=(num_query_texts, image_global.shape[0]))
    score_i2t[:] = (image_global[:num_query_images] @ text_global.t()).numpy().astype(np.float32) * alpha
    score_t2i[:] = (text_global[:num_query_texts] @ image_global.t()).numpy().astype(np.float32) * alpha
    if image_patch is not None:
        local_i2t = np.zeros(score_i2t.shape, dtype=np.float32)
        local_t2i = np.zeros(score_t2i.shape, dtype=np.float32)
        fgvla_local_scores(runner, image_patch[:num_query_images], text_noun_feats, local_i2t)
        fgvla_local_scores(
            runner, image_patch, text_noun_feats[:num_query_texts], local_t2i, transpose=True
        )
        score_i2t[:] = score_i2t[:] + (1 - alpha) * local_i2t
        score_t2i[:] = score_t2i[:] + (1 - alpha) * local_t2i
    score_i2t.flush()
    score_t2i.flush()
    i2t_ranks = []
    for image_idx in range(num_query_images):
        order = np.argsort(score_i2t[image_idx])[::-1]
        i2t_ranks.append(min(np.where(order == pos)[0][0] for pos in range(5 * image_idx, 5 * image_idx + 5)))
    t2i_ranks = []
    for text_idx in range(num_query_texts):
        order = np.argsort(score_t2i[text_idx])[::-1]
        t2i_ranks.append(np.where(order == text_idx // 5)[0][0])
    i2t_r = rs5m_recall_from_ranks(np.asarray(i2t_ranks))
    t2i_r = rs5m_recall_from_ranks(np.asarray(t2i_ranks))
    i2t_mr = round(float(np.mean(i2t_r)), 2)
    t2i_mr = round(float(np.mean(t2i_r)), 2)
    return {
        "method": METHOD,
        "dataset": "rsicd",
        "distractor_source": "rs5m",
        "gallery_size": size,
        "num_query_images": num_query_images,
        "num_query_texts": num_query_texts,
        "num_gallery_images": len(image_gallery),
        "num_gallery_texts": len(text_gallery),
        "i2t_r1": i2t_r[0],
        "i2t_r5": i2t_r[1],
        "i2t_r10": i2t_r[2],
        "t2i_r1": t2i_r[0],
        "t2i_r5": t2i_r[1],
        "t2i_r10": t2i_r[2],
        "rsum": round(float(sum(i2t_r) + sum(t2i_r)), 2),
        "i2t_mR": i2t_mr,
        "t2i_mR": t2i_mr,
        "mR": round((i2t_mr + t2i_mr) / 2.0, 2),
        "i2t_score_file": str(i2t_path),
        "t2i_score_file": str(t2i_path),
        "checkpoint": checkpoint,
        "time_seconds": round(time.time() - start, 2),
        "status": "ok",
        "error": "",
        "notes": "RSICD test queries; RS5M samples appended only as gallery distractors; FGVLA global+local scores are query-only.",
    }


def run_rs5m_distractor(args):
    checkpoint = checkpoint_for(args, "rsicd")
    summary_path = args.rs5m_distractor_root / "annotations" / "summary.json"
    sizes = [1000, 5000, 10000, 50000]
    if summary_path.is_file():
        sizes = args.rs5m_sizes or json.loads(summary_path.read_text(encoding="utf-8")).get("sizes", sizes)
    failures = []
    for size in sizes:
        row = {
            "method": METHOD,
            "dataset": "rsicd",
            "distractor_source": "rs5m",
            "gallery_size": size,
            "checkpoint": checkpoint,
            "status": "failed",
        }
        try:
            row = run_fgvla_rs5m_size(args, checkpoint, int(size))
        except Exception as exc:
            row["error"] = repr(exc)
            row["notes"] = "RS5M expanded-gallery evaluation failed before completion."
            failures.append("size {}: {}".format(size, repr(exc)))
            print("[RS5M][FGVLA] {}".format(failures[-1]), file=sys.stderr, flush=True)
        append_rs5m_result(args, row)
    if failures:
        raise RuntimeError("RS5M evaluation failed: " + "; ".join(failures))


def ensure_csv(path, header):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(header)


def append_csv(path, header, row):
    ensure_csv(path, header)
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([row.get(name, "") for name in header])


def scene_from_image(image_name):
    stem = Path(str(image_name)).stem.lower()
    stem = re.sub(r"[_-]?\d+$", "", stem)
    return stem or Path(str(image_name)).stem.lower() or "unknown"


def dataset_root(project_dir):
    return (project_dir / ".." / ".." / ".." / "Dataset").resolve()


def make_config(args, dataset_name, tag):
    project_dir = args.project_dir
    data_root = dataset_root(project_dir)
    (args.record_root / "logs").mkdir(parents=True, exist_ok=True)

    class DatasetConfig(pipeline.ConfigCommon):
        def __init__(self):
            super().__init__()
            self.model = "vit"
            self.lr = 0.001
            self.output_dir = Tools.new_dir(str(project_dir / "outputs" / f"{dataset_name}_fgvla_eval"))
            self.log_filename = str(
                args.record_root / "logs" / f"{tag}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
            )
            self.image_root = str(data_root / dataset_name / "images")
            if dataset_name.lower() == "rsicd" and getattr(args, "image_root_override", None):
                self.image_root = str(args.image_root_override)
            self.train_file = [str(project_dir / "prepared_data" / "finetune" / f"{dataset_name}_train.json")]
            self.val_file = str(project_dir / "prepared_data" / "finetune" / f"{dataset_name}_val.json")
            self.test_file = str(project_dir / "prepared_data" / "finetune" / f"{dataset_name}_test.json")
            if args.batch_size:
                self.batch_size_test = args.batch_size
                self.batch_size_test_text = args.batch_size
            if args.device == "cpu":
                self.device = "cpu"

    return DatasetConfig()


def build_runner(args, dataset_name, checkpoint, tag):
    pipeline.config = make_config(args, dataset_name, tag)
    runner = pipeline.Runner()
    runner.load_checkpoint(runner.model, checkpoint)
    runner.model.eval()
    return runner


def compute_scores(args, dataset_name, checkpoint, tag):
    matrix_dir = args.record_root / "matrices"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    runner = build_runner(args, dataset_name, checkpoint, tag)
    score_i2t, score_t2i = runner.evaluation(runner.create_dataset.test_loader)
    np.save(matrix_dir / f"{tag}_score_i2t.npy", score_i2t)
    np.save(matrix_dir / f"{tag}_score_t2i.npy", score_t2i)
    return score_i2t, score_t2i, runner.create_dataset.test_dataset


def ranks_i2t(scores, img2txt):
    ranks = []
    top_indices = []
    for image_idx, score in enumerate(scores):
        order = np.argsort(score)[::-1]
        positives = set(img2txt.get(image_idx, []))
        rank = min((np.where(order == txt_idx)[0][0] for txt_idx in positives), default=10 ** 9)
        ranks.append(rank)
        top_indices.append(order)
    return np.asarray(ranks), top_indices


def ranks_t2i(scores, txt2img):
    ranks = []
    top_indices = []
    for text_idx, score in enumerate(scores):
        order = np.argsort(score)[::-1]
        ranks.append(np.where(order == txt2img[text_idx])[0][0])
        top_indices.append(order)
    return np.asarray(ranks), top_indices



def metric_bundle(score_i2t, score_t2i, dataset, txt2img=None, img2txt=None):
    txt2img = txt2img or dataset.txt2img
    img2txt = img2txt or dataset.img2txt
    i2t_ranks, i2t_top = ranks_i2t(score_i2t, img2txt)
    t2i_ranks, t2i_top = ranks_t2i(score_t2i, txt2img)
    i2t_r = [round(100.0 * np.mean(i2t_ranks < k), 2) for k in (1, 5, 10)]
    t2i_r = [round(100.0 * np.mean(t2i_ranks < k), 2) for k in (1, 5, 10)]
    i2t_mr = round(float(np.mean(i2t_r)), 2)
    t2i_mr = round(float(np.mean(t2i_r)), 2)
    i2t_asp, t2i_asp, masp = compute_cider_asp(score_i2t, score_t2i, dataset.text, img2txt)
    return {
        "i2t_r1": i2t_r[0], "i2t_r5": i2t_r[1], "i2t_r10": i2t_r[2],
        "i2t_ASP": i2t_asp,
        "t2i_r1": t2i_r[0], "t2i_r5": t2i_r[1], "t2i_r10": t2i_r[2],
        "t2i_ASP": t2i_asp,
        "rsum": round(float(sum(i2t_r) + sum(t2i_r)), 2),
        "i2t_mR": i2t_mr, "t2i_mR": t2i_mr,
        "mR": round((i2t_mr + t2i_mr) / 2.0, 2),
        "mASP": masp,
        "_i2t_ranks": i2t_ranks, "_t2i_ranks": t2i_ranks,
        "_i2t_top": i2t_top, "_t2i_top": t2i_top,
    }


def strip_private(metrics):
    return {k: v for k, v in metrics.items() if not k.startswith("_")}


def write_metric_json(path, metrics):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(strip_private(metrics), f, indent=2)


def noisy_mappings(dataset, noise_ratio, seed, out_json):
    rng = random.Random(seed)
    txt2img = dict(dataset.txt2img)
    text_ids = list(txt2img.keys())
    n = int(round(len(text_ids) * noise_ratio))
    chosen = rng.sample(text_ids, min(n, len(text_ids)))
    image_ids = [txt2img[i] for i in chosen]
    shuffled = image_ids[:]
    rng.shuffle(shuffled)
    if len(shuffled) > 1 and shuffled == image_ids:
        shuffled = shuffled[1:] + shuffled[:1]
    for text_idx, image_idx in zip(chosen, shuffled):
        txt2img[text_idx] = image_idx
    img2txt = {i: [] for i in range(len(dataset.image))}
    for text_idx, image_idx in txt2img.items():
        img2txt[image_idx].append(text_idx)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"noise_ratio": noise_ratio, "seed": seed, "changed_text_ids": chosen, "txt2img": txt2img},
            f, indent=2,
        )
    return txt2img, img2txt


def scene_error_rows(dataset_name, dataset, metrics, checkpoint, log_file, record_root):
    scenes = [scene_from_image(x) for x in dataset.image]
    text_scenes = [scenes[dataset.txt2img[i]] for i in range(len(dataset.text))]
    rows = []
    for scene in sorted(set(scenes)):
        image_ids = [i for i, s in enumerate(scenes) if s == scene]
        text_ids = [i for i, s in enumerate(text_scenes) if s == scene]
        i2t_hits = np.mean(metrics["_i2t_ranks"][image_ids] < 5) if image_ids else 0.0
        t2i_hits = np.mean(metrics["_t2i_ranks"][text_ids] < 5) if text_ids else 0.0
        row = {
            "method": METHOD, "dataset": dataset_name, "scene": scene,
            "num_queries_i2t": len(image_ids),
            "i2t_recall_at5": round(100.0 * i2t_hits, 2),
            "i2t_error_rate": round(1.0 - float(i2t_hits), 4),
            "num_queries_t2i": len(text_ids),
            "t2i_recall_at5": round(100.0 * t2i_hits, 2),
            "t2i_error_rate": round(1.0 - float(t2i_hits), 4),
            "checkpoint": checkpoint, "log_file": log_file,
            "notes": "scene parsed from image filename prefix",
        }
        append_csv(record_root / "scene_error_rate.csv", CSV_HEADERS["scene"], row)
        rows.append(row)
    return rows


def write_visual_html(path, title, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = [
        "<!doctype html><meta charset='utf-8'>",
        "<style>body{font-family:Arial,sans-serif;margin:24px;}"
        ".gt{color:#118a32}.err{color:#c62828}.item{margin:8px 0}</style>",
        f"<h1>{html.escape(title)}</h1>",
    ]
    for row in rows:
        klass = "gt" if row["is_ground_truth"] else "err"
        parts.append(
            "<div class='item'>"
            f"<b>#{row['result_rank']}</b> "
            f"<span class='{klass}'>{'GT' if row['is_ground_truth'] else 'ERR'}</span> "
            f"{html.escape(str(row['result_text'] or row['result_path']))}"
            "</div>"
        )
    path.write_text("\n".join(parts), encoding="utf-8")


def visualization_rows(dataset_name, dataset, metrics, scene_rows, record_root):
    scenes = [scene_from_image(x) for x in dataset.image]
    text_scene = [scenes[dataset.txt2img[i]] for i in range(len(dataset.text))]
    by_scene = {r["scene"]: r for r in scene_rows}
    top_i2t_scenes = sorted(by_scene, key=lambda s: by_scene[s]["i2t_error_rate"], reverse=True)[:5]
    top_t2i_scenes = sorted(by_scene, key=lambda s: by_scene[s]["t2i_error_rate"], reverse=True)[:5]
    manifest = record_root / "visualization_manifest.csv"
    image_root = Path(getattr(dataset, "image_root", ""))

    def emit(direction, scene, query_ids):
        for rank_group, query_id in enumerate(query_ids[:30], start=1):
            rows_for_html = []
            if direction == "i2t":
                query_path = str(image_root / dataset.image[query_id])
                order = metrics["_i2t_top"][query_id][:5]
                positives = set(dataset.img2txt[query_id])
                for result_rank, text_idx in enumerate(order, start=1):
                    text_idx = int(text_idx)
                    rows_for_html.append({
                        "method": METHOD, "dataset": dataset_name, "direction": "i2t",
                        "scene": scene, "rank_group": rank_group, "query_id": query_id,
                        "query_path": query_path, "query_text": "", "result_rank": result_rank,
                        "result_id": text_idx,
                        "result_path": str(image_root / dataset.image[dataset.txt2img[text_idx]]),
                        "result_text": dataset.text[text_idx],
                        "is_ground_truth": text_idx in positives,
                        "is_error": text_idx not in positives,
                        "html_path": "", "notes": "top5 retrieval item; green=GT red=error",
                    })
                html_path = record_root / "visualizations" / "i2t" / f"{dataset_name}_{scene}_{query_id}.html"
            else:
                order = metrics["_t2i_top"][query_id][:5]
                positive = dataset.txt2img[query_id]
                for result_rank, image_idx in enumerate(order, start=1):
                    image_idx = int(image_idx)
                    rows_for_html.append({
                        "method": METHOD, "dataset": dataset_name, "direction": "t2i",
                        "scene": scene, "rank_group": rank_group, "query_id": query_id,
                        "query_path": "", "query_text": dataset.text[query_id],
                        "result_rank": result_rank, "result_id": image_idx,
                        "result_path": str(image_root / dataset.image[image_idx]),
                        "result_text": "", "is_ground_truth": image_idx == positive,
                        "is_error": image_idx != positive,
                        "html_path": "", "notes": "top5 retrieval item; green=GT red=error",
                    })
                html_path = record_root / "visualizations" / "t2i" / f"{dataset_name}_{scene}_{query_id}.html"
            write_visual_html(html_path, f"{dataset_name} {direction} {scene} query {query_id}", rows_for_html)
            for row in rows_for_html:
                row["html_path"] = str(html_path)
                append_csv(manifest, CSV_HEADERS["visual"], row)

    for scene in top_i2t_scenes:
        ids = [i for i, s in enumerate(scenes) if s == scene and metrics["_i2t_ranks"][i] >= 5]
        emit("i2t", scene, ids)
    for scene in top_t2i_scenes:
        ids = [i for i, s in enumerate(text_scene) if s == scene and metrics["_t2i_ranks"][i] >= 5]
        emit("t2i", scene, ids)


def eval_one(args, dataset_name, checkpoint, tag):
    score_i2t, score_t2i, dataset = compute_scores(args, dataset_name, checkpoint, tag)
    matrix_dir = args.record_root / "matrices"
    np.save(matrix_dir / f"{tag}_rank_i2t.npy", np.asarray([np.argsort(x)[::-1] for x in score_i2t]))
    np.save(matrix_dir / f"{tag}_rank_t2i.npy", np.asarray([np.argsort(x)[::-1] for x in score_t2i]))
    metrics = metric_bundle(score_i2t, score_t2i, dataset)
    write_metric_json(matrix_dir / f"{tag}_metrics.json", metrics)
    return metrics, dataset, score_i2t, score_t2i


def checkpoint_for(args, dataset_name):
    noise_level = int(args.train_noise_level)
    noise_tag = f"nc{noise_level:02d}"
    output_name = f"{dataset_name}_fgvla" if noise_level == 0 else f"{dataset_name}_fgvla_{noise_tag}"
    roots = [args.project_dir / "outputs" / output_name]
    if args.checkpoint_root:
        roots += [
            Path(args.checkpoint_root) / dataset_name,
            Path(args.checkpoint_root) / output_name,
            Path(args.checkpoint_root) / f"{dataset_name}_fgvla",
        ]
    names = ["checkpoint_best.pth", "checkpoint_last.pth", "best.pth", "last.pth"]
    for root in roots:
        for name in names:
            path = root / name
            if path.is_file():
                return str(path)
        if root.is_dir():
            pths = sorted(root.glob("*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
            if pths:
                return str(pths[0])
    raise FileNotFoundError(f"missing checkpoint for {dataset_name}: expected under {roots[0]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["main", "noisy", "zero_shot", "scene", "visual", "visual_degradation", "rs5m_distractor", "all"], default="all")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--record-root", type=Path, default=Path("../../experiment_records/2024_FGVLA"))
    parser.add_argument("--checkpoint-root", default="")
    parser.add_argument("--train-noise-level", type=int, default=0)
    parser.add_argument("--train-noise-levels", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--reset-records", action="store_true")
    parser.add_argument("--rs5m-distractor-root", type=Path, default=COMMON_ROOT.parent / "Dataset" / "rs5m_distractors")
    parser.add_argument("--rs5m-sizes", nargs="+", type=int, default=None)
    parser.add_argument("--rsicd-visual-degradation-root", type=Path, default=COMMON_ROOT.parent / "Dataset" / "rsicd_visual_degradation_test")
    args = parser.parse_args()

    args.project_dir = args.project_dir.resolve()
    args.record_root = args.record_root.resolve()
    if args.reset_records and args.record_root.exists():
        shutil.rmtree(args.record_root)
    args.record_root.mkdir(parents=True, exist_ok=True)

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    modes = ["main", "noisy", "zero_shot", "scene", "visual", "visual_degradation", "rs5m_distractor"] if args.mode == "all" else [args.mode]
    for dataset_name in args.datasets:
        if any(m in modes for m in ("main", "scene", "visual")):
            checkpoint = checkpoint_for(args, dataset_name)
            tag = f"{dataset_name}_main"
            start = time.time()
            metrics, dataset, score_i2t, score_t2i = eval_one(args, dataset_name, checkpoint, tag)
            log_file = str(args.record_root / "logs" / f"{tag}.log")
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            Path(log_file).write_text(json.dumps(strip_private(metrics), indent=2), encoding="utf-8")
            if "main" in modes:
                row = {"method": METHOD, "dataset": dataset_name, "split": "test",
                       "checkpoint": checkpoint, "log_file": log_file,
                       "notes": f"matrix evaluation in {time.time() - start:.1f}s"}
                row.update(strip_private(metrics))
                append_csv(args.record_root / "main_results.csv", CSV_HEADERS["main"], row)
            scene_rows = []
            if "scene" in modes or "visual" in modes:
                scene_rows = scene_error_rows(dataset_name, dataset, metrics, checkpoint, log_file, args.record_root)
            if "visual" in modes:
                visualization_rows(dataset_name, dataset, metrics, scene_rows, args.record_root)
        if "noisy" in modes:
            previous_train_noise = args.train_noise_level
            try:
                for train_noise_level in args.train_noise_levels:
                    args.train_noise_level = int(train_noise_level)
                    train_tag = f"{dataset_name}_train_noise_nc{args.train_noise_level:02d}"
                    train_checkpoint = checkpoint_for(args, dataset_name)
                    start = time.time()
                    metrics = eval_one(args, dataset_name, train_checkpoint, train_tag)[0]
                    log_file = str(args.record_root / "logs" / f"{train_tag}.log")
                    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
                    Path(log_file).write_text(json.dumps(strip_private(metrics), indent=2), encoding="utf-8")
                    row = {"method": METHOD, "dataset": dataset_name,
                           "train_noise_level": f"nc{args.train_noise_level:02d}", "split": "test",
                           "checkpoint": train_checkpoint, "log_file": log_file,
                           "notes": f"train_noise=nc{args.train_noise_level:02d}; clean test; matrix evaluation in {time.time() - start:.1f}s"}
                    row.update(strip_private(metrics))
                    append_csv(args.record_root / "train_noise_results.csv", CSV_HEADERS["train_noise"], row)
            finally:
                args.train_noise_level = previous_train_noise


    if "visual_degradation" in modes:
        checkpoint = checkpoint_for(args, "rsicd")
        previous_override = getattr(args, "image_root_override", None)
        for variant in visual_degradation_variants(args):
            args.image_root_override = variant["image_root"]
            tag = f"rsicd_visual_degradation_{variant['name']}"
            start = time.time()
            try:
                result = eval_one(args, "rsicd", checkpoint, tag)
                metrics = result[0]
                log_file = str(args.record_root / "logs" / f"{tag}.log")
                Path(log_file).parent.mkdir(parents=True, exist_ok=True)
                Path(log_file).write_text(json.dumps(strip_private(metrics), indent=2), encoding="utf-8")
                append_visual_degradation_result(args, variant, metrics, checkpoint, log_file, time.time() - start)
            finally:
                args.image_root_override = previous_override

    if "rs5m_distractor" in modes:
        run_rs5m_distractor(args)

    if "zero_shot" in modes:
        for source in args.datasets:
            source_checkpoint = checkpoint_for(args, source)
            for target in args.datasets:
                if source == target:
                    continue
                tag = f"zero_{source}_to_{target}"
                metrics, _, _, _ = eval_one(args, target, source_checkpoint, tag)
                log_file = str(args.record_root / "logs" / f"{tag}.log")
                Path(log_file).parent.mkdir(parents=True, exist_ok=True)
                Path(log_file).write_text(json.dumps(strip_private(metrics), indent=2), encoding="utf-8")
                row = {"method": METHOD, "source_dataset": source, "target_dataset": target,
                       "checkpoint": source_checkpoint, "log_file": log_file,
                       "notes": "zero-shot: source checkpoint on target test set, no finetune"}
                row.update(strip_private(metrics))
                append_csv(args.record_root / "zero_shot_matrix.csv", CSV_HEADERS["zero"], row)

    print(f"[FGVLA] suite finished: {args.record_root}")


if __name__ == "__main__":
    main()
