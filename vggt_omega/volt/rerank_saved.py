"""Replay simple confidence rules on saved narrow-Volt masks; never run either model."""

import argparse
import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from vggt_omega.evaluation.instance_ap import accumulate_instances, make_instance_accumulator, summarize_instance_accumulator

TASK_LABELS = ["rotate", "key_press", "tip_push", "hook_pull", "pinch_pull", "hook_turn", "foot_push", "plug_in", "unplug"]


def features(rows, candidates, faro_ids):
    by_id = {int(row["track_id"]): row for row in candidates}
    cores = {key: np.asarray(faro_ids[np.asarray(row["faro_array_indices"])[np.asarray(row["coarse_membership"], bool)]], np.int64)
             for key, row in by_id.items()}
    masks = [np.asarray(row["vertex_indices"], np.int64) for row in rows]
    result = []
    for i, row in enumerate(rows):
        sources = [by_id[int(key)] for key in row["source_crop_ids"]]
        same = [source for source in sources if source["label"] == row["label"]]
        core_hit = any(np.intersect1d(masks[i], cores[int(source["track_id"])], assume_unique=True).size for source in same)
        agreement = min(np.log2(max(len(sources), 1)) / 2, 1.0)
        support = 1.0 if core_hit else 0.5 if same else 0.0
        original_i = float(row.get("volt_pre_rerank_confidence", row["confidence"]))
        conflict = max((np.intersect1d(masks[i], masks[j], assume_unique=True).size / min(len(masks[i]), len(masks[j]))
                        for j, other in enumerate(rows) if other["label"] != row["label"] and
                        float(other.get("volt_pre_rerank_confidence", other["confidence"])) > original_i), default=0.0)
        result.append(dict(agreement=agreement, support=support, conflict=conflict, source_crops=len(sources),
                           same_class_source=bool(same), same_class_core_hit=bool(core_hit)))
    return result


def variants(score, feature):
    a, v, c = (feature[key] for key in ("agreement", "support", "conflict"))
    return {"baseline": score, "agreement_005": score + .05*a, "agreement_010": score + .10*a,
            "support_005": score + .05*v, "support_010": score + .10*v,
            "conflict_005": score - .05*c, "conflict_010": score - .10*c,
            "agreement_support_005": score + .05*(a + v), "agreement_support_010": score + .10*(a + v),
            "combined_0025": score + .025*(a + v - c), "combined_005": score + .05*(a + v - c), "combined_010": score + .10*(a + v - c),
            "combined_020": score + .20*(a + v - c), "combined_050": score + .50*(a + v - c)}


class MaskView:
    def __init__(self, indices, points): self.indices, self.shape = indices, (len(indices), points)
    def __getitem__(self, index):
        mask = np.zeros(self.shape[1], dtype=bool)
        mask[self.indices[index]] = True
        return mask


def native_targets(visit, raw_ids, segment, instance, labels):
    valid = np.flatnonzero((instance >= 0) & (segment > 0) & (segment <= len(labels)))
    order = valid[np.argsort(instance[valid], kind="stable")]
    starts = np.r_[0, np.flatnonzero(instance[order][1:] != instance[order][:-1]) + 1]
    ends = np.r_[starts[1:], len(order)]
    return [dict(sample_id=visit, label=TASK_LABELS[int(segment[order[start]])-1], voxels=frozenset(raw_ids[order[start:end]].tolist()))
            for start, end in zip(starts, ends)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pointcept", type=Path, default=Path("/data/datasets/scenefun3d/downloads_pointcept/val"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--official", action="store_true", help="Also replay the released Volt evaluator from saved masks")
    parser.add_argument("--volt-root", type=Path, default=Path("../Volt"), help="Volt source checkout for --official")
    args = parser.parse_args()
    visits = sorted(path.name for path in (args.root / "scenes").iterdir() if (path / "scene.pt").is_file())
    assert len(visits) == 30, f"Expected 30 visits, got {len(visits)}"
    labels = list(torch.load(args.root / "scenes" / visits[0] / "scene.pt", map_location="cpu", weights_only=False, mmap=True)["labels"])
    pools = {name: make_instance_accumulator(labels, "mask3d") for name in variants(0, dict(agreement=0, support=0, conflict=0))}
    feature_rows, saved_rerank = [], False
    if args.official:
        sys.path[:0] = [str(args.volt_root.resolve() / "research"), str(args.volt_root.resolve())]
        from compare_scenefun3d_tta import compact_matches, evaluator
        tester = evaluator(SimpleNamespace(data=SimpleNamespace(names=["background", *TASK_LABELS], num_classes=len(TASK_LABELS)+1, ignore_index=-1)))
        official_records, official_scores, official_indices = [], [], []
    for visit in visits:
        scene = torch.load(args.root / "scenes" / visit / "scene.pt", map_location="cpu", weights_only=False, mmap=True)
        with gzip.open(args.root / "candidates" / f"{visit}.pt.gz", "rb") as stream:
            shard = torch.load(stream, map_location="cpu", weights_only=False)
        point_root = args.pointcept / visit
        raw_ids = np.flatnonzero(np.load(point_root / "crop_mask.npy", mmap_mode="r"))
        assert np.array_equal(raw_ids, shard["faro_vertex_indices"])
        segment, instance = np.load(point_root / "segment.npy"), np.load(point_root / "instance.npy")
        targets = native_targets(visit, raw_ids, segment, instance, labels)
        rows = scene["instances"]
        saved_rerank |= any("volt_pre_rerank_confidence" in row for row in rows)
        values = features(rows, shard["candidates"], np.asarray(shard["faro_vertex_indices"], np.int64))
        predictions = [dict(sample_id=visit, label=row["label"], voxels=frozenset(np.asarray(row["vertex_indices"], np.int64).tolist()))
                       for row in rows]
        for item, row, feature in zip(predictions, rows, values):
            original = float(row.get("volt_pre_rerank_confidence", row["confidence"]))
            item["scores"] = variants(original, feature)
            feature_rows.append(dict(visit=visit, label=row["label"], score=original, **feature))
        for name, pool in pools.items():
            accumulate_instances(pool, [{**item, "confidence": item["scores"][name]} for item in predictions], targets, labels)
        if args.official:
            indices = [np.searchsorted(raw_ids, np.asarray(row["vertex_indices"], np.int64)) for row in rows]
            assert all(np.array_equal(raw_ids[indices[i]], rows[i]["vertex_indices"]) for i in range(len(rows)))
            prediction = dict(pred_masks=MaskView(indices, len(segment)), pred_classes=np.asarray([TASK_LABELS.index(row["label"])+1 for row in rows]),
                              pred_scores=np.asarray([row["confidence"] for row in rows]))
            gt_matches, pred_matches = tester.associate_instances(prediction, torch.from_numpy(segment), torch.from_numpy(instance))
            official_indices.append({pred["uuid"]: pred["instance_id"] for group in pred_matches.values() for pred in group})
            official_records.append(compact_matches(gt_matches, pred_matches))
            official_scores.append([item["scores"] for item in predictions])
        print(f"{visit}: {len(rows)} masks, {len(targets)} GT", flush=True)
    report = dict(root=str(args.root), visits=len(visits), masks=len(feature_rows), gt=sum(pool["instance_micro"]["num_targets"] for name, pool in pools.items() if name == "baseline"),
                  rules={"agreement": "min(log2(number of source crops)/2, 1)",
                         "support": "1 if any same-class source core intersects mask; 0.5 if same-class source only; else 0",
                         "conflict": "maximum smaller-mask overlap with a higher-original-score, different-class mask"},
                  variants={})
    for name, pool in pools.items():
        summary = summarize_instance_accumulator(pool)
        per_class = summary["per_class_diagnostic"]
        report["variants"][name] = dict(macro={key: float(np.mean([row[key] for row in per_class.values()])) for key in ("AP_percent", "AP50_percent", "AP25_percent", "AR_percent", "AR50_percent", "AR25_percent")},
                                        micro={key: summary["instance_micro"][key] for key in ("AP_percent", "AP50_percent", "AP25_percent", "AR_percent", "AR50_percent", "AR25_percent", "tp50", "fp50", "fn50")},
                                        class_AP50={label: per_class[label]["AP50_percent"] for label in labels})
    report["feature_counts"] = dict(multiple_source=sum(row["source_crops"] > 1 for row in feature_rows),
                                    same_class_source=sum(row["same_class_source"] for row in feature_rows),
                                    same_class_core_hit=sum(row["same_class_core_hit"] for row in feature_rows),
                                    cross_class_conflict=sum(row["conflict"] > 0 for row in feature_rows))
    if args.official:
        report["official_variants"] = {}
        for name in pools:
            for record, lookup, scores in zip(official_records, official_indices, official_scores):
                for group in record["pred"].values():
                    for pred in group: pred["confidence"] = scores[lookup[pred["uuid"]]][name]
                for group in record["gt"].values():
                    for gt in group:
                        for pred in gt["matched_pred"]: pred["confidence"] = scores[lookup[pred["uuid"]]][name]
            result = tester.evaluate_matches(official_records)
            report["official_variants"][name] = dict(AP=100*result["all_ap"], AP50=100*result["all_ap_50%"],
                                                     AP25=100*result["all_ap_25%"],
                                                     class_AP={label: 100*result["classes"][label]["ap"] for label in labels},
                                                     class_AP50={label: 100*result["classes"][label]["ap50%"] for label in labels},
                                                     class_AP25={label: 100*result["classes"][label]["ap25%"] for label in labels})
        saved = json.loads((args.root / "all30_volt_matcher.json").read_text())
        saved_rule = "combined_005" if saved_rerank else "baseline"
        assert all(abs(report["official_variants"][saved_rule][key] - saved[key]) < 1e-8 for key in ("AP", "AP50", "AP25"))
    output = args.output or args.root / "rerank_saved_v1.json"
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({name: values["macro"] for name, values in report["variants"].items()}, indent=2))
    if args.official: print(json.dumps({name: {key: row[key] for key in ("AP", "AP50", "AP25")} for name, row in report["official_variants"].items()}, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__": main()
