#!/usr/bin/env python3
"""Build a frozen class-frame ignore sidecar for reviewed affordance evaluation.

A rejected native annotation makes its exact affordance class/frame an
evaluation void. This suppresses both predictions and targets at scoring time;
it does not alter the source manifest, inference, or refinement.
"""

import csv
from pathlib import Path




KEY_FIELDS = ("visit_id", "video_id", "frame_id", "annot_id")


def load_rejected_keys(samples, data_root, reject_decisions):
    rejected, missing = set(), []
    videos = sorted({(str(row["visit_id"]), str(row["video_id"])) for row in samples})
    for visit_id, video_id in videos:
        path = Path(data_root) / visit_id / video_id / "affordance_review_metadata.csv"
        if not path.is_file(): missing.append(str(path)); continue
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("decision") in reject_decisions:
                    rejected.add(tuple(str(row[field]) for field in KEY_FIELDS))
    return rejected, missing


