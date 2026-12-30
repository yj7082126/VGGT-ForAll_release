"""SceneFun3D/Volt policy and artifact adapter for the portable experiment runner."""

import hashlib
from pathlib import Path

from automation.common import atomic_json, digest, git, read_json
from automation.project import Project

DATA_KEYS = ("data", "eval-data", "rgbd-data", "rgbd-eval-data")
PATH_KEYS = (*DATA_KEYS, "checkpoint", "volt-root")


class VoltProject(Project):
    """Keep Volt's data views, fixed comparison protocol and instance metrics in one adapter."""

    checkpoint_pattern = "ema_step_{step:06d}.pth"
    metric_format = "percent"

    def configure(self):
        """Resolve Volt inputs and preserve the original source mixture and ranking metric."""
        super().configure()
        for key in PATH_KEYS:
            if key == "volt-root" and self.config["baseline"][key] == "Volt":
                continue  # Resolve bundled source inside each dedicated experiment worktree.
            self.config["baseline"][key] = str((self.root / self.config["baseline"][key]).resolve())
        if self.config["primary_metric"] != "rgbd.open_micro_f1":
            raise ValueError("Volt ranks RGB-D micro F1")
        if self.config.get("metric_direction", "max") != "max":
            raise ValueError("Volt maximizes RGB-D micro F1")
        if self.config["baseline"]["rgbd-share"] != 0.5:
            raise ValueError("the baseline and comparison protocol use the fixed 50/50 source mixture")

    def validate_arguments(self, arguments):
        """Keep Volt's existing hard limits on the three permitted training overrides."""
        hard = {"early-lr": (1e-7, 1e-3), "late-lr": (1e-7, 1e-3), "accumulate": (1, 16)}
        if set(self.config["argument_bounds"]) - hard.keys():
            raise ValueError("argument policy cannot modify evaluation, splits, mixture, or launch controls")
        for name, (low, high) in self.config["argument_bounds"].items():
            if not hard[name][0] <= low <= high <= hard[name][1]:
                raise ValueError(f"bounds exceed hard policy: {name}")
        super().validate_arguments(arguments)

    def prepare(self, state_root):
        """Keep source datasets read-only while placing class-index caches in campaign-local dataset views."""
        config = self.config
        arguments, provenance = dict(config["baseline"]), {}
        for key in DATA_KEYS:
            source = Path(arguments[key]); target = Path(state_root) / "data" / key
            target.mkdir(parents=True)
            manifest = read_json(source / "manifest.json")
            index_path = source / "native_classes_index.json"
            index = read_json(index_path) if index_path.exists() else {}
            local_index = {}
            for row in manifest["rows"]:
                name = row["file"]; filename = str((source / name).resolve())
                if not Path(filename).is_file():
                    raise FileNotFoundError(filename)
                if row.get("variant", 0) == 0:
                    if name in index:
                        local_index[filename] = index[name]
                    elif not row.get("has_instance"):
                        local_index[filename] = {}
                    else:
                        import numpy as np
                        with np.load(filename) as sample:
                            segment, instance = sample["segment"], sample["instance"]
                        active = (segment > 0) & (instance >= 0)
                        local_index[filename] = {
                            str(int(c)): np.unique(instance[active & (segment == c)]).astype(int).tolist()
                            for c in np.unique(segment[active])}
                row["file"] = filename
            atomic_json(target / "manifest.json", manifest)
            atomic_json(target / "native_classes_index.json", local_index)
            provenance[str(source / "manifest.json")] = digest(source / "manifest.json")
            provenance[str(target / "manifest.json")] = digest(target / "manifest.json")
            provenance[str(target / "native_classes_index.json")] = digest(target / "native_classes_index.json")
            arguments[key] = str(target)
        provenance[config["baseline"]["checkpoint"]] = digest(config["baseline"]["checkpoint"])
        config["data_views"] = {key: arguments[key] for key in DATA_KEYS}
        return arguments, provenance

    def provenance(self):
        """Record bundled source hashes or an explicitly selected external Volt checkout."""
        if self.config["baseline"]["volt-root"] == "Volt":
            volt = self.root / "Volt"
            return dict(vendored_volt={str(p.relative_to(volt)): digest(p) for p in volt.rglob("*")
                                      if p.is_file() and "__pycache__" not in p.parts})
        volt = Path(self.config["baseline"]["volt-root"])
        return dict(external_commit=git(volt, "rev-parse", "HEAD"),
                    external_diff=hashlib.sha256(git(volt, "diff", "HEAD", "--binary").encode()).hexdigest())

    def integrity(self, state):
        """Check reference Volt source while approved edits use the committed experiment worktree."""
        state = state.get("project_provenance", state)
        if "vendored_volt" in state:
            if self.provenance() != state:
                raise RuntimeError("reference bundled Volt source changed")
            return
        volt = self.config["baseline"]["volt-root"]
        if git(volt, "rev-parse", "HEAD") != state["external_commit"]:
            raise RuntimeError("external Volt checkout changed")
        if state.get("external_diff") is not None:
            current = hashlib.sha256(git(volt, "diff", "HEAD", "--binary").encode()).hexdigest()
            if current != state["external_diff"]:
                raise RuntimeError("external Volt working changes differ from campaign initialization")

    def environment(self, run_id):
        """Supply the existing trainer's managed-run marker for checkpoint retention and output ownership."""
        return dict(super().environment(run_id), VOLT_AUTOMATION_RUN_ID=run_id)

    def summary(self, trial):
        """Keep aggregate initial metrics in model context instead of every initial crop record."""
        summary = super().summary(trial)
        summary["initial"] = {key: summary["initial"][key] for key in ("summary", "rgbd_summary")
                              if key in summary["initial"]}
        return summary

    def complete(self, trial, result):
        """Verify attachment provenance and consolidate only this completed managed trial's checkpoints."""
        source = Path(trial["source_output"])
        if trial.get("attached"):
            declared = read_json(source / "selection.json")
            if declared["world_size"] != len(self.config["gpus"].split(",")):
                raise ValueError("attached baseline used a different GPU count")
            for name, expected in self.config["baseline"].items():
                actual = declared["args"][name.replace("-", "_")]
                if name in {"data", "eval-data", "rgbd-data", "rgbd-eval-data", "checkpoint", "volt-root"}:
                    actual = str((self.root / actual).resolve())
                    expected = str((self.root / expected).resolve())
                if actual != expected:
                    raise ValueError(f"attached baseline differs from the fixed protocol: {name}")
        summary = super().complete(trial, result)
        if not trial.get("attached"):
            keep = {"last.pth", "best.pth", Path(summary["best_checkpoint"]).name}
            for pattern in ("stage_*.pth", "ema_step_*.pth"):
                for path in source.glob(pattern):
                    if path.name not in keep:
                        path.unlink()
        return summary

    def describe(self, trial, summary):
        """Explain RGB-D detections, initialization, native preservation and the retained peak."""
        s = summary
        text = ""
        row = s["best"]
        if row:
            rgbd = row["rgbd"]
            text += (f"The best retained checkpoint reached {100 * rgbd['open_micro_f1']:.2f}% "
                     f"RGB-D micro F1 at step {row['step']:,}.")
            initial = s["initial"].get("rgbd_summary", {}).get("open_micro_f1")
            if initial is not None:
                text += f" This is {100 * (rgbd['open_micro_f1'] - initial):+.2f} pp versus initialization."
            if all(k in rgbd for k in ["open_tp", "open_fp", "open_fn"]):
                tp, fp, fn = (rgbd[k] for k in ["open_tp", "open_fp", "open_fn"])
                text += (f" It has {tp} true positives, {fp} false positives and {fn} missed targets "
                         f"(precision {100 * tp / max(1, tp + fp):.2f}%, "
                         f"recall {100 * tp / max(1, tp + fn):.2f}%).")
            if "open_micro_f1" in row:
                text += f" Native micro F1 at that checkpoint is {100 * row['open_micro_f1']:.2f}%."
            text += "\n\n"
        latest = s.get("latest")
        if latest:
            text += (f"Latest evaluation: step {latest['step']:,} of {trial['arguments']['steps']:,}, "
                     f"RGB-D micro F1 {100 * latest['rgbd']['open_micro_f1']:.2f}%.")
            if row and latest["step"] != row["step"]:
                delta = 100 * (latest["rgbd"]["open_micro_f1"] - row["rgbd"]["open_micro_f1"])
                text += f" This is {delta:+.2f} pp versus the retained peak."
            text += "\n\n"
        elif not s.get("artifact_error"):
            text += "Waiting for the first evaluation; no progress is inferred from missing rows.\n\n"
        return text
