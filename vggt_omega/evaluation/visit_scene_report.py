"""Compact 3D and 2D affordance reports from saved inference scenes."""

import base64
import colorsys
import html
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.colors import qualitative
import torch

from vggt_omega.utils.visualization import AFFORDANCE_COLORS, AFFORDANCE_LABELS, _rgb_strings, _sample


def _box_lines(low, high):
    corners = np.array([[high[j] if i & (1 << j) else low[j] for j in range(3)] for i in range(8)])
    edges = [(i, i ^ (1 << axis)) for i in range(8) for axis in range(3) if not i & (1 << axis)]
    return [
        np.array([value for i, j in edges for value in (corners[i, k], corners[j, k], np.nan)])
        for k in range(3)
    ]


def plotly_figure_renderer(
    xyz, rgb, instances, labels, *,
    scene_name="Scene", point_ids=None, targets=(), initial=None, candidates=(),
    comparisons=None, label_colors=None, max_background=120_000,
    max_mask_points=12_000, default_view=None,
    export_html=None,
):
    """Show a colored cloud and optional GT, proposals, crops, and predictions.

    All mask indices refer to rows of the full ``xyz`` array. ``point_ids`` limits
    only the RGB background, so instance masks retain their original point IDs.
    No dataset parser, annotations, or evaluation scores are required.
    """
    xyz, rgb = np.asarray(xyz), np.asarray(rgb)
    labels = list(labels)
    instances = list(instances)
    targets = list(targets)
    candidates = list(candidates)
    initial = initial or {}
    comparisons = comparisons or {}
    if point_ids is None:
        point_ids = np.arange(len(xyz), dtype=np.int64)
    else:
        point_ids = np.asarray(point_ids, dtype=np.int64)

    palette = {
        label: "rgb({},{},{})".format(*(color * 255).astype(int))
        for label, color in zip(AFFORDANCE_LABELS, AFFORDANCE_COLORS)
    }
    palette.update({
        label: qualitative.Alphabet[i % len(qualitative.Alphabet)]
        for i, label in enumerate(labels) if label not in palette
    })
    if label_colors:
        palette.update(label_colors)

    background = _sample(point_ids, max_background, np.random.default_rng(42))
    traces = [
        go.Scatter3d(
            x=xyz[background, 0],
            y=xyz[background, 1],
            z=xyz[background, 2],
            mode="markers",
            name="RGB point cloud",
            hoverinfo="skip",
            marker=dict(size=2, opacity=0.70, color=_rgb_strings(rgb[background])),
        )
    ]
    groups = ["background"]

    def add(ids, name, group, color, seed):
        ids = np.asarray(list(ids) if isinstance(ids, (set, frozenset)) else ids, dtype=np.int64)
        if not len(ids):
            return
        shown = _sample(ids, max_mask_points, np.random.default_rng(seed))
        traces.append(
            go.Scatter3d(
                x=xyz[shown, 0],
                y=xyz[shown, 1],
                z=xyz[shown, 2],
                mode="markers",
                name=name,
                customdata=shown,
                marker=dict(size=3, opacity=0.87, color=color),
                hovertemplate=name
                + "<br>Point ID %{customdata}<br>x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra></extra>",
            )
        )
        groups.append(group)

    for i, target in enumerate(targets):
        label = target["label"]
        add(target["voxels"], f"GT {i} · {label}", "gt", palette[label], 100 + i)
    for i, label in enumerate(labels):
        add(initial.get(label, []), f"Lifted {label}", "initial", palette[label], 200 + i)
    for i, candidate in enumerate(candidates):
        track_id = candidate.get("track_id", i)
        hue = colorsys.hsv_to_rgb((i * 0.618034) % 1, 0.85, 1)
        color = "rgb({},{},{})".format(*(int(value * 255) for value in hue))
        add(
            candidate.get("vertex_indices", []),
            f"Candidate {track_id} · {candidate['label']}",
            "candidates",
            color,
            300 + i,
        )
        if "crop_low" in candidate and "crop_high" in candidate:
            x, y, z = _box_lines(candidate["crop_low"], candidate["crop_high"])
            traces.append(
                go.Scatter3d(
                    x=x,
                    y=y,
                    z=z,
                    mode="lines",
                    name=f"Crop {track_id}",
                    showlegend=False,
                    line=dict(color="yellow", width=4),
                    hoverinfo="skip",
                )
            )
            groups.append("boxes")
    for i, row in enumerate(instances):
        label = row["label"]
        add(
            row["vertex_indices"],
            f"Final {i} · {label} · {float(row['confidence']):.3f}",
            "final",
            palette[label],
            400 + i,
        )
    for name, rows in comparisons.items():
        for i, row in enumerate(rows):
            label = row["label"]
            add(
                row["vertex_indices"],
                f"{name} {i} · {label}",
                f"comparison:{name}",
                palette[label],
                600 + i,
            )

    choices = [("RGB point cloud", "background")]
    if targets:
        choices.append(("Ground truth", "gt"))
    if any(len(ids) for ids in initial.values()):
        choices.append(("Initial lifted masks", "initial"))
    if candidates:
        choices.append(("Candidates and crop boxes", "candidates"))
        if targets:
            choices.append(("GT and candidates", "overlay"))
    if instances:
        choices.append(("Final predictions", "final"))
    choices.extend((name, f"comparison:{name}") for name, rows in comparisons.items() if rows)
    available = {mode for _, mode in choices}
    mode = default_view if default_view in available else (
        "gt" if targets else "final" if instances else "background")

    def visible(selected):
        return [
            group == "background" or group == selected
            or (selected in ("candidates", "overlay") and group == "boxes")
            or (selected == "overlay" and group in ("gt", "candidates"))
            for group in groups
        ]

    fig = go.Figure(traces)
    for trace, show in zip(fig.data, visible(mode)):
        trace.visible = show
    title = next(name for name, key in choices if key == mode)
    fig.update_layout(
        height=900,
        margin=dict(t=85, l=0, r=0, b=0),
        scene=dict(aspectmode="data"),
        title=f"{scene_name}: {title}",
        updatemenus=[
            dict(
                type="dropdown",
                x=0,
                y=1.07,
                active=next(i for i, (_, key) in enumerate(choices) if key == mode),
                buttons=[
                    dict(
                        label=name,
                        method="update",
                        args=[{"visible": visible(key)}, {"title.text": f"{scene_name}: {name}"}],
                    )
                    for name, key in choices
                ],
            )
        ],
    )
    if export_html is not None:
        fig.write_html(export_html, include_plotlyjs=True, config=dict(scrollZoom=True, displaylogo=False))
    return fig



def write_scene_dagger_report(scene_path):
    """Write a self-contained 3D and image-overlay report from a Dagger scene or RGB-only prediction."""
    scene_path = Path(scene_path)
    scene = torch.load(scene_path, map_location="cpu", weights_only=False, mmap=True)
    scene_name = scene_path.parent.name
    is_dagger = "instances" in scene
    if not is_dagger:
        with np.load(scene_path.with_name("reconstruction.npz")) as reconstruction:
            scene = {
                "labels": reconstruction["labels"].tolist(), "instances": [],
                "scene_xyz": reconstruction["xyz"], "scene_rgb": reconstruction["rgb"],
                "scene_point_ids": np.arange(len(reconstruction["class_id"])),
                "reconstruction_class_ids": reconstruction["class_id"], "visualization_points": 70_000,
            }
    labels = list(scene["labels"])
    sample_ids = np.asarray(scene["scene_point_ids"], np.int64)
    instances = []
    for row in scene["instances"]:
        native_ids = np.asarray(row["vertex_indices"], np.int64)
        positions = np.searchsorted(sample_ids, native_ids)
        valid = positions < len(sample_ids)
        valid[valid] = sample_ids[positions[valid]] == native_ids[valid]
        instances.append({**row, "vertex_indices": positions[valid]})
    xyz = np.asarray(scene["scene_xyz"])
    comparisons = {}
    if "reconstruction_class_ids" in scene:
        classes = np.asarray(scene["reconstruction_class_ids"])
        comparisons["VGGT-ForAll"] = [
            {"label": label, "vertex_indices": np.flatnonzero(classes == class_id)}
            for class_id, label in enumerate(labels, 1) if (classes == class_id).any()
        ]
    visible = np.arange(len(xyz))
    if scene.get("geometry_source") != "rendered_scan":
        masks = [row["vertex_indices"] for row in instances if len(row["vertex_indices"])]
        focus = np.unique(np.concatenate(masks)) if masks else visible
        low, high = np.quantile(xyz[focus], [0.005, 0.995], axis=0)
        padding = np.maximum(0.25 * (high - low), 0.75)
        low, high = low - padding, high + padding
        visible = np.flatnonzero(((xyz >= low) & (xyz <= high)).all(axis=1))
    for rows in (instances, *comparisons.values()):
        for row in rows:
            row["vertex_indices"] = np.intersect1d(row["vertex_indices"], visible)
    cloud = plotly_figure_renderer(
        xyz, scene["scene_rgb"], instances, labels, point_ids=visible, scene_name=scene_name,
        default_view="final" if is_dagger else "comparison:VGGT-ForAll",
        comparisons=comparisons, max_background=scene.get("visualization_points", 120_000),
    )

    encoded = base64.b64encode(scene_path.with_name("sample.png").read_bytes()).decode("ascii")

    report_path = scene_path.with_name("report.html")
    report_path.write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<title>{html.escape(scene_name)}</title>'
        '<style>body{font:15px system-ui;margin:24px auto;max-width:1300px}'
        'h1,h2{margin:12px 0}img{max-width:100%;height:auto}</style></head><body>'
        f'<h1>{html.escape(scene_name)}</h1>'
        + ('<h2>VGGT-ForAll-Dagger · 3D point cloud</h2>' if is_dagger else
           '<h2>VGGT-ForAll · 3D reconstruction</h2>')
        + pio.to_html(cloud, full_html=False, include_plotlyjs=True)
        + '<h2>VGGT-ForAll · 2D affordances</h2>'
        + f'<img src="data:image/png;base64,{encoded}" alt="Base-model affordance overlays">'
        + '</body></html>', encoding="utf-8",
    )
    return {"path": str(report_path)}


