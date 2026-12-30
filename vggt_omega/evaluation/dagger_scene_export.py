"""Build scene-wide Dagger candidates and refine point-cloud masks in memory."""

import numpy as np

from vggt_omega.evaluation.scene_candidates import (
    make_pixel_vote_candidates, assemble_scene_proposals, select_scene_tracks,
)
from vggt_omega.evaluation.proposal_association import extract_frame_proposals
from vggt_omega.evaluation.volt_crop_refinement import refine_volt_narrow
from vggt_omega.utils.affordance_mask import decode_soft_scene_proposals


def append_scene_evidence_only(payload, scene_evidence, sample_index=0, 
                               foreground_probability_threshold=0.20, component_pixels=16):
    """Extract soft foreground proposals for the released v3 crop protocol."""
    logits = payload["coarse_logits"][:, 1:].float().permute(1, 0, 2, 3).unsqueeze(0)
    decoded = decode_soft_scene_proposals(logits, foreground_probability_threshold)

    proposals, proposal_map = extract_frame_proposals(
        decoded["affordance_masks"],
        decoded["affordance_probabilities"],
        payload["class_labels"][1:],
        min_component_pixels=component_pixels,
    )
    scene_evidence.append({
        "window_index": sample_index,
        "video_id": payload["video_id"],
        "frame_ids": payload["frame_ids"],
        "proposals": proposals,
        "proposal_map": proposal_map,
        "selected_tracks": [],
        "reference_depth": payload["reference_depth"].numpy(),
        "reference_depth_mask": payload["reference_depth_mask"].numpy(),
        "reference_camera_to_world": payload["reference_camera_to_world"].numpy(),
        "reference_intrinsics": payload["reference_intrinsics"].numpy(),
    })
    return len(proposals)


def scene_global_candidates(evidence, xyz, rgb, point_ids, labels, spatial, min_support_views=2):
    """Associate RGB-D evidence and construct the same scene-wide candidates used for inference."""

    graph, reference, sources, diagnostic = assemble_scene_proposals(
        evidence,
        labels,
        faro_spatial_index=spatial,
        min_common_faro_vertices=3,
        min_support_overlap=0.12,
        selection_mode="v3",
    )
    evidence.clear()
    before_gate = len(sources)

    graph, sources, selected = select_scene_tracks(
        graph, sources, min_support_views, "v3",
        0,
        96,
        12,
        0.12,
    )

    diagnostic["groups_below_view_support"] = before_gate - selected
    diagnostic["selected_groups"] = selected
    vote_kwargs = {
        "padding_m": 0.08,
        "crop_quantile": 0.01,
        "depth_rel_tol": 0.02,
        "depth_abs_tol": 0.03,
        "vote_threshold": 0.25,
        "min_views": 1,
    }
    candidates = make_pixel_vote_candidates(0, "scene",
        {"association_graph": graph, "faro_xyz": xyz, "faro_rgb": rgb, "faro_ids": point_ids}, labels,
        reference["depth"], reference["depth_mask"], reference["camera_to_world"], reference["intrinsics"],
        faro_spatial_index=spatial, seed_trim_radius_m=0.30, **vote_kwargs)

    del graph, reference
    rows = [
        {
            key: candidate[key]
            for key in (
                "track_id", "label", "class_index", "confidence", "faro_array_indices",
                "full_crop_array_indices", "crop_low", "crop_high", "vote_score",
                "support_views", "visible_views", "coarse_membership",
            )
        }
        | {"source": sources[int(candidate["track_id"])]}
        for candidate in candidates
    ]
    diagnostic.update(candidates=len(candidates), selection_mode="v3")
    return rows, diagnostic


def scene_global_refined_instances(
    evidence, xyz, rgb, point_ids, labels, spatial, normals,
    *, volt_root, volt_checkpoint, device="cuda", volt_tta=False, min_support_views=2,
):
    """Build point-cloud candidates from every selected view, then refine once per scene."""
    rows, diagnostic = scene_global_candidates(
        evidence, xyz, rgb, point_ids, labels, spatial, min_support_views,
    )
    scene = dict(xyz=np.asarray(xyz, np.float32), color=(rgb * 255).clip(0, 255).astype(np.uint8),
                 normal=np.asarray(normals, np.float32), faro_ids=point_ids)
    instances, crop_diagnostic = refine_volt_narrow(
        scene, rows, volt_root, volt_checkpoint, device=device, tta=volt_tta,
    )
    diagnostic.update(crop_diagnostic, refiner_backend="volt_narrow")
    return instances, diagnostic, rows
