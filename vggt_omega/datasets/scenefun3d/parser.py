#
# Helpers for parsing the data
#
# SceneFun3D Toolkit
#

import json
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
from collections import defaultdict
import cv2
import imageio
import lmdb
import numpy as np
import open3d as o3d
import pandas as pd

from .paths import data_asset_to_path
from .rigid_interpolation import rigid_interp_geodesic, rigid_interp_split


@dataclass(frozen=True)
class LmdbRef:
    """A lightweight reference to a single record stored in an LMDB-backed asset."""
    lmdb_path: str
    timestamp: str


class LmdbAssetReader:
    """Read-only helper around a single LMDB asset store."""

    def __init__(self, lmdb_path):
        self.lmdb_path = Path(lmdb_path)
        self.env = lmdb.open(str(self.lmdb_path), 
            subdir=True, readonly=True, lock=False, readahead=False, meminit=False,
        )

    def keys(self):
        with self.env.begin(write=False) as txn:
            keys = txn.get(b"__keys__")
        return json.loads(keys.decode("utf-8"))

    def record_bytes(self, timestamp):
        with self.env.begin(write=False) as txn:
            data = txn.get(f"data:{timestamp}".encode("utf-8"))
        return data

    def record_meta(self, timestamp):
        with self.env.begin(write=False) as txn:
            data = txn.get(f"meta:{timestamp}".encode("utf-8"))
        return json.loads(data.decode("utf-8"))

    def close(self):
        self.env.close()


class LmdbAssetWriter:
    """Write-only helper around a single LMDB asset store."""

    def __init__(self, lmdb_path, map_size=1 << 40):
        self.lmdb_path = Path(lmdb_path)
        self.lmdb_path.parent.mkdir(parents=True, exist_ok=True)
        self.env = lmdb.open(str(self.lmdb_path), 
            subdir=True, create=True, map_size=map_size, lock=True, readahead=False, meminit=False,
        )
        with self.env.begin(write=False) as txn:
            existing = txn.get(b"__keys__")
        self.keys = json.loads(existing.decode("utf-8")) if existing is not None else []

    def write_bytes(self, timestamp, data, meta=None):
        with self.env.begin(write=True) as txn:
            txn.put(f"data:{timestamp}".encode("utf-8"), data)
            if meta is not None:
                txn.put(f"meta:{timestamp}".encode("utf-8"), json.dumps(meta).encode("utf-8"),)
        self.keys.append(timestamp)

    def write(self, timestamp, frame_data, meta=None):
        buffer = BytesIO()
        np.savez_compressed(buffer, **frame_data)
        self.write_bytes(timestamp, buffer.getvalue(), meta=meta)

    def close(self):
        with self.env.begin(write=True) as txn:
            txn.put(b"__keys__", json.dumps(sorted(set(self.keys))).encode("utf-8"),)
        self.env.close()


class DataParser:
    ## A class for parsing data files in the SceneFun3D dataset.

    def __init__(self, root, split):
        ## Initialize the DataParser instance with the root path.
        self.root = Path(root)
        self.split = split
        self.data_root_path = self.root
        if split not in ("", ".") and (self.root / split).is_dir():
            self.data_root_path = self.root / split

    @cached_property
    def df(self):
        """Load benchmark rows only when enumerating dataset visits or videos."""
        return self.get_split_rows()

    def get_data_asset_path(self, data_asset_identifier, visit_id, video_id=None, **path_args):
        ## Get the file path for a specified data asset.
        data_path = str(data_asset_to_path[data_asset_identifier])
        replacements = {"data_dir": self.data_root_path, "visit_id": visit_id, "video_id": video_id, **path_args}
        for key, value in replacements.items():
            if value is not None:
                data_path = data_path.replace(f"<{key}>", str(value))
        return Path(data_path)

    def get_split_rows(self):
        benchmark_dir = self.root.parent / "benchmark_file_lists"

        split_csv_path = benchmark_dir / f"{self.split}_set.csv"
        if self.split not in ("", ".") and split_csv_path.is_file():
            return pd.read_csv(split_csv_path, dtype=str)

        train_val_path = benchmark_dir / "train_val_set.csv"
        if self.split in {"train", "val"}:
            scenes_path = benchmark_dir / f"{self.split}_scenes.txt"
            rows = pd.read_csv(train_val_path, dtype=str)
            scene_ids = pd.read_csv(scenes_path, header=None, names=["visit_id"], dtype=str)
            return rows.merge(scene_ids, on="visit_id", how="inner")[["visit_id", "video_id"]]
        else:
            return pd.read_csv(train_val_path, dtype=str)

    def get_visits(self) -> list:
        return sorted(self.df["visit_id"].drop_duplicates().tolist())

    def get_videos(self, visit_id) -> list:
        return sorted(self.df.loc[self.df["visit_id"] == str(visit_id), "video_id"].tolist())
    
    def get_asset_mapping(self, asset_path, suffix):
        asset_path = Path(asset_path)
        if asset_path.is_dir():
            return { asset.stem.split("_")[1]: asset for asset in sorted(asset_path.glob(f"*{suffix}"))}
        elif asset_path.with_suffix(".lmdb").is_dir():
            reader = LmdbAssetReader(asset_path.with_suffix(".lmdb"))
            return {ts: LmdbRef(lmdb_path=asset_path.with_suffix(".lmdb"), timestamp=ts) for ts in reader.keys()}
        else:
            raise FileNotFoundError("Asset directory does not exists")

    def get_frame_asset_mapping(self, visit_id, video_id, data_asset_identifier, suffix_by_asset):
        asset_path = self.get_data_asset_path(data_asset_identifier, visit_id, video_id,)
        return self.get_asset_mapping(asset_path, suffix_by_asset[data_asset_identifier])
    
    def read_lmdb_bytes(self, asset_ref):
        reader = LmdbAssetReader(asset_ref.lmdb_path)
        return reader.record_bytes(asset_ref.timestamp)

    def get_mask_writer(self, visit_id: str, video_id: str, mask_type: str, map_size: int = 1 << 40):
        return LmdbAssetWriter(self.get_data_asset_path("owl_mask_lmdb", visit_id, video_id, mask_type=mask_type), map_size=map_size,)

    def TrajStringToMatrix(self, traj_str):
        """
        Converts a line from the camera trajectory file into translation and rotation matrices.
        Args:
            traj_str (str): A space-delimited string where each line represents a camera pose at a particular timestamp.
                            The line consists of seven columns:
                - Column 1: timestamp
                - Columns 2-4: rotation (axis-angle representation in radians)
                - Columns 5-7: translation (in meters)

        Returns:
            (tuple): A tuple containing:
                - ts (str): Timestamp.
                - Rt (numpy.ndarray): 4x4 transformation matrix representing rotation and translation.
        """
        tokens = traj_str.split()
        if len(tokens) != 7:
            raise ValueError("Trajectory line must have exactly 7 space-delimited values.")
        ts = tokens[0]

        # Rotation in angle axis
        angle_axis = [float(tokens[1]), float(tokens[2]), float(tokens[3])]
        r_w_to_p, _ = cv2.Rodrigues(np.asarray(angle_axis))

        # Translation
        t_w_to_p = np.asarray([float(tokens[4]), float(tokens[5]), float(tokens[6])])
        extrinsics = np.eye(4, 4)
        extrinsics[:3, :3] = r_w_to_p
        extrinsics[:3, -1] = t_w_to_p
        Rt = np.linalg.inv(extrinsics)
        return (ts, Rt)

    def get_camera_trajectory(self, visit_id, video_id, pose_source="colmap"):
        ## Retrieve the camera trajectory from a file and convert it into a dictionary whose keys are timestamps and
        ## values are the corresponding camera poses.

        data_asset_identifier = "lowres_poses" if pose_source == "arkit" else "hires_poses"
        traj_file_path = self.get_data_asset_path(data_asset_identifier, visit_id, video_id,)
        traj = Path(traj_file_path).read_text().splitlines()

        # Convert trajectory to a dictionary
        poses_from_traj = {}
        for line in traj:
            traj_timestamp = float(line.split(" ")[0])
            traj_timestamp = f"{round(traj_timestamp, 3):.3f}" if pose_source == "arkit" else f"{traj_timestamp}"
            traj_value = np.array(self.TrajStringToMatrix(line)[1].tolist())
            poses_from_traj[traj_timestamp] = traj_value

        return poses_from_traj

    def get_laser_scan(self, visit_id):
        """Load a point cloud from a .ply file containing laser scan data."""
        return o3d.io.read_point_cloud(str(self.get_data_asset_path("laser_scan_5mm", visit_id)))
    
    def get_transform(self, visit_id, video_id):
        ## Load the transformation matrix from a .npy file. This transformation matrix converts coordinates from the Faro laser scan coordinate system to the ARKit coodinate system.
        return np.load(self.get_data_asset_path("transform", visit_id, video_id))
    
    def get_arkit_reconstruction(self, visit_id, video_id, format="point_cloud"):
        """
        Load ARKit mesh reconstruction data based on the iPad video sequence from a .ply file.
        """
        mesh_path = str(self.get_data_asset_path("arkit_mesh", visit_id, video_id))

        if format == "point_cloud":
            mesh = o3d.io.read_point_cloud(mesh_path)
        elif format == "mesh":
            mesh = o3d.io.read_triangle_mesh(mesh_path)
        else:
            raise ValueError(f"Unknown mesh format {format}")
        return mesh

    def get_rgb_frames(self, visit_id, video_id, data_asset_identifier="hires_wide"):
        ## Retrieve the paths to the RGB frames for a given scene and video sequence.
        return self.get_frame_asset_mapping(visit_id, video_id, data_asset_identifier, { "hires_wide": ".jpg", "lowres_wide": ".png"})

    def get_depth_frames(self, visit_id, video_id, data_asset_identifier="hires_depth"):
        ## Retrieve the paths to the depth frames for a given scene and video sequence.
        return self.get_frame_asset_mapping(visit_id, video_id, data_asset_identifier, {"hires_depth": ".png", "lowres_depth": ".png"},)

    def get_camera_intrinsics(self, visit_id, video_id, data_asset_identifier="hires_wide_intrinsics"):
        ## Retrieve the camera intrinsics for a given scene and video sequence.
        return self.get_frame_asset_mapping(visit_id, video_id, data_asset_identifier, {"hires_wide_intrinsics": ".pincam", "lowres_wide_intrinsics": ".pincam"},)

    def _resolve_pose_timestamp_key(self, desired_ts, poses_from_traj, atol=1e-6):
        desired_ts = float(desired_ts)
        for key in poses_from_traj.keys():
            if abs(float(key) - desired_ts) <= atol:
                return key
        return None
    
    def get_nearest_pose(self, desired_ts, poses_from_traj, time_d_thresh=np.inf):
        """
        Get the nearest pose to a desired timestamp from a dictionary of poses.
        """
        max_ts = max(float(key) for key in poses_from_traj.keys())
        min_ts = min(float(key) for key in poses_from_traj.keys())

        if float(desired_ts) < min_ts or float(desired_ts) > max_ts:
            return None

        resolved_key = self._resolve_pose_timestamp_key(desired_ts, poses_from_traj)
        if resolved_key is not None:
            H = poses_from_traj[resolved_key]
        else:
            close_ts = min(poses_from_traj.keys(), key=lambda x: abs(float(x) - float(desired_ts)))
            if (abs(float(close_ts) - float(desired_ts)) > time_d_thresh):
                return None
            H = poses_from_traj[close_ts]

        desired_pose = H
        if desired_pose.shape != (4, 4):
            raise ValueError("Nearest pose must be a 4x4 matrix.")

        return desired_pose

    def get_interpolated_pose(
        self,
        desired_ts,
        poses_from_traj,
        time_d_thresh=np.inf,
        interpolation_method="split",
        frame_distance_threshold=np.inf,
    ):
        """
        Get the interpolated pose for a desired timestamp from a dictionary of poses.

        Note:
            This function uses interpolation between two nearest poses if `desired_timestamp` is not directly available.
            The interpolation method can be either "split" (for rigid body interpolation in SO(3) x R^3) or "geodesic_path" (for SE(3)).
            If the difference between the timestamps or poses is beyond the specified thresholds, the function will return None.
        """
        max_ts = max(float(key) for key in poses_from_traj.keys())
        min_ts = min(float(key) for key in poses_from_traj.keys())

        if (float(desired_ts) < min_ts or float(desired_ts) > max_ts):
            return None

        resolved_key = self._resolve_pose_timestamp_key(desired_ts, poses_from_traj)
        if resolved_key is not None:
            H = poses_from_traj[resolved_key]
        else:
            gc_ts = min([x for x in poses_from_traj.keys() if float(x) >= float(desired_ts)], key=lambda x: abs(float(x) - float(desired_ts)))
            sc_ts = min([x for x in poses_from_traj.keys() if float(x) <= float(desired_ts)], key=lambda x: abs(float(x) - float(desired_ts)))

            if (abs(float(gc_ts) - float(desired_ts)) > time_d_thresh or abs(float(sc_ts) - float(desired_ts)) > time_d_thresh):
                return None

            H0_t = poses_from_traj[sc_ts][:3, 3]
            H1_t = poses_from_traj[gc_ts][:3, 3]
            if np.linalg.norm(H0_t - H1_t) > frame_distance_threshold:
                return None

            if interpolation_method == "split":
                H = rigid_interp_split(float(desired_ts), poses_from_traj[sc_ts], float(sc_ts), poses_from_traj[gc_ts], float(gc_ts))
            elif interpolation_method == "geodesic_path":
                H = rigid_interp_geodesic(float(desired_ts), poses_from_traj[sc_ts], float(sc_ts), poses_from_traj[gc_ts], float(gc_ts))
            else:
                raise ValueError(f"Unknown interpolation method {interpolation_method}")

        desired_pose = H
        if desired_pose.shape != (4, 4):
            raise ValueError("Interpolated pose must be a 4x4 matrix.")
        return desired_pose

        

    def read_rgb_frame(self, rgb_frame_path, normalize=False):
        ## Read an RGB frame from the specified path.
        rgb_frame_path = BytesIO(self.read_lmdb_bytes(rgb_frame_path)) if isinstance(rgb_frame_path, LmdbRef) else rgb_frame_path
        color = imageio.v2.imread(rgb_frame_path)
        return color / 255.0 if normalize else color

    def read_depth_frame(self, depth_frame_path, conversion_factor=1000):
        ## Read a depth frame from the specified path and convert it to depth values.
        depth_frame_path = BytesIO(self.read_lmdb_bytes(depth_frame_path)) if isinstance(depth_frame_path, LmdbRef) else depth_frame_path
        return imageio.v2.imread(depth_frame_path) / conversion_factor

    def read_camera_intrinsics(self, intrinsics_file_path, format="tuple"):
        ## Parses a file containing camera intrinsic parameters and returns them in the specified format.
        if isinstance(intrinsics_file_path, LmdbRef):
            reader = LmdbAssetReader(str(intrinsics_file_path.lmdb_path))
            intrinsics_meta = reader.record_meta(intrinsics_file_path.timestamp)
            if "intrinsics" in intrinsics_meta:
                intrinsics = intrinsics_meta["intrinsics"]
                w, h = float(intrinsics["width"]), float(intrinsics["height"])
                fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
                hw, hh = float(intrinsics["cx"]), float(intrinsics["cy"])
            else:
                raw_intrinsics = self.read_lmdb_bytes(intrinsics_file_path).decode("utf-8")
                w, h, fx, fy, hw, hh = np.fromstring(raw_intrinsics, sep=" ")
        else:
            w, h, fx, fy, hw, hh = np.loadtxt(intrinsics_file_path)

        if format == "tuple":
            return (w, h, fx, fy, hw, hh)
        elif format == "matrix":
            return np.asarray([[fx, 0, hw], [0, fy, hh], [0, 0, 1]])
        else:
            raise ValueError(f"Unknown format {format}")

    def get_gt_points(self, visit_id):
        return json.loads(self.get_data_asset_path("gt_points", visit_id).read_text())

    def get_pred_points(self, visit_id, type):
        return json.loads(self.get_data_asset_path("pred_points", visit_id, pred_type=type).read_text())

    def get_crop_mask(self, visit_id, return_indices=False):
        ## Load the crop mask from a .npy file.
        crop_mask = np.load(self.get_data_asset_path(data_asset_identifier="crop_mask", visit_id=visit_id))
        return np.where(crop_mask)[0] if return_indices else crop_mask

    def get_cropped_laser_scan(self, visit_id, laser_scan):
        ## Crop a laser scan using a crop mask.
        filtered_idx_list = self.get_crop_mask(visit_id, return_indices=True)

        laser_scan_points = np.array(laser_scan.points)[filtered_idx_list]
        laser_scan_colors = np.array(laser_scan.colors)[filtered_idx_list]

        cropped_laser_scan = o3d.geometry.PointCloud()
        cropped_laser_scan.points = o3d.utility.Vector3dVector(laser_scan_points)
        cropped_laser_scan.colors = o3d.utility.Vector3dVector(laser_scan_colors)
        return cropped_laser_scan

    def get_annotations(self, visit_id, group_excluded_points=True):
        ## Retrieve the functionality annotations for a specified scene.
        annotations_data = json.loads(self.get_data_asset_path("annotations", visit_id).read_text())["annotations"]

        if group_excluded_points:
            # group the excluded points into a single annotation instance
            exclude_indices_set = set()
            first_exclude_annotation = None
            filtered_annotation_data = []

            for annotation in annotations_data:
                if annotation["label"] == "exclude":
                    if first_exclude_annotation is None:
                        first_exclude_annotation = annotation
                    exclude_indices_set.update(annotation["indices"])
                else:
                    filtered_annotation_data.append(annotation)
            if first_exclude_annotation:
                first_exclude_annotation["indices"] = sorted(list(exclude_indices_set))
                filtered_annotation_data.append(first_exclude_annotation)
            annotations_data = filtered_annotation_data

        return annotations_data

    def get_descriptions(self, visit_id):
        ## Retrieve the natural language task descriptions for a specified scene.
        return json.loads(self.get_data_asset_path("descriptions", visit_id).read_text())["descriptions"]

    def get_descriptions_list(self, visit_id: str):
        ## List of descriptions given a visit_id
        return {desc["desc_id"]: desc["description"] for desc in self.get_descriptions(visit_id)}

    def get_mask_frames(self, visit_id: str, video_id: str, mask_type: str):
        asset_path = self.get_data_asset_path("owl_mask_dir", visit_id, video_id, mask_type=mask_type)
        lmdb_path = self.get_data_asset_path("owl_mask_lmdb", visit_id, video_id, mask_type=mask_type)
        # Prefer LMDB when both exist so reruns can switch away from per-frame files cleanly.
        if lmdb_path.is_dir():
            reader = LmdbAssetReader(lmdb_path)
            mask_keys = sorted(list(reader.keys()))
            reader.close()
        elif asset_path.is_dir():
            mask_keys = sorted([x.stem.split("_")[-1] for x in asset_path.glob(f"{video_id}_*.npz")])
        else:
            raise FileNotFoundError("Asset directory does not exists")
    
        return mask_keys

    def read_owl_mask(
        self, visit_id: str, video_id: str, mask_type: str, frame_id: str
    ) -> dict:
        asset_path = self.get_data_asset_path("owl_mask_dir", visit_id, video_id, mask_type=mask_type)
        lmdb_path = self.get_data_asset_path("owl_mask_lmdb", visit_id, video_id, mask_type=mask_type)
        # Prefer LMDB when both exist so reruns can switch away from per-frame files cleanly.
        if lmdb_path.is_dir():
            asset_ref = LmdbRef(lmdb_path=lmdb_path, timestamp=frame_id)
            mask_data = np.load(BytesIO(self.read_lmdb_bytes(asset_ref)), allow_pickle=True)
        elif asset_path.is_dir():
            mask_data = np.load(asset_path / f"{video_id}_{frame_id}.npz", allow_pickle=True)
        else:
            raise FileNotFoundError("Asset directory does not exists")
    
        return mask_data

    def read_owl_mask_metadata(
        self, visit_id: str, video_id: str, mask_type: str, frame_id: str
    ) -> dict:
        """
        Lightweight mask reader used for candidate mining.

        Only loads label/score metadata and skips dense masks, which makes
        manifest preprocessing much faster.
        """
        mask_data = self.read_owl_mask(visit_id, video_id, mask_type, frame_id)
        return {
            "labels": np.asarray(mask_data["labels"]),
            "scores": np.asarray(mask_data["scores"]),
            "angle_scores": np.asarray(mask_data["angle_scores"]),
            "mod_scores": np.asarray(mask_data["mod_scores"]),
        }

    def get_pred_mask(
        self, visit_id: str, video_id: str, mask_type: str, frame_id: str, label: str
    ) -> dict:
        mask_data = self.read_owl_mask(visit_id, video_id, mask_type, frame_id)
        present_idxs = mask_data["labels"] == label
        valid_mask = np.count_nonzero(mask_data["masks"], axis=(1, 2)) > 0
        present_idxs = np.logical_and(present_idxs, valid_mask)

        return (
            mask_data["masks"][present_idxs],
            mask_data["scores"][present_idxs],
            mask_data["angle_scores"][present_idxs],
            mask_data["mod_scores"][present_idxs],
        )

    def get_mask_index(self, visit_id: str, mask_type: str) -> dict:
        return json.loads(self.get_data_asset_path("mask_index", visit_id, mask_type=mask_type).read_text())

    def get_grouped_annotation(self, visit_id: str, desc_id: str) -> np.ndarray:
        """
        Retrieve the annotations grouped for a single description.
        """
        # because indexes are non-cropped
        crop_mask = self.get_crop_mask(visit_id)
        full_mask = np.zeros(crop_mask.shape[0])

        descriptions = self.get_descriptions(visit_id)
        annots = self.get_annotations(visit_id)
        # look for specific description
        for desc in descriptions:
            if desc["desc_id"] == desc_id:
                annot_list = desc["annot_id"]
                break

        # now look in the annotation lists
        for annot in annots:
            if annot["annot_id"] in annot_list and annot["label"] != "exclude":
                idxs = np.asarray(annot["indices"])
                full_mask[idxs] = 1

        full_mask = full_mask[crop_mask == 1]
        return full_mask

    def get_separate_annotation(self, visit_id: str, desc_id: str) -> list[np.ndarray]:
        ## Retrieve the separated masks for a single description.

        crop_mask = self.get_crop_mask(visit_id)
        descriptions = self.get_descriptions(visit_id)
        annots = self.get_annotations(visit_id)
        # look for specific description
        for desc in descriptions:
            if desc["desc_id"] == desc_id:
                annot_list = desc["annot_id"]
                break

        mask_list = []
        # now look in the annotation lists
        for annot in annots:
            if annot["annot_id"] in annot_list and annot["label"] != "exclude":
                idxs = np.asarray(annot["indices"])
                full_mask = np.zeros(crop_mask.shape[0])
                full_mask[idxs] = 1
                mask_list.append(full_mask[crop_mask == 1])

        return mask_list

    def get_gdino_boxes(self, visit_id: str) -> dict:
        return json.loads(self.get_data_asset_path("gdino_boxes", visit_id).read_text())

    def get_llm_data(self, visit_id, llm):
        ## Retrieve the LLM data descriptions for a specified scene.
        descriptions_data = json.loads(self.get_data_asset_path("llm_cot", visit_id, llm_type=llm).read_text())

        for desc_id, llm_annot in descriptions_data.items():
            try:
                p = llm_annot["prompt"]
                if p.startswith("How do I ") and p.endswith("?"):
                    descriptions_data[desc_id]["prompt"] = p.strip("How do I ").strip("?")
            except Exception as e:
                print("Error: ", e)
                print("Fields missing from a description in {}".format(visit_id))
        return descriptions_data

    def get_llm_prompts(self, visit_id: str, llm_type: str) -> dict:
        """
        Returns association of each desc_id to the list of objects to be found by GroundingDINO,
        as a dict object -> list of descriptions
        """
        json_data = self.get_llm_data(visit_id, llm_type)

        data_dict = defaultdict(list)
        for desc_id, llm_annot in json_data.items():
            prompt = llm_annot.get("acted_on_object_hierarchy", [None])[0]
            if prompt is not None:
                data_dict[prompt.lower()].append(desc_id)
        return data_dict

    def get_llm_prompts_func(self, visit_id: str, llm_type: str) -> dict:
        ## Returns association of each desc_id to the list of objects to be found by GroundingDINO,
        ## as a dict object -> list of descriptions, but only for functional objects.
        llm_annots = self.get_llm_data(visit_id, llm_type)
        descs_annots = self.get_descriptions(visit_id)

        data_dict = dict()
        for llm_annot, descs_annot in zip(llm_annots, descs_annots):
            desc_id = descs_annot["desc_id"]
            func_object = None
            try:
                func_object = llm_annot["acted_on_object"]
            except:
                print(
                    f"Problem with annotation {desc_id} of visit {visit_id}, missing key."
                )
                print(llm_annot)
                continue

            if func_object is not None:
                func_object = func_object.lower()
                if func_object not in data_dict.keys():
                    data_dict[func_object] = []
                data_dict[func_object].append(desc_id)

        return data_dict

    def get_baselines_prompts(self, visit_id: str, llm_type: str) -> dict:
        ## Returns association of each desc_id to (1) the original prompt, and (2) the prompt extracted from LLM
        llm_annots = self.get_llm_data(visit_id, llm_type)
        descs_annots = self.get_descriptions(visit_id)

        data_dict = dict()
        for llm_annot, desc_annot in zip(llm_annots, descs_annots):
            desc_id = desc_annot["desc_id"]
            description = desc_annot["description"]
            try:
                specific_object = llm_annot["acted_on_object"]
                top_object = llm_annot["acted_on_object_hierarchy"][0]
                if top_object in specific_object:
                    final = specific_object
                else:
                    final = top_object + " " + specific_object
            except:
                print(
                    f"Problem with annotation {desc_id} of visit {visit_id}, missing key."
                )
                print(llm_annot)
                continue

            data_dict[desc_id] = {
                "original": description,
                "parsed": final,
                "specific": specific_object,
            }

        return data_dict

    def get_motions(self, visit_id):
        ## Retrieve the motion annotations for a specified scene.
        return json.loads(self.get_data_asset_path(data_asset_identifier="motions", visit_id=visit_id).read_text())["motions"]
