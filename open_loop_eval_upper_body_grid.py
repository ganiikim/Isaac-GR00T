# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from copy import deepcopy
from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
from typing import Any
import warnings

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.utils import parse_observation_gr00t
from gr00t.eval._horizon_contract import PolicyHorizonSpec, migrate_deprecated_action_horizon_argv
from gr00t.policy import BasePolicy
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.policy.server_client import PolicyClient
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import tyro


warnings.simplefilter("ignore", category=FutureWarning)

"""
Example commands:

NOTE: provide --model_path to load up the model checkpoint in this script,
        else it will use the default host and port via RobotInferenceClient

"""


def parse_action_gr00t(action: dict[str, Any]) -> dict[str, Any]:
    # Unbatch and add prefix
    return {f"action.{key}": action[key][0] for key in action}


def plot_group(out, traj_id, k, start, d, gt, pred, frames, chunks,
               execution_horizon, dataset_fps, save_plot_path=None):
    n = len(gt)
    time = np.arange(n) / dataset_fps
    cols = 4
    rows = (d + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(20, 3.1 * rows),
                             sharex=True, squeeze=False)
    fingers = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
    for j, ax in enumerate(axes.flat):
        if j >= d:
            ax.set_visible(False)
            continue
        idx = start + j
        for t, c in zip(frames, chunks):
            ax.plot((t + np.arange(len(c))) / dataset_fps, c[:, idx],
                    color="gray", alpha=.18, linewidth=.7)
        ax.plot(time, gt[:, idx], label="GT", linewidth=1.4)
        ax.plot(time, pred[:, idx], label="Prediction", linewidth=1.1)
        if k in ("left_hand", "right_hand") and d == 20:
            ax.set_title(f"{fingers[j // 4]} J{j % 4 + 1} (J{j + 1})")
        else:
            ax.set_title(f"J{j + 1}")
        ax.set_ylabel("Position (rad)")
        ax.tick_params(labelbottom=True)
        if j // cols == rows - 1:
            ax.set_xlabel("Time (s)")
        ax.grid(alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([0], [0], color="gray", alpha=.6, linewidth=1))
    labels.append("Full predicted chunks")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .955), ncol=3)
    fig.suptitle(f"Trajectory {traj_id}: {k} | predicted {chunks.shape[1]}, executed {execution_horizon}")
    fig.tight_layout(rect=(0, 0, 1, .92))
    filename = re.sub(r"[^a-zA-Z0-9_-]", "_", k)
    fig.savefig(out / f"{filename}_comparison.png", dpi=160)
    if save_plot_path:
        p = Path(save_plot_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p.with_name(f"{p.stem}_traj{traj_id}_{filename}{p.suffix or '.png'}"), dpi=160)
    plt.close(fig)


def replot_saved(npz_path):
    path = Path(npz_path)
    with np.load(path, allow_pickle=False) as data:
        names = data["joint_names"].tolist()
        keys = data["action_keys"].tolist()
        gt, pred = data["ground_truth"], data["stitched_predictions"]
        frames, chunks = data["inference_frames"], data["predictions"]
        horizon, fps = int(data["execution_horizon"]), float(data["dataset_fps"])
        start = 0
        for k in keys:
            d = sum(name.startswith(f"{k}_J") for name in names)
            if not d:
                raise ValueError(f"No saved joints for {k}")
            plot_group(path.parent, path.parent.name.removeprefix("traj_"), k,
                       start, d, gt, pred, frames, chunks, horizon, fps)
            start += d
    print(f"Regenerated comparison plots in {path.parent}")


def evaluate_single_trajectory(
    policy, loader, traj_id, embodiment_tag, modality_keys=None,
    steps=300, execution_horizon=10, save_plot_path=None,
    save_full_chunks_dir=None, dataset_fps=30.0,
):
    traj = loader[traj_id]
    n = min(steps, len(traj))
    if n <= 0 or dataset_fps <= 0:
        raise ValueError("Need positive steps, trajectory length and FPS")
    configs = loader.modality_configs
    state_keys = list(configs["state"].modality_keys)
    action_keys = list(configs["action"].modality_keys)
    if modality_keys is not None:
        action_keys = modality_keys
    PolicyHorizonSpec.from_modality_config(configs, n_action_steps=execution_horizon)
    obs_configs = deepcopy(configs)
    obs_configs.pop("action")
    def values(prefix, key):
        return np.vstack([np.atleast_1d(v) for v in traj[f"{prefix}.{key}"]])[:n]
    gt_groups = {k: values("action", k) for k in action_keys}
    gt = np.concatenate(list(gt_groups.values()), axis=1)
    states = np.concatenate([values("state", k) for k in state_keys], axis=1)
    names = [f"{k}_J{j+1}" for k in action_keys for j in range(gt_groups[k].shape[1])]
    frames, chunks = [], []
    for t in range(0, n, execution_horizon):
        data = extract_step_data(traj, t, obs_configs, embodiment_tag)
        obs = {f"state.{k}": v for k, v in data.states.items()}
        obs.update({f"video.{k}": np.array(v) for k, v in data.images.items()})
        for k in configs["language"].modality_keys:
            obs[k] = data.text
        raw, _ = policy.get_action(parse_observation_gr00t(obs, configs))
        action = parse_action_gr00t(raw)
        groups = []
        for k in action_keys:
            q = np.asarray(action[f"action.{k}"], dtype=np.float64)
            if q.ndim == 1:
                q = q[:, None]
            if q.ndim != 2 or q.shape[1] != gt_groups[k].shape[1]:
                raise ValueError(f"Unexpected action shape for {k}: {q.shape}")
            groups.append(q)
        chunk = np.concatenate(groups, axis=1)
        if len(chunk) < execution_horizon:
            raise ValueError(f"Chunk shorter than execution horizon: {chunk.shape}")
        frames.append(t)
        chunks.append(chunk)
        logging.info("Inference frame %d / %d, chunk=%s", t, n, chunk.shape)
    frames = np.asarray(frames)
    chunks = np.stack(chunks)
    pred = np.concatenate([c[:execution_horizon] for c in chunks], axis=0)[:n]
    err = pred - gt
    mse, mae = float(np.mean(err**2)), float(np.mean(np.abs(err)))
    out = Path(save_full_chunks_dir or "/tmp/open_loop_eval_upper_body") / f"traj_{traj_id}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "full_chunks.npz", inference_frames=frames,
        predictions=chunks, observed_states=states[frames], ground_truth=gt,
        state_all=states, stitched_predictions=pred, joint_names=np.asarray(names),
        state_keys=np.asarray(state_keys), action_keys=np.asarray(action_keys),
        execution_horizon=execution_horizon, dataset_fps=dataset_fps)
    records = {"frame": np.arange(n)}
    for j, name in enumerate(names):
        records.update({f"gt_{name}":gt[:,j], f"pred_{name}":pred[:,j], f"error_{name}":err[:,j]})
    pd.DataFrame(records).to_csv(out / f"actions_{len(names)}j.csv", index=False)
    records = []
    for ci, (t, chunk) in enumerate(zip(frames, chunks)):
        for h, q in enumerate(chunk):
            row = dict(chunk=ci, inference_frame=t, horizon_step=h, target_frame=t+h,
                       target_time_s=(t+h)/dataset_fps, within_evaluation=t+h<n)
            row.update(zip(names, q))
            records.append(row)
    pd.DataFrame(records).to_csv(out / "full_chunk_predictions.csv", index=False)
    rows = []
    for ci, (t, chunk) in enumerate(zip(frames, chunks)):
        delta = np.diff(chunk, axis=0)
        row = dict(chunk=ci, inference_frame=t, max_step_delta_rad=np.max(np.abs(delta)) if len(delta) else 0.0)
        if ci:
            row["stitched_boundary_max_rad"] = np.max(np.abs(pred[t]-pred[t-1]))
            offset = t-frames[ci-1]
            if offset < chunks.shape[1]:
                row["overlap_same_frame_max_rad"] = np.max(np.abs(chunks[ci-1,offset]-chunk[0]))
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "chunk_summary.csv", index=False)
    metrics = [{"group":"all", "mae":mae, "rmse":np.sqrt(mse), "mse":mse}]
    start = 0
    for k in action_keys:
        d = gt_groups[k].shape[1]
        e = err[:,start:start+d]
        metrics.append(dict(group=k, mae=np.mean(np.abs(e)), rmse=np.sqrt(np.mean(e**2)), mse=np.mean(e**2)))
        plot_group(out, traj_id, k, start, d, gt, pred, frames, chunks,
                   execution_horizon, dataset_fps, save_plot_path)
        start += d
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame({"joint":names,"mae":np.mean(np.abs(err),axis=0),"rmse":np.sqrt(np.mean(err**2,axis=0))}).to_csv(out / "joint_metrics.csv",index=False)
    logging.info("Saved %s; full chunks=%s, stitched=%s, MAE=%g, RMSE=%g", out, chunks.shape, pred.shape, mae, np.sqrt(mse))
    return mse, mae


@dataclass
class ArgsConfig:
    """Configuration for evaluating a policy."""

    replot_npz: str | None = None
    """Regenerate comparison graphs from an existing full_chunks.npz without inference."""

    host: str = "127.0.0.1"
    """Host to connect to."""

    port: int = 5555
    """Port to connect to."""

    steps: int = 200
    """Maximum number of steps to evaluate (will be capped by trajectory length)."""

    traj_ids: list[int] = field(default_factory=lambda: [0])
    """List of trajectory IDs to evaluate."""

    execution_horizon: int = 10
    """How many steps of each predicted action chunk to execute before re-planning
    (must be <= the model's predicted chunk length)."""

    dataset_path: str = "demo_data/cube_to_bowl_5/"
    """Path to the dataset."""

    embodiment_tag: str = "new_embodiment"
    """Embodiment tag (name or value, case-insensitive). Run with --help to see known tags."""

    model_path: str | None = None
    """Path to the model checkpoint."""

    denoising_steps: int = 4
    """Number of denoising steps to use."""

    save_plot_path: str | None = None
    """Path to save the plot to."""

    modality_keys: list[str] | None = None
    """List of modality keys to plot. If None, plot all keys."""

    save_full_chunks_dir: str | None = None
    """Output directory for full action chunks, CSV and graphs."""

    dataset_fps: float = 30.0
    """Dataset frame rate for diagnostic time axis (does not change model inference)."""


def main(args: ArgsConfig):
    if args.replot_npz is not None:
        replot_saved(args.replot_npz)
        return
    args.embodiment_tag = EmbodimentTag.resolve(args.embodiment_tag)
    # Set up logging
    logging.basicConfig(level=logging.INFO)

    # Download model checkpoint if it's an S3 path
    local_model_path = args.model_path

    # Extract global_step and checkpoint directory name from checkpoint path
    global_step = None
    if local_model_path:
        # Search for pattern "checkpoint-{number}" anywhere in the path
        match = re.search(r"checkpoint-(\d+)", local_model_path)
        if match:
            try:
                global_step = int(match.group(1))
                logging.info(f"Extracted global_step {global_step} from checkpoint path")
            except ValueError:
                logging.warning(
                    f"Could not parse step number from checkpoint path: {local_model_path}"
                )
        else:
            logging.warning(f"Could not find checkpoint-<step> pattern in path: {local_model_path}")

    if local_model_path is not None:
        import torch

        policy = Gr00tPolicy(
            embodiment_tag=args.embodiment_tag,
            model_path=local_model_path,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        # Apply --denoising-steps: the action head reads num_inference_timesteps
        # at sampling time.
        policy.model.action_head.num_inference_timesteps = args.denoising_steps
        logging.info(f"Using {args.denoising_steps} denoising steps")
    else:
        policy = PolicyClient(host=args.host, port=args.port)
        if args.denoising_steps != ArgsConfig.denoising_steps:
            logging.warning(
                "--denoising-steps=%d is ignored when running against a remote "
                "policy server; set the denoising steps on the server "
                "(run_gr00t_server.py) instead.",
                args.denoising_steps,
            )

    # Get the supported modalities for the policy
    modality = policy.get_modality_config()
    logging.info(f"Current modality config: \n{modality}")

    # Create the dataset
    dataset = LeRobotEpisodeLoader(
        dataset_path=args.dataset_path,
        modality_configs=modality,
    )

    logging.info(f"Dataset length: {len(dataset)}")
    logging.info(f"Running evaluation on trajectories: {args.traj_ids}")

    all_mse = []
    all_mae = []

    for traj_id in args.traj_ids:
        if traj_id >= len(dataset):
            logging.warning(f"Trajectory ID {traj_id} is out of range. Skipping.")
            continue

        logging.info(f"Running trajectory: {traj_id}")
        mse, mae = evaluate_single_trajectory(
            policy,
            dataset,
            traj_id,
            args.embodiment_tag,
            args.modality_keys,
            steps=args.steps,
            execution_horizon=args.execution_horizon,
            save_plot_path=args.save_plot_path,
            save_full_chunks_dir=args.save_full_chunks_dir,
            dataset_fps=args.dataset_fps,
        )
        logging.info(f"MSE for trajectory {traj_id}: {mse}, MAE: {mae}")
        all_mse.append(mse)
        all_mae.append(mae)

    if all_mse:
        avg_mse = np.mean(np.array(all_mse))
        avg_mae = np.mean(np.array(all_mae))
        logging.info(f"Average MSE across all trajs: {avg_mse}")
        logging.info(f"Average MAE across all trajs: {avg_mae}")
    else:
        logging.info("No valid trajectories were evaluated.")
    logging.info("Done")


if __name__ == "__main__":
    if migrate_deprecated_action_horizon_argv():
        logging.warning("--action-horizon is deprecated; use --execution-horizon.")
    # Parse arguments using tyro
    config = tyro.cli(ArgsConfig)
    main(config)
