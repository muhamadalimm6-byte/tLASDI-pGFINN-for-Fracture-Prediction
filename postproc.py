"""Evaluate a fracture checkpoint and save RGB errors and diagnostic plots."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import torch
from utilities.dataset_loader import IMAGE_SHAPES, load_fracture_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SPLITS = {"train": "training", "test": "testing"}


@dataclass
class Rollout:
    predicted_rgb: torch.Tensor
    true_rgb: torch.Tensor
    predicted_latent: torch.Tensor
    encoded_latent: torch.Tensor
    energy: torch.Tensor
    energy_rate: torch.Tensor
    entropy: torch.Tensor
    entropy_rate: torch.Tensor


def evaluate_rollout(ae, net, data, device, image_shape=IMAGE_SHAPES[2]):
    cases = data["data"]
    if not cases or cases[0]["x"].shape[0] < 2:
        raise ValueError("Expected at least one case with two or more frames.")
    if data.get("normalized", False):
        raise ValueError("Expected unnormalized RGB data for this evaluation.")

    frames = cases[0]["x"].shape[0]
    true_rgb = torch.from_numpy(np.concatenate([case["x"] for case in cases]))
    true_rgb = true_rgb.to(device=device, dtype=torch.float32).reshape(-1, 3, *image_shape)
    geometry = torch.from_numpy(np.concatenate([case["g"] for case in cases]))
    geometry = geometry.to(device=device, dtype=torch.float32).reshape(-1, 1, *image_shape)
    parameters = torch.as_tensor(np.asarray(data["param"]), dtype=torch.float32, device=device)

    with torch.no_grad():
        _, _, initial_latent, geometry_latent = ae(true_rgb[::frames], geometry[::frames])

    latent_dim = initial_latent.shape[1]
    predicted_latent = initial_latent.new_empty((len(cases) * frames, latent_dim))
    energy, energy_rate, entropy, entropy_rate = (
        initial_latent.new_empty(len(cases) * frames) for _ in range(4)
    )
    state = torch.cat((initial_latent, parameters), dim=1)

    # pGFINN needs autograd to compute the energy and entropy gradients.
    for step in range(frames):
        if step:
            state = net.integrator2(state.detach()).detach()
        at_step = slice(step, None, frames)
        predicted_latent[at_step] = state[:, :latent_dim].detach()
        d_energy, mobility = net.netE(state)
        d_entropy, poisson = net.netS(state)
        with torch.no_grad():
            energy[at_step] = net.netE.E(state).reshape(-1)
            entropy[at_step] = net.netS.S(state).reshape(-1)
            # Keep the original postprocessor's diagnostic rate convention.
            vector = (d_energy[:, None] @ poisson + d_entropy[:, None] @ mobility).squeeze(1)
            energy_rate[at_step] = (d_energy * vector).sum(dim=1)
            entropy_rate[at_step] = (d_entropy * vector).sum(dim=1)

    with torch.no_grad():
        fixed_geometry = geometry_latent.repeat_interleave(frames, dim=0)
        predicted_rgb = torch.cat([
            ae.decode(latent, fixed)
            for latent, fixed in zip(predicted_latent.chunk(10), fixed_geometry.chunk(10))
        ])
        encoded_latent = torch.cat([
            ae(rgb, mask)[2]
            for rgb, mask in zip(true_rgb.chunk(10), geometry.chunk(10))
        ])

    return Rollout(
        predicted_rgb, true_rgb, predicted_latent, encoded_latent,
        energy, energy_rate, entropy, entropy_rate,
    )


def rgb_errors(predicted, truth):
    difference = predicted - truth
    relative_l2 = 100 * np.linalg.norm(difference) / (np.linalg.norm(truth) + 1e-12)
    mse = np.mean(difference ** 2)
    return relative_l2, mse


def save_plot(fig, path, dpi=200):
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_latent(time, encoded, predicted, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    scale = max(0, encoded.max()) or 1
    colors = plt.get_cmap("tab20", 10)
    for i, (true_trace, predicted_trace) in enumerate(zip(encoded.T, predicted.T)):
        color = colors(i)
        ax.plot(time, true_trace / scale, "-", lw=2, color=color,
                label="Encoder" if i == 0 else None)
        ax.plot(time, predicted_trace / scale, "*--", lw=2, markersize=5, color=color,
                label="pGFINN" if i == 0 else None)
    ax.set(xlim=(0, None))
    ax.set_xlabel("Time", fontsize=14)
    ax.set_ylabel("z", fontsize=14)
    ax.tick_params(labelsize=14)
    ax.minorticks_on()
    ax.grid(color="gray", linestyle=":", linewidth=0.5)
    ax.legend(frameon=False, fontsize=18)
    save_plot(fig, path)


def plot_trace(time, values, label, color, path, *, ylim=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(time, values, color=color, lw=2, zorder=3)
    ax.set_xlabel("Time", fontsize=14)
    ax.set_ylabel(label, fontsize=14)
    ax.set_xlim(left=time[0])
    ax.tick_params(labelsize=14)
    ax.minorticks_on()
    ax.grid(which="minor", color="gray", linestyle=":", linewidth=0.5)
    ax.grid(which="major", color="black", linestyle="-", linewidth=0.5)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if label == "E":
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    save_plot(fig, path)


def plot_rgb(time_steps, predicted, truth, path):
    fig, axes = plt.subplots(2, len(time_steps), figsize=(18, 5), squeeze=False)
    for step, (true_ax, predicted_ax) in zip(time_steps, axes.T):
        # Clip only for display; errors use the raw RGB values.
        true_ax.imshow(np.clip(truth[step].transpose(1, 2, 0), 0, 1))
        true_ax.set_title(f"True t={step}", fontsize=10)
        predicted_ax.imshow(np.clip(predicted[step].transpose(1, 2, 0), 0, 1))
        rel_l2, mse = rgb_errors(predicted[step], truth[step])
        predicted_ax.set_title(f"RelL2={rel_l2:.2f}%\nMSE={mse:.2e}", fontsize=9)
        for ax in (true_ax, predicted_ax):
            ax.set_xticks([])
            ax.set_yticks([])
    save_plot(fig, path)


def write_report(data, rollout, output_dir, split, epoch):
    frames = data["data"][0]["x"].shape[0]
    time = np.asarray(data["data"][0]["t"])
    plot_steps = np.linspace(0, frames - 1, 8, dtype=int)
    plot_label = "Best" if epoch is None else f"Epoch{epoch}"
    plot_dir = output_dir / f"crack_evolution_{split.title()}_{plot_label}"
    rows = []

    for case_id in range(len(data["data"])):
        case = slice(case_id * frames, (case_id + 1) * frames)
        predicted = rollout.predicted_rgb[case].cpu().numpy()
        truth = rollout.true_rgb[case].cpu().numpy()
        # Frame zero is the initial condition, not a forecast.
        rel_l2, mse = zip(*(rgb_errors(p, t) for p, t in zip(predicted[1:], truth[1:])))
        rows.append((case_id, np.mean(rel_l2), np.mean(mse)))

        case_dir = plot_dir / f"index_{case_id:03d}"
        case_dir.mkdir(parents=True, exist_ok=True)
        plot_latent(time, rollout.encoded_latent[case].cpu().numpy(),
                    rollout.predicted_latent[case].cpu().numpy(), case_dir / "latent_dynamics.png")
        plot_trace(time, rollout.entropy[case].cpu().numpy(), "S", "r", case_dir / "entropy.png")
        plot_trace(time, rollout.entropy_rate[case].cpu().numpy(), "dS/dt", "r",
                   case_dir / "entropy_rate.png", ylim=(0, None))
        plot_trace(time[1:], rollout.energy[case].cpu().numpy()[1:], "E", "b",
                   case_dir / "energy.png", ylim=(-5, 5))
        plot_trace(time, rollout.energy_rate[case].cpu().numpy(), "dE/dt", "b",
                   case_dir / "energy_rate.png")
        plot_rgb(plot_steps, predicted, truth, case_dir / f"case_{case_id:03d}.png")

    csv_suffix = "_best" if epoch is None else str(epoch)
    csv_path = output_dir / f"testing_average_metrics{csv_suffix}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case_id", "avg_rel_l2_percent", "avg_mse"))
        writer.writerows(rows)

    case_ids, rel_l2, mse = zip(*rows)
    fig, ax = plt.subplots()
    ax.bar(case_ids, rel_l2, edgecolor="black")
    ax.set(xlabel="Case Index", ylabel="Average Relative L2 Error (%)",
           title="Average RelL2 Error Per Case")
    ax.grid(True)
    save_plot(fig, output_dir / "average_rel_l2_per_case.png", dpi=300)

    for label, values, format_spec in (("Relative L2 (%)", rel_l2, ".4f"), ("MSE", mse, ".6e")):
        low, high = np.argmin(values), np.argmax(values)
        print(f"{label}: mean={np.mean(values):{format_spec}}, "
              f"min={values[low]:{format_spec}} (case {case_ids[low]}), "
              f"max={values[high]:{format_spec}} (case {case_ids[high]})")
    print(f"Report saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Only load trusted dataset and model pickle files.",
    )
    parser.add_argument("--example", type=int, choices=IMAGE_SHAPES, default=2,
                        help="Dataset and image layout to use (default: 2).")
    parser.add_argument("--split", choices=SPLITS, default="train",
                        help="Dataset split to evaluate (default: train; use test for held-out scores).")
    parser.add_argument("--epoch", type=int,
                        help="Load numbered checkpoints instead of the final saved model pair.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Compute device (default: auto, preferring CUDA when available).")
    parser.add_argument("--data-dir", type=Path,
                        help="Dataset directory (default: Data/data_example<example>/).")
    parser.add_argument("--checkpoint-dir", type=Path, required=True,
                        help="Directory containing the model and autoencoder saved by training.")
    parser.add_argument("--output-dir", type=Path,
                        help="Report directory (default: postproc_<split>_best or "
                             "postproc_<split>_epoch_<epoch> under the checkpoint directory).")
    args = parser.parse_args()

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    elif device_name == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was requested, but CUDA is unavailable.")
    device = torch.device(device_name)
    checkpoint_dir = args.checkpoint_dir
    if args.epoch is None:
        checkpoint_label = "best"
        net_name, ae_name = "model_best.pkl", "model_best_AE.pkl"
    else:
        checkpoint_label = f"epoch_{args.epoch}"
        net_name = f"model_{checkpoint_label}.pkl"
        ae_name = f"model_AE_{checkpoint_label}.pkl"
    output_dir = args.output_dir or checkpoint_dir / f"postproc_{args.split}_{checkpoint_label}"

    net_path = checkpoint_dir / net_name
    ae_path = checkpoint_dir / ae_name
    for path in (net_path, ae_path):
        if not path.is_file():
            parser.error(f"required input not found: {path}")

    print(f"Evaluating {args.split} split with checkpoints from {checkpoint_dir} on {device}")
    try:
        data = load_fracture_split(args.example, SPLITS[args.split], args.data_dir)
    except FileNotFoundError as error:
        parser.error(f"required input not found: {error.filename}")
    net = torch.load(net_path, weights_only=False, map_location=device).eval()
    ae = torch.load(ae_path, weights_only=False, map_location=device).eval()
    rollout = evaluate_rollout(ae, net, data, device, IMAGE_SHAPES[args.example])
    write_report(data, rollout, output_dir, args.split, args.epoch)


if __name__ == "__main__":
    main()
