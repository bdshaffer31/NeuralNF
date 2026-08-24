"""
demo.py — end-to-end demo for the CERTAIN neural navigation library.

Usage:  python demo.py --train <train_mesh_dir> --test <test_mesh_dir>

Outputs written to --out (default results/demo/):
  training_curve.png, <name>_phi.png, <name>_paths.png, metrics.txt
"""
from __future__ import annotations
import os, sys, argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from utils import (
    load_geoms, train_certain_full, eval_model_certain,
    eval_geoms, aggregate_metrics, save_results_txt, rollout_single,
)

_GEOM_ROOT    = os.path.join(HERE, "..", "geometries")
DEFAULT_TRAIN = os.path.join(_GEOM_ROOT, "HouseExpo_meshes")
DEFAULT_OUT   = os.path.join(HERE, "..", "results", "demo")


# ── Plotting helpers ──────────────────────────────────────────────────────────

def _save(fig, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {path}")


def _plot_phi(geom, phi, x0, ax, title=""):
    p = geom.p.cpu().numpy(); t = geom.t.cpu().numpy().T
    v = phi.detach().cpu().numpy() if torch.is_tensor(phi) else np.asarray(phi)
    v = (v - v.min()) / (v.max() - v.min() + 1e-12)
    ax.tricontourf(p[0], p[1], t, v, levels=48, cmap="magma")
    x0n = x0.cpu().numpy()
    ax.plot(x0n[0], x0n[1], "o", color="#00ff88", ms=7, zorder=5)
    ax.set_aspect("equal"); ax.axis("off")
    if title: ax.set_title(title, fontsize=8)


def _plot_paths(geom, phi, x0, starts, ax, title=""):
    _plot_phi(geom, phi, x0, ax, title=title)
    phi_np = phi.detach().cpu().numpy() if torch.is_tensor(phi) else np.asarray(phi)
    phi_01 = torch.from_numpy((phi_np - phi_np.min()) / (phi_np.max() - phi_np.min() + 1e-12))
    goal = x0.cpu().numpy()
    for s in starts:
        path, _, _ = rollout_single(geom, phi_01, s, goal, ascent=True)
        ax.plot(path[:, 0], path[:, 1], color="#ff3333", lw=1.1, alpha=0.85, zorder=3)
        ax.plot(s[0], s[1], "s", color="#ff3333", ms=3, zorder=4)


def parse_args():
    p = argparse.ArgumentParser(description="CERTAIN demo")
    p.add_argument("--train",   default=DEFAULT_TRAIN)
    p.add_argument("--test",    default=None,
                   help="test mesh dir; defaults to train dir with offset indices")
    p.add_argument("--n-train", type=int,   default=10)
    p.add_argument("--n-test",  type=int,   default=4)
    p.add_argument("--epochs",  type=int,   default=200)
    p.add_argument("--hidden",  type=int,   default=128)
    p.add_argument("--lr",      type=float, default=1e-3)
    p.add_argument("--batch",   type=int,   default=16)
    p.add_argument("--cache",   type=int,   default=128)
    p.add_argument("--seed",    type=int,   default=42)
    p.add_argument("--out",     default=DEFAULT_OUT)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    test_dir = args.test or args.train

    # ── 1. Load geometries ────────────────────────────────────────────────────
    print("\n[1/4] Loading geometries …")
    train_geoms = load_geoms(args.train,
                             geoms_range=(0, args.n_train) if args.n_train else None,
                             dtype=torch.float32, cache_size=args.cache)

    # Offset test indices when sharing the same directory as train.
    if test_dir == args.train and args.n_train:
        n_all = len([f for f in os.listdir(test_dir) if f.endswith(".msh")])
        ts = min(args.n_train, n_all)
        te = min(ts + (args.n_test or n_all), n_all)
        test_range = (ts, te) if ts < te else None
    else:
        test_range = (0, args.n_test) if args.n_test else None
    test_geoms = load_geoms(test_dir, geoms_range=test_range,
                            dtype=torch.float32, cache_size=32)

    # ── 2. Train ──────────────────────────────────────────────────────────────
    print(f"\n[2/4] Training for {args.epochs} epochs …")
    model, history = train_certain_full(
        train_geoms, args.epochs,
        cfg={"batch_size": args.batch, "lr": args.lr, "hidden": args.hidden},
        return_history=True,
    )
    model.eval()
    print(f"  final loss: {history['loss'][-1]:.5f}")

    fig, ax = plt.subplots(figsize=(5, 3.2), facecolor="white")
    ax.plot(history["loss"]); ax.set_yscale("log")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save(fig, os.path.join(args.out, "training_curve.png"))

    # ── 3. Evaluate ───────────────────────────────────────────────────────────
    print("\n[3/4] Evaluating …")
    agg = aggregate_metrics(eval_geoms(test_geoms, model, n_per_geom=5))
    for k, v in agg.items():
        print(f"  {k:20s}  {v['mean']:.4f} ± {v['std']:.4f}")
    save_results_txt({"CERTAIN": agg}, os.path.join(args.out, "metrics.txt"))

    # ── 4. Visualise ─────────────────────────────────────────────────────────
    print("\n[4/4] Visualising …")
    rng = np.random.default_rng(args.seed)
    for name, geom in list(test_geoms.items())[:2]:
        x0  = geom.point_within_geom(n=1)[0]
        phi, _ = eval_model_certain(geom, model, x0)

        fig, ax = plt.subplots(figsize=(5, 5), facecolor="white")
        _plot_phi(geom, phi, x0, ax, title=name)
        _save(fig, os.path.join(args.out, f"{name}_phi.png"))

        p_np = geom.p.cpu().numpy()
        goal = x0.cpu().numpy()
        starts = []
        for _ in range(4):
            for _ in range(300):
                s = p_np[:, rng.integers(p_np.shape[1])]
                if np.linalg.norm(s - goal) > 0.2:
                    starts.append(s); break

        fig, ax = plt.subplots(figsize=(5, 5), facecolor="white")
        _plot_paths(geom, phi, x0, starts, ax, title=f"{name} — trajectories")
        _save(fig, os.path.join(args.out, f"{name}_paths.png"))

    print(f"\nDone.  Results in: {args.out}")


if __name__ == "__main__":
    main()

