from __future__ import annotations
import os, sys, glob, time
from typing import Dict, List

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from fem_core import Geom, normalize, normalize_mesh, MeshTri
from nav_core import ConductivityNet, solve_pde, neg_log_transform, train_step

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Loss functions ────────────────────────────────────────────────────────────

def _nodal_grad_lumped(geom, f):
    gx = torch.sparse.mm(geom.Gx, f.unsqueeze(1)).squeeze(1) * geom.M_lumped_inv
    gy = torch.sparse.mm(geom.Gy, f.unsqueeze(1)).squeeze(1) * geom.M_lumped_inv
    return gx, gy


def navigation_loss(phi, y, geom, norm=False):
    """M-weighted L²."""
    if norm:
        phi = normalize(phi); y = normalize(y)
    r = phi - y
    Mr = torch.sparse.mm(geom.M, r.unsqueeze(1)).squeeze(1)
    return r.dot(Mr)


def norm_navigation_loss(phi, y, geom, norm=False):
    """M-weighted relative RMSE."""
    if norm:
        phi = normalize(phi); y = normalize(y)
    r = phi - y
    Mr = torch.sparse.mm(geom.M, r.unsqueeze(1)).squeeze(1)
    Mt = torch.sparse.mm(geom.M, y.unsqueeze(1)).squeeze(1)
    return torch.sqrt(r.dot(Mr) / y.dot(Mt).clamp_min(1e-12))


# ── Data loading ──────────────────────────────────────────────────────────────

def load_geoms(msh_dir: str, geoms_range=None, dtype=torch.float32,
               cache_size: int = 128, device=None) -> Dict[str, Geom]:
    """Load .msh files from msh_dir into a {name: Geom} dict."""
    paths = sorted(glob.glob(os.path.join(msh_dir, "*.msh")))
    if not paths:
        raise FileNotFoundError(f"No .msh files in {msh_dir!r}")
    if geoms_range is not None:
        paths = paths[geoms_range[0]:geoms_range[1]]
    geoms = {}
    for i, p in enumerate(paths):
        name = os.path.splitext(os.path.basename(p))[0]
        t0 = time.time()
        geom = Geom(normalize_mesh(MeshTri.load(p)), dtype=dtype,
                    cache_size=cache_size, device=device)
        geoms[name] = geom
        print(f"  {i+1}/{len(paths)}  {name}  "
              f"({geom.p.shape[1]} nodes, {geom.t.shape[1]} tris, {time.time()-t0:.1f}s)")
    return geoms


# ── Training ──────────────────────────────────────────────────────────────────

def train_certain_full(train_geoms: Dict[str, Geom], epochs: int,
                       loss_fn=None, cfg: dict = None,
                       return_history: bool = False):
    loss_fn = loss_fn or norm_navigation_loss
    cfg = {**{"batch_size": 16, "reg_kappa": 1e-4, "reg_k0": 1e-6,
               "grad_clip": 10.0}, **(cfg or {})}
    first = next(iter(train_geoms.values()))
    model = ConductivityNet(
        first.get_input_dim(),
        hidden=int(cfg.get("hidden", 128)),
        n_hidden=int(cfg.get("n_hidden", 4)),
        kappa_min=float(cfg.get("kappa_min", 0.05)),
        k0_min=float(cfg.get("k0_min", 1e-4)),
    ).to(device=DEVICE, dtype=first.dtype)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.get("lr", 1e-3)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    hist = []
    for ep in range(1, epochs + 1):
        m = train_step(train_geoms, model, opt, loss_fn, cfg, scheduler=sched)
        hist.append(float(m["loss"]))
        if ep % max(1, epochs // 5) == 0:
            print(f"  ep {ep:4d}/{epochs}  loss={m['loss']:.5f}")
    return (model, {"loss": hist}) if return_history else model


# ── Evaluation ────────────────────────────────────────────────────────────────

def eval_model_certain(geom: Geom, model, x0: torch.Tensor, k0_override=None):
    """Run inference on a single source point; return (phi, metrics)."""
    _dev = next(model.parameters()).device
    with torch.no_grad():
        feats = geom.get_features(x0)
        kappa, k0 = model(feats.to(_dev))
        kappa, k0 = kappa.cpu(), k0.cpu()
        if k0_override is not None:
            k0 = torch.full_like(k0, k0_override)
        phi = neg_log_transform(solve_pde(geom, kappa, k0, x0))
    d_gt = geom.geodist(x0=x0)
    m = field_metrics(phi, d_gt, geom)
    m.update(boundary_metrics(phi, geom))
    return phi, m


def field_metrics(phi_pred: torch.Tensor, phi_gt: torch.Tensor, geom: Geom) -> dict:
    with torch.no_grad():
        l2 = float(norm_navigation_loss(phi_pred, phi_gt, geom, norm=True).item())
        gx_p, gy_p = geom.nodal_grad(phi_pred)
        gx_g, gy_g = geom.nodal_grad(phi_gt)
        gp = (gx_p**2 + gy_p**2).sqrt().clamp(min=1e-9)
        gg = (gx_g**2 + gy_g**2).sqrt().clamp(min=1e-9)
        cos = (gx_p*gx_g + gy_p*gy_g) / (gp * gg)
        dir_err = float(((1 - cos) * geom.M_lumped).sum() / geom.M_lumped.sum())
    return {"l2_norm": l2, "grad_dir": dir_err}


def boundary_metrics(phi: torch.Tensor, geom: Geom) -> dict:
    with torch.no_grad():
        gx, gy = geom.nodal_grad(phi)
        wx, wy = geom.nodal_grad(geom.wall_dist)
        wn = (wx**2 + wy**2).sqrt().clamp(min=1e-9)
        nflow = float((gx*(-wx/wn) + gy*(-wy/wn))[geom.boundary_nodes].abs().max())
    return {"normal_flow": nflow}


def eval_geoms(geoms: Dict[str, Geom], model, n_per_geom: int = 5,
               gt_fn=None) -> List[dict]:
    results = []
    for geom in geoms.values():
        for _ in range(n_per_geom):
            x0 = geom.point_within_geom(n=1)[0]
            d_gt = gt_fn(geom, x0) if gt_fn is not None else geom.geodist(x0=x0)
            try:
                phi, _ = eval_model_certain(geom, model, x0)
                m = field_metrics(phi, d_gt, geom)
                m.update(boundary_metrics(phi, geom))
                results.append(m)
            except Exception as e:
                print(f"  [warn] {e}")
    return results


def aggregate_metrics(metric_list: List[dict]) -> dict:
    all_vals: dict = {}
    for m in metric_list:
        for k, v in m.items():
            all_vals.setdefault(k, []).append(v)
    return {k: {"mean": float(np.nanmean(vs)), "std": float(np.nanstd(vs))}
            for k, vs in all_vals.items()}


# ── Rollout ───────────────────────────────────────────────────────────────────

def _grad_interp(p_np, t_np, phi_np):
    """Build a callable that returns the normalised ∇phi at any point via P1 interpolation."""
    from matplotlib.tri import Triangulation
    N = p_np.shape[1]
    xA, xB, xC = p_np[:, t_np[0]], p_np[:, t_np[1]], p_np[:, t_np[2]]
    fA, fB, fC = phi_np[t_np[0]], phi_np[t_np[1]], phi_np[t_np[2]]
    area2 = (xB[0]-xA[0])*(xC[1]-xA[1]) - (xB[1]-xA[1])*(xC[0]-xA[0])
    area  = np.abs(area2) / 2.0
    gx_e = ((xC[1]-xB[1])*fA + (xA[1]-xC[1])*fB + (xB[1]-xA[1])*fC) / area2
    gy_e = ((xB[0]-xC[0])*fA + (xC[0]-xA[0])*fB + (xA[0]-xB[0])*fC) / area2
    gx_n = np.zeros(N); gy_n = np.zeros(N); wn = np.zeros(N)
    for lv in t_np:
        np.add.at(gx_n, lv, gx_e*area); np.add.at(gy_n, lv, gy_e*area)
        np.add.at(wn, lv, area)
    wn = np.maximum(wn, 1e-12); gx_n /= wn; gy_n /= wn
    finder = Triangulation(p_np[0], p_np[1], t_np.T).get_trifinder()
    def grad_fn(xy):
        e = int(finder(xy[0], xy[1]))
        if e < 0: return np.zeros(2)
        xa=p_np[:,t_np[0,e]]; xb=p_np[:,t_np[1,e]]; xc=p_np[:,t_np[2,e]]
        w0=abs((xb[0]-xy[0])*(xc[1]-xy[1])-(xc[0]-xy[0])*(xb[1]-xy[1]))
        w1=abs((xc[0]-xy[0])*(xa[1]-xy[1])-(xa[0]-xy[0])*(xc[1]-xy[1]))
        w2=abs((xa[0]-xy[0])*(xb[1]-xy[1])-(xb[0]-xy[0])*(xa[1]-xy[1]))
        d = w0+w1+w2+1e-12
        g = (w0*np.array([gx_n[t_np[0,e]],gy_n[t_np[0,e]]]) +
             w1*np.array([gx_n[t_np[1,e]],gy_n[t_np[1,e]]]) +
             w2*np.array([gx_n[t_np[2,e]],gy_n[t_np[2,e]]])) / d
        n = np.linalg.norm(g)
        return g / (n + 1e-12)
    return grad_fn


def rollout_single(geom, phi, start, goal, v_np=None,
                   dt=1e-3, max_steps=15000, tol=0.03, ascent=True):
    p_np   = geom.p.cpu().numpy(); t_np = geom.t.cpu().numpy()
    phi_np = phi.detach().cpu().numpy() if torch.is_tensor(phi) else phi
    grad_fn = _grad_interp(p_np, t_np, phi_np)
    sign = +1.0 if ascent else -1.0
    pos = start.copy(); path = [pos.copy()]
    for _ in range(max_steps):
        pos = pos + sign * dt * grad_fn(pos)
        path.append(pos.copy())
        if np.linalg.norm(pos - goal) < tol:
            return np.array(path), True, float(np.linalg.norm(pos - goal))
    return np.array(path), False, float(np.linalg.norm(pos - goal))


# ── Results I/O ───────────────────────────────────────────────────────────────

def save_results_txt(results: Dict[str, dict], out_path: str) -> None:
    if not results:
        return
    metric_keys: List[str] = []
    for agg in results.values():
        for k in agg:
            if k not in metric_keys:
                metric_keys.append(k)
    method_w = max(len(m) for m in results) + 2
    col_w = max(max(len(k) for k in metric_keys), 14) + 2
    header = f"{'Method':<{method_w}}" + "".join(f"{k:^{col_w}}" for k in metric_keys)
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for method, agg in results.items():
        row = f"{method:<{method_w}}"
        for k in metric_keys:
            cell = f"{agg[k]['mean']:.4f}±{agg[k]['std']:.4f}" if k in agg else "—"
            row += f"{cell:^{col_w}}"
        lines.append(row)
    lines.append(sep)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"  saved {out_path}")
