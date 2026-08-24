import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from solver import parallel_tsolve
from fem_core import tenforce


# ═══════════════════════════════════════════════════════════════
#  Model
# ═══════════════════════════════════════════════════════════════


class ConductivityNet(nn.Module):
    def __init__(self, in_dim, *, hidden=128, n_hidden=4,
                 kappa_min=0.05, k0_min=1e-4):
        super().__init__()
        self.kappa_min = float(kappa_min)
        self.k0_min = float(k0_min)

        self.proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList()
        for _ in range(n_hidden):
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "norm": nn.LayerNorm(hidden),
                        "lin": nn.Linear(hidden, hidden),
                    }
                )
            )
        self.head = nn.Linear(hidden, 2)

        # Initialise so softplus(bias) + floor ≈ 1
        with torch.no_grad():
            self.head.weight.mul_(0.01)
            target_k = max(1.0 - self.kappa_min, 0.5)
            self.head.bias[0] = float(np.log(np.exp(target_k) - 1.0))
            self.head.bias[1] = -10.0

    def forward(self, x):
        input_shape = x.shape
        if x.dim() == 3:
            B, N, D = input_shape
            x = x.view(B * N, D)

        h = F.gelu(self.proj(x))
        for blk in self.blocks:
            h = h + F.gelu(blk["lin"](blk["norm"](h)))
        out = self.head(h)
        kappa = F.softplus(out[:, 0]) + self.kappa_min
        k0 = F.softplus(out[:, 1]) + self.k0_min

        if len(input_shape) == 3:
            kappa = kappa.view(B, N)
            k0 = k0.view(B, N)

        return kappa, k0


# ═══════════════════════════════════════════════════════════════
#  PDE utilities
# ═══════════════════════════════════════════════════════════════


def solve_pde(geom, kappa, k0, x0, bc_nodes=None):
    kappa_edge = geom.D_avg @ kappa
    A = geom.system(kappa_edge, k0)
    b = geom.bump(x0)
    return geom.solve(A, b, D=bc_nodes)


def batched_solve_pde(geoms, kappas, k0s, x0s, bc_nodes=None):
    A_list, b_list = [], []
    for geom, kappa, k0, x0 in zip(geoms, kappas, k0s, x0s):
        kappa_edge = geom.D_avg @ kappa
        A = geom.system(kappa_edge, k0)
        b = geom.bump(x0)
        A_e, b_e = tenforce(A, b, D=bc_nodes)
        A_list.append(A_e)
        b_list.append(b_e)
    return parallel_tsolve(A_list, b_list)


def neg_log_transform(z, eps=1e-6):
    return -torch.log(z.clamp(min=eps))


# ═══════════════════════════════════════════════════════════════
#  Batching utilities
# ═══════════════════════════════════════════════════════════════


def pad_to_batch(tensor_list, pad_value=0.0):
    max_len = max(t.shape[0] for t in tensor_list)
    lengths = [int(t.shape[0]) for t in tensor_list]
    padded = []
    for t in tensor_list:
        pad_size = max_len - t.shape[0]
        if pad_size > 0:
            if t.dim() == 1:
                padding = torch.full(
                    (pad_size,), pad_value, dtype=t.dtype, device=t.device
                )
            elif t.dim() == 2:
                padding = torch.full(
                    (pad_size, t.shape[1]),
                    pad_value,
                    dtype=t.dtype,
                    device=t.device,
                )
            padded.append(torch.cat([t, padding], dim=0))
        else:
            padded.append(t)
    return torch.stack(padded, dim=0), lengths
def unpad_batch(tensor_batch, lengths):
    return [tensor_batch[i, : lengths[i]] for i in range(len(lengths))]


def sample_cached_batch(geoms, batchsize):
    if batchsize <= 0:
        raise ValueError("batchsize must be positive")

    keys = list(geoms.keys())
    geom_list, feats_list, gt_list, x_list = [], [], [], []

    for _ in range(batchsize):
        key = keys[np.random.randint(len(keys))]
        geom = geoms[key]
        if not geom.cache:
            raise RuntimeError(
                "Geom cache is empty; construct Geom with cache_size > 0 "
                "or pre-populate geom.cache manually."
            )
        idx = np.random.randint(len(geom.cache))
        x0, gt, feats = geom.cache[idx]
        feats_list.append(feats)
        gt_list.append(gt)
        geom_list.append(geom)
        x_list.append(x0)

    return geom_list, feats_list, gt_list, x_list


# ═══════════════════════════════════════════════════════════════
#  Single training / evaluation step
# ═══════════════════════════════════════════════════════════════


def train_step(geoms, model, optimizer, loss_fn, cfg, *, scheduler=None):
    batchsize = int(cfg.get("batch_size", 16))
    reg_kappa = float(cfg.get("reg_kappa", 1e-4))
    reg_k0 = float(cfg.get("reg_k0", 1e-6))
    grad_clip = float(cfg.get("grad_clip", 10.0))

    # Infer dtype/device from first geometry
    first_geom = next(iter(geoms.values()))
    dtype = first_geom.dtype
    device = first_geom.device
    # Model may live on GPU; features are moved there for the forward pass,
    # then kappas/k0s are moved back to CPU for the PDE solve.
    _model_device = next(model.parameters()).device

    optimizer.zero_grad(set_to_none=True)

    loss = torch.tensor(0.0, dtype=dtype, device=device)
    reg = torch.tensor(0.0, dtype=dtype, device=device)

    geoms_list, feats_list, gt_list, x_list = sample_cached_batch(
        geoms, batchsize=batchsize
    )

    feats_batch, lengths = pad_to_batch(feats_list, pad_value=0.0)

    kappas_batch, k0s_batch = model(feats_batch.to(_model_device))
    # Move back to CPU for PDE solve (geom sparse ops require CPU tensors;
    # first_geom.device may be None, so use .cpu() rather than .to(device))
    kappas_batch = kappas_batch.cpu()
    k0s_batch = k0s_batch.cpu()
    kappas = unpad_batch(kappas_batch, lengths)
    k0s = unpad_batch(k0s_batch, lengths)

    z_list = batched_solve_pde(geoms_list, kappas, k0s, x_list)

    for i in range(batchsize):
        gt = gt_list[i]
        geom = geoms_list[i]
        kappa = kappas[i]
        k0 = k0s[i]
        z = z_list[i]

        phi = neg_log_transform(z)
        loss = loss + loss_fn(phi, gt, geom, norm=True)
        reg = reg + (
            reg_kappa * (kappa - 1.0).pow(2).mean()
            + reg_k0 * (k0 - model.k0_min).pow(2).mean()
        )

    loss = loss / batchsize + reg / batchsize
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    if scheduler is not None:
        scheduler.step()

    return {"loss": float(loss.detach().cpu().item())}


def per_geom_eval_step(geoms, model, loss_fn, cfg, *, n_samples_per_geom=5):
    results = {}
    for name, geom in geoms.items():
        total_err = 0.0
        for _ in range(n_samples_per_geom):
            x0 = geom.point_within_geom(n=1)[0]
            with torch.no_grad():
                feats = geom.get_features(x0)
                d_gt = geom.geodist(x0)
                kappa, k0 = model(feats)
                z = solve_pde(geom, kappa, k0, x0)
                phi = neg_log_transform(z)
            err = loss_fn(phi, d_gt, geom, norm=True).item()
            total_err += err
        results[name] = total_err / float(n_samples_per_geom)
    return results

def eval_step(geoms, model, loss_fn, cfg, batchsize=16, n=4):
    val_loss = 0.0
    for _ in range(n):
        geom_list, feats_list, gt_list, x_list = sample_cached_batch(
            geoms, batchsize=batchsize
        )
        feats_batch, lengths = pad_to_batch(feats_list, pad_value=0.0)
        with torch.no_grad():
            kappas_batch, k0s_batch = model(feats_batch)
            kappas = unpad_batch(kappas_batch, lengths)
            k0s = unpad_batch(k0s_batch, lengths)
            z_list = batched_solve_pde(geom_list, kappas, k0s, x_list)
            for i in range(batchsize):
                gt = gt_list[i]
                geom = geom_list[i]
                z = z_list[i]
                phi = neg_log_transform(z)
                val_loss += loss_fn(phi, gt, geom, norm=True).item()
    total_val_loss = val_loss / (batchsize * n)
    return {"loss": float(total_val_loss)}