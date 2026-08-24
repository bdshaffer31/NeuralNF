
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.sparse.csgraph as csg
from numpy.linalg import cholesky, inv
from scipy.sparse.linalg import eigsh

import torch
import pygeodesic.geodesic as geodesic
from pydec import simplicial_complex

from skfem import (
    Basis, BilinearForm, LinearForm, ElementTriP1,
    asm, MeshTri, MeshTet,
)
from skfem.element import ElementTriN1, ElementTetP1, ElementTetN1
from skfem.helpers import dot, grad

from solver import tsolve, scipy_to_torch_sparse, torch_sparse_to_scipy_csr


# ═══════════════════════════════════════════════════════════════
#  Spectral utilities (called at Geom construction time)
# ═══════════════════════════════════════════════════════════════

def compute_eigenpairs(K, M, boundary_nodes, k=128, tol=1e-6,
                       use_shift_invert=True, ncv=None, tdtype=torch.float64):
    """Compute k smallest eigenpairs of K φ = λ M φ with Dirichlet BCs."""
    K_sp = torch_sparse_to_scipy_csr(K)
    M_sp = torch_sparse_to_scipy_csr(M)

    n = K_sp.shape[0]
    boundary_nodes = np.array(
        sorted(set(np.asarray(boundary_nodes, dtype=np.int64).tolist())), dtype=np.int64
    )
    interior = np.setdiff1d(np.arange(n, dtype=np.int64), boundary_nodes)
    ni = interior.size

    Kii = 0.5 * (K_sp[interior][:, interior] + K_sp[interior][:, interior].T)
    Mii = 0.5 * (M_sp[interior][:, interior] + M_sp[interior][:, interior].T)

    k_eff   = min(int(k), max(1, ni - 1))
    ncv_val = min(max(2 * k_eff + 10, 20), max(ni - 1, 20)) if ncv is None else int(ncv)

    try:
        if use_shift_invert:
            evals, vecs = eigsh(Kii, M=Mii, k=k_eff, sigma=0.0, which="LM",
                                tol=tol, ncv=ncv_val)
        else:
            evals, vecs = eigsh(Kii, M=Mii, k=k_eff, which="SM", tol=tol, ncv=ncv_val)
    except Exception:
        k_fb = max(1, min(k_eff, 32))
        evals, vecs = eigsh(Kii, M=Mii, k=k_fb, sigma=0.0, which="LM",
                            tol=max(tol, 1e-5))

    idx   = np.argsort(evals)
    evals = np.maximum(evals[idx], 0.0)
    vecs  = vecs[:, idx]

    try:
        Gram = vecs.T @ (Mii @ vecs)
        R    = cholesky(Gram)
        vecs = vecs @ inv(R)
    except Exception:
        pass

    evecs_full = np.zeros((n, vecs.shape[1]), dtype=np.float32)
    evecs_full[interior, :] = vecs.astype(np.float32)

    return (
        torch.as_tensor(evals, dtype=tdtype),
        torch.as_tensor(evecs_full, dtype=tdtype),
    )


def heat_kernel_signature(lam, phi, *, boundary_nodes=None,
                           n_steps=8, eps=1e-12, normalize=True):
    """Compute the log-HKS from Laplace eigenpairs.

    Returns
    -------
    hks   : (N, n_steps) tensor — z-normalised log heat-kernel signature
    times : (n_steps,)   tensor — diffusion times used
    """
    c = 4.0 * np.log(10)
    lam_pos = lam[lam > 1e-6]
    t_min = c / float(lam.max())   if lam.max()    > 0 else 1e-2
    t_max = c / float(lam_pos[0]) if len(lam_pos) > 0 else 1e2
    times = torch.logspace(np.log10(t_min), np.log10(t_max), steps=int(n_steps))

    decay = torch.exp(-torch.outer(times, lam))
    hks   = torch.einsum("nk,tk->nt", phi * phi, decay)
    hks   = torch.log(hks.clamp(min=eps))

    if normalize:
        n_nodes = int(phi.shape[0])
        if boundary_nodes is None:
            interior = torch.arange(n_nodes, dtype=torch.long)
        else:
            bn      = boundary_nodes.to(torch.long)
            mask    = ~torch.isin(torch.arange(n_nodes, dtype=torch.long), bn)
            interior = torch.arange(n_nodes, dtype=torch.long)[mask]
        hks = hks - hks[interior].mean(dim=0, keepdim=True)
        hks = hks / (hks[interior].std(dim=0, keepdim=True) + eps)
        hks = hks / (hks.mean(dim=0, keepdim=True) + eps)

    return hks, times




class Geom():
    def __init__(self, mesh, eig_k=128, *, device=None, dtype=torch.float64, cache_size=0):
        self.mesh = mesh
        self.basis = Basis(mesh, ElementTriP1())

        self.device = device
        self.dtype = dtype
        self.cache_size = cache_size
        self.assemble()

        p_min = self.p.min(dim=1).values
        p_max = self.p.max(dim=1).values
        self.char_length = float((p_max - p_min).max().item())
        self.bbox_min = p_min
        self.bbox_max = p_max

        self.boundary_nodes = torch.as_tensor(mesh.boundary_nodes(), dtype=torch.int64)
        self.outer_boundary_nodes = torch.as_tensor(find_outer_boundary_nodes(mesh), dtype=torch.int64)

        self.eigvals, self.eigvecs = compute_eigenpairs(self.K, self.M, self.boundary_nodes, k=eig_k, tdtype=self.dtype)
        self.hks, self.hks_times = heat_kernel_signature(self.eigvals, self.eigvecs, boundary_nodes=self.boundary_nodes)
        self.poisson_depth = self.solve(self.K, self.unit_load, D=self.boundary_nodes)

        self.geoalg = setup_geoalg(mesh)

        self.k0_feat = 0.01 / max(self.char_length, 1e-6) ** 2
        A_feat = (self.K + self.k0_feat * self.M).coalesce()
        A_sp = torch_sparse_to_scipy_csr(A_feat).tocsc()
        self.A_feat_factorized = spla.factorized(A_sp)

        M_sp = torch_sparse_to_scipy_csr(self.M).tocsc()
        self.M_factorized = spla.factorized(M_sp)

        self.poisson_depth_grad_x, self.poisson_depth_grad_y = self.nodal_grad(self.poisson_depth)

        bn_np = mesh.boundary_nodes()
        wall_dist_np, _ = self.geoalg.geodesicDistances(np.array(bn_np, dtype=np.int32), None)
        self.wall_dist = torch.as_tensor(
            np.asarray(wall_dist_np, dtype=np.float64), dtype=self.dtype, device=self.device
        )

        ones = torch.ones(self.M.shape[0], dtype=self.dtype, device=self.device)
        self.M_lumped = torch.sparse.mm(self.M, ones.unsqueeze(1)).squeeze(1)
        self.M_lumped_inv = 1.0 / self.M_lumped.clamp(min=1e-12)
        self.setup_cache()

    def assemble(self):
        K = laplace.assemble(self.basis)
        M = mass.assemble(self.basis)
        M1 = assemble_M1(self.mesh)
        D0 = coboundaries(self.mesh)
        D_avg = get_D_avg(D0)
        unit_load = rhs.assemble(self.basis)

        Gx = xgrad.assemble(self.basis)
        Gy = ygrad.assemble(self.basis)

        self.K = scipy_to_torch_sparse(K, device=self.device, dtype=self.dtype)
        self.M = scipy_to_torch_sparse(M, device=self.device, dtype=self.dtype)
        self.M1 = scipy_to_torch_sparse(M1, device=self.device, dtype=self.dtype)
        self.D0 = scipy_to_torch_sparse(D0, device=self.device, dtype=self.dtype)
        self.D_avg = scipy_to_torch_sparse(D_avg, device=self.device, dtype=self.dtype)
        self.unit_load = torch.as_tensor(unit_load, dtype=self.dtype, device=self.device)
        self.Gx = scipy_to_torch_sparse(Gx, device=self.device, dtype=self.dtype)
        self.Gy = scipy_to_torch_sparse(Gy, device=self.device, dtype=self.dtype)

        self.p = torch.as_tensor(self.mesh.p, dtype=self.dtype, device=self.device)
        self.t = torch.as_tensor(self.mesh.t, dtype=torch.long, device=self.device)
    
    def weighted_laplacian(self, w):
        return weighted_laplacian(self.D0, self.M1, w)

    def weighted_mass(self, q):
        return weighted_mass(self.M, q)
    
    def system(self, w, q):
        return (self.weighted_laplacian(w) + self.weighted_mass(q)).coalesce()
    
    def setup_cache(self):
        self.cache = []
        if self.cache_size > 0:
            x0s = self.point_within_geom(n=self.cache_size)
            for x0 in x0s:
                d_gt = self.geodist(x0=x0)
                feats = self.get_features(x0)
                self.cache.append((x0, d_gt, feats))

    def solve_fast(self, b):
        """Fast non-differentiable solve using pre-factorized screened Poisson."""
        b_np = b.detach().cpu().numpy()
        u_np = self.A_feat_factorized(b_np)
        return torch.as_tensor(u_np, dtype=self.dtype, device=self.device)

    def point_within_geom(self, n=1):
        lo = self.bbox_min
        hi = self.bbox_max
        points = []
        while len(points) < n:
            x = lo + (hi - lo) * torch.rand(2, dtype=self.dtype, device=self.device)
            try:
                self.point_source(x)
                points.append(x)
            except Exception:
                continue
        return torch.stack(points)  

    def bump(self, x, r=None):
        if r is None:
            r = 0.02 * self.char_length
        x_t = torch.as_tensor(x, dtype=self.dtype, device=self.device).reshape(1, -1)
        pts = self.p.T
        d2 = ((pts - x_t) ** 2).sum(dim=1)
        sigma2 = float(r) ** 2
        w = torch.exp(-0.5 * d2 / (sigma2 + 1e-12))
        w = w / (w.sum() + 1e-12)
        return w

    def point_source(self, x):
        return torch.tensor(self.basis.point_source(np.array(x)), dtype=self.dtype, device=self.device)
    
    def solve(self, K, b, D=None):
        K_e, b_e = tenforce(K, b, D=D)
        return tsolve(K_e, b_e)

    def closest_vertex(self, x):
        x_t = torch.as_tensor(x, dtype=self.p.dtype, device=self.p.device).reshape(1, -1)
        pts = self.p.T
        d2 = ((pts - x_t) ** 2).sum(dim=1)
        return int(torch.argmin(d2).item())

    def geodist(self, x0=None, src=None):
        if x0 is not None:
            src = self.closest_vertex(x0)
        elif src is None:
            raise ValueError("Either x0 or src must be provided")
        distances, _best_source = self.geoalg.geodesicDistances(
            np.array([src], dtype=np.int32), None
        )
        dist_np = np.asarray(distances, dtype=np.float64)
        return torch.as_tensor(dist_np, dtype=self.dtype, device=self.device)

    def weighted_geodist(self, c, x0=None, src=None):
        if src is None:
            src = self.closest_vertex(x0)

        t_np = self.t.cpu().numpy()
        p_np = self.p.cpu().numpy()
        c_np = c.detach().cpu().numpy() if torch.is_tensor(c) else np.asarray(c)

        edges = set()
        for tri in t_np.T:
            for a, b in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[0], tri[2])]:
                edges.add((min(a, b), max(a, b)))

        rows, cols, weights = [], [], []
        for a, b in edges:
            length = float(np.linalg.norm(p_np[:, a] - p_np[:, b]))
            speed  = 0.5 * (c_np[a] + c_np[b])
            w = length / max(speed, 1e-12)
            rows += [a, b]; cols += [b, a]; weights += [w, w]

        N = p_np.shape[1]
        graph = sp.csr_matrix((weights, (rows, cols)), shape=(N, N))
        dist_np = csg.dijkstra(graph, indices=src, directed=False)
        return torch.as_tensor(dist_np, dtype=self.dtype, device=self.device)

    def nodal_grad(self, f):
        rhs_x = torch.sparse.mm(self.Gx, f.unsqueeze(1)).squeeze(1).detach().cpu().numpy()
        rhs_y = torch.sparse.mm(self.Gy, f.unsqueeze(1)).squeeze(1).detach().cpu().numpy()
        gx = torch.as_tensor(self.M_factorized(rhs_x), dtype=self.dtype, device=self.device)
        gy = torch.as_tensor(self.M_factorized(rhs_y), dtype=self.dtype, device=self.device)
        return gx, gy

    def norm_grad(self, phi):
        grad_x, grad_y = self.nodal_grad(phi)
        return torch.sqrt(grad_x**2 + grad_y**2 + 1e-12)

    def div_norm_grad(self, phi):
        # Correct nodal gradient via M⁻¹, then normalize, then weak divergence
        grad_x, grad_y = self.nodal_grad(phi)
        grad_norm = torch.sqrt(grad_x**2 + grad_y**2 + 1e-12)
        grad_x_normalized = grad_x / grad_norm
        grad_y_normalized = grad_y / grad_norm
        div_x = torch.sparse.mm(self.Gx.transpose(0, 1), grad_x_normalized.unsqueeze(1)).squeeze(1)
        div_y = torch.sparse.mm(self.Gy.transpose(0, 1), grad_y_normalized.unsqueeze(1)).squeeze(1)
        return div_x + div_y

    def get_features(self, x0, norm=True):
        """Get normalized input features for source x0."""
        u = self.solve_fast(self.point_source(x0))
        phi = -torch.log(u.clamp(min=1e-12))

        phi_grad_x, phi_grad_y = self.nodal_grad(phi)
        phi_grad_norm = torch.sqrt(phi_grad_x**2 + phi_grad_y**2 + 1e-12)

        # Use precomputed poisson_depth gradient (geometry-fixed, no solve needed)
        depth_gnorm = torch.sqrt(self.poisson_depth_grad_x**2 + self.poisson_depth_grad_y**2 + 1e-12)
        depth_align = (phi_grad_x * self.poisson_depth_grad_x + phi_grad_y * self.poisson_depth_grad_y) / (phi_grad_norm * depth_gnorm + 1e-12)

        feats = [
            u.unsqueeze(-1),
            phi.unsqueeze(-1),
            phi_grad_norm.unsqueeze(-1),
            self.div_norm_grad(phi).unsqueeze(-1),
            depth_align.unsqueeze(-1),
            self.hks,
            self.poisson_depth.unsqueeze(-1),
        ]
        feats = torch.cat(feats, dim=1)
        return self._znorm(feats) if norm else feats

    def _znorm(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        m = x.mean(dim=0, keepdim=True)
        s = x.std(dim=0, keepdim=True).clamp(min=1e-8)
        return (x - m) / s

    def get_input_dim(self):
        x = self.point_within_geom(n=1)
        return self.get_features(x[0]).shape[1]
    
    def plot(self, u, *args, **kwargs):
        u_plt = u.detach().cpu().numpy() if torch.is_tensor(u) else np.asarray(u)
        default_kwargs = dict(shading='gouraud', cmap='magma', colorbar=True)
        for k, v in default_kwargs.items():
            kwargs.setdefault(k, v)
        return self.basis.plot(u_plt, *args, **kwargs)
    
    def draw(self, *args, **kwargs):
        return self.mesh.draw(*args, **kwargs)
    


# ═══════════════════════════════════════════════════════════════
#  3D helpers and Geom3D
# ═══════════════════════════════════════════════════════════════

def assemble_M1_3d(mesh, intorder=None):
    basis1 = Basis(mesh, ElementTetN1(), intorder=intorder)
    M1 = asm(mass, basis1).tocsr()
    return M1


def normalize_mesh_3d(mesh: MeshTet) -> MeshTet:
    p = mesh.p.copy()
    p = p - p.min(axis=1, keepdims=True)
    p = p / p.max()
    return MeshTet(p, mesh.t)


def find_outer_boundary_nodes_3d(mesh, *, frac: float = 1e-3):
    """Return nodes on the 6 axis-aligned faces of the bounding box."""
    bnd = np.asarray(mesh.boundary_nodes(), dtype=np.int64)
    if bnd.size == 0:
        return bnd
    p = mesh.p
    xb, yb, zb = p[0, bnd], p[1, bnd], p[2, bnd]
    xmin, xmax = float(xb.min()), float(xb.max())
    ymin, ymax = float(yb.min()), float(yb.max())
    zmin, zmax = float(zb.min()), float(zb.max())
    scale = max(xmax - xmin, ymax - ymin, zmax - zmin)
    tol = max(frac * scale, 1e-12)
    m = (
        (np.abs(xb - xmin) <= tol) | (np.abs(xb - xmax) <= tol)
        | (np.abs(yb - ymin) <= tol) | (np.abs(yb - ymax) <= tol)
        | (np.abs(zb - zmin) <= tol) | (np.abs(zb - zmax) <= tol)
    )
    return np.unique(bnd[m])


class Geom3D(Geom):
    """3D tetrahedral FEM extension of Geom (MeshTet + ElementTetP1).

    Provides the same feature set as Geom for zero-shot 2D→3D transfer.
    dim_norm_power: optional power transform u <- u**alpha before phi=-log(u)
    to compensate for 2D/3D Green's function differences (suggested alpha=2/3).
    """

    def __init__(self, mesh: MeshTet, eig_k: int = 64, *,
                 device=None, dtype=torch.float64,
                 cache_size: int = 0, dim_norm_power=None):
        self.dim_norm_power = dim_norm_power
        self._ndim = 3

        self.mesh = mesh
        self.device = device
        self.dtype = dtype
        self.cache_size = cache_size

        self.assemble()

        p_min = self.p.min(dim=1).values
        p_max = self.p.max(dim=1).values
        self.char_length = float((p_max - p_min).max().item())
        self.bbox_min = p_min
        self.bbox_max = p_max

        self.boundary_nodes = torch.as_tensor(mesh.boundary_nodes(), dtype=torch.int64)
        self.outer_boundary_nodes = torch.as_tensor(
            find_outer_boundary_nodes_3d(mesh), dtype=torch.int64
        )

        self.eigvals, self.eigvecs = compute_eigenpairs(
            self.K, self.M, self.boundary_nodes, k=eig_k, tdtype=self.dtype
        )
        self.hks, self.hks_times = heat_kernel_signature(
            self.eigvals, self.eigvecs, boundary_nodes=self.boundary_nodes
        )
        self.poisson_depth = self.solve(self.K, self.unit_load, D=self.boundary_nodes)

        self._tet_graph_cache = None

        self.k0_feat = 0.01 / max(self.char_length, 1e-6) ** 2
        A_feat = (self.K + self.k0_feat * self.M).coalesce()
        A_sp = torch_sparse_to_scipy_csr(A_feat).tocsc()
        self.A_feat_factorized = spla.factorized(A_sp)

        M_sp = torch_sparse_to_scipy_csr(self.M).tocsc()
        self.M_factorized = spla.factorized(M_sp)

        gx, gy, gz = self.nodal_grad(self.poisson_depth)
        self.poisson_depth_grad_x = gx
        self.poisson_depth_grad_y = gy
        self.poisson_depth_grad_z = gz

        bn_np = mesh.boundary_nodes().astype(np.int32)
        g = self._build_tet_graph()
        wall_dist_np = csg.dijkstra(g, indices=bn_np, directed=False).min(axis=0)
        self.wall_dist = torch.as_tensor(wall_dist_np, dtype=self.dtype, device=self.device)

        ones = torch.ones(self.M.shape[0], dtype=self.dtype, device=self.device)
        self.M_lumped = torch.sparse.mm(self.M, ones.unsqueeze(1)).squeeze(1)
        self.M_lumped_inv = 1.0 / self.M_lumped.clamp(min=1e-12)

        self.setup_cache()

    # ── FEM assembly ──────────────────────────────────────────────────────────

    def assemble(self):
        basis = Basis(self.mesh, ElementTetP1())
        self.basis = basis

        K  = laplace.assemble(basis)
        M  = mass.assemble(basis)
        M1 = assemble_M1_3d(self.mesh)
        D0 = coboundaries(self.mesh)
        D_avg = get_D_avg(D0)
        unit_load = rhs.assemble(basis)

        Gx = xgrad.assemble(basis)
        Gy = ygrad.assemble(basis)
        Gz = zgrad.assemble(basis)

        self.K  = scipy_to_torch_sparse(K,  device=self.device, dtype=self.dtype)
        self.M  = scipy_to_torch_sparse(M,  device=self.device, dtype=self.dtype)
        self.M1 = scipy_to_torch_sparse(M1, device=self.device, dtype=self.dtype)
        self.D0 = scipy_to_torch_sparse(D0, device=self.device, dtype=self.dtype)
        self.D_avg = scipy_to_torch_sparse(D_avg, device=self.device, dtype=self.dtype)
        self.unit_load = torch.as_tensor(unit_load, dtype=self.dtype, device=self.device)

        self.Gx = scipy_to_torch_sparse(Gx, device=self.device, dtype=self.dtype)
        self.Gy = scipy_to_torch_sparse(Gy, device=self.device, dtype=self.dtype)
        self.Gz = scipy_to_torch_sparse(Gz, device=self.device, dtype=self.dtype)

        self.p = torch.as_tensor(self.mesh.p, dtype=self.dtype, device=self.device)
        self.t = torch.as_tensor(self.mesh.t, dtype=torch.long, device=self.device)

    # ── Geodesic: Dijkstra on tet edge graph ──────────────────────────────────

    def _build_tet_graph(self, weights=None):
        if self._tet_graph_cache is not None and weights is None:
            return self._tet_graph_cache
        t_np = self.t.cpu().numpy()
        p_np = self.p.cpu().numpy()
        N = p_np.shape[1]
        edges = set()
        for tet in t_np.T:
            for i in range(4):
                for j in range(i + 1, 4):
                    edges.add((min(int(tet[i]), int(tet[j])),
                               max(int(tet[i]), int(tet[j]))))
        c_np = weights.detach().cpu().numpy() if (weights is not None and torch.is_tensor(weights)) \
               else np.asarray(weights) if weights is not None else None
        rows, cols, ws = [], [], []
        for a, b in edges:
            length = float(np.linalg.norm(p_np[:, a] - p_np[:, b]))
            if c_np is not None:
                speed = 0.5 * (c_np[a] + c_np[b])
                w = length / max(speed, 1e-12)
            else:
                w = length
            rows += [a, b]; cols += [b, a]; ws += [w, w]
        g = sp.csr_matrix((ws, (rows, cols)), shape=(N, N))
        if weights is None:
            self._tet_graph_cache = g
        return g

    def geodist(self, x0=None, src=None):
        if x0 is not None:
            src = self.closest_vertex(x0)
        elif src is None:
            raise ValueError("Either x0 or src must be provided")
        dist_np = csg.dijkstra(self._build_tet_graph(), indices=src, directed=False)
        return torch.as_tensor(dist_np, dtype=self.dtype, device=self.device)

    def weighted_geodist(self, c, x0=None, src=None):
        if src is None:
            src = self.closest_vertex(x0)
        dist_np = csg.dijkstra(self._build_tet_graph(c), indices=src, directed=False)
        return torch.as_tensor(dist_np, dtype=self.dtype, device=self.device)

    # ── Gradient operators: 3 components ─────────────────────────────────────

    def nodal_grad(self, f):
        """3D nodal gradient via L²-projection (M⁻¹ Gd f for d in {x,y,z})."""
        def _proj(G):
            rhs = torch.sparse.mm(G, f.unsqueeze(1)).squeeze(1).detach().cpu().numpy()
            return torch.as_tensor(self.M_factorized(rhs), dtype=self.dtype, device=self.device)
        return _proj(self.Gx), _proj(self.Gy), _proj(self.Gz)

    def norm_grad(self, phi):
        gx, gy, gz = self.nodal_grad(phi)
        return torch.sqrt(gx**2 + gy**2 + gz**2 + 1e-12)

    def div_norm_grad(self, phi):
        gx, gy, gz = self.nodal_grad(phi)
        gnorm = torch.sqrt(gx**2 + gy**2 + gz**2 + 1e-12)
        div_x = torch.sparse.mm(self.Gx.T, (gx / gnorm).unsqueeze(1)).squeeze(1)
        div_y = torch.sparse.mm(self.Gy.T, (gy / gnorm).unsqueeze(1)).squeeze(1)
        div_z = torch.sparse.mm(self.Gz.T, (gz / gnorm).unsqueeze(1)).squeeze(1)
        return div_x + div_y + div_z

    # ── Point sampling: 3D bounding box ──────────────────────────────────────

    def point_within_geom(self, n: int = 1):
        lo = self.bbox_min  # (3,)
        hi = self.bbox_max  # (3,)
        points = []
        while len(points) < n:
            x = lo + (hi - lo) * torch.rand(3, dtype=self.dtype, device=self.device)
            try:
                self.point_source(x)
                points.append(x)
            except Exception:
                continue
        return torch.stack(points)

    # ── Feature extraction with optional dim normalisation ────────────────────

    def get_features(self, x0, norm: bool = True):
        u = self.solve_fast(self.point_source(x0))

        # Optional power transform to compensate 2D/3D Green's function shift:
        #   2D: z ~ log(1/r)  →  phi = -log(z) ~ log(log(r))
        #   3D: z ~ 1/r       →  phi = -log(z) ~ log(r)
        # Applying u <- u^alpha scales phi by alpha; alpha=2/3 maps 3D toward 2D shape.
        if self.dim_norm_power is not None:
            u = u.clamp(min=1e-12) ** float(self.dim_norm_power)

        phi = -torch.log(u.clamp(min=1e-12))
        gx, gy, gz = self.nodal_grad(phi)
        phi_grad_norm = torch.sqrt(gx**2 + gy**2 + gz**2 + 1e-12)

        depth_gnorm = torch.sqrt(
            self.poisson_depth_grad_x**2 +
            self.poisson_depth_grad_y**2 +
            self.poisson_depth_grad_z**2 + 1e-12
        )
        depth_align = (
            gx * self.poisson_depth_grad_x +
            gy * self.poisson_depth_grad_y +
            gz * self.poisson_depth_grad_z
        ) / (phi_grad_norm * depth_gnorm + 1e-12)

        feats = [
            u.unsqueeze(-1),
            phi.unsqueeze(-1),
            phi_grad_norm.unsqueeze(-1),
            self.div_norm_grad(phi).unsqueeze(-1),
            depth_align.unsqueeze(-1),
            self.hks,
            self.poisson_depth.unsqueeze(-1),
        ]
        feats = torch.cat(feats, dim=1)
        return self._znorm(feats) if norm else feats







# ═══════════════════════════════════════════════════════════════
#  torch version of scikitfem Enforce for BCs
# ═══════════════════════════════════════════════════════════════

def tenforce(A, b, D=None, x=None, *, diag=1.0):
    if D is None:
        return A, b

    D = D.to(device=b.device, dtype=torch.long)

    if D.numel() == 0:
        return A, b

    A = A.coalesce()
    n = A.shape[0]

    rows = A.indices()[0]
    cols = A.indices()[1]
    vals = A.values()

    # row mask: keep entries NOT in D
    is_dirichlet_row = torch.zeros(n, dtype=torch.bool, device=b.device)
    is_dirichlet_row[D] = True
    keep = ~is_dirichlet_row[rows]

    kept_idx = torch.stack([rows[keep], cols[keep]], dim=0)
    kept_vals = vals[keep]

    # add diagonal entries for D
    diag_idx = torch.stack([D, D], dim=0)
    diag_vals = torch.full((D.numel(),), float(diag), dtype=vals.dtype, device=vals.device)

    new_idx = torch.cat([kept_idx, diag_idx], dim=1)
    new_vals = torch.cat([kept_vals, diag_vals], dim=0)

    A2 = torch.sparse_coo_tensor(new_idx, new_vals, size=A.shape, device=A.device, dtype=vals.dtype).coalesce()

    # RHS
    b2 = b.clone()
    if x is None:
        x_t = torch.zeros((D.numel(),) + b2.shape[1:], dtype=b2.dtype, device=b2.device)
    else:
        x_t = torch.as_tensor(x, dtype=b2.dtype, device=b2.device)
        if x_t.ndim == 0:
            x_t = x_t.expand((D.numel(),) + b2.shape[1:])
        elif x_t.shape[0] != D.numel():
            # allow x shaped like b (n, ...) and index into it
            if x_t.shape == b2.shape:
                x_t = x_t[D]
            else:
                raise ValueError("x must be scalar, shape (len(D), ...), or same shape as b")

    if b2.ndim == 1:
        b2[D] = float(diag) * x_t.reshape(-1)
    else:
        b2[D, ...] = float(diag) * x_t

    return A2, b2





def normalize(u):
    u_min = u.min()
    u_max = u.max()
    if u_max > u_min:
        return (u - u_min) / (u_max - u_min)
    else:
        return u

def normalize_mesh(mesh):
    p = mesh.p
    p = p - np.min(p)
    p = p / np.max(p)
    mesh = MeshTri(p, mesh.t)
    return mesh


def coboundaries(mesh):
    vertices = mesh.p.T
    triangles = mesh.t.T
    sc = simplicial_complex((vertices,triangles))
    return sc[0].d


def find_outer_boundary_nodes(mesh, *, frac: float = 1e-3, tol: float | None = None):
    bnd = np.asarray(mesh.boundary_nodes(), dtype=np.int64)
    if bnd.size == 0:
        return bnd

    p = mesh.p
    xb = p[0, bnd]
    yb = p[1, bnd]

    xmin, xmax = float(xb.min()), float(xb.max())
    ymin, ymax = float(yb.min()), float(yb.max())

    if tol is None:
        scale = max(xmax - xmin, ymax - ymin)
        tol = float(frac) * scale
        # avoid tol=0 for degenerate / normalized meshes
        if tol == 0.0:
            tol = 1e-12

    m = (
        (np.abs(xb - xmin) <= tol)
        | (np.abs(xb - xmax) <= tol)
        | (np.abs(yb - ymin) <= tol)
        | (np.abs(yb - ymax) <= tol)
    )

    return np.unique(bnd[m])

def get_D_avg(D0):
   return np.abs(D0)/2


@BilinearForm
def laplace(u, v, _):
    return dot(grad(u), grad(v))


@BilinearForm
def mass(u, v, _):
    return dot(u, v)

@LinearForm
def rhs(v, _):
    return 1. * v


@BilinearForm
def xgrad(u, v, w):
    return grad(u)[0] * v


@BilinearForm
def ygrad(u, v, w):
    return grad(u)[1] * v


@BilinearForm
def zgrad(u, v, w):
    return grad(u)[2] * v


def assemble_M1(mesh, intorder=None):
    basis1 = Basis(mesh, ElementTriN1(), intorder=intorder)
    M1 = asm(mass, basis1).tocsr()
    return M1

def weighted_laplacian(D0, M1, w):
    M1w = torch.sparse_coo_tensor(
        M1.indices(),
        w[M1.indices()[0]] * M1.values(),
        size=M1.shape,
        device=M1.device
    )
    KD = torch.sparse.mm(M1w, D0)
    return torch.sparse.mm(D0.transpose(0, 1), KD).coalesce()


def weighted_mass(M, q):
    M = M.coalesce()
    idx  = M.indices()
    vals = q[idx[0]] * M.values()
    return torch.sparse_coo_tensor(idx, vals, M.shape, device=M.device, dtype=M.dtype).coalesce()


def setup_geoalg(mesh):
    Verts = np.ascontiguousarray(mesh.p.T, dtype=np.float64)
    Faces = np.ascontiguousarray(mesh.t.T, dtype=np.int32)
    if Verts.shape[1] == 2:
        Verts3 = np.column_stack([Verts, np.zeros(len(Verts), dtype=np.float64)])
    else:
        Verts3 = Verts
    geoalg = geodesic.PyGeodesicAlgorithmExact(Verts3, Faces)
    return geoalg

