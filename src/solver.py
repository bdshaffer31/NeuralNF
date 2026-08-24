from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import torch


# ═══════════════════════════════════════════════════════════════
#  Sparse matrix conversion utilities
# ═══════════════════════════════════════════════════════════════

def scipy_to_torch_sparse(A, device=None, dtype=None):
    if dtype is None:
        dtype = torch.float64
    A = A.tocoo()
    indices = torch.tensor(np.vstack((A.row, A.col)), dtype=torch.long, device=device)
    values  = torch.tensor(A.data, dtype=dtype, device=device)
    return torch.sparse_coo_tensor(indices, values, size=A.shape, device=device).coalesce()


def torch_sparse_to_scipy_csr(A_torch) -> sp.csr_matrix:
    A   = A_torch.coalesce()
    idx = A.indices().cpu().numpy()
    val = A.values().detach().cpu().numpy()
    return sp.csr_matrix((val, (idx[0], idx[1])), shape=A.shape)


# ═══════════════════════════════════════════════════════════════
#  Differentiable Solvers (batched and unbatched)
# ═══════════════════════════════════════════════════════════════

class SparseSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, b):
        A = A.coalesce()
        A_sp = torch_sparse_to_scipy_csr(A)
        u_np = spla.spsolve(A_sp, b.detach().cpu().numpy())
        u = torch.from_numpy(u_np).to(device=b.device, dtype=b.dtype)
        ctx.A_sp = A_sp
        ctx.A_indices = A.indices()
        ctx.A_shape = A.shape
        ctx.save_for_backward(u)
        return u

    @staticmethod
    def backward(ctx, grad_u):
        (u,) = ctx.saved_tensors
        lam_np = spla.spsolve(ctx.A_sp.T, grad_u.detach().cpu().numpy())
        lam = torch.from_numpy(lam_np).to(device=grad_u.device, dtype=grad_u.dtype)
        rows, cols = ctx.A_indices
        grad_A = torch.sparse_coo_tensor(
            ctx.A_indices, -(lam[rows] * u[cols]),
            size=ctx.A_shape, device=grad_u.device, dtype=grad_u.dtype,
        ).coalesce()
        return grad_A, lam


class BatchedSparseSolve(torch.autograd.Function):
    """Differentiable block-diagonal solve: forward all at once, backward adjoint."""

    @staticmethod
    def forward(ctx, A_list, b_list):
        sizes = [A.shape[0] for A in A_list]
        device = b_list[0].device
        dtype = b_list[0].dtype
        
        A_sp_list = [torch_sparse_to_scipy_csr(A.coalesce()) for A in A_list]
        A_block = sp.block_diag(A_sp_list, format='csr')
        u_cat = spla.spsolve(A_block, torch.cat(b_list).detach().cpu().numpy())
        u_split = np.split(u_cat, np.cumsum(sizes[:-1]))
        u_list = [torch.from_numpy(u).to(device=device, dtype=dtype) for u in u_split]
        ctx.A_sp_list = A_sp_list
        ctx.A_indices_list = [A.indices() for A in A_list]
        ctx.A_shapes = [A.shape for A in A_list]
        ctx.sizes = sizes
        ctx.save_for_backward(*u_list)
        return u_list

    @staticmethod
    def backward(ctx, *grad_u_list):
        u_list = ctx.saved_tensors
        device = grad_u_list[0].device
        dtype  = grad_u_list[0].dtype
        A_block_T = sp.block_diag([A.T for A in ctx.A_sp_list], format='csr')
        lam_cat = spla.spsolve(A_block_T, torch.cat(grad_u_list).detach().cpu().numpy())
        lam_split = np.split(lam_cat, np.cumsum(ctx.sizes[:-1]))
        lam_list = [torch.from_numpy(lam).to(device=device, dtype=dtype) for lam in lam_split]
        grad_A_list = []
        for lam, u, idx, shape in zip(lam_list, u_list, ctx.A_indices_list, ctx.A_shapes):
            rows, cols = idx[0], idx[1]
            grad_A_list.append(torch.sparse_coo_tensor(
                idx, -(lam[rows] * u[cols]), size=shape, device=device, dtype=dtype,
            ).coalesce())
        return grad_A_list, lam_list


def tsolve(A, b):
    return SparseSolve.apply(A, b)


# ── Parallel forward solve via multiprocessing, sequential backward ──────────

def _solve_worker(args):
    data, indices, indptr, shape, b_np = args
    return spla.spsolve(sp.csr_matrix((data, indices, indptr), shape=shape), b_np)

def _serialize_system(A, b):
    A_sp = torch_sparse_to_scipy_csr(A.coalesce())
    return (A_sp.data, A_sp.indices, A_sp.indptr, A_sp.shape, b.detach().cpu().numpy())

_POOL = None
_POOL_SIZE = None

def _get_pool(n_workers=None):
    global _POOL, _POOL_SIZE
    if n_workers is None:
        n_workers = min(mp.cpu_count(), 8)
    if _POOL is None or _POOL_SIZE != n_workers:
        if _POOL is not None:
            _POOL.shutdown(wait=False)
        _POOL = ProcessPoolExecutor(max_workers=n_workers)
        _POOL_SIZE = n_workers
    return _POOL

def parallel_solve(A_list, b_list, n_workers=None):
    """Non-differentiable parallel sparse solve via multiprocessing."""
    results = list(_get_pool(n_workers).map(_solve_worker,
                   [_serialize_system(A, b) for A, b in zip(A_list, b_list)]))
    device, dtype = b_list[0].device, b_list[0].dtype
    return [torch.from_numpy(u).to(device=device, dtype=dtype) for u in results]


class ParallelSparseSolve(torch.autograd.Function):
    """Parallel forward, sequential backward."""
    
    @staticmethod
    def forward(ctx, *inputs):
        # inputs = A1, b1, A2, b2, ...
        n = len(inputs) // 2
        A_list = [inputs[2*i] for i in range(n)]
        b_list = [inputs[2*i + 1] for i in range(n)]
        
        # Parallel forward
        u_list = parallel_solve(A_list, b_list)
        
        # Save for backward — pre-compute transposes
        ctx.save_for_backward(*u_list)
        A_sp_list = [torch_sparse_to_scipy_csr(A.coalesce()) for A in A_list]
        ctx.A_sp_T_list = [A_sp.T.tocsr() for A_sp in A_sp_list]  # cache transposed CSR
        ctx.A_indices_list = [A.coalesce().indices() for A in A_list]
        ctx.A_shapes = [A.shape for A in A_list]
        ctx.n = n
        
        return tuple(u_list)
    
    @staticmethod
    def backward(ctx, *grad_u_list):
        u_list = ctx.saved_tensors
        A_sp_T_list = ctx.A_sp_T_list
        n = ctx.n
        
        grads = []
        for i in range(n):
            grad_u = grad_u_list[i]
            u = u_list[i]
            A_sp_T = A_sp_T_list[i]
            idx = ctx.A_indices_list[i]
            shape = ctx.A_shapes[i]
            
            # Adjoint solve: A^T λ = grad_u (using pre-transposed matrix)
            grad_u_np = grad_u.detach().cpu().numpy()
            lam_np = spla.spsolve(A_sp_T, grad_u_np)
            lam = torch.from_numpy(lam_np).to(device=grad_u.device, dtype=grad_u.dtype)
            
            # grad_A projected onto sparsity (indices already unique, no coalesce needed)
            rows, cols = idx[0], idx[1]
            grad_vals = -(lam[rows] * u[cols])
            grad_A = torch.sparse_coo_tensor(
                idx, grad_vals, size=shape, device=grad_u.device, dtype=grad_u.dtype,
                is_coalesced=True
            )
            
            # grad_b = λ
            grads.extend([grad_A, lam])
        
        return tuple(grads)


def parallel_tsolve(A_list, b_list):
    """Differentiable parallel solve: fast forward, sequential backward."""
    # Flatten inputs for autograd
    inputs = []
    for A, b in zip(A_list, b_list):
        inputs.extend([A, b])
    outputs = ParallelSparseSolve.apply(*inputs)
    return list(outputs)
