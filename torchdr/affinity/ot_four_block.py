"""Optimal-transport four-block affinity for integrated OT-tSNE."""

from dataclasses import dataclass
from typing import Any, Optional, Tuple, Union

import torch

from torchdr.affinity.base import Affinity


@dataclass
class EffectiveKSplit:
    """Record the total neighbor budget and its per-batch quotas."""

    effective_k: int
    batch0_k: int
    batch1_k: int


def _validate_batch_sizes(n0: int, n1: int) -> Tuple[int, int]:
    """Check that both batches contain at least one sample."""
    n0, n1 = int(n0), int(n1)
    if n0 <= 0 or n1 <= 0:
        raise ValueError(
            f"Both batches must contain at least one sample, got n0={n0}, n1={n1}."
        )
    return n0, n1


def validate_batch_labels(batch, n_samples: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return validated integer batch labels with exactly two distinct values."""
    if batch is None:
        raise ValueError(
            "OT-tSNE requires batch labels. Pass `batch` to the affinity "
            "`__call__`, or fit torchdr.OTTSNE with `y=batch`."
        )
    batch = torch.as_tensor(batch)
    if batch.ndim != 1 or batch.shape[0] != n_samples:
        raise ValueError(
            f"batch must be a 1D array with one label per sample "
            f"({n_samples}), got shape {tuple(batch.shape)}."
        )
    labels = torch.unique(batch)
    if labels.numel() != 2:
        raise ValueError(
            f"batch must contain exactly two distinct values, got "
            f"{labels.numel()}."
        )
    return batch.to(torch.long), labels


def _median_squared_distance(dist: torch.Tensor) -> float:
    """Return NumPy's median definition on a torch tensor.

    Unlike NumPy, ``torch.median`` returns the lower middle value for
    even-sized arrays, so the two middles are averaged explicitly.
    """
    flat = dist.reshape(-1)
    count = int(flat.numel())
    ordered = torch.sort(flat).values
    if count % 2:
        return float(ordered[count // 2])
    return float(0.5 * (ordered[count // 2 - 1] + ordered[count // 2]))


def resolve_effective_k_split(
    effective_k: int, n0: int, n1: int
) -> EffectiveKSplit:
    """Split an exact neighbor budget proportionally across two batches.

    The budget is distributed by largest remainder; remainder ties go to the
    smallest batch, then to batch 0, so the split is deterministic.
    """
    n0, n1 = _validate_batch_sizes(n0, n1)
    if not float(effective_k).is_integer():
        raise ValueError(f"effective_k must be an integer, got {effective_k}.")
    effective_k = int(effective_k)
    if effective_k <= 0:
        raise ValueError(f"effective_k must be positive, got {effective_k}.")

    capacities = torch.tensor([max(n0 - 1, 0), max(n1 - 1, 0)], dtype=torch.long)
    max_effective_k = int(capacities.sum())
    if effective_k > max_effective_k:
        raise ValueError(
            "effective_k exceeds the available non-self neighbors under a shared "
            f"batch split: got {effective_k}, max is {max_effective_k} for "
            f"n0={n0}, n1={n1}."
        )

    sizes = torch.tensor([n0, n1], dtype=torch.float64)
    quotas = effective_k * sizes / float(n0 + n1)
    counts = torch.floor(quotas).to(torch.long)
    counts = torch.minimum(counts, capacities)
    remainders = quotas - torch.floor(quotas)

    remaining = effective_k - int(counts.sum())
    while remaining > 0:
        eligible = torch.nonzero(counts < capacities, as_tuple=False).flatten()
        if eligible.numel() == 0:
            raise ValueError(
                "Unable to allocate effective_k exactly within the available "
                f"batch capacities for n0={n0}, n1={n1}."
            )
        best_remainder = remainders[eligible].max()
        tied = eligible[torch.isclose(remainders[eligible], best_remainder)]
        if tied.numel() > 1:
            tied_sizes = torch.tensor([n0, n1], dtype=torch.long)[tied]
            smallest_size = tied_sizes.min()
            tied = tied[tied_sizes == smallest_size]
        chosen = int(tied.min())
        counts[chosen] += 1
        remaining -= 1

    return EffectiveKSplit(
        effective_k=effective_k,
        batch0_k=int(counts[0]),
        batch1_k=int(counts[1]),
    )


def sinkhorn_four_block_plan(
    x0: torch.Tensor,
    x1: torch.Tensor,
    rel_reg: float = 1.0,
    epsilon: Optional[float] = None,
    tol: float = 1e-12,
    max_iter: int = 10000,
) -> Tuple[torch.Tensor, dict]:
    """Compute a balanced entropic OT plan between two batches (log-domain).

    ``rel_reg`` scales the entropic regularization by the median squared
    distance between the two batches; an explicit ``epsilon`` overrides it.
    Marginals are uniform. Returns the plan and a dict of artifacts
    (``cost_matrix``, ``epsilon``, ``median_squared_distance``).
    """
    x0 = x0.to(torch.float64)
    x1 = x1.to(torch.float64)
    n0, n1 = x0.shape[0], x1.shape[0]

    sq0 = (x0**2).sum(dim=1, keepdim=True)
    sq1 = (x1**2).sum(dim=1, keepdim=True)
    cost = sq0 + sq1.T - 2.0 * (x0 @ x1.T)
    cost = cost.clamp_min(0.0)

    median_squared_distance = _median_squared_distance(cost)
    if epsilon is None:
        rel_reg = float(rel_reg)
        if rel_reg <= 0.0:
            raise ValueError(f"rel_reg must be positive, got {rel_reg}.")
        epsilon = median_squared_distance * rel_reg
    else:
        epsilon = float(epsilon)
    if epsilon <= 0.0:
        raise ValueError(
            "The OT regularization epsilon is zero. Check that the two inputs are "
            "not degenerate, or use a larger rel_reg value."
        )

    a = torch.full((n0,), 1.0 / n0, dtype=torch.float64, device=x0.device)
    b = torch.full((n1,), 1.0 / n1, dtype=torch.float64, device=x1.device)
    log_a = a.log()
    log_b = b.log()

    f = torch.zeros(n0, dtype=torch.float64, device=x0.device)
    g = torch.zeros(n1, dtype=torch.float64, device=x1.device)
    for _ in range(int(max_iter)):
        f = epsilon * log_a - epsilon * torch.logsumexp(
            (g[None, :] - cost) / epsilon, dim=1
        )
        g = epsilon * log_b - epsilon * torch.logsumexp(
            (f[:, None] - cost) / epsilon, dim=0
        )
        plan = torch.exp((f[:, None] + g[None, :] - cost) / epsilon)
        if (
            (plan.sum(dim=1) - a).abs().max() < tol
            and (plan.sum(dim=0) - b).abs().max() < tol
        ):
            break

    artifacts = {
        "cost_matrix": cost,
        "epsilon": float(epsilon),
        "median_squared_distance": float(median_squared_distance),
    }
    return plan, artifacts


def build_four_block_matrix(
    plan: torch.Tensor,
    svd_directions: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build the joint affinity matrix from the transport plan spectrum.

    The plan is viewed as the rectangular factor of a symmetric four-block
    matrix: the within-batch blocks come from the plan's SVD spectrum and the
    cross-batch blocks from the plan itself. Negative rounding noise is
    clipped and the diagonal is cleared.

    ``svd_directions`` optionally provides a precomputed ``(u, vt)`` plan SVD
    to skip the decomposition (``None`` computes the full SVD).
    """
    plan = plan.to(torch.float64)
    if plan.ndim != 2:
        raise ValueError(f"plan must be a 2D tensor, got shape {tuple(plan.shape)}.")
    n0, n1 = plan.shape

    if svd_directions is None:
        u, singular_values, vt = torch.linalg.svd(plan, full_matrices=False)
    else:
        u, vt = svd_directions
        if u.shape != (n0, min(n0, n1)) or vt.shape != (min(n0, n1), n1):
            raise ValueError(
                "svd_directions must be the (u, vt) factors of the plan's SVD "
                f"with shapes ({n0}, {min(n0, n1)}) and ({min(n0, n1)}, {n1}), "
                f"got {tuple(u.shape)} and {tuple(vt.shape)}."
            )
        singular_values = torch.diagonal(u.T @ plan @ vt.T)

    eot = torch.cat(
        [u * (n0**0.5), vt.T * (n1**0.5)], dim=0
    )
    matrix = (eot * singular_values) @ eot.T / (n0 * n1) ** 0.5
    matrix = torch.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    matrix = matrix.clamp_min(0.0)
    matrix = matrix - torch.diag_embed(matrix.diagonal())
    return matrix, singular_values


def _top_k_indices_mask(values: torch.Tensor, k: int, dim: int) -> torch.Tensor:
    """Select the top-k entries along ``dim`` (stable order for tie handling)."""
    k = min(int(k), values.shape[dim])
    indices = torch.sort(values, dim=dim, descending=True, stable=True).indices
    mask = torch.zeros_like(values, dtype=torch.bool)
    if dim == 1:
        rows = torch.arange(values.shape[0], device=values.device).unsqueeze(1)
        mask[rows, indices[:, :k]] = True
    else:
        cols = torch.arange(values.shape[1], device=values.device).unsqueeze(0)
        mask[indices[:k, :], cols] = True
    return mask


def _row_or_col_topk_mask(
    block: torch.Tensor,
    row_k: int,
    col_k: int,
    exclude_diagonal: bool = False,
) -> torch.Tensor:
    """Retain entries selected per-row (``row_k``) OR per-column (``col_k``)."""
    mask = _top_k_indices_mask(block, row_k, dim=1) | _top_k_indices_mask(
        block, col_k, dim=0
    )
    if exclude_diagonal:
        mask = mask.clone()
        mask.diagonal().fill_(False)
    return mask


def _mutual_topk_mask(
    block: torch.Tensor,
    row_k: int,
    col_k: int,
    exclude_diagonal: bool = False,
) -> torch.Tensor:
    """Retain entries selected per-row AND per-column (reciprocity)."""
    mask = _top_k_indices_mask(block, row_k, dim=1) & _top_k_indices_mask(
        block, col_k, dim=0
    )
    if exclude_diagonal:
        mask = mask.clone()
        mask.diagonal().fill_(False)
    return mask


def sparsify_four_block_top_k(
    matrix: torch.Tensor,
    n0: int,
    n1: int,
    effective_k: int,
    binarize: bool = False,
    graph_symmetrization: str = "or",
    ensure_nonempty: bool = False,
) -> Tuple[torch.Tensor, EffectiveKSplit]:
    """Select per-block top-k entries and combine directed choices.

    ``"or"`` retains choices from either endpoint; ``"and"`` requires
    reciprocity. Mutual selection can leave isolated points, so with
    ``ensure_nonempty=True`` every row and column receives its largest
    remaining entry.
    """
    n0, n1 = _validate_batch_sizes(n0, n1)
    if graph_symmetrization not in ("or", "and"):
        raise ValueError(
            f"graph_symmetrization must be 'or' or 'and', got "
            f"{graph_symmetrization!r}."
        )
    matrix = (matrix + matrix.T) / 2
    expected_shape = (n0 + n1, n0 + n1)
    if matrix.shape != expected_shape:
        raise ValueError(
            f"Expected a square 4-block matrix with shape {expected_shape}, "
            f"got {tuple(matrix.shape)}."
        )

    split = resolve_effective_k_split(effective_k=effective_k, n0=n0, n1=n1)
    batch_ks = (split.batch0_k, split.batch1_k)
    slices = (slice(0, n0), slice(n0, n0 + n1))
    block_mask_fn = (
        _row_or_col_topk_mask if graph_symmetrization == "or" else _mutual_topk_mask
    )

    mask = torch.zeros_like(matrix, dtype=torch.bool)
    for row_batch, row_slice in enumerate(slices):
        for col_batch, col_slice in enumerate(slices):
            block = matrix[row_slice, col_slice]
            mask[row_slice, col_slice] = block_mask_fn(
                block,
                row_k=batch_ks[col_batch],
                col_k=batch_ks[row_batch],
                exclude_diagonal=row_batch == col_batch,
            )

    if ensure_nonempty:
        # Symmetrized matrix: fix degree-zero rows, then mirror on columns.
        empty_rows = ~mask.any(dim=1)
        if empty_rows.any():
            candidates = matrix.clone()
            candidates[
                torch.arange(matrix.shape[0], device=matrix.device),
                torch.arange(matrix.shape[1], device=matrix.device),
            ] = -torch.inf
            mask[empty_rows, candidates[empty_rows].argmax(dim=1)] = True
        empty_cols = ~mask.any(dim=0)
        if empty_cols.any():
            candidates = matrix.clone()
            candidates[
                torch.arange(matrix.shape[0], device=matrix.device),
                torch.arange(matrix.shape[1], device=matrix.device),
            ] = -torch.inf
            mask[candidates[:, empty_cols].argmax(dim=0), empty_cols] = True

    mask = mask.clone()
    mask.diagonal().fill_(False)
    sparse_matrix = torch.where(mask, matrix, torch.zeros_like(matrix))
    sparse_matrix = torch.nan_to_num(sparse_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    sparse_matrix = sparse_matrix.clamp_min(0.0)
    if binarize:
        sparse_matrix = mask.to(matrix.dtype)
    return sparse_matrix, split


def normalize_ot_tsne_graph(
    matrix: torch.Tensor, binarize: bool = True
) -> torch.Tensor:
    """Return a symmetric, loop-free graph normalized to unit total mass.

    With ``binarize=True`` (the OT-tSNE default, matching the reference
    implementation) the graph is the or-symmetrized adjacency mask; otherwise
    edge weights are kept via a max-based or-symmetrization.
    """
    graph = matrix.to(torch.float64)
    if graph.ndim != 2 or graph.shape[0] != graph.shape[1]:
        raise ValueError(
            f"Expected a square 2D graph matrix, got shape {tuple(graph.shape)}."
        )
    graph = torch.nan_to_num(graph, nan=0.0, posinf=0.0, neginf=0.0)
    graph = graph.clamp_min(0.0)
    if binarize:
        graph = (graph > 0.0).to(graph.dtype)
    graph = torch.maximum(graph, graph.T)
    graph = graph - torch.diag_embed(graph.diagonal())

    total_mass = float(graph.sum())
    if total_mass <= 0.0:
        raise ValueError("Graph has zero total mass after normalization.")
    return graph / total_mass


class OTFourBlockAffinity(Affinity):
    r"""Four-block joint affinity built from a balanced entropic OT plan.

    Given data stacked as two batches ``X = [X0; X1]``, computes a balanced
    entropic optimal transport plan between the batches (with the entropic
    regularization scaled by the median squared cross-batch distance), forms
    the symmetric four-block joint affinity from the plan and its SVD
    spectrum, sparsifies each block with a shared top-k neighbor budget, and
    normalizes the resulting graph to unit total mass.

    This affinity is the input graph of :class:`~torchdr.OTTSNE`. It is
    dense-only: KeOps, FAISS and sparse outputs are not supported, and the
    whole ``(n0 + n1)``-sample cost matrix and plan are materialized.

    Parameters
    ----------
    rel_reg : float, optional
        Relative entropic regularization; epsilon = ``rel_reg`` times the
        median squared cross-batch distance. Default is 1.0.
    effective_k : int, optional
        Total per-point neighbor budget, split proportionally between the
        two batches. Default is 15.
    binarize : bool, optional
        Whether the sparsified graph is a binary adjacency. Default is True.
    ensure_nonempty : bool, optional
        Whether to grant isolated rows/columns their largest remaining entry.
        Default is True.
    tol : float, optional
        Sinkhorn marginal-error stopping tolerance. Default is 1e-12.
    max_iter : int, optional
        Maximum number of Sinkhorn iterations. Default is 10000.
    svd_directions : tuple of torch.Tensor or None, optional
        Precomputed ``(u, vt)`` SVD factors of the plan, skipping the
        decomposition. Default is None (full SVD).
    device : str, optional
        Device for computation, by default "auto".
    verbose : bool, optional
        Verbosity, by default False.
    random_state : float, optional
        Random seed for reproducibility, by default None.

    Attributes
    ----------
    plan_ : torch.Tensor of shape (n0, n1)
        The balanced entropic transport plan.
    cost_matrix_ : torch.Tensor of shape (n0, n1)
        The squared euclidean cross-batch cost matrix.
    epsilon_ : float
        The entropic regularization actually used.
    median_squared_distance_ : float
        The median squared cross-batch distance.
    effective_k_split_ : EffectiveKSplit
        The resolved per-batch neighbor quotas.
    singular_values_ : torch.Tensor
        The singular values of the transport plan.
    """

    def __init__(
        self,
        rel_reg: float = 1.0,
        effective_k: int = 15,
        binarize: bool = True,
        ensure_nonempty: bool = True,
        tol: float = 1e-12,
        max_iter: int = 10000,
        svd_directions: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        device: str = "auto",
        verbose: bool = False,
        random_state: float = None,
        compile: bool = False,
    ):
        super().__init__(
            metric="sqeuclidean",
            zero_diag=True,
            device=device,
            backend=None,
            verbose=verbose,
            random_state=random_state,
            compile=compile,
        )
        self.rel_reg = rel_reg
        self.effective_k = effective_k
        self.binarize = binarize
        self.ensure_nonempty = ensure_nonempty
        self.tol = tol
        self.max_iter = max_iter
        self.svd_directions = svd_directions
        # Batch labels are fit-time data, set by :class:`~torchdr.OTTSNE` or
        # passed as a ``batch`` keyword to ``__call__``.
        self.batch = None

    def _compute_affinity(
        self,
        X: torch.Tensor,
        batch: Optional[Union[torch.Tensor, Any]] = None,
    ):
        """Compute the normalized four-block OT affinity.

        Parameters
        ----------
        X : torch.Tensor of shape (n0 + n1, n_features)
            Stacked input data.
        batch : array-like of shape (n0 + n1,), optional
            Integer batch labels with exactly two distinct values. Defaults
            to the labels stored on the instance.

        Returns
        -------
        affinity_matrix : torch.Tensor of shape (n0 + n1, n0 + n1)
            The normalized four-block affinity matrix (float64).
        """
        batch, labels = validate_batch_labels(
            batch if batch is not None else self.batch, X.shape[0]
        )
        in_batch0 = batch == labels[0]
        x0 = X[in_batch0].to(torch.float64)
        x1 = X[~in_batch0].to(torch.float64)
        n0, n1 = x0.shape[0], x1.shape[0]

        plan, artifacts = sinkhorn_four_block_plan(
            x0,
            x1,
            rel_reg=self.rel_reg,
            tol=self.tol,
            max_iter=self.max_iter,
        )
        self.plan_ = plan
        self.cost_matrix_ = artifacts["cost_matrix"]
        self.epsilon_ = artifacts["epsilon"]
        self.median_squared_distance_ = artifacts["median_squared_distance"]

        matrix, singular_values = build_four_block_matrix(
            plan, svd_directions=self.svd_directions
        )
        self.singular_values_ = singular_values

        graph, split = sparsify_four_block_top_k(
            matrix,
            n0=n0,
            n1=n1,
            effective_k=self.effective_k,
            binarize=self.binarize,
            ensure_nonempty=self.ensure_nonempty,
        )
        self.effective_k_split_ = split
        if self.verbose:
            self.logger.info(
                f"OTFourBlockAffinity: epsilon={self.epsilon_:.3e}, "
                f"split={split.batch0_k}/{split.batch1_k}, "
                f"nnz={int((graph > 0).sum())}."
            )
        return normalize_ot_tsne_graph(graph, binarize=self.binarize)
