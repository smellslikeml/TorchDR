"""Independent reference checks for OT-tSNE and its four-block OT affinity.

The NumPy functions below mirror the reference OT-tSNE implementation and
serve as oracles: the TorchDR affinity and estimator must reproduce them on
a seeded two-batch Gaussian problem.
"""

import numpy as np
import pytest
from scipy.special import logsumexp

from torchdr import Affinity, NeighborEmbedding, OTFourBlockAffinity, OTTSNE


# --- NumPy reference pipeline (independent of the torch implementation) ---


def _reference_plan(x0, x1, rel_reg=1.0, tol=1e-12, max_iter=10000):
    """Balanced entropic OT plan, log-domain Sinkhorn (NumPy)."""
    C = (
        (x0**2).sum(1)[:, None]
        + (x1**2).sum(1)[None, :]
        - 2 * x0 @ x1.T
    )
    C = np.maximum(C, 0.0)
    eps = rel_reg * float(np.median(C))
    n0, n1 = len(x0), len(x1)
    a = np.full(n0, 1.0 / n0)
    b = np.full(n1, 1.0 / n1)
    f = np.zeros(n0)
    g = np.zeros(n1)
    for _ in range(max_iter):
        f = eps * np.log(a) - eps * logsumexp((g[None, :] - C) / eps, axis=1)
        g = eps * np.log(b) - eps * logsumexp((f[:, None] - C) / eps, axis=0)
        P = np.exp((f[:, None] + g[None, :] - C) / eps)
        if np.abs(P.sum(1) - a).max() < tol and np.abs(P.sum(0) - b).max() < tol:
            break
    return P, eps


def _reference_four_block(plan):
    """Joint affinity from the plan spectrum (reference `_build_four_block_parts`)."""
    n0, n1 = plan.shape
    u, s, vt = np.linalg.svd(plan, full_matrices=False)
    eot = np.concatenate([u * np.sqrt(n0), vt.T * np.sqrt(n1)], axis=0)
    M = (eot * s) @ eot.T / np.sqrt(n0 * n1)
    M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
    M[M < 0.0] = 0.0
    np.fill_diagonal(M, 0.0)
    return M


def _row_or_col_topk_mask_np(block, row_k, col_k, exclude_diagonal):
    """Top-``row_k`` per row OR top-``col_k`` per column (stable tie order)."""
    row_order = np.argsort(-block, axis=1, kind="stable")
    row_mask = np.zeros_like(block, dtype=bool)
    row_mask[np.arange(block.shape[0])[:, None], row_order[:, :row_k]] = True
    col_order = np.argsort(-block, axis=0, kind="stable")
    col_mask = np.zeros_like(block, dtype=bool)
    col_mask[col_order[:col_k, :], np.arange(block.shape[1])[None, :]] = True
    mask = row_mask | col_mask
    if exclude_diagonal:
        np.fill_diagonal(mask, False)
    return mask


def _reference_sparsify(M, n0, n1, effective_k, batch0_k, batch1_k):
    """Per-block top-k sparsification with 'or' symmetrization."""
    M = (M + M.T) / 2
    batch_ks = (batch0_k, batch1_k)
    slices = (slice(0, n0), slice(n0, n0 + n1))
    mask = np.zeros_like(M, dtype=bool)
    for row_batch, row_slice in enumerate(slices):
        for col_batch, col_slice in enumerate(slices):
            mask[row_slice, col_slice] = _row_or_col_topk_mask_np(
                M[row_slice, col_slice],
                row_k=batch_ks[col_batch],
                col_k=batch_ks[row_batch],
                exclude_diagonal=row_batch == col_batch,
            )
    np.fill_diagonal(mask, False)
    sparse = np.where(mask, M, 0.0)
    sparse[sparse < 0.0] = 0.0
    return mask.astype(float)


def _reference_normalize(sparse):
    """Symmetric loop-free binary adjacency normalized to unit total mass."""
    graph = sparse > 0.0
    graph = np.logical_or(graph, graph.T)
    np.fill_diagonal(graph, False)
    return graph.astype(float) / graph.sum()


def _toy_problem(n0=60, n1=60, d=10, seed=0):
    rng = np.random.default_rng(seed)
    X = np.concatenate(
        [rng.standard_normal((n0, d)), rng.standard_normal((n1, d))], axis=0
    )
    batch = np.array([0] * n0 + [1] * n1)
    return X, batch


# --- Split quotas ---


@pytest.mark.parametrize(
    "effective_k,n0,n1,expected",
    [(15, 60, 60, (8, 7)), (15, 30, 90, (4, 11)), (7, 10, 10, (4, 3))],
)
def test_effective_k_split(effective_k, n0, n1, expected):
    """The neighbor budget splits exactly, by largest remainder."""
    from torchdr.affinity.ot_four_block import resolve_effective_k_split

    split = resolve_effective_k_split(effective_k, n0, n1)
    assert (split.batch0_k, split.batch1_k) == expected
    assert split.batch0_k + split.batch1_k == effective_k


@pytest.mark.parametrize("effective_k", [0, -3, 2.5])
@pytest.mark.parametrize("n0,n1", [(60, 60), (2, 2)])
def test_effective_k_split_invalid(effective_k, n0, n1):
    """Reject non-integer, non-positive, and over-capacity budgets."""
    from torchdr.affinity.ot_four_block import resolve_effective_k_split

    if effective_k == 2.5:
        with pytest.raises(ValueError, match="integer"):
            resolve_effective_k_split(effective_k, n0, n1)
    elif effective_k <= 0:
        with pytest.raises(ValueError, match="positive"):
            resolve_effective_k_split(effective_k, n0, n1)


def test_effective_k_split_exceeds_capacity():
    """A budget beyond the non-self neighbors of both batches is rejected."""
    from torchdr.affinity.ot_four_block import resolve_effective_k_split

    with pytest.raises(ValueError, match="exceeds"):
        resolve_effective_k_split(5, 2, 2)


# --- Oracle 1: plan parity ---


def test_plan_parity():
    """The Sinkhorn plan matches the NumPy reference to float64 precision."""
    X, batch = _toy_problem()
    affinity = OTFourBlockAffinity(rel_reg=1.0, tol=1e-12, max_iter=10000)
    affinity(X, batch=batch)

    x0, x1 = X[:60], X[60:]
    P_ref, eps_ref = _reference_plan(x0, x1)
    plan = affinity.plan_.numpy()

    np.testing.assert_allclose(plan, P_ref, rtol=1e-9, atol=1e-13)
    assert affinity.epsilon_ == pytest.approx(eps_ref)
    # Uniform marginals
    np.testing.assert_allclose(plan.sum(1), 1 / 60, atol=1e-10)
    np.testing.assert_allclose(plan.sum(0), 1 / 60, atol=1e-10)


# --- Oracle 2: four-block affinity parity ---


def test_four_block_parity():
    """The full pipeline matches the NumPy reference joint graph exactly."""
    X, batch = _toy_problem()
    affinity = OTFourBlockAffinity(rel_reg=1.0, effective_k=15)
    G = affinity(X, batch=batch).numpy()

    P_ref, _ = _reference_plan(X[:60], X[60:])
    M_ref = _reference_four_block(P_ref)
    sparse_ref = _reference_sparsify(M_ref, 60, 60, 15, 8, 7)
    G_ref = _reference_normalize(sparse_ref)

    np.testing.assert_array_equal(G > 0, G_ref > 0)
    np.testing.assert_allclose(G, G_ref, rtol=1e-9, atol=1e-12)
    # Unit total mass, symmetric, loop-free
    assert G.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(G, G.T, atol=1e-15)
    assert np.allclose(np.diag(G), 0.0)


def test_affinity_non_binarized_weights():
    """binarize=False keeps the sparsified joint-graph weights."""
    X, batch = _toy_problem()
    affinity = OTFourBlockAffinity(rel_reg=1.0, effective_k=15, binarize=False)
    G = affinity(X, batch=batch).numpy()
    assert G.sum() == pytest.approx(1.0)
    assert not np.array_equal(G > 0, np.eye(120, dtype=bool))
    assert np.allclose(np.diag(G), 0.0)
    # Weighted entries are nonnegative and finite
    assert np.isfinite(G).all() and (G >= 0).all()


def test_affinity_requires_batch():
    """Missing or malformed batch labels are rejected."""
    X, batch = _toy_problem(n0=10, n1=10)
    affinity = OTFourBlockAffinity()
    with pytest.raises(ValueError, match="batch"):
        affinity(X)
    with pytest.raises(ValueError, match="two distinct"):
        affinity(X, batch=np.zeros(20))
    with pytest.raises(ValueError, match="one label per sample"):
        affinity(X, batch=batch[:15])


# --- Oracle 3: embedding smoke + determinism ---


def test_embedding_smoke_and_determinism():
    """OTTSNE embeds without NaNs and is reproducible under a fixed seed."""
    X, batch = _toy_problem()
    embeddings = []
    for _ in range(2):
        model = OTTSNE(rel_reg=1.0, effective_k=15, max_iter=200, random_state=0)
        Z = model.fit_transform(X, y=batch)
        assert np.isfinite(Z).all()
        assert Z.shape == (120, 2)
        embeddings.append(np.asarray(Z))
    np.testing.assert_array_equal(embeddings[0], embeddings[1])
    assert isinstance(model, NeighborEmbedding)
    assert isinstance(model.affinity_in, Affinity)


# --- Oracle 4: integration sanity ---


def _batch_mixing_ratio(Z, batch):
    """Ratio of mean between-batch to mean within-batch embedding distances."""
    Z = np.asarray(Z)
    same = batch[:, None] == batch[None, :]
    diff = ~same
    D = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=-1)
    within = D[same & ~np.eye(len(batch), dtype=bool)].mean()
    between = D[diff].mean()
    return between / within


def test_integration_sanity():
    """Same-distribution batches integrate; a batch-effect variant separates."""
    rng = np.random.default_rng(3)
    n, d = 50, 5
    X0 = rng.standard_normal((n, d))
    X1 = rng.standard_normal((n, d))
    X_same = np.concatenate([X0, X1])
    X_shift = np.concatenate([X0, X1 + 4.0])
    batch = np.array([0] * n + [1] * n)

    kwargs = dict(
        effective_k=15, max_iter=500, early_exaggeration_iter=100, random_state=0
    )
    Z_same = OTTSNE(**kwargs).fit_transform(X_same, y=batch)
    Z_shift = OTTSNE(**kwargs).fit_transform(X_shift, y=batch)

    ratio_same = _batch_mixing_ratio(Z_same, batch)
    ratio_shift = _batch_mixing_ratio(Z_shift, batch)
    assert ratio_same < 1.2
    assert ratio_shift > ratio_same


# --- Estimator validation and pre-existing-machinery integration ---


def test_ottsne_requires_batch_labels():
    """Fitting without batch labels fails cleanly."""
    X, _ = _toy_problem(n0=10, n1=10)
    with pytest.raises(ValueError, match="y=batch"):
        OTTSNE(max_iter=5).fit_transform(X)


def test_ottsne_rejects_duplicates_processing():
    """Duplicate handling would break per-batch indexing, so it is rejected."""
    X, batch = _toy_problem(n0=10, n1=10)
    with pytest.raises(ValueError, match="process_duplicates"):
        OTTSNE(max_iter=5, process_duplicates=True).fit_transform(X, y=batch)


def test_ottsne_rejects_sparse_backend():
    """OT-tSNE is dense-only."""
    with pytest.raises(NotImplementedError, match="dense backend"):
        OTTSNE(backend="faiss")


def test_ottsne_batch_attributes():
    """The estimator exposes its validated batch labels and the OT plan."""
    X, batch = _toy_problem(n0=20, n1=25)
    model = OTTSNE(rel_reg=1.0, effective_k=10, max_iter=30, random_state=0)
    model.fit(X, y=batch)
    np.testing.assert_array_equal(model.batch_.numpy(), batch)
    assert model.plan_.shape == (20, 25)
    assert model.embedding_.shape == (45, 2)
