"""Optimal-transport t-distributed Stochastic Neighbor Embedding (OT-tSNE)."""

from typing import Any, Dict, Optional, Union, Type

import torch

from torchdr.affinity.ot_four_block import OTFourBlockAffinity, validate_batch_labels
from torchdr.neighbor_embedding.base import NeighborEmbedding
from torchdr.distance import pairwise_distances, pairwise_distances_indexed
from torchdr.utils import logsumexp_red, cross_entropy_loss


class OTTSNE(NeighborEmbedding):
    r"""Optimal-transport t-SNE (OT-tSNE) for two-batch data integration.

    OT-tSNE embeds two batches jointly so that shared structure integrates
    while batch effects are not forced apart. Instead of perplexity-based
    affinities, it computes a balanced entropic optimal transport plan
    between the batches and builds a symmetric four-block joint affinity:
    the within-batch blocks come from the plan's SVD spectrum and the
    cross-batch blocks from the plan itself. The joint graph is sparsified
    per block with a shared neighbor budget (see
    :class:`~torchdr.OTFourBlockAffinity`), normalized to unit total mass,
    and embedded with the standard t-SNE objective
    :cite:`hiebmann2026ottsne`.

    Pass the batch labels as ``y`` when fitting::

        model = OTTSNE()
        embedding = model.fit_transform(X, y=batch)

    Parameters
    ----------
    rel_reg : float, optional
        Relative entropic regularization of the transport plan; the actual
        epsilon is ``rel_reg`` times the median squared cross-batch
        distance. Default is 1.0.
    effective_k : int, optional
        Total per-point neighbor budget of the sparsified joint graph,
        split proportionally between the two batches. Default is 15.
    binarize : bool, optional
        Whether the sparsified joint graph is a binary adjacency.
        Default is True.
    ensure_nonempty : bool, optional
        Whether isolated points of the sparsified graph receive their
        largest remaining edge. Default is True.
    tol : float, optional
        Sinkhorn marginal-error stopping tolerance. Default is 1e-12.
    max_iter_sinkhorn : int, optional
        Maximum number of Sinkhorn iterations. Default is 10000.
    svd_directions : tuple of torch.Tensor or None, optional
        Precomputed ``(u, vt)`` SVD factors of the transport plan, skipping
        the decomposition. Default is None (full SVD).
    n_components : int, optional
        Dimension of the embedding space.
    lr : float or 'auto', optional
        Learning rate for the algorithm, by default 'auto'.
    optimizer : str or torch.optim.Optimizer, optional
        Name of an optimizer from torch.optim or an optimizer class.
        Default is "SGD".
    optimizer_kwargs : dict or 'auto', optional
        Additional keyword arguments for the optimizer. Default is 'auto',
        which sets appropriate momentum values for SGD based on early
        exaggeration phase.
    scheduler : str or torch.optim.lr_scheduler.LRScheduler, optional
        Name of a scheduler from torch.optim.lr_scheduler or a scheduler
        class. Default is None (no scheduler).
    scheduler_kwargs : dict, optional
        Additional keyword arguments for the scheduler.
    init : {'normal', 'pca'} or torch.Tensor of shape (n_samples, output_dim), optional
        Initialization for the embedding Z, default 'pca'.
    init_scaling : float, optional
        Scaling factor for the initialization, by default 1e-4.
    min_grad_norm : float, optional
        Precision threshold at which the algorithm stops, by default 1e-7.
    max_iter : int, optional
        Number of maximum iterations for the descent algorithm, by default 2000.
    device : str, optional
        Device to use, by default "auto".
    verbose : bool, optional
        Verbosity, by default False.
    random_state : float, optional
        Random seed for reproducibility, by default None.
    early_exaggeration_coeff : float, optional
        Coefficient for the attraction term during the early exaggeration
        phase. By default 12.0 for early exaggeration.
    early_exaggeration_iter : int, optional
        Number of iterations for early exaggeration, by default 250.
    check_interval : int, optional
        Interval for checking the convergence of the algorithm, by default 50.
    compile : bool, optional
        Whether to compile the algorithm using torch.compile. Default is False.

    Attributes
    ----------
    batch_ : torch.Tensor of shape (n_samples,)
        The validated integer batch labels used at fit time.
    plan_ : torch.Tensor of shape (n0, n1)
        The balanced entropic transport plan computed at fit time.

    Notes
    -----
    This method is dense-only: sparse, KeOps, FAISS and distributed modes
    are not supported, and the ``(n0 + n1, n0 + n1)`` joint graph is
    materialized. There is no out-of-sample transform. Unlike
    :class:`~torchdr.TSNE`, the within-batch affinities are plan-spectral
    rather than perplexity-based, so there is no reduction of OT-tSNE to
    plain t-SNE. Duplicated rows are processed as-is (duplicate handling is
    disabled) because duplicates across batches are legitimate integration
    anchors.
    """  # noqa: E501

    def __init__(
        self,
        rel_reg: float = 1.0,
        effective_k: int = 15,
        binarize: bool = True,
        ensure_nonempty: bool = True,
        tol: float = 1e-12,
        max_iter_sinkhorn: int = 10000,
        svd_directions: Optional[Any] = None,
        n_components: int = 2,
        lr: Union[float, str] = "auto",
        optimizer: Union[str, Type[torch.optim.Optimizer]] = "SGD",
        optimizer_kwargs: Union[Dict, str] = "auto",
        scheduler: Optional[
            Union[str, Type[torch.optim.lr_scheduler.LRScheduler]]
        ] = None,
        scheduler_kwargs: Optional[Dict] = None,
        init: str = "pca",
        init_scaling: float = 1e-4,
        min_grad_norm: float = 1e-7,
        max_iter: int = 2000,
        device: str = "auto",
        verbose: bool = False,
        random_state: Optional[float] = None,
        early_exaggeration_coeff: float = 12.0,
        early_exaggeration_iter: int = 250,
        check_interval: int = 50,
        compile: bool = False,
        **kwargs,
    ):
        backend = kwargs.pop("backend", None)
        if backend is not None:
            raise NotImplementedError("OTTSNE requires a dense backend (backend=None).")
        metric = kwargs.pop("metric", "sqeuclidean")
        if metric != "sqeuclidean":
            raise NotImplementedError(
                "OTTSNE uses squared euclidean OT costs; other metrics are "
                "not supported."
            )
        if kwargs.get("process_duplicates", False):
            raise ValueError(
                "OTTSNE disables process_duplicates: duplicated points across "
                "batches are legitimate integration anchors and must keep "
                "their per-batch embeddings."
            )
        kwargs["process_duplicates"] = False

        affinity_in = OTFourBlockAffinity(
            rel_reg=rel_reg,
            effective_k=effective_k,
            binarize=binarize,
            ensure_nonempty=ensure_nonempty,
            tol=tol,
            max_iter=max_iter_sinkhorn,
            svd_directions=svd_directions,
            device=device,
            verbose=verbose,
            random_state=random_state,
        )
        super().__init__(
            affinity_in=affinity_in,
            n_components=n_components,
            optimizer=optimizer,
            optimizer_kwargs=optimizer_kwargs,
            min_grad_norm=min_grad_norm,
            max_iter=max_iter,
            lr=lr,
            scheduler=scheduler,
            scheduler_kwargs=scheduler_kwargs,
            init=init,
            init_scaling=init_scaling,
            device=device,
            backend=None,
            verbose=verbose,
            random_state=random_state,
            early_exaggeration_coeff=early_exaggeration_coeff,
            early_exaggeration_iter=early_exaggeration_iter,
            check_interval=check_interval,
            compile=compile,
            distributed=False,
            **kwargs,
        )

    @property
    def plan_(self) -> torch.Tensor:
        """The balanced entropic transport plan computed at fit time."""
        return self.affinity_in.plan_

    def _fit_transform(self, X: torch.Tensor, y: Optional[Any] = None) -> torch.Tensor:
        """Validate the batch labels and fit the joint embedding.

        Parameters
        ----------
        X : torch.Tensor of shape (n0 + n1, n_features)
            Stacked input data.
        y : array-like of shape (n0 + n1,)
            Integer batch labels with exactly two distinct values.

        Returns
        -------
        embedding_ : torch.Tensor of shape (n0 + n1, n_components)
        """
        if y is None:
            raise ValueError(
                "[TorchDR] OTTSNE requires batch labels: call "
                "fit_transform(X, y=batch) with exactly two distinct labels."
            )
        batch, labels = validate_batch_labels(y, X.shape[0])
        self.batch_ = batch
        self.batch_labels_ = labels
        self.affinity_in.batch = batch
        return super()._fit_transform(X, y)

    def _compute_attractive_loss(self):
        distances_sq = pairwise_distances_indexed(
            self.embedding_,
            query_indices=self.chunk_indices_,
            key_indices=None,
            metric="sqeuclidean",
        )
        log_Q = -(1 + distances_sq).log()
        return cross_entropy_loss(self.affinity_in_, log_Q, log=True)

    def _compute_repulsive_loss(self):
        distances_sq = pairwise_distances(
            self.embedding_, metric="sqeuclidean", backend=None
        )
        log_Q = -(1 + distances_sq).log()
        loss = logsumexp_red(log_Q, dim=(0, 1))
        if getattr(self, "world_size", 1) > 1:
            loss = loss / self.world_size
        return loss
