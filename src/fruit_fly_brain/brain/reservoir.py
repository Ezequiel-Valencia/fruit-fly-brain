from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_array
from scipy.sparse.linalg import eigs

from fruit_fly_brain.data.banc import BANC_CACHE_PATH, load_neurons, load_signed_edges


@dataclass(frozen=True)
class SensoryPathway:
    """Where a stimulus enters the brain and where its translation is read out.

    ``input_map`` is how features reach the input neurons:
    - ``"typed"``: each feature drives every neuron of a few randomly chosen cell types
      (for ORNs: a few receptor types / glomeruli, like a real odour).
    - ``"random"``: each feature drives a random ``density`` share of the input neurons.
    """
    input_roles: tuple[str, ...]
    readout_roles: tuple[str, ...]
    input_map: str = "typed"
    description: str = ""


# Odours enter at the olfactory receptor neurons, pass ORN -> PN -> KC, and are read out from the
# Kenyon cells. KCs are the mushroom body's high-dimensional odour code; in the real fly, learning
# happens downstream of them (KC -> MBON synapses), which is the role the deep model plays here.
PATHWAYS: dict[str, SensoryPathway] = {
    "smell": SensoryPathway(input_roles=("ORN",), readout_roles=("KC",), input_map="typed",
                            description="Olfactory receptor neurons in, Kenyon cells out"),
}


# https://arxiv.org/html/2412.13212v1
class FlyBrainReservoirHarness:
    """Signed BANC connectome used as a fixed translation function.

    A task's encoded state ``x`` (n_features,) is fed into a sensory pathway's input neurons,
    the network settles, and the activity of the pathway's readout neurons is returned. A
    downstream model is trained on that output; the fly brain itself is never trained.

        h = FlyBrainReservoirHarness()
        h.use_pathway("smell", n_features=26)
        Y = h.output_matrix(X)            # (n_samples, n_KC) -> train a model on Y

    ``shuffle_seed`` builds a control brain with the same neurons, degrees and weights but
    randomised wiring. If a model does as well on the shuffled brain, the fly's wiring is not
    what is helping.
    """

    def __init__(self, cache_dir: str | Path = BANC_CACHE_PATH, min_count: int = 5,
                 spectral_radius: float = 0.9, shuffle_seed: int | None = None):
        self.cache = Path(cache_dir)
        self.min_count = min_count
        self.spectral_radius = spectral_radius # https://pmc.ncbi.nlm.nih.gov/articles/PMC9355935/ https://backoffice.biblio.ugent.be/download/3153844/4134286
        self.shuffle_seed = shuffle_seed
        self.meta = load_neurons()
        self.N = self.meta.height
        self._W: csr_array | None = None
        self.M: csr_array | None = None
        self.pathway: SensoryPathway | None = None
        self.readout: pl.DataFrame | None = None  # metadata of the readout neurons, in output column order
        self.feature_types: dict[int, list[str]] = {}  # typed input map: feature -> cell types it drives

    @property
    def W(self) -> csr_array:
        """Signed (post x pre) weight matrix scaled to ``spectral_radius``. Built lazily."""
        if self._W is None:
            e = load_signed_edges(self.meta, self.min_count, self.cache)
            pre, post = e["pre_i"].to_numpy(), e["post_i"].to_numpy()
            if self.shuffle_seed is not None:
                # Reassign every synapse to a random target. Each neuron keeps its outgoing
                # weights and transmitter sign (out-degree) and its number of inputs (in-degree);
                # only who-connects-to-whom is randomised.
                post = np.random.default_rng(self.shuffle_seed).permutation(post)
            W = csr_array((e["w"].to_numpy(), (post, pre)), shape=(self.N, self.N), dtype=np.float32)
            rho = abs(eigs(W, k=1, which="LM")[0][0])  # get largest eigen value, and normalize W by it
            self._W = (W * np.float32(self.spectral_radius / rho)).tocsr()
        return self._W

    # ------------------------------------------------------------- selection
    def select(self, *predicates: pl.Expr, roles: str | list[str] | None = None,
               **equals) -> pl.DataFrame:
        """Select neurons from the metadata with polars.

        ``h.select(roles="ORN")``
        ``h.select(roles=["PN", "KC"], side="left")``
        ``h.select(pl.col("cell_type").str.starts_with("DA1"), pl.col("z") > 1e5)``

        ``equals`` values may be scalars (==) or lists (is_in).
        """
        exprs = list(predicates)
        if roles is not None:
            exprs.append(pl.col("role").is_in([roles] if isinstance(roles, str) else list(roles)))
        for col, val in equals.items():
            exprs.append(pl.col(col).is_in(val) if isinstance(val, (list, tuple, set))
                         else pl.col(col) == val)
        return self.meta.filter(*exprs) if exprs else self.meta

    @staticmethod
    def indices(selection: pl.DataFrame | np.ndarray) -> np.ndarray:
        """Row indices into W for a selection (DataFrame from ``select`` or index array)."""
        if isinstance(selection, pl.DataFrame):
            return selection["i"].to_numpy()
        return np.asarray(selection)

    # ----------------------------------------------------------------- input
    def use_pathway(self, pathway: str | SensoryPathway, n_features: int, seed: int = 0,
                    types_per_feature: int = 3, density: float = 0.1) -> "FlyBrainReservoirHarness":
        """Choose the sense the task is presented through. Builds the input map onto the
        pathway's input neurons and sets its readout neurons as the default output.

        ``types_per_feature`` applies to ``"typed"`` input maps, ``density`` to ``"random"``."""
        p = PATHWAYS[pathway] if isinstance(pathway, str) else pathway
        inputs = self.select(roles=list(p.input_roles))
        if p.input_map == "typed":
            self.build_typed_input_map(inputs, n_features, types_per_feature, seed=seed)
        elif p.input_map == "random":
            self.build_input_map(inputs, n_features, density, seed)
        else:
            raise ValueError(f"unknown input_map {p.input_map!r}; use 'typed' or 'random'")
        self.pathway = p
        self.readout = self.select(roles=list(p.readout_roles))
        return self

    def build_typed_input_map(self, input_sel: pl.DataFrame, n_features: int,
                              types_per_feature: int = 3, type_col: str = "cell_type",
                              min_type_size: int = 5, seed: int = 0) -> csr_array:
        """Map each feature onto every neuron of ``types_per_feature`` cell types.

        For ORNs a cell type is one receptor type, and all ORNs of a type feed the same
        glomerulus, so a feature behaves like an odour that activates a few glomeruli.
        Types are drawn at random per feature (different features may share a type, as real
        odours do). Types with fewer than ``min_type_size`` neurons are skipped as too weak.
        The chosen types are stored in ``self.feature_types`` (feature index -> type names).
        Stored as ``self.M``."""
        groups = (input_sel.group_by(type_col).agg(pl.col("i"))
                  .filter(pl.col("i").list.len() >= min_type_size)
                  .sort(type_col))
        names, members = groups[type_col].to_list(), groups["i"].to_list()
        if types_per_feature > len(names):
            raise ValueError(f"only {len(names)} {type_col} groups available, "
                             f"asked for {types_per_feature} per feature")
        rng = np.random.default_rng(seed)
        rows, cols = [], []
        self.feature_types = {}
        for f in range(n_features):
            chosen = rng.choice(len(names), size=types_per_feature, replace=False)
            self.feature_types[f] = [names[g] for g in chosen]
            for g in chosen:
                rows.extend(members[g])
                cols.extend([f] * len(members[g]))
        self.M = csr_array((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                           shape=(self.N, n_features))
        return self.M

    def build_input_map(self, input_sel: pl.DataFrame | np.ndarray, n_features: int,
                        density: float = 0.1, seed: int = 0) -> csr_array:
        """Random sparse non-negative map (N x n_features) from encoded features onto the
        selected input neurons only. Stored as ``self.M``.

        This stands in for receptor tuning: each feature excites a random ~``density`` share of
        the input neurons. It is fixed by ``seed`` so the same feature always smells the same."""
        idx = self.indices(input_sel)
        rng = np.random.default_rng(seed)
        block = rng.random((len(idx), n_features)) * (rng.random((len(idx), n_features)) < density)
        rows, cols = np.nonzero(block)
        self.M = csr_array((block[rows, cols].astype(np.float32), (idx[rows], cols)),
                           shape=(self.N, n_features))
        self.feature_types = {}
        return self.M

    def _drive(self, X: np.ndarray, gain: float) -> np.ndarray:
        """External input current for a batch: (n_samples, n_features) -> (N, n_samples)."""
        if self.M is None:
            raise RuntimeError("call use_pathway() or build_input_map() first")
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))
        if X.shape[1] != self.M.shape[1]:
            raise ValueError(f"expected {self.M.shape[1]} features, got {X.shape[1]}")
        return gain * (self.M @ X.T)

    # -------------------------------------------------------------- dynamics
    def simulate(self, x: np.ndarray, T: int = 30, gain: float = 2.0) -> np.ndarray:
        """Full activity history for one encoded state: (T, N). Useful for inspecting how the
        signal spreads; use ``output_matrix`` for datasets."""
        W, u = self.W, self._drive(x, gain)[:, 0]
        r = np.zeros(self.N, dtype=np.float32)
        hist = np.empty((T, self.N), dtype=np.float32)
        for t in range(T):
            r = np.maximum(0, np.tanh(W @ r + u))
            hist[t] = r
        return hist

    def activity(self, hist: np.ndarray, t: int = -1) -> pl.DataFrame:
        """Metadata joined with the activity at step ``t`` (column ``act``)."""
        return self.meta.with_columns(act=pl.Series(hist[t]))

    # ---------------------------------------------------------------- output
    def output_matrix(self, X: np.ndarray, readout_sel: pl.DataFrame | np.ndarray | None = None,
                      T: int = 30, gain: float = 2.0, window: int = 1,
                      batch_size: int = 256) -> np.ndarray:
        """Translate a batch of encoded states.

        X: (n_samples, n_features) -> (n_samples, n_readout), each row the activity of the
        readout neurons averaged over the last ``window`` steps. ``readout_sel`` defaults to the
        pathway's readout; columns follow its row order (``self.readout`` for the default).
        Samples are independent and simulated ``batch_size`` at a time.
        """
        if readout_sel is None:
            if self.readout is None:
                raise RuntimeError("pass readout_sel or call use_pathway() first")
            readout_sel = self.readout
        idx = self.indices(readout_sel)
        X = np.atleast_2d(X)
        W = self.W
        out = np.empty((X.shape[0], len(idx)), dtype=np.float32)
        for start in range(0, X.shape[0], batch_size):
            U = self._drive(X[start:start + batch_size], gain)           # (N, B)
            R = np.zeros_like(U)
            acc = np.zeros((len(idx), U.shape[1]), dtype=np.float32)
            for t in range(T):
                R = np.maximum(0, np.tanh(W @ R + U))
                if t >= T - window:
                    acc += R[idx]
            out[start:start + U.shape[1]] = (acc / window).T
        return out

    def translation_report(self, X: np.ndarray, threshold: float = 1e-3, **output_kw) -> dict:
        """Quick health check of the translation on a sample of inputs.

        - ``coding_level``: average share of readout neurons active per input.
        - ``silent_fraction``: readout neurons that never respond to any input.
        - ``input_rank`` / ``output_rank``: how many independent directions the inputs and
          outputs span. An output rank below the input rank means the brain merges inputs that
          were distinct, and no downstream model can separate them again.
        """
        X = np.atleast_2d(X)
        Y = self.output_matrix(X, **output_kw)
        active = Y > threshold

        def rank(A: np.ndarray) -> int:
            s = np.linalg.svd(A - A.mean(0), compute_uv=False)
            return int((s > 1e-3 * s[0]).sum()) if s.size and s[0] > 0 else 0

        return {"coding_level": float(active.mean()),
                "silent_fraction": float((~active.any(0)).mean()),
                "input_rank": rank(X.astype(np.float64)),
                "output_rank": rank(Y.astype(np.float64)),
                "max_activity": float(Y.max())}

    def response_summary(self, hist: np.ndarray, t: int = -1, threshold: float = 1e-3,
                         by: tuple[str, ...] = ("role", "super_class", "cell_type")) -> pl.DataFrame:
        """Responding cell groups ranked by mean activity."""
        return (self.activity(hist, t).filter(pl.col("act") > threshold)
                .group_by(*by)
                .agg(n=pl.len(), mean_act=pl.col("act").mean())
                .sort("mean_act", descending=True))
