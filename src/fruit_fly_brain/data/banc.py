from polars import LazyFrame, DataFrame
from logging import Logger
import os
import gcsfs
import pandas as pd
from pathlib import Path
import logging
from fruit_fly_brain.utils.gen import get_project_root
import polars as pl

logger: Logger = logging.getLogger(__name__)

_brain_cache_path: Path = os.path.join(get_project_root(), ".fly_brain_cache")
_edgelist_name = "banc_888_edgelist_simple_v3.feather"
_metadata_name = "banc_888_meta.feather"

BANC_CACHE_PATH: Path = os.path.join(_brain_cache_path, 'BANC')


# There are different versions of the sliced fly brain available, we will be using the female brain from the BANC dataset
# https://github.com/htem/BANC-project
def download_brain_dataset() -> Path:

    # 1. Connect anonymously to the public bucket
    fs = gcsfs.GCSFileSystem(token='anon')
    gcs_dir = 'lee-lab_brain-and-nerve-cord-fly-connectome/compiled_data/banc_888/'
    os.makedirs(BANC_CACHE_PATH, exist_ok=True)

    # Files that are needed for this project, all of the files together are huge so keeping it small is best
    files_desired = (_metadata_name, _edgelist_name)

    # 2. List and download all files in the directory
    remote_files = fs.ls(gcs_dir)
    for remote_path in remote_files:
        filename = os.path.basename(remote_path)
        if filename:  # Skip the directory entry itself
            local_path = os.path.join(BANC_CACHE_PATH, filename)
            if os.path.exists(local_path) or filename not in files_desired:
                logger.info(f"Fly brain file {filename} skipping download.")
            else:
                logger.info(f"Downloading {filename}...")
                fs.get(remote_path, local_path)

    logger.info("Download complete!")
    return os.path.join


def get_brain_edgelist(inMemory: bool = True) -> LazyFrame | DataFrame:
    edge_list_path = os.path.join(BANC_CACHE_PATH, _edgelist_name)
    if not os.path.exists(edge_list_path):
        download_brain_dataset()
    if inMemory:
        return pl.read_ipc(edge_list_path)
    return pl.scan_ipc(edge_list_path)


def get_meta_data(inMemory: bool = True) -> LazyFrame | DataFrame:
    meta_data_path  = os.path.join(BANC_CACHE_PATH, _metadata_name)
    if not os.path.exists(meta_data_path):
        download_brain_dataset()
    if inMemory:
        return pl.read_ipc(meta_data_path)
    return pl.scan_ipc(meta_data_path)


# ------------------------------------------------------------------ pre-processing
SIGNED_EDGES_FILE = "full_edges_signed_min{min_count}.feather"
LABEL_COLS = ("super_class", "cell_class", "cell_sub_class", "cell_type")
NT_SIGN = {"acetylcholine": 1.0, "gaba": -1.0, "glutamate": -1.0}  # 1 = excitatory, -1 = inhibitory, unknown transmitters = 0
ROLE_DESCRIPTIONS = {
    "ORN": "Olfactory receptor neuron: sensory input, detects odours in the antenna",
    "PN": "Projection neuron: relays odour signals from the antennal lobe to the mushroom body",
    "AL": "Antennal lobe local neuron: shapes odour signals within the antennal lobe",
    "KC": "Kenyon cell: mushroom body neuron forming a sparse odour code",
    "APL": "Anterior paired lateral neuron: single inhibitory neuron that keeps KC activity sparse",
    "other": "Not part of the modelled olfactory circuit",
}


def load_neurons() -> DataFrame:
    """Neuron table: one row per neuron with row index ``i`` (its position in the weight
    matrix), soma position ``x, y, z``, and an olfactory-circuit ``role``."""
    # Lowercased "super_class cell_class cell_sub_class cell_type" string used to classify roles.
    labels: pl.Expr = pl.concat_str(*LABEL_COLS, separator=" ", ignore_nulls=True).str.to_lowercase()
    # Soma position "x, y, z" string -> [x, y, z] floats.
    pos: pl.Expr = pl.col("root_position_nm").str.split(", ").cast(pl.List(pl.Float64))

    role: pl.Expr = (pl.when(pl.col("cell_type") == "APL").then(pl.lit("APL"))
            .when(labels.str.contains("kenyon")).then(pl.lit("KC"))
            .when(labels.str.contains("olfactory_receptor")).then(pl.lit("ORN"))
            .when(labels.str.contains("antennal_lobe.*projection")).then(pl.lit("PN"))
            .when(labels.str.contains("antennal_lobe")).then(pl.lit("AL"))
            .otherwise(pl.lit("other")))

    return (get_meta_data(inMemory=False)
            .select("banc_888_id", "region", "side", "root_position_nm", "neurotransmitter_predicted",
                    *LABEL_COLS,
                    x=pos.list.get(0), y=pos.list.get(1), z=pos.list.get(2),
                    role=role, id=pl.col("banc_888_id"))
            .with_columns(role_description=pl.col("role").replace_strict(ROLE_DESCRIPTIONS))
            .with_row_index("i")
            .collect())


def load_signed_edges(neurons: DataFrame, min_count: int = 5,
                      cache_dir: str | Path = BANC_CACHE_PATH) -> DataFrame:
    """Edges with at least ``min_count`` synapses as ``pre_i, post_i, w``, where the indices are
    rows of ``neurons`` (from ``load_neurons``) and ``w`` is the synapse count signed by the
    presynaptic neuron's predicted transmitter. Cached per ``min_count``."""
    cache_dir = Path(cache_dir)
    # The threshold is part of the file name so changing min_count never reuses a stale cache.
    signed = cache_dir / SIGNED_EDGES_FILE.format(min_count=min_count)
    if signed.exists():
        return pl.read_ipc(signed)

    lazy_neurons: pl.LazyFrame = neurons.lazy()
    pre: pl.LazyFrame = lazy_neurons.select(pre="id", pre_i="i", nt="neurotransmitter_predicted")
    post: pl.LazyFrame = lazy_neurons.select(post="id", post_i="i")
    sign: pl.Expr = pl.col("nt").replace_strict(NT_SIGN, default=0.0, return_dtype=pl.Float32)

    e = (get_brain_edgelist(inMemory=False)
         .filter(pl.col("count") >= min_count)
         .join(pre, on="pre")
         .join(post, on="post")
         .select("pre_i", "post_i", w=(pl.col("count") * sign.fill_null(0.0)).cast(pl.Float32))
         .collect())
    os.makedirs(cache_dir, exist_ok=True)
    e.write_ipc(signed)
    return e
