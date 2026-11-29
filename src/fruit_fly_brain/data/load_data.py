from polars import LazyFrame
from logging import Logger
import os
import gcsfs
import pandas as pd
from pathlib import Path
import logging
from fruit_fly_brain.utils.gen import get_project_root
import polars as pl

logger: Logger = logging.getLogger(__name__)

_brain_cache_path: Path = os.path.join(get_project_root(), "fly_brain_cache")
BANC_CACHE_PATH: Path = os.path.join(_brain_cache_path, 'BANC')

# There are different versions of the sliced fly brain available, we will be using the female brain from the BANC dataset
# https://github.com/htem/BANC-project
def download_brain_dataset() -> Path:

    # 1. Connect anonymously to the public bucket
    fs = gcsfs.GCSFileSystem(token='anon')
    gcs_dir = 'lee-lab_brain-and-nerve-cord-fly-connectome/compiled_data/banc_888/'
    os.makedirs(BANC_CACHE_PATH, exist_ok=True)

    # Files that are needed for this project, all of the files together are huge so keeping it small is best
    files_desired = ("banc_888_meta.feather", "banc_888_edgelist_simple_v3.feather")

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


def get_brain_edgelist() -> LazyFrame:
    edge_list_path = os.path.join(BANC_CACHE_PATH, 'banc_888_edgelist_simple_v3.feather')
    if not os.path.exists(edge_list_path):
        download_brain_dataset()
    return pl.scan_ipc(edge_list_path)

