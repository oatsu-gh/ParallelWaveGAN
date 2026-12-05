import pickle
from functools import partial
from pathlib import Path

import numpy as np

from parallel_wavegan.datasets import AudioMelDataset
from parallel_wavegan.utils import read_hdf5, write_hdf5


def test_cached_dataset_is_picklable(tmp_path: Path) -> None:
    # forkserver (Python 3.14+ on Linux) / spawn (Windows) pickle the dataset
    write_hdf5(tmp_path / "a.h5", "wave", np.ones(240, dtype=np.float32))
    write_hdf5(tmp_path / "a.h5", "feats", np.ones((1, 2), dtype=np.float32))
    dataset = AudioMelDataset(
        str(tmp_path),
        audio_load_fn=partial(read_hdf5, hdf5_path="wave"),
        mel_load_fn=partial(read_hdf5, hdf5_path="feats"),
        allow_cache=True,
    )
    dataset[0]
    audio, mel = pickle.loads(pickle.dumps(dataset))[0]
    assert audio.shape == (240,) and mel.shape == (1, 2)
