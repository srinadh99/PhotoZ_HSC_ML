"""
DataMakerPlus.py

It is designed to be a drop-in replacement at the import level:
    from DataMakerPlus import HDF5DataGenerator

Your training script should then wrap it with a DataLoader:
    train_loader = DataLoader(HDF5DataGenerator(...), batch_size=..., shuffle=True)

Expected HDF5 layout:
- image dataset under `image_key` (use: "image")
  shape: (N, C, H, W) where C=5 (channels-first)
- label dataset under `y_key` (use: "specz_redshift")
  shape: (N,) or (N,1)
- optional numerical datasets under each key in `numerical_keys`
  each shape: (N,)
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple, Union

import h5py as h5
import numpy as np
import torch
from torch.utils.data import Dataset

available_modes = {"train", "test"}
available_labels_encoding = {"hot", "smooth", False}


def _to_categorical(y: np.ndarray, num_classes: int) -> np.ndarray:
    """Simple numpy one-hot encoding replacement for keras.utils.to_categorical."""
    y_int = y.astype(np.int64).ravel()
    out = np.zeros((y_int.shape[0], num_classes), dtype=np.float32)
    out[np.arange(y_int.shape[0]), y_int] = 1.0
    return out


class HDF5DataGenerator(Dataset):
    """
    PyTorch Dataset reading samples from an HDF5 file.

    Parameters mirror your original implementation for familiarity, but note:
    - `batch_size` and `shuffle` are handled by the DataLoader in PyTorch.
    - `mode="test"` returns inputs only (to mimic your original predict generator).
    """

    def __init__(
        self,
        src: str,
        image_key: str = "images",
        y_key: str = "labels",
        numerical_keys: Optional[List[str]] = None,
        classes_key: Optional[str] = None,
        batch_size: int = 32,   # kept for API compatibility; DataLoader controls batching
        shuffle: bool = True,   # kept for API compatibility; DataLoader controls shuffling
        scaler: Union[bool, str] = True,
        num_classes: Optional[int] = None,
        labels_encoding: Union[str, bool] = "hot",
        smooth_factor: float = 0.1,
        augmenter: Any = False,
        mode: str = "train",
    ) -> None:
        if mode not in available_modes:
            raise ValueError(
                "`mode` should be 'train' (fit/eval) or 'test' (predict). "
                f"Received: {mode}"
            )
        self.mode = mode

        if labels_encoding not in available_labels_encoding:
            raise ValueError(
                "`labels_encoding` should be 'hot', 'smooth', or False. "
                f"Received: {labels_encoding}"
            )
        self.labels_encoding = labels_encoding

        if (self.labels_encoding == "smooth") and not (0 < smooth_factor <= 1):
            raise ValueError("`smooth_factor` must satisfy 0 < smooth_factor <= 1")

        # Albumentations Compose is optional; we accept any callable augmenter(image=...) -> dict(image=...)
        self.augmenter = augmenter

        self.src = src
        self.image_key = image_key
        self.y_key = y_key
        self.numerical_keys = numerical_keys
        self.classes_key = classes_key

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.scaler = scaler

        self.num_classes = num_classes
        self.smooth_factor = smooth_factor

        # Cache dataset length
        with h5.File(self.src, "r") as f:
            self._length = int(f[self.image_key].shape[0])

        # File handle is opened lazily (important for multi-worker DataLoader)
        self._file: Optional[h5.File] = None

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(src={self.src!r}, mode={self.mode!r}, image_key={self.image_key!r}, y_key={self.y_key!r})"

    def __getstate__(self):
        """
        Ensure the HDF5 file handle is not pickled into worker processes.
        Each worker will open its own handle on first access.
        """
        state = self.__dict__.copy()
        state["_file"] = None
        return state

    def _ensure_open(self) -> h5.File:
        if self._file is None:
            self._file = h5.File(self.src, "r")
        return self._file

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            finally:
                self._file = None

    @property
    def num_items(self) -> int:
        return self._length

    @property
    def classes(self) -> np.ndarray:
        if self.classes_key is None:
            raise ValueError("Canceled. parameter `classes_key` is set to None.")
        f = self._ensure_open()
        return f[self.classes_key][:]

    def __len__(self) -> int:
        return self._length

    @staticmethod
    def apply_labels_smoothing(batch_y: np.ndarray, factor: float) -> np.ndarray:
        batch_y = batch_y.astype(np.float32, copy=False)
        batch_y *= 1.0 - factor
        batch_y += factor / batch_y.shape[1]
        return batch_y

    def apply_labels_encoding(self, y: np.ndarray) -> np.ndarray:
        if self.num_classes is None:
            raise ValueError("`num_classes` must be provided when labels_encoding is enabled.")
        y_cat = _to_categorical(y, num_classes=self.num_classes)
        if self.labels_encoding == "smooth":
            y_cat = self.apply_labels_smoothing(y_cat, factor=float(self.smooth_factor))
        return y_cat

    @staticmethod
    def apply_normalization(img: np.ndarray) -> np.ndarray:
        return img.astype(np.float32) / 255.0

    def _read_image(self, idx: int) -> np.ndarray:
        f = self._ensure_open()
        img = f[self.image_key][idx]

        # Optional augmentation (albumentations usually expects HxWxC)
        if self.augmenter:
            # Convert to HWC if needed
            if img.ndim == 3 and img.shape[0] in (1, 3, 4, 5):  # likely CHW
                img_hwc = np.moveaxis(img, 0, -1)
                augmented = self.augmenter(image=img_hwc)
                img_hwc = augmented["image"]
                img = np.moveaxis(img_hwc, -1, 0)
            else:
                augmented = self.augmenter(image=img)
                img = augmented["image"]

        # Scaling 
        if self.scaler:
            img = self.apply_normalization(img)

        return img

    def _read_numerical(self, idx: int) -> Optional[np.ndarray]:
        if self.numerical_keys is None:
            return None
        f = self._ensure_open()
        vals = []
        for key in self.numerical_keys:
            v = f[key][idx]
            vals.append(v)
        num = np.asarray(vals, dtype=np.float32)
        return num

    def _read_label(self, idx: int) -> np.ndarray:
        f = self._ensure_open()
        y = f[self.y_key][idx]
        y = np.asarray(y, dtype=np.float32)
        return y

    def __getitem__(self, idx: int):
        img = self._read_image(idx)
        num = self._read_numerical(idx)

        img_t = torch.from_numpy(img).to(torch.float32)
        if num is not None:
            num_t = torch.from_numpy(num).to(torch.float32)

        if self.mode == "test":
            if num is not None:
                return img_t, num_t
            return img_t

        # mode == "train": return inputs and labels
        y = self._read_label(idx)

        # Optional label encoding (mostly for classification; not used for regression use-case)
        if self.labels_encoding:
            y = self.apply_labels_encoding(np.asarray([y]))
            y_t = torch.from_numpy(y).to(torch.float32)
        else:
            y_t = torch.from_numpy(y).to(torch.float32)
            # Ensure shape (1,) for scalar regression targets
            if y_t.ndim == 0:
                y_t = y_t.unsqueeze(0)

        if num is not None:
            return (img_t, num_t), y_t
        return img_t, y_t
