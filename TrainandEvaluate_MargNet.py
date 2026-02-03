"""
It trains a multi-modal model:
- CNN branch on 5-band images (channels-first): (C=5, H, W)
- MLP branch on 5 numerical magnitudes
- Concatenates both branches and regresses spectroscopic redshift.

Expected HDF5 keys:
- image_key: "image"
- y_key: "specz_redshift"
- numerical keys: e.g. "g_cmodel_mag", "r_cmodel_mag", ...
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple

import h5py
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from DataMakerPlus import HDF5DataGenerator  # PyTorch Dataset version
from photoz_utils import plot_predictions, plot_point_metrics, get_point_metrics
from photoz_utils import plot_metrics_grid_2x2_lsst, photoz_metrics, print_binned_metrics_table

# Configuration 

model_name = "HSC_v6_CNN_delta_v2_galaxiesml_script"

checkpoint_filepath = f"./{model_name}/checkpoints/cp.pt"
checkpoint_dir = os.path.dirname(checkpoint_filepath)
log_dir = os.path.join("./", model_name)

os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

GB_LIMIT = 15  # requested GPU memory cap (best-effort)

image_size = 64
image_size_str = str(image_size)

IMAGE_SHAPE = (5, image_size, image_size)
NUM_DENSE_UNITS = 200
BATCH_SIZE = 512
NUM_EPOCHS = 100
LEARNING_RATE = 1e-4
Z_MAX = 4

hparams: Dict[str, float | int] = {
    "num_dense_units": NUM_DENSE_UNITS,
    "batch_size": BATCH_SIZE,
    "num_epochs": NUM_EPOCHS,
    "learning_rate": LEARNING_RATE,
    "z_max": Z_MAX,
}


TRAIN_PATH = f"/data/HSC/HSC_v6/step2A/{image_size_str}x{image_size_str}/5x{image_size_str}x{image_size_str}_training_with_morphology.hdf5"
VAL_PATH = f"/data/HSC/HSC_v6/step2A/{image_size_str}x{image_size_str}/5x{image_size_str}x{image_size_str}_validation_with_morphology.hdf5"
TEST_PATH = f"/data/HSC/HSC_v6/step2A/{image_size_str}x{image_size_str}/5x{image_size_str}x{image_size_str}_testing_with_morphology.hdf5"

# --- Magnitude keys ---
mag_keys = ["g_cmodel_mag", "i_cmodel_mag", "r_cmodel_mag", "y_cmodel_mag", "z_cmodel_mag"]

# --- file paths ---
hdf5_path_train = "/scratch/srinadb/Foundation/GalaxyML/5x64x64_training_with_morphology.hdf5"
hdf5_path_test  = "/scratch/srinadb/Foundation/GalaxyML/5x64x64_testing_with_morphology.hdf5"
hdf5_path_val   = "/scratch/srinadb/Foundation/GalaxyML/5x64x64_validation_with_morphology.hdf5"

# paths by default
TRAIN_PATH = hdf5_path_train
VAL_PATH   = hdf5_path_val
TEST_PATH  = hdf5_path_test


# Utilities

def try_limit_gpu_memory(gb_limit: int = 15) -> None:
    """
    Best-effort GPU memory limiting in PyTorch.

    PyTorch normally allocates GPU memory dynamically. This function sets a
    per-process memory fraction limit when possible.

    Note: This does NOT guarantee an exact GB cap; it requests a fraction of
    total GPU memory.
    """
    if not torch.cuda.is_available():
        return

    try:
        props = torch.cuda.get_device_properties(0)
        total_bytes = int(props.total_memory)
        requested_bytes = int(gb_limit * (1024**3))
        frac = min(1.0, max(0.0, requested_bytes / float(total_bytes)))
        # Available in most modern PyTorch versions
        torch.cuda.set_per_process_memory_fraction(frac, device=0)
        print(f"[GPU] total={total_bytes/1024**3:.2f} GB | requested cap={gb_limit} GB | fraction={frac:.3f}")
    except Exception as e:
        # If unsupported, silently continue (dynamic allocation)
        print(f"[GPU] Could not set memory fraction cap (continuing without cap): {e}")


def seed_everything(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hsc_loss(pred: torch.Tensor, target: torch.Tensor, gamma: float = 0.15) -> torch.Tensor:
    """
    Matches your train.py Keras backend loss (note: this version does NOT divide by (1+z_spec)).

    Keras version:
        dz = z_photo - z_spec
        L = 1 - 1/(1 + (dz/gamma)^2)
    """
    dz = pred - target
    denom = 1.0 + (dz / gamma).pow(2)
    L = 1.0 - 1.0 / denom
    return L.mean()


@torch.no_grad()
def rmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((pred - target) ** 2))


# Model

class HSCPhotoZModel(nn.Module):
    def __init__(self, image_size: int, num_dense_units: int):
        super().__init__()

        # CNN branch (channels-first)
        self.cnn = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.flatten = nn.Flatten()

        # Infer flattened dim for the fully-connected part (so image_size is configurable)
        with torch.no_grad():
            dummy = torch.zeros(1, 5, image_size, image_size)
            flat_dim = self.flatten(self.cnn(dummy)).shape[1]

        self.cnn_head = nn.Sequential(
            nn.Linear(flat_dim, 512),
            nn.Tanh(),
            nn.Linear(512, 128),
            nn.Tanh(),
            nn.Linear(128, 32),
            nn.Tanh(),
        )

        # Numerical branch (5 -> 200 -> ... -> 200)
        self.mlp = nn.Sequential(
            nn.Linear(5, num_dense_units),
            nn.ReLU(),
            nn.Linear(num_dense_units, num_dense_units),
            nn.ReLU(),
            nn.Linear(num_dense_units, num_dense_units),
            nn.ReLU(),
            nn.Linear(num_dense_units, num_dense_units),
            nn.ReLU(),
            nn.Linear(num_dense_units, num_dense_units),
            nn.ReLU(),
            nn.Linear(num_dense_units, num_dense_units),
            nn.ReLU(),
        )

        # Concat (32 + 200) -> output(1)
        self.out = nn.Linear(32 + num_dense_units, 1)

    def forward(self, x_img: torch.Tensor, x_num: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x_img)
        x = self.flatten(x)
        x = self.cnn_head(x)

        y = self.mlp(x_num)

        z = torch.cat([x, y], dim=1)
        return self.out(z)


# Training / Validation loops

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss_sum = 0.0     # sum of per-sample HSC losses
    total_sse_sum = 0.0      # sum of squared errors
    n_samples = 0

    for (imgs, nums), y in loader:
        imgs = imgs.to(device, non_blocking=True)
        nums = nums.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        pred = model(imgs, nums)

        # Per-sample loss vector (for correct epoch averaging)
        dz = pred - y
        denom = 1.0 + (dz / 0.15).pow(2)
        L = 1.0 - 1.0 / denom  # shape: (batch, 1) or (batch,)
        loss = L.mean()

        loss.backward()
        optimizer.step()

        bs = int(y.shape[0])
        total_loss_sum += float(L.detach().sum().item())
        total_sse_sum += float(((pred.detach() - y) ** 2).sum().item())
        n_samples += bs

    avg_loss = total_loss_sum / max(1, n_samples)
    epoch_rmse = float(np.sqrt(total_sse_sum / max(1, n_samples)))
    return avg_loss, epoch_rmse



@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss_sum = 0.0
    total_sse_sum = 0.0
    n_samples = 0

    for (imgs, nums), y in loader:
        imgs = imgs.to(device, non_blocking=True)
        nums = nums.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        pred = model(imgs, nums)

        dz = pred - y
        denom = 1.0 + (dz / 0.15).pow(2)
        L = 1.0 - 1.0 / denom
        bs = int(y.shape[0])
        total_loss_sum += float(L.sum().item())
        total_sse_sum += float(((pred - y) ** 2).sum().item())
        n_samples += bs

    avg_loss = total_loss_sum / max(1, n_samples)
    epoch_rmse = float(np.sqrt(total_sse_sum / max(1, n_samples)))
    return avg_loss, epoch_rmse



@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    preds = []
    for batch in loader:
        # In "test" mode, dataset returns inputs only.
        if isinstance(batch, (tuple, list)) and len(batch) == 2:
            imgs, nums = batch
        else:
            raise ValueError("Unexpected batch structure for test loader.")

        imgs = imgs.to(device, non_blocking=True)
        nums = nums.to(device, non_blocking=True)
        pred = model(imgs, nums)
        preds.append(pred.detach().cpu().numpy())
    return np.concatenate(preds, axis=0)


def main() -> None:
    seed_everything(42)
    try_limit_gpu_memory(GB_LIMIT)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    # Print dataset size (as in TF script)
    with h5py.File(TRAIN_PATH, "r") as f:
        train_len = len(f["specz_redshift"])
    print(f"[Train set size] {train_len}")

    # Numerical feature keys
    param_names = list(mag_keys)

    gen_args = {
        "image_key": "image",
        "numerical_keys": param_names,
        "y_key": "specz_redshift",
        "scaler": True,          # divides images by 255, same as your TF generator
        "labels_encoding": False,
        "batch_size": hparams["batch_size"],
        "shuffle": False,        # DataLoader controls shuffling; kept to match your args
    }

    train_ds = HDF5DataGenerator(TRAIN_PATH, mode="train", **gen_args)
    val_ds = HDF5DataGenerator(VAL_PATH, mode="train", **gen_args)
    test_ds = HDF5DataGenerator(TEST_PATH, mode="test", **gen_args)

    train_loader = DataLoader(
        train_ds,
        batch_size=hparams["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=True if 4 > 0 else False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=hparams["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=True if 4 > 0 else False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=hparams["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=True if 4 > 0 else False,
    )

    model = HSCPhotoZModel(image_size=image_size, num_dense_units=hparams["num_dense_units"]).to(device)
    optimizer = Adam(model.parameters(), lr=float(hparams["learning_rate"]))

    writer = SummaryWriter(log_dir=log_dir)
    writer.add_text("hparams", str(hparams))

    best_val_loss = float("inf")

    for epoch in range(1, int(hparams["num_epochs"]) + 1):
        train_loss, train_rmse = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_rmse = validate_one_epoch(model, val_loader, device)

        print(
            f"Epoch {epoch:04d}/{hparams['num_epochs']} | "
            f"train_loss={train_loss:.6f} train_rmse={train_rmse:.6f} | "
            f"val_loss={val_loss:.6f} val_rmse={val_rmse:.6f}"
        )

        # TensorBoard scalars
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("rmse/train", train_rmse, epoch)
        writer.add_scalar("rmse/val", val_rmse, epoch)

        # Parameter histograms (similar spirit to histogram_freq=1)
        for name, param in model.named_parameters():
            if param.requires_grad:
                writer.add_histogram(name, param.detach().cpu().numpy(), epoch)

        # Checkpointing (monitor training loss, save best only)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "hparams": hparams,
            }
            torch.save(ckpt, checkpoint_filepath)
            print(f"[Checkpoint] Saved best model @ epoch {epoch} with val_loss={best_val_loss:.6f}")

    # Log hparams summary at end (TensorBoard HPARAMS plugin compatible)
    writer.add_hparams(hparams, {"best_val_loss": best_val_loss})
    writer.close()

    # Optional: load best weights + predict on test

    kpt = torch.load(checkpoint_filepath, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    pred = predict(model, test_loader, device).ravel()
    
    with h5py.File(TEST_PATH, "r") as file:
        y_test = np.asarray(file["specz_redshift"][:])
        oid_test = np.asarray(file["object_id"][:]) if "object_id" in file else None
    
    # ---- Save prediction plot ----
    plot_predictions(pred, y_test)
    metrics_binned = get_point_metrics(pd.Series(pred),pd.Series(y_test), binned=True)

    plot_dir = os.path.join(log_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    plot_path = os.path.join(plot_dir, "pred_vs_true_redshift.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[Saved] Prediction plot -> {plot_path}")
    
    plot_point_metrics(metrics_binned)
    plot_path = os.path.join(plot_dir, "point_metrics_vs_redshift.png")

    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[Saved] Point-metrics plot -> {plot_path}")
    
    # LSST-style evaluation + 2x2 grid plot
    
    # Optional: print global metrics (reference definitions)
    global_met = photoz_metrics(y_test, pred, gamma=0.15)

    print("\n========== Global Test Metrics (LSST reference) ==========")
    print(f"N_gals                 : {global_met['N']}")
    print(f"Outlier frac |Δz|>0.15 : {global_met['outlier_frac']:.4f}")
    print(f"RMS (Δz)               : {global_met['rms']:.6f}")
    print(f"Bias (mean Δz)         : {global_met['bias']:+.3e}")
    print(f"3σ outlier frac        : {global_met['three_sigma_outlier_frac']:.4f}")
    print(f"Loss (γ=0.15)          : {global_met['loss']:.6f}")

    # Create + save the 2x2 LSST grid
    fig, axs, binres = plot_metrics_grid_2x2_lsst(
        zspec=y_test,
        zphoto=pred,
        title="HSC CNN+MLP (Test)",
        save_path=os.path.join(
            plot_dir,
            "TEST_metrics_grid_2x2_LSST_req_z0_2p5.png",
        ),
        zplot_min=0.0,
        zplot_max=2.5,
        n_bins=20,
        min_count=20,
        gamma=0.15,
        show=False,      # IMPORTANT: avoid blocking in scripts
    )

    # Optional: print the binned table (matches your reference output)
    print_binned_metrics_table(binres)
    
    metrics = get_point_metrics(pd.Series(pred), pd.Series(y_test), binned=False)
    print(metrics)


if __name__ == "__main__":
    main()
