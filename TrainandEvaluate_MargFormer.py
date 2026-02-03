"""
ViT + LinformerCA (pf + img)

- Uses HDF5DataGenerator (PyTorch Dataset) for (image, mags/pf) and y
- Model forward expects: model(pf, img)
- training/validation loop, TensorBoard, checkpoints
- Saves:
    - pred_vs_true_redshift.png
    - point_metrics_vs_redshift.png
    - TEST_metrics_grid_2x2_LSST_req_z0_2p5.png
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

import h5py
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from DataMakerPlus import HDF5DataGenerator  # PyTorch Dataset version
from photoz_utils import (
    plot_predictions,
    plot_point_metrics,
    get_point_metrics,
    plot_metrics_grid_2x2_lsst,
    photoz_metrics,
    print_binned_metrics_table,
)

# model imports
from linformer import LinformerCA
from vit_pytorch.efficient_new import ViT


# Configuration
model_name = "HSC_v6_ViT_LinformerCA_script"

checkpoint_filepath = f"./{model_name}/checkpoints/cp.pt"
checkpoint_dir = os.path.dirname(checkpoint_filepath)
log_dir = os.path.join("./", model_name)

os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

GB_LIMIT = 15  # requested GPU memory cap (best-effort)

image_size = 64
image_size_str = str(image_size)

IMAGE_SHAPE = (5, image_size, image_size)  # (C,H,W)
BATCH_SIZE = 512
NUM_EPOCHS = 100
LEARNING_RATE = 1e-4
Z_MAX = 4

hparams: Dict[str, float | int] = {
    "batch_size": BATCH_SIZE,
    "num_epochs": NUM_EPOCHS,
    "learning_rate": LEARNING_RATE,
    "z_max": Z_MAX,
}

TRAIN_PATH = f"/data/HSC/HSC_v6/step2A/{image_size_str}x{image_size_str}/5x{image_size_str}x{image_size_str}_training_with_morphology.hdf5"
VAL_PATH   = f"/data/HSC/HSC_v6/step2A/{image_size_str}x{image_size_str}/5x{image_size_str}x{image_size_str}_validation_with_morphology.hdf5"
TEST_PATH  = f"/data/HSC/HSC_v6/step2A/{image_size_str}x{image_size_str}/5x{image_size_str}x{image_size_str}_testing_with_morphology.hdf5"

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
    if not torch.cuda.is_available():
        return
    try:
        props = torch.cuda.get_device_properties(0)
        total_bytes = int(props.total_memory)
        requested_bytes = int(gb_limit * (1024**3))
        frac = min(1.0, max(0.0, requested_bytes / float(total_bytes)))
        torch.cuda.set_per_process_memory_fraction(frac, device=0)
        print(f"[GPU] total={total_bytes/1024**3:.2f} GB | requested cap={gb_limit} GB | fraction={frac:.3f}")
    except Exception as e:
        print(f"[GPU] Could not set memory fraction cap (continuing without cap): {e}")


def seed_everything(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Training / Validation loops
# IMPORTANT: model expects model(pf, img)
# IMPORTANT: y must be (B,1) to avoid broadcasting bugs

def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss_sum = 0.0
    total_sse_sum = 0.0
    n_samples = 0

    for (imgs, pfs), y in loader:
        imgs = imgs.to(device, non_blocking=True)
        pfs  = pfs.to(device, non_blocking=True)
        y    = y.to(device, non_blocking=True).view(-1, 1)

        optimizer.zero_grad(set_to_none=True)

        pred = model(pfs, imgs).view(-1, 1)

        # HSC loss used in your TF train.py (no / (1+z) here)
        loss_vec = 1.0 - 1.0 / (1.0 + ((pred - y) / 0.15).pow(2))
        loss = loss_vec.mean()

        loss.backward()
        optimizer.step()

        bs = int(y.shape[0])
        total_loss_sum += float(loss_vec.detach().sum().item())
        total_sse_sum  += float(((pred.detach() - y) ** 2).sum().item())
        n_samples += bs

    avg_loss = total_loss_sum / max(1, n_samples)
    epoch_rmse = float(np.sqrt(total_sse_sum / max(1, n_samples)))
    return avg_loss, epoch_rmse


@torch.no_grad()
def validate_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss_sum = 0.0
    total_sse_sum = 0.0
    n_samples = 0

    for (imgs, pfs), y in loader:
        imgs = imgs.to(device, non_blocking=True)
        pfs  = pfs.to(device, non_blocking=True)
        y    = y.to(device, non_blocking=True).view(-1, 1)

        pred = model(pfs, imgs).view(-1, 1)

        loss_vec = 1.0 - 1.0 / (1.0 + ((pred - y) / 0.15).pow(2))

        bs = int(y.shape[0])
        total_loss_sum += float(loss_vec.sum().item())
        total_sse_sum  += float(((pred - y) ** 2).sum().item())
        n_samples += bs

    avg_loss = total_loss_sum / max(1, n_samples)
    epoch_rmse = float(np.sqrt(total_sse_sum / max(1, n_samples)))
    return avg_loss, epoch_rmse


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    preds = []

    for batch in loader:
        # robust to either (imgs, pfs) OR ((imgs, pfs),)
        if isinstance(batch, (tuple, list)) and len(batch) == 2:
            imgs, pfs = batch
        elif (
            isinstance(batch, (tuple, list)) and len(batch) == 1
            and isinstance(batch[0], (tuple, list)) and len(batch[0]) == 2
        ):
            imgs, pfs = batch[0]
        else:
            raise ValueError(f"Unexpected batch structure for test loader: type={type(batch)}")

        imgs = imgs.to(device, non_blocking=True)
        pfs  = pfs.to(device, non_blocking=True)

        pred = model(pfs, imgs).view(-1, 1)
        preds.append(pred.detach().cpu().numpy())

    return np.concatenate(preds, axis=0)


# Main

def main() -> None:
    seed_everything(42)
    try_limit_gpu_memory(GB_LIMIT)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    with h5py.File(TRAIN_PATH, "r") as f:
        train_len = len(f["specz_redshift"])
    print(f"[Train set size] {train_len}")

    param_names = list(mag_keys)

    gen_args = {
        "image_key": "image",
        "numerical_keys": param_names,   # pf/mags
        "y_key": "specz_redshift",
        "scaler": True,                  # divides images by 255
        "labels_encoding": False,
        "batch_size": hparams["batch_size"],
        "shuffle": False,
    }

    train_ds = HDF5DataGenerator(TRAIN_PATH, mode="train", **gen_args)
    val_ds   = HDF5DataGenerator(VAL_PATH, mode="train", **gen_args)
    test_ds  = HDF5DataGenerator(TEST_PATH, mode="test", **gen_args)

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

    # MODEL: ViT + LinformerCA  (pf + img)

    PATCH_SIZE = 8
    DEPTH = 6
    HIDDEN_DIM = 128
    K_DIM = 64
    NUM_HEADS = 8
    LIN_DROPOUT = 0.1

    num_patches = (image_size // PATCH_SIZE) ** 2
    seq_len = num_patches + 1

    lin = LinformerCA(
        dim=HIDDEN_DIM,
        seq_len=seq_len,
        depth=DEPTH,
        k=K_DIM,
        heads=NUM_HEADS,
        dropout=LIN_DROPOUT,
    )

    model = ViT(
        image_size=image_size,
        patch_size=PATCH_SIZE,
        num_classes=1,          # regression output
        dim=HIDDEN_DIM,
        transformer=lin,
        pool="cls",
        channels=IMAGE_SHAPE[0] # 5
    ).to(device)

    # quick forward signature sanity print (optional)
    # import inspect
    # print("[Model forward signature]", inspect.signature(model.forward))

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

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("rmse/train", train_rmse, epoch)
        writer.add_scalar("rmse/val", val_rmse, epoch)

        for name, param in model.named_parameters():
            if param.requires_grad:
                writer.add_histogram(name, param.detach().cpu().numpy(), epoch)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_obj = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "hparams": hparams,
            }
            torch.save(save_obj, checkpoint_filepath)
            print(f"[Checkpoint] Saved best model @ epoch {epoch} with val_loss={best_val_loss:.6f}")

    writer.add_hparams(hparams, {"best_val_loss": best_val_loss})
    writer.close()

    # Load best + evaluate
    
    best_ckpt = torch.load(checkpoint_filepath, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])

    pred = predict(model, test_loader, device).ravel()

    with h5py.File(TEST_PATH, "r") as file:
        y_test = np.asarray(file["specz_redshift"][:])

    plot_dir = os.path.join(log_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    # ---- Save prediction plot ----
    plot_predictions(pred, y_test)
    plt.savefig(os.path.join(plot_dir, "pred_vs_true_redshift.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Saved] Prediction plot -> {os.path.join(plot_dir, 'pred_vs_true_redshift.png')}")

    # ---- HSC-style point metrics plot ----
    metrics_binned = get_point_metrics(pd.Series(pred), pd.Series(y_test), binned=True)
    plot_point_metrics(metrics_binned)
    plt.savefig(os.path.join(plot_dir, "point_metrics_vs_redshift.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Saved] Point-metrics plot -> {os.path.join(plot_dir, 'point_metrics_vs_redshift.png')}")

    # ---- LSST-style 2x2 grid ----
    global_met = photoz_metrics(y_test, pred, gamma=0.15)
    print("\n========== Global Test Metrics (LSST reference) ==========")
    print(f"N_gals                 : {global_met['N']}")
    print(f"Outlier frac |Δz|>0.15 : {global_met['outlier_frac']:.4f}")
    print(f"RMS (Δz)               : {global_met['rms']:.6f}")
    print(f"Bias (mean Δz)         : {global_met['bias']:+.3e}")
    print(f"3σ outlier frac        : {global_met['three_sigma_outlier_frac']:.4f}")
    print(f"Loss (γ=0.15)          : {global_met['loss']:.6f}")

    fig, axs, binres = plot_metrics_grid_2x2_lsst(
        zspec=y_test,
        zphoto=pred,
        title="ViT + LinformerCA (Test)",
        save_path=os.path.join(plot_dir, "TEST_metrics_grid_2x2_LSST_req_z0_2p5.png"),
        zplot_min=0.0,
        zplot_max=2.5,
        n_bins=20,
        min_count=20,
        gamma=0.15,
        show=False,
    )
    plt.close(fig)
    print(f"[Saved] LSST 2x2 grid -> {os.path.join(plot_dir, 'TEST_metrics_grid_2x2_LSST_req_z0_2p5.png')}")

    print_binned_metrics_table(binres)

    # unbinned metrics table (existing helper)
    metrics = get_point_metrics(pd.Series(pred), pd.Series(y_test), binned=False)
    print(metrics)


if __name__ == "__main__":
    main()
