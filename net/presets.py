from __future__ import annotations


def resolve_hyperparams(
    *,
    preset: str,
    device: str,
    task: str,
    epochs: int | None,
    batch: int | None,
    imgsz: int | None,
    lr: float | None,
) -> dict:
    default_lr = 0.01 if task == "detect" else 0.001
    if preset == "fast":
        chosen = {
            "epochs": 1,
            "batch": 2,
            "imgsz": 128,
            "lr": default_lr if lr is None else float(lr),
        }
    elif preset == "standard":
        batches = {"cuda": 8, "mps": 4, "cpu": 2}
        chosen = {
            "epochs": 5,
            "batch": batches.get(device, 2),
            "imgsz": 320,
            "lr": default_lr if lr is None else float(lr),
        }
    elif preset == "custom":
        chosen = {
            "epochs": 1 if epochs is None else int(epochs),
            "batch": 2 if batch is None else int(batch),
            "imgsz": 128 if imgsz is None else int(imgsz),
            "lr": default_lr if lr is None else float(lr),
        }
    else:
        raise ValueError("preset không hợp lệ")
    if chosen["epochs"] < 1 or chosen["batch"] < 1 or chosen["imgsz"] < 1:
        raise ValueError("epochs, batch và imgsz phải lớn hơn 0")
    if chosen["lr"] <= 0:
        raise ValueError("lr phải lớn hơn 0")
    return chosen
