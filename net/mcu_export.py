"""Generate a self-contained C99/C++ header for the fixed Nét MCU backbones."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import torch
from torch import nn

from net.mcu import describe, load_mcu


def _quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    channels = weight.detach().flatten(1)
    scale = channels.abs().amax(dim=1) / 127
    scale[scale == 0] = 1
    values = (channels / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return values, scale


def _array(name: str, tensor: torch.Tensor) -> str:
    values = tensor.detach().flatten().tolist()
    if tensor.dtype == torch.int8:
        kind = "int8_t"
        literals = list(map(str, values))
    else:
        kind = "float"
        literals = [f"{v:.8e}f" for v in values]
    lines = [", ".join(literals[i : i + 16]) for i in range(0, len(literals), 16)]
    return f"static const {kind} {name}[] = {{\n    " + ",\n    ".join(lines) + "\n};"


def _backbone(model: nn.Module):
    stem, *blocks = model.backbone
    yield stem.conv, stem.norm
    for block in blocks:
        yield block.dw, block.dw_norm
        yield block.pw, block.pw_norm


def _generate(model: nn.Module, spec: dict, classes: list[str], labels: bool) -> tuple[str, dict]:
    size = spec["imgsz"]
    classify = spec["task"] == "classify"
    grid = 1 if classify else spec["grid"]
    arrays = []
    calls = []
    flash = 0

    def emit(name: str, value: torch.Tensor) -> None:
        nonlocal flash
        arrays.append(_array(name, value))
        flash += value.numel() * value.element_size()

    if labels:
        # Fixed-width octal escapes keep arbitrary UTF-8 out of C source syntax.
        names = [label.encode("utf-8") for label in classes]
        strings = ['"' + "".join(f"\\{b:03o}" for b in name) + '"' for name in names]
        arrays.append("static const char *const net_labels[] = {\n    " + ",\n    ".join(strings) + "\n};")
        flash += sum(len(name) + 1 + 4 for name in names)  # 32-bit pointers

    # Two alternating CHW buffers, each sized to its largest live tensor.
    capacity = {"a": 3 * size * size, "b": 0}
    src, dst = "a", "b"
    side = size
    for i, (conv, norm) in enumerate(_backbone(model)):
        prefix = f"net_l{i}"
        values, scale = _quantize(conv.weight)
        emit(prefix + "_q", values)
        emit(prefix + "_s", scale)
        emit(prefix + "_g", norm.weight)
        emit(prefix + "_b", norm.bias)
        width = side // conv.stride[0]
        cin, cout = conv.in_channels, conv.out_channels
        calls.extend([
            f"net_conv({src}, {dst}, {side}, {cin}, {cout}, {conv.kernel_size[0]}, "
            f"{conv.stride[0]}, {conv.groups}, {prefix}_q, {prefix}_s);",
            f"net_norm_relu({dst}, {cout}, {width * width}, {norm.num_groups}, "
            f"{norm.eps:.8e}f, {prefix}_g, {prefix}_b);",
        ])
        capacity[dst] = max(capacity[dst], cout * width * width)
        side = width
        src, dst = dst, src

    head = model.fc if classify else model.head
    values, scale = _quantize(head.weight)
    emit("net_head_q", values)
    emit("net_head_s", scale)
    emit("net_head_b", head.bias)
    if classify:
        calls.append(
            f"for (int c = 0; c < {head.in_features}; ++c)\n"
            f"        {src}[c] = net_mean({src} + c * {side * side}, {side * side});"
        )
    calls.append(
        f"net_conv({src}, logits, NET_GRID, {values.shape[1]}, NET_CLASSES, 1, 1, 1, net_head_q, net_head_s);"
    )
    calls.append("for (int i = 0; i < NET_OUTPUT_FLOATS; ++i) logits[i] += net_head_b[i / (NET_GRID * NET_GRID)];")
    workspace = sum(capacity.values())
    outputs = len(classes) * grid * grid
    ram = size * size * 3 + 4 * (workspace + outputs)
    header = f"""#ifndef NET_MODEL_H
#define NET_MODEL_H
#include <stdint.h>
#include <math.h>

#define NET_SIZE {size}
#define NET_CLASSES {len(classes)}
#define NET_GRID {grid}
#define NET_HAS_LABELS {int(labels)}
#define NET_INPUT_BYTES {size * size * 3}
#define NET_WORK_FLOATS {workspace}
#define NET_OUTPUT_FLOATS {outputs}
"""
    header += "\n\n".join(arrays)
    header += _KERNELS
    header += f"""
/* Non-overlapping buffers: packed HWC RGB8, FP32 scratch, FP32 CHW logits. */
static inline void net_predict(const uint8_t *rgb, float *work, float *logits) {{
    float *a = work;
    float *b = work + {capacity["a"]};
    for (int p = 0; p < NET_SIZE * NET_SIZE; ++p)
        for (int c = 0; c < 3; ++c)
            a[c * NET_SIZE * NET_SIZE + p] = rgb[3 * p + c] / 255.0f;
    """
    header += "\n    ".join(calls) + "\n}\n#endif\n"
    return header, {
        "input": "RGB uint8 HWC; net_predict converts to float32 CHW / 255",
        "output": "logits C; softmax" if classify else "logits C,H,W; independent sigmoid per cell",
        "output_shape": [len(classes)] if classify else [len(classes), grid, grid],
        "quantization": "symmetric int8 per output channel (conv/linear weights only); FP32 arithmetic",
        "workspace_bytes": 4 * workspace,
        "estimated_ram_bytes": ram,
        "estimated_flash_bytes": flash,
        "estimate_scope": "32-bit buffers and constants only; excludes code, stack, alignment and camera",
    }


def export_bundle(row: dict, dest: Path, include_labels: bool) -> None:
    model, classes, size = load_mcu(Path(row["path"]), "cpu")
    spec = describe(model.mcu_arch)
    if (not spec or model.mcu_arch != row["arch"] or size != spec["imgsz"]
            or spec["task"] != row["task"]):
        raise ValueError("Checkpoint không khớp với kiến trúc MCU")
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Trọng số MCU có NaN hoặc Inf")
    header, metadata = _generate(model, spec, classes, include_labels)
    card = {
        "format": "mcu",
        "model_id": row["id"],
        "arch": row["arch"],
        "source": row["source"],
        "task": spec["task"],
        "imgsz": size,
        "stride": spec["stride"],
        "num_classes": len(classes),
        **metadata,
    }
    if row["task"] == "detect":
        card["grid"] = spec["grid"]
    warning = "" if row["source"] == "trained" else "WARNING: Starter weights, not trained for prediction.\n"
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("net_model.h", header)
        archive.writestr("card.json", json.dumps(card, ensure_ascii=False, indent=2))
        if include_labels:
            archive.writestr("labels.json", json.dumps(classes, ensure_ascii=False, indent=2))
        archive.writestr("example.c", _EXAMPLE)
        archive.writestr("README.txt", warning + _GUIDE)


_KERNELS = """

/* Odd kernels, same padding, OIHW weights. Also handles depthwise and FC. */
static inline void net_conv(const float *x, float *out, int size, int cin, int cout,
                            int k, int stride, int groups, const int8_t *q, const float *scale) {
    const int n = size / stride, depth = cin / groups;
    for (int c = 0; c < cout; ++c) {
        const int first = (c / (cout / groups)) * depth;
        for (int y = 0; y < n; ++y) {
            for (int z = 0; z < n; ++z) {
                float sum = 0;
                for (int d = 0; d < depth; ++d) {
                    for (int r = 0; r < k; ++r) {
                        int iy = y * stride + r - k / 2;
                        if (iy < 0 || iy >= size) continue;
                        for (int s = 0; s < k; ++s) {
                            int ix = z * stride + s - k / 2;
                            if (ix < 0 || ix >= size) continue;
                            sum += x[((first + d) * size + iy) * size + ix]
                                 * q[((c * depth + d) * k + r) * k + s];
                        }
                    }
                }
                out[(c * n + y) * n + z] = sum * scale[c];
            }
        }
    }
}

static inline float net_mean(const float *x, int n) {
    float sum = 0, error = 0;
    for (int i = 0; i < n; ++i) {
        float term = x[i] - error, next = sum + term;
        error = (next - sum) - term;
        sum = next;
    }
    return sum / n;
}

static inline void net_norm_relu(float *x, int channels, int plane, int groups, float eps,
                                 const float *gain, const float *bias) {
    const int count = channels / groups * plane;
    for (int g = 0; g < groups; ++g) {
        float *data = x + g * count;
        float mean = net_mean(data, count);
        float variance = 0, error = 0;
        for (int i = 0; i < count; ++i) {
            data[i] -= mean;
            float term = data[i] * data[i] - error, next = variance + term;
            error = (next - variance) - term;
            variance = next;
        }
        float inv = 1.0f / sqrtf(variance / count + eps);
        for (int i = 0; i < count; ++i) {
            int c = (g * count + i) / plane;
            float value = data[i] * inv * gain[c] + bias[c];
            data[i] = value > 0 ? value : 0;
        }
    }
}
"""

_EXAMPLE = """#include "net_model.h"
#include <stdio.h>

static uint8_t rgb[NET_INPUT_BYTES];
static float work[NET_WORK_FLOATS], logits[NET_OUTPUT_FLOATS];

int main(void) {
    for (int i = 0; i < NET_INPUT_BYTES; ++i) rgb[i] = (uint8_t)(i * 37 + 11);
    net_predict(rgb, work, logits);
    for (int i = 0; i < NET_OUTPUT_FLOATS; ++i) printf("%.9g\\n", logits[i]);
    return 0;
}
"""

_GUIDE = """Compile the synthetic-input example with: cc -std=c99 -O2 example.c -lm -o example
On device include net_model.h once, use 32-bit int/float and allocate the three
buffers as in example.c (not on the stack). Replace the pattern with RGB888,
resized directly to NET_SIZE x NET_SIZE. No other normalization.
Classification: softmax across NET_CLASSES, or take the largest logit.
Detection: sigmoid(logits[(class_id * NET_GRID + y) * NET_GRID + x]) scores
the cell center ((x+0.5)/NET_GRID, (y+0.5)/NET_GRID); no box regression.
If NET_HAS_LABELS, net_labels[class_id] is the UTF-8 name.
See card.json for memory estimates. This is a reference C implementation with
INT8 weights and FP32 activations, not integer-only or TFLite Micro. Check
accuracy on your own images and memory use on the target before deployment.
"""
