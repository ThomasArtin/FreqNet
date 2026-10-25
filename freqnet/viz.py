"""Block diagrams of the RGB and DCT networks."""

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch

INPUT_COLOR = "#e8eaed"
CONV_COLOR = "#cfe2f3"
RES_COLOR = "#fce5cd"
HEAD_COLOR = "#d9ead3"

BOX_PADDING = 0.02
BOX_GAP = 0.04
ROW_GAP = 0.028


def _shape(tensor):
    return "x".join(str(dim) for dim in tensor.shape[1:])


def _box(module, *inputs, label, color=CONV_COLOR):
    with torch.no_grad():
        out = module(*inputs)
    return {"label": label, "detail": _shape(out), "color": color}


def _head_rows(model, features):
    pooled = model.global_pool(features)
    return [
        [{"label": "global avg pool", "detail": _shape(pooled), "color": HEAD_COLOR}],
        [_box(model.classifier, torch.flatten(pooled, 1), label="linear", color=HEAD_COLOR)],
    ]


def _rgb_rows(model, input_size):
    image = torch.randn(1, 3, input_size, input_size)
    rows = [[{"label": "RGB image", "detail": _shape(image), "color": INPUT_COLOR}]]

    rows.append([_box(model.stem, image, label="conv3x3 + BN + ReLU, stem")])
    features = model.stem(image)

    # consecutive residual blocks with the same output shape form one stage
    stages = []
    for block in model.stages:
        with torch.no_grad():
            out = block(features)
        if stages and stages[-1]["shape"] == _shape(out):
            stages[-1]["blocks"] += 1
        else:
            stages.append({"shape": _shape(out), "blocks": 1})
        features = out

    for stage in stages:
        rows.append([{
            "label": f"ResidualBlock ×{stage['blocks']}",
            "detail": stage["shape"],
            "color": RES_COLOR,
        }])

    rows += _head_rows(model, features)
    return rows


def _dct_rows(model, num_coefficients, luma_size, chroma_size):
    luma = torch.randn(1, num_coefficients, luma_size, luma_size)
    chroma_blue = torch.randn(1, num_coefficients, chroma_size, chroma_size)
    chroma_red = torch.randn(1, num_coefficients, chroma_size, chroma_size)
    upsample = luma_size // chroma_size

    rows = [[
        {"label": "luma DCT", "detail": _shape(luma), "color": INPUT_COLOR},
        {"label": "chroma Cb DCT", "detail": _shape(chroma_blue), "color": INPUT_COLOR},
        {"label": "chroma Cr DCT", "detail": _shape(chroma_red), "color": INPUT_COLOR},
    ]]

    with torch.no_grad():
        luma_norm = model.luma_norm(luma)
        size = luma.shape[-2:]
        blue_input = F.interpolate(model.chroma_norm(chroma_blue), size=size, mode="nearest")
        red_input = F.interpolate(model.chroma_norm(chroma_red), size=size, mode="nearest")

    rows.append([
        _box(model.luma_path, luma_norm, label="BN + 2x conv3x3 + ResBlock"),
        _box(model.chroma_path, blue_input, label=f"BN + x{upsample} upsample + conv3x3"),
        _box(model.chroma_path, red_input, label=f"BN + x{upsample} upsample + conv3x3"),
    ])

    with torch.no_grad():
        combined = torch.cat([
            model.luma_path(luma_norm),
            model.chroma_path(blue_input),
            model.chroma_path(red_input),
        ], dim=1)

    rows.append([{"label": "concat", "detail": _shape(combined), "color": CONV_COLOR}])
    rows.append([_box(model.merge, combined, label="1x1 conv + BN + ReLU, merge")])
    features = model.merge(combined)

    for block in model.post_merge:
        rows.append([_box(block, features, label="ResidualBlock")])
        with torch.no_grad():
            features = block(features)

    rows += _head_rows(model, features)
    return rows


def _draw_rows(ax, rows, title):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

    available = 1 - 2 * BOX_PADDING
    height = (1 - 2 * BOX_PADDING - ROW_GAP * (len(rows) - 1)) / len(rows)

    placed = []
    y = 1 - BOX_PADDING
    for row in rows:
        width = (available - BOX_GAP * (len(row) - 1)) / len(row)
        boxes = []
        x = BOX_PADDING
        for item in row:
            boxes.append((item, x, y - height, width))
            x += width + BOX_GAP
        for item, box_x, box_y, box_width in boxes:
            ax.add_patch(FancyBboxPatch(
                (box_x, box_y), box_width, height,
                boxstyle="round,pad=0.004,rounding_size=0.01",
                linewidth=1, edgecolor="0.35", facecolor=item["color"],
            ))
            center_x = box_x + box_width / 2
            ax.text(center_x, box_y + height * 0.62, item["label"], ha="center", va="center", fontsize=8)
            ax.text(center_x, box_y + height * 0.28, item["detail"], ha="center", va="center",
                    fontsize=6.5, color="0.25")
        placed.append(boxes)
        y -= height + ROW_GAP

    for parents, children in zip(placed, placed[1:]):
        column = [x + w / 2 for _, x, _, w in parents]
        targets = [x + w / 2 for _, x, _, w in children]
        start_y = parents[0][2]
        end_y = children[0][2] + height
        if len(parents) == len(children):
            pairs = list(zip(column, targets))
        else:
            pairs = [(from_x, to_x) for from_x in column for to_x in targets]
        for from_x, to_x in pairs:
            ax.annotate("", xy=(to_x, end_y), xytext=(from_x, start_y),
                        arrowprops=dict(arrowstyle="-|>", color="0.45", lw=1, shrinkA=0, shrinkB=0))


def plot_architectures(rgb_model, dct_model, input_size=32, num_coefficients=64, chroma_size=2,
                       figsize=(13, 9)):
    """Draw a block diagram per model with the output shape of every stage.

    The models are only inspected, not trained: they must be freshly initialized
    (running statistics of the batch-norm layers are used as-is).
    """
    training = [(model, model.training) for model in (rgb_model, dct_model)]
    try:
        for model, _ in training:
            model.eval()

        rgb_rows = _rgb_rows(rgb_model, input_size)
        dct_rows = _dct_rows(dct_model, num_coefficients, input_size // 8, chroma_size)

        figure, axes = plt.subplots(1, 2, figsize=figsize)
        _draw_rows(axes[0], rgb_rows, "RGB ResNet (pixels)")
        _draw_rows(axes[1], dct_rows, "DCT late-concat ResNet (coefficients)")
        figure.tight_layout()
    finally:
        for model, was_training in training:
            model.train(was_training)

    return figure
