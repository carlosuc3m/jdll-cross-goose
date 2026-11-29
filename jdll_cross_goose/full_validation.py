"""Optional case-wise evaluation, separate from regular patch validation."""

from pathlib import Path

import numpy as np
import torch
from crossgoose.cellpose.metrics import average_precision
from jdll_roi import annotation_source, indexed, open_index
from jdll_unet.crop_reading import CropArray
from torch.nn import functional as F

from .inference import resize_labels, segment_normalized
from .patches import ImageView
from .runtime import CancelledError, write_json


def compact(labels):
    ids, inverse = np.unique(labels, return_inverse=True)
    return (inverse + (0 if ids[0] == 0 else 1)).reshape(labels.shape).astype(np.int32)


def membership_ap(objects, prediction):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    prediction = compact(prediction).ravel()
    sizes = np.bincount(prediction)
    n_pred = int(prediction.max(initial=0))
    rows, cols, ious = [], [], []
    n_true = 0
    for pixels in objects:
        if hasattr(pixels, "detach"):
            pixels = pixels.detach().cpu().numpy()
        ids, overlap = np.unique(prediction[pixels], return_counts=True)
        for label, count in zip(ids, overlap):
            if label:
                rows.append(n_true)
                cols.append(label - 1)
                ious.append(count / (len(pixels) + sizes[label] - count))
        n_true += 1
    if not n_true or not n_pred:
        return np.full(3, float(n_true == n_pred))
    scores = []
    for threshold in (0.5, 0.75, 0.9):
        keep = np.asarray(ious) >= threshold
        graph = csr_matrix(
            (
                np.ones(np.count_nonzero(keep)),
                (np.asarray(rows, dtype=int)[keep], np.asarray(cols, dtype=int)[keep]),
            ),
            shape=(n_true, n_pred),
        )
        tp = int(np.count_nonzero(maximum_bipartite_matching(graph, perm_type="column") >= 0))
        scores.append(tp / (n_true + n_pred - tp))
    return np.array(scores)


def instance_ap(truths, predictions):
    with np.errstate(invalid="ignore", divide="ignore"):
        ap, _, _, _ = average_precision(
            [compact(v) for v in truths], [compact(v) for v in predictions], [0.5, 0.75, 0.9]
        )
    for i, (truth, prediction) in enumerate(zip(truths, predictions)):
        if not np.any(truth) and not np.any(prediction):
            ap[i] = 1.0
    return ap


@torch.inference_mode()
def evaluate(model, data, epoch, config, events):
    path = Path(data.directory) / "full_validation" / f"epoch-{epoch:04d}.json"
    results = []
    was_training = model.training
    try:
        model.eval()
        for index, pair in enumerate(data.val_pairs):
            events.check()
            record = data.records[(str(pair.image), pair.region)]
            height, width = pair.domain_shape
            scale = data.nominal_scale(record.diameter)
            shape = (max(1, round(height * scale)), max(1, round(width * scale)))
            # Embedding grids and global instance reconstruction scale with area.
            # Refuse excessive host allocations before decoding the source.
            estimate = max(height * width, np.prod(shape)) * (
                (2 * model.embeddings_dim + 1) * 8 + 64
            )
            limit = config["adapter"]["validation"]["full_memory_mb"] * 1024**2
            if estimate > limit:
                raise ValueError(
                    f"Full validation of {pair.image} needs approximately {estimate / 1024**2:.0f} MiB; "
                    "increase validation.full_memory_mb or use regular patch validation."
                )
            view = ImageView(data.raw_image(pair), record.normalization, data.config["grayscale"])
            image = view[:, :height, :width][:2]
            truth = None if indexed(pair.mask) else np.asarray(CropArray(pair, data.reader, mask=True))
            if shape != (height, width):
                image = F.interpolate(
                    torch.from_numpy(image)[None],
                    size=shape,
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )[0].numpy()
            result = segment_normalized(
                model, image, model.inference_config, events, progress=False
            )
            prediction = result["labels"]
            if prediction.shape != pair.domain_shape:
                prediction = resize_labels(prediction, pair.domain_shape)
            scores = (
                membership_ap(open_index(pair.mask).plane_objects(pair.region), prediction)
                if truth is None
                else instance_ap([truth], [prediction])[0]
            )
            results.append(
                {
                    "source_image_path": str(pair.image),
                    "source_label_path": str(annotation_source(pair.mask)),
                    "region": pair.region,
                    "scale_factor": scale,
                    "metrics": {
                        f"ap_{t}": float(score) for t, score in zip((0.5, 0.75, 0.9), scores)
                    },
                }
            )
            # Persist completed cases, even if a later case fails/cancels.
            write_json(path, {"epoch": epoch, "status": "running", "cases": results})
            events.emit(
                {
                    "type": "full_validation",
                    "status": "progress",
                    "epoch": epoch,
                    "current": index + 1,
                    "maximum": len(data.val_pairs),
                    "unit": "cases",
                    "message": f"Full validation: {index + 1}/{len(data.val_pairs)} cases.",
                }
            )
        metrics = {
            key: float(np.mean([case["metrics"][key] for case in results]))
            for key in results[0]["metrics"]
        }
        write_json(
            path, {"epoch": epoch, "status": "completed", "cases": results, "metrics": metrics}
        )
        return path, metrics
    except BaseException as exc:
        write_json(
            path,
            {
                "epoch": epoch,
                "status": "cancelled" if isinstance(exc, CancelledError) else "failed",
                "cases": results,
                "error": str(exc),
            },
        )
        raise
    finally:
        model.train(was_training)
