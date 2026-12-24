"""
YOLO-Pose 模型验证脚本
=====================

在带标注的数据集上评估模型, 输出检测框 (box) 与关键点 (pose) 两组指标 P / R / mAP50 / mAP50-95, 逐类别指标,
以及关键点像素误差 (本任务只有 2 个关键点, pose mAP 对几十像素的偏差几乎不扣分, 像素误差更能反映定位精度).

使用:
    python val_pose.py --model runs/pose/ito_pose/weights/best.pt
    python val_pose.py --model best.pt --data datasets/ito_pose/data.yaml --result-json val_result.json
    python val_pose.py --model best.onnx --imgsz 640          # 导出后的模型同样可以验证

平台调用:
    from val_pose import validate
    result = validate(model="runs/pose/ito_pose/weights/best.pt", data="datasets/ito_pose/data.yaml")
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset, img2label_paths

# ==== 路径配置 ====
REPO_ROOT = Path(__file__).resolve().parent
DATA_YAML = REPO_ROOT / "TEST_DATA_POSE" / "data.yaml"
PROJECT_DIR = REPO_ROOT / "runs" / "pose"


def metrics_to_dict(metrics: Any) -> dict[str, Any]:
    """把 Ultralytics 的 PoseMetrics 整理成可 JSON 序列化的字典 (训练与验证共用)."""

    def _fmt(p: float, r: float, map50: float, map50_95: float) -> dict[str, float]:
        return {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "mAP50": round(float(map50), 4),
            "mAP50-95": round(float(map50_95), 4),
        }

    per_class = []
    for i, c in enumerate(metrics.ap_class_index):
        c = int(c)
        per_class.append(
            {
                "class_id": c,
                "class_name": metrics.names[c],
                "images": int(metrics.nt_per_image[c]),
                "instances": int(metrics.nt_per_class[c]),
                "box": _fmt(*metrics.box.class_result(i)),
                "pose": _fmt(*metrics.pose.class_result(i)),
            }
        )
    return {
        "box": _fmt(metrics.box.mp, metrics.box.mr, metrics.box.map50, metrics.box.map),
        "pose": _fmt(metrics.pose.mp, metrics.pose.mr, metrics.pose.map50, metrics.pose.map),
        "fitness": round(float(metrics.fitness), 4),
        "per_class": per_class,
        "speed_ms": {k: round(float(v), 2) for k, v in metrics.speed.items()},
    }


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """一个 xyxy 框与 N 个 xyxy 框的 IoU."""
    wh = np.clip(np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2]), 0, None)
    inter = wh[:, 0] * wh[:, 1]
    area = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area - inter + 1e-9)


def keypoint_pixel_error(
    yolo: YOLO,
    data: str | Path,
    split: str = "val",
    imgsz: int = 640,
    conf: float = 0.25,
    device: str = "",
) -> dict[str, dict[str, float]]:
    """关键点像素误差 (原图像素): 预测框与同类真值框 IoU>=0.5 时, 计算每个已标注关键点到对应预测点的距离.

    Returns:
        {类别名: {"count", "mean", "median", "p95", "max"}, ..., "all": {...}}; 没有匹配上的真值目标不计入 (由 box 召回率体现).
    """
    sources = check_det_dataset(str(data))[split]
    errors: dict[str, list[float]] = defaultdict(list)
    for source in sources if isinstance(sources, list) else [sources]:
        for r in yolo.predict(source, stream=True, imgsz=imgsz, conf=conf, device=device, verbose=False):
            label = Path(img2label_paths([r.path])[0])
            if not label.is_file() or label.stat().st_size == 0:
                continue
            h, w = r.orig_shape
            pred_boxes, pred_cls = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
            pred_kpts = r.keypoints.xy.cpu().numpy()
            used = np.zeros(len(pred_boxes), dtype=bool)
            for row in np.loadtxt(label, ndmin=2):
                c, (cx, cy, bw, bh) = int(row[0]), row[1:5] * (w, h, w, h)
                iou = _iou(np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]), pred_boxes)
                iou[(pred_cls != c) | used] = 0
                if not len(iou) or iou.max() < 0.5:
                    continue
                j = int(iou.argmax())
                used[j] = True
                for k, (kx, ky, v) in enumerate(row[5:].reshape(-1, 3)):
                    if v > 0:
                        errors[r.names[c]].append(float(np.hypot(pred_kpts[j, k, 0] - kx * w, pred_kpts[j, k, 1] - ky * h)))

    def _stats(values: list[float]) -> dict[str, float]:
        a = np.array(values)
        return {"count": len(a), "mean": round(float(a.mean()), 2), "median": round(float(np.median(a)), 2),
                "p95": round(float(np.percentile(a, 95)), 2), "max": round(float(a.max()), 2)}

    result = {name: _stats(errors[name]) for name in yolo.names.values() if errors.get(name)}
    if errors:
        result["all"] = _stats([e for values in errors.values() for e in values])
    return result


def validate(
    model: str | Path,
    data: str | Path = DATA_YAML,
    split: str = "val",
    imgsz: int = 640,
    batch: int = 2,
    conf: float = 0.001,
    iou: float = 0.7,
    device: str = "",
    workers: int = 1,
    project: str | Path = PROJECT_DIR,
    name: str = "ito_pose_val",
    plots: bool = True,
    kpt_error: bool = True,
    kpt_error_conf: float = 0.25,
    **overrides: Any,
) -> dict[str, Any]:
    """在 data.yaml 指定的数据集上验证模型.

    参数与命令行同名参数含义一致, 另外 **overrides 为其他 Ultralytics 验证参数 (如 half=True, rect=False), 原样传给 model.val().

    Returns:
        {"save_dir", "box", "pose", "fitness", "per_class", "speed_ms", "kpt_error_px"}, 字段说明见 POSE_PLATFORM_README.md.
    """
    if not Path(model).exists():
        raise FileNotFoundError(f"找不到权重文件: {model}")
    if not Path(data).exists():
        raise FileNotFoundError(f"找不到数据集配置: {data}")

    print(f"[INFO] 加载权重: {model}")
    yolo = YOLO(model, task="pose")  # 导出模型 (如 best.onnx) 无法从文件名推断任务, 需显式指定
    metrics = yolo.val(
        data=str(data),
        split=split,
        imgsz=imgsz,
        batch=batch,
        conf=conf,
        iou=iou,
        device=device,
        workers=workers,
        project=str(project),
        name=name,
        plots=plots,
        **overrides,
    )
    result = {"save_dir": str(metrics.save_dir), **metrics_to_dict(metrics)}
    if kpt_error:
        result["kpt_error_px"] = keypoint_pixel_error(yolo, data, split, imgsz, conf=kpt_error_conf, device=device)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO Pose 验证脚本 (ITO 关键点检测)")
    parser.add_argument("--model", required=True, help="待验证的权重, .pt 或导出后的 .onnx / .engine 等")
    parser.add_argument("--data", default=str(DATA_YAML), help="data.yaml 路径")
    parser.add_argument("--split", default="val", help="验证哪个划分: val / test / train (需在 data.yaml 中定义)")
    parser.add_argument("--imgsz", type=int, default=640, help="输入边长, 需与训练一致")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--conf", type=float, default=0.001,
                        help="置信度阈值, 计算 mAP 时保持 0.001 (调高会使 mAP 偏低)")
    parser.add_argument("--iou", type=float, default=0.7,
                        help="NMS IoU 阈值. YOLO26 为端到端模型, 推理不做 NMS, 此参数不生效")
    parser.add_argument("--device", default="",
                        help="验证设备, 留空自动选择 (有 GPU 用 GPU, 否则 CPU). 也可填 0 / cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--project", default=str(PROJECT_DIR))
    parser.add_argument("--name", default="ito_pose_val")
    parser.add_argument("--no-plots", dest="plots", action="store_false", help="不保存 PR 曲线 / 混淆矩阵等图片")
    parser.add_argument("--no-kpt-error", dest="kpt_error", action="store_false",
                        help="不计算关键点像素误差 (该项需要对验证集额外推理一遍)")
    parser.add_argument("--kpt-error-conf", type=float, default=0.25,
                        help="计算像素误差时的目标置信度阈值, 建议与线上推理阈值一致")
    parser.add_argument("--result-json", default=None, help="把验证结果写入该 JSON 文件, 便于平台读取")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = validate(**{k: v for k, v in vars(args).items() if k != "result_json"})

    print(f"[INFO] box  P={result['box']['precision']:.4f} R={result['box']['recall']:.4f} "
          f"mAP50={result['box']['mAP50']:.4f} mAP50-95={result['box']['mAP50-95']:.4f}")
    print(f"[INFO] pose P={result['pose']['precision']:.4f} R={result['pose']['recall']:.4f} "
          f"mAP50={result['pose']['mAP50']:.4f} mAP50-95={result['pose']['mAP50-95']:.4f}")
    for name, s in result.get("kpt_error_px", {}).items():
        print(f"[INFO] 关键点像素误差 {name:>10}: n={s['count']} mean={s['mean']} median={s['median']} "
              f"p95={s['p95']} max={s['max']}")
    print(f"[INFO] 结果目录: {result['save_dir']}")
    if args.result_json:
        Path(args.result_json).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[INFO] 结果已写入: {args.result_json}")


if __name__ == "__main__":
    main()
