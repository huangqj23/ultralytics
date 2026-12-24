"""
YOLO-Pose 推理脚本
=================

对图片 / 目录 / 视频做关键点检测, 输出每个目标的类别、置信度、框和关键点 (原图像素坐标), 可保存可视化图片.

使用:
    python predict_pose.py --model runs/pose/ito_pose/weights/best.pt --source test.jpg
    python predict_pose.py --model best.pt --source D:/images --save --result-json pred.json
    python predict_pose.py --model best.pt --source a.jpg b.jpg c.jpg --conf 0.5

平台调用:
    from ultralytics import YOLO
    from predict_pose import predict
    model = YOLO("runs/pose/ito_pose/weights/best.pt")   # 服务启动时加载一次; 导出模型写 YOLO("best.onnx", task="pose")
    result = predict(model, "test.jpg")                   # 每次请求复用已加载的模型
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from ultralytics import YOLO

# ==== 路径配置 ====
REPO_ROOT = Path(__file__).resolve().parent
PROJECT_DIR = REPO_ROOT / "runs" / "pose"


def _resolve_kpt_names(yolo: YOLO, kpt_names: list[str] | dict[int, list[str]] | None) -> dict[int, list[str]]:
    """关键点名优先级: 显式传入 > 权重中记录的 kpt_names (训练时来自 data.yaml) > 序号 "0", "1" ..."""
    if isinstance(kpt_names, dict):
        return {int(k): [str(n) for n in v] for k, v in kpt_names.items()}
    if kpt_names:
        return {int(c): [str(n) for n in kpt_names] for c in yolo.names}
    # .pt 权重记录在 nn.Module 上; 导出模型 (onnx / engine ...) 的元数据在推理后端上
    model = yolo.model if isinstance(yolo.model, torch.nn.Module) else yolo.predictor.model
    names = getattr(model, "kpt_names", None) or {}
    return {int(k): [str(n) for n in v] for k, v in names.items()}


def result_to_dict(result: Any, kpt_names: dict[int, list[str]]) -> dict[str, Any]:
    """把单张图的 Ultralytics Results 转成字典, 坐标均为原图像素坐标."""
    h, w = result.orig_shape
    detections = []
    boxes, kpts = result.boxes, result.keypoints
    if boxes is not None and len(boxes):
        xyxy, conf = boxes.xyxy.tolist(), boxes.conf.tolist()
        cls = [int(c) for c in boxes.cls.tolist()]
        kxy = kpts.xy.tolist()
        kconf = kpts.conf.tolist() if kpts.conf is not None else None
        for i, c in enumerate(cls):
            names = kpt_names.get(c) or [str(j) for j in range(len(kxy[i]))]
            detections.append(
                {
                    "class_id": c,
                    "class_name": result.names[c],
                    "confidence": round(conf[i], 4),
                    "box": dict(zip(("x1", "y1", "x2", "y2"), (round(v, 2) for v in xyxy[i]))),
                    "keypoints": [
                        {
                            "name": n,
                            "x": round(kxy[i][j][0], 2),
                            "y": round(kxy[i][j][1], 2),
                            "conf": round(kconf[i][j], 4) if kconf else None,
                        }
                        for j, n in enumerate(names[: len(kxy[i])])
                    ],
                }
            )
    return {"image": result.path, "width": w, "height": h, "detections": detections}


def predict(
    model: str | Path | YOLO,
    source: Any,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.7,
    device: str = "",
    max_det: int = 300,
    kpt_names: list[str] | dict[int, list[str]] | None = None,
    save: bool = False,
    project: str | Path = PROJECT_DIR,
    name: str = "ito_pose_predict",
    **overrides: Any,
) -> dict[str, Any]:
    """对 source 做关键点检测.

    参数与命令行同名参数含义一致, 另外:
        model: 权重路径, 或已加载的 YOLO 对象 (服务场景加载一次后反复调用, 避免每次重新加载).
        source: 图片 / 目录 / 通配符 / 视频路径, 路径列表, 或内存中的图片 (numpy BGR 数组 / PIL.Image, 及其列表).
        kpt_names: 关键点名, 列表 (所有类别共用) 或 {类别id: 列表}; 默认读取权重中记录的名称.
        **overrides: 其他 Ultralytics 推理参数 (如 half=True, save_txt=True, verbose=False), 原样传给 model.predict().

    Returns:
        {"save_dir": 可视化输出目录 (save=False 时为 None), "results": [每张图一个字典]}, 字段说明见 POSE_PLATFORM_README.md.
    """
    # 导出模型 (如 best.onnx) 无法从文件名推断任务, 需显式指定 task; .pt 以权重内记录的任务为准
    yolo = model if isinstance(model, YOLO) else YOLO(model, task="pose")
    if yolo.task != "pose":
        raise ValueError(f"模型任务类型为 {yolo.task}, 不是 pose 模型")

    list_file = None
    if isinstance(source, (list, tuple)) and all(isinstance(s, (str, Path)) for s in source):
        # Ultralytics 直接接收路径列表时会先把图片全部读进内存并丢失文件名, 改为传 .txt 清单.
        # 清单按系统默认编码写, 与 Ultralytics 读取 (Path.read_text) 时一致
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("\n".join(str(Path(s).resolve()) for s in source))
        source = list_file = f.name

    try:
        results, names_by_class = [], None
        stream = yolo.predict(source, stream=True, imgsz=imgsz, conf=conf, iou=iou, device=device,
                              max_det=max_det, save=save, project=str(project), name=name, **overrides)
        for r in stream:
            if names_by_class is None:
                names_by_class = _resolve_kpt_names(yolo, kpt_names)
            results.append(result_to_dict(r, names_by_class))
    finally:
        if list_file:
            os.unlink(list_file)
    return {"save_dir": str(yolo.predictor.save_dir) if save else None, "results": results}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO Pose 推理脚本 (ITO 关键点检测)")
    parser.add_argument("--model", required=True, help="权重路径, .pt 或导出后的 .onnx / .engine 等")
    parser.add_argument("--source", nargs="+", required=True,
                        help="图片 / 目录 / 通配符 (如 \"D:/imgs/*.jpg\") / 视频, 可传多个")
    parser.add_argument("--imgsz", type=int, default=640, help="输入边长, 需与训练一致")
    parser.add_argument("--conf", type=float, default=0.25, help="目标置信度阈值, 低于该值的目标不输出")
    parser.add_argument("--iou", type=float, default=0.7,
                        help="NMS IoU 阈值. YOLO26 为端到端模型, 推理不做 NMS, 此参数不生效")
    parser.add_argument("--device", default="",
                        help="推理设备, 留空自动选择 (有 GPU 用 GPU, 否则 CPU). 也可填 0 / cpu")
    parser.add_argument("--max-det", type=int, default=300, help="每张图最多输出的目标数")
    parser.add_argument("--kpt-names", nargs="+", default=None,
                        help="关键点名 (所有类别共用), 默认读取权重中记录的名称; 旧权重未记录时可传 HeadCenter TailCenter")
    parser.add_argument("--save", action="store_true", help="保存画好框和关键点的可视化图片")
    parser.add_argument("--project", default=str(PROJECT_DIR))
    parser.add_argument("--name", default="ito_pose_predict")
    parser.add_argument("--result-json", default=None, help="把推理结果写入该 JSON 文件, 便于平台读取")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    kwargs = {k: v for k, v in vars(args).items() if k != "result_json"}
    kwargs["source"] = args.source[0] if len(args.source) == 1 else args.source
    output = predict(**kwargs)

    counts = Counter(d["class_name"] for r in output["results"] for d in r["detections"])
    print(f"[INFO] 共 {len(output['results'])} 张图, 检测到 {sum(counts.values())} 个目标: {dict(counts)}")
    if output["save_dir"]:
        print(f"[INFO] 可视化结果: {output['save_dir']}")
    if args.result_json:
        Path(args.result_json).write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[INFO] 结果已写入: {args.result_json}")


if __name__ == "__main__":
    main()
