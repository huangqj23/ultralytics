"""
YOLO-Pose 模型导出脚本
=====================

将训练好的 .pt 权重导出为 ONNX, 便于在 OpenCV / TensorRT / OpenVINO / ONNX Runtime 等环境部署.

使用:
    python export_pose.py                                    # 使用默认参数
    python export_pose.py --model path/to/best.pt            # 指定权重
    python export_pose.py --model best.pt --imgsz 960 --dynamic
    python export_pose.py --model best.pt --format engine    # 导出 TensorRT
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO Pose 模型导出脚本")
    parser.add_argument("--model", default="/data2/autorepair/ruanzhifeng/yk_work/ultralytics/runs/pose/ito_pose-4/weights/best.pt",
                        help="训练好的 .pt 权重路径")
    parser.add_argument("--format", default="onnx",
                        help="导出格式: onnx / engine / openvino / coreml 等")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="输入边长, 需与训练一致")
    parser.add_argument("--half", action="store_true",
                        help="FP16 量化 (仅 engine/onnx 在 GPU 上有效)")
    parser.add_argument("--dynamic", action="store_true",
                        help="动态 batch size (ONNX)")
    parser.add_argument("--simplify", action="store_true", default=True,
                        help="onnxslim 简化图 (默认开启)")
    parser.add_argument("--opset", type=int, default=12,
                        help="ONNX opset 版本, 兼容性推荐 12 / 13 / 17")
    parser.add_argument("--batch", type=int, default=1,
                        help="静态导出时的 batch size")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not Path(args.model).exists():
        raise FileNotFoundError(f"找不到权重文件: {args.model}")

    print(f"[INFO] 加载权重: {args.model}")
    model = YOLO(args.model)

    print(f"[INFO] 导出格式: {args.format}, imgsz: {args.imgsz}, opset: {args.opset}")
    print(f"[INFO] half: {args.half}, dynamic: {args.dynamic}, simplify: {args.simplify}")

    export_kwargs = dict(
        format=args.format,
        imgsz=args.imgsz,
        half=args.half,
        dynamic=args.dynamic,
        simplify=args.simplify,
        opset=args.opset,
        batch=args.batch,
    )

    path = model.export(**export_kwargs)

    print(f"[INFO] 导出完成: {path}")
    print("[INFO] 推理示例:")
    print(f"  yolo predict task=pose model={path} source=test.jpg imgsz={args.imgsz}")
    print(f"  yolo val     task=pose model={path} data=TEST_DATA_POSE/data.yaml imgsz={args.imgsz}")


if __name__ == "__main__":
    main()
