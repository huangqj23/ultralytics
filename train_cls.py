"""
T9 图像分类训练脚本
==================

数据集: datasets/T9-cls
  - 类别: Repair, RepairOK, RepairNG
  - 结构: train/val 按类别子目录组织 (Ultralytics 分类格式)

使用:
    python train_cls.py
    python train_cls.py --epochs 100 --model yolo26s-cls.pt
    python train_cls.py --imgsz 640 --batch 32 --device 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

# ==== 路径配置 ====
REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "datasets" / "T9-cls"
PROJECT_DIR = REPO_ROOT / "runs" / "classify"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO 分类训练脚本 (T9 Repair)")
    parser.add_argument("--model", default="yolo26x-cls.pt",
                        help="预训练模型, 推荐 yolo26n-cls.pt / yolo26s-cls.pt / YOLO26m-cls")
    parser.add_argument("--data", default=str(DATA_DIR),
                        help="分类数据集根目录 (含 train/ 和 val/)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640,
                        help="输入图像尺寸, 分类默认 224, 工业图像可设 640")
    parser.add_argument("--batch", type=int, default=16,
                        help="batch size, -1 为自动")
    parser.add_argument("--device", default="",
                        help="训练设备, 留空自动选择. 也可填 0 / 0,1 / cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", default=str(PROJECT_DIR))
    parser.add_argument("--name", default="t9_repair")
    parser.add_argument("--patience", type=int, default=20,
                        help="早停耐心值, 0 关闭")
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--lrf", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="分类头 dropout, 过拟合时可适当增大")
    parser.add_argument("--fliplr", type=float, default=0.5,
                        help="左右翻转概率")
    parser.add_argument("--flipud", type=float, default=0.0,
                        help="上下翻转概率")
    parser.add_argument("--auto_augment", default="randaugment",
                        help="自动增强策略: randaugment / autoaugment / augmix / none")
    parser.add_argument("--resume", action="store_true",
                        help="从上次中断处继续")
    parser.add_argument("--exist_ok", action="store_true",
                        help="允许覆盖已有同名实验")
    return parser.parse_args()


def check_dataset(data_dir: Path) -> None:
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            f"数据集目录需包含 train/ 和 val/ 子目录: {data_dir}\n"
            f"可先运行: python scripts/prepare_t9_cls_dataset.py"
        )

    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    if not classes:
        raise FileNotFoundError(f"train/ 下未找到类别子目录: {train_dir}")

    print("[INFO] 数据集类别:")
    for cls in classes:
        train_n = len(list((train_dir / cls).glob("*")))
        val_n = len(list((val_dir / cls).glob("*"))) if (val_dir / cls).is_dir() else 0
        print(f"       {cls:>10}: train={train_n}, val={val_n}")


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data)

    if not data_dir.exists():
        raise FileNotFoundError(f"找不到数据集: {data_dir}")

    check_dataset(data_dir)

    auto_augment = None if args.auto_augment.lower() == "none" else args.auto_augment

    print(f"[INFO] 加载预训练模型: {args.model}")
    model = YOLO(args.model)

    print(f"[INFO] 数据集:   {args.data}")
    print(f"[INFO] 训练轮数: {args.epochs}, 图像尺寸: {args.imgsz}, batch: {args.batch}")
    print(f"[INFO] 输出目录: {args.project}/{args.name}")

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        patience=args.patience,
        lr0=args.lr0,
        lrf=args.lrf,
        dropout=args.dropout,
        fliplr=args.fliplr,
        flipud=args.flipud,
        auto_augment=auto_augment,
        exist_ok=args.exist_ok,
        resume=args.resume,
        seed=42,
        verbose=True,
        plots=True,
    )

    print("[INFO] 训练完成, 开始验证...")
    metrics = model.val(data=args.data, imgsz=args.imgsz, batch=args.batch, device=args.device)
    print(f"[INFO] Top-1 Accuracy: {metrics.top1:.4f}")
    print(f"[INFO] Top-5 Accuracy: {metrics.top5:.4f}")

    best_pt = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"[INFO] 最佳权重: {best_pt}")
    print(f"[INFO] 推理示例: yolo classify predict model={best_pt} source=your_image.jpg")


if __name__ == "__main__":
    main()
