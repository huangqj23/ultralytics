"""
ITO 关键点检测训练脚本
=====================

数据集: TEST_DATA_POSE (labelme 标注先用 scripts/labelme2yolo_pose.py 转换)
  - 类别: 0=CUT, 1=ITO_REMOVE, 2=Line_Point
  - 关键点: HeadCenter, TailCenter (kpt_shape=[2, 3]), Line_Point 只用第 0 个槽位 (Center)
  - 数据格式: YOLO-pose (归一化 cx cy w h + kpt_x kpt_y visible)

使用:
    python train_pose.py                  # 使用默认参数
    python train_pose.py --epochs 200     # 自定义 epoch
    python train_pose.py --model yolo26s-pose.pt --imgsz 960
    python train_pose.py --resume --model runs/pose/ito_pose/weights/last.pt   # 断点续训

平台调用:
    from train_pose import train
    summary = train(data="datasets/ito_pose/data.yaml", epochs=100, name="job_001")
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from ultralytics import YOLO

from val_pose import metrics_to_dict

# ==== 路径配置 ====
# 仓库根目录: ultralytics/
REPO_ROOT = Path(__file__).resolve().parent
DATA_YAML = REPO_ROOT / "TEST_DATA_POSE" / "data.yaml"
PROJECT_DIR = REPO_ROOT / "runs" / "pose"


def _add_epoch_callback(yolo: YOLO, on_epoch_end: Callable[[dict[str, Any]], None]) -> None:
    """注册 epoch 进度回调. 训练结束后的 final_eval 也会触发 on_fit_epoch_end, 用 on_train_epoch_start 区分并跳过."""
    in_epoch = False

    def _start(trainer) -> None:
        nonlocal in_epoch
        in_epoch = True

    def _end(trainer) -> None:
        nonlocal in_epoch
        if not in_epoch:
            return
        in_epoch = False
        losses = trainer.label_loss_items(trainer.tloss) if trainer.tloss is not None else {}
        stats = {**losses, **trainer.metrics, **trainer.lr}
        on_epoch_end({"epoch": trainer.epoch + 1, "epochs": trainer.epochs,
                      **{k: round(float(v), 5) for k, v in stats.items()}})

    yolo.add_callback("on_train_epoch_start", _start)
    yolo.add_callback("on_fit_epoch_end", _end)


def train(
    data: str | Path = DATA_YAML,
    model: str | Path = "yolo26s-pose.pt",
    epochs: int = 300,
    imgsz: int = 640,
    batch: int = 2,
    device: str = "",
    workers: int = 1,
    project: str | Path = PROJECT_DIR,
    name: str = "ito_pose",
    patience: int = 50,
    lr0: float = 1e-3,
    lrf: float = 1e-2,
    degrees: float = 0.0,
    fliplr: float = 0.0,
    mosaic: float = 1.0,
    close_mosaic: int = 10,
    resume: bool = False,
    exist_ok: bool = False,
    on_epoch_end: Callable[[dict[str, Any]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """训练 YOLO-Pose 模型.

    参数与命令行同名参数含义一致, 另外:
        on_epoch_end: 每个 epoch 验证完成后回调一次, 参数为 {"epoch", "epochs", 训练损失, 验证指标, 学习率}, 用于平台上报进度.
        should_stop: 每个 batch 结束时调用, 返回 True 则提前结束训练 (仍会保存权重并用 best.pt 做最终验证), 用于平台取消任务.
        **overrides: 其他 Ultralytics 训练参数 (如 freeze=10, cos_lr=True, hsv_v=0.3), 原样传给 model.train().

    Returns:
        {"save_dir": 实际输出目录, "best": best.pt, "last": last.pt, "metrics": best.pt 在验证集上的指标}
    """
    if not Path(data).exists():
        raise FileNotFoundError(f"找不到数据集配置: {data}")

    print(f"[INFO] 加载预训练模型: {model}")
    yolo = YOLO(model)
    if on_epoch_end is not None:
        _add_epoch_callback(yolo, on_epoch_end)
    if should_stop is not None:

        def _check_stop(trainer) -> None:
            if should_stop():
                trainer.stop = True

        yolo.add_callback("on_train_batch_end", _check_stop)

    print(f"[INFO] 数据集:   {data}")
    print(f"[INFO] 训练轮数: {epochs}, 图像尺寸: {imgsz}, batch: {batch}")

    train_args = dict(
        data=str(data),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        project=str(project),
        name=name,
        patience=patience,
        lr0=lr0,
        lrf=lrf,
        degrees=degrees,
        fliplr=fliplr,
        mosaic=mosaic,
        close_mosaic=close_mosaic,
        exist_ok=exist_ok,
        resume=resume,
        seed=42,
        verbose=True,
        plots=True,
    )
    train_args.update(overrides)
    # 训练结束时 Ultralytics 已用 best.pt 在验证集上评估, 直接取其指标, 无需再跑一次 val
    metrics = yolo.train(**train_args)

    trainer = yolo.trainer
    if metrics is None:  # 多卡 DDP 训练时 Ultralytics 不回传指标, 补做一次验证
        metrics = yolo.val(data=str(data), imgsz=imgsz, batch=batch, device=device,
                           project=str(project), name=f"{trainer.save_dir.name}_val")
    return {
        "save_dir": str(trainer.save_dir),
        "best": str(trainer.best) if trainer.best.exists() else None,
        "last": str(trainer.last),
        "metrics": metrics_to_dict(metrics),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO Pose 训练脚本 (ITO 关键点检测)")
    parser.add_argument("--model", default="yolo26s-pose.pt",
                        help="预训练模型, 推荐 yolo26n-pose.pt / yolo26s-pose.pt; 断点续训时填中断任务的 last.pt")
    parser.add_argument("--data", default=str(DATA_YAML),
                        help="data.yaml 路径")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2,
                        help="batch size, -1 为自动")
    parser.add_argument("--device", default="",
                        help="训练设备, 留空自动选择 (有 GPU 用 GPU, 否则 CPU). 也可填 0 / 0,1 / cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--project", default=str(PROJECT_DIR))
    parser.add_argument("--name", default="ito_pose")
    parser.add_argument("--patience", type=int, default=50,
                        help="早停耐心值, 0 关闭")
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--lrf", type=float, default=1e-2)
    parser.add_argument("--degrees", type=float, default=0.0,
                        help="旋转增强角度, 小样本建议 0")
    parser.add_argument("--fliplr", type=float, default=0.0,
                        help="水平翻转概率. 保持 0: 翻转会把水平目标的 Head/Tail 左右对调, 导致关键点塌缩到中点")
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--close_mosaic", type=int, default=10)
    parser.add_argument("--resume", action="store_true",
                        help="从上次中断处继续, 需配合 --model 指向中断任务的 last.pt")
    parser.add_argument("--exist_ok", action="store_true",
                        help="允许覆盖已有同名实验")
    parser.add_argument("--result-json", default=None,
                        help="训练结束后把输出目录 / 权重路径 / 指标写入该 JSON 文件, 便于平台读取")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = train(**{k: v for k, v in vars(args).items() if k != "result_json"})

    metrics = summary["metrics"]
    print(f"[INFO] mAP50-95 (box):  {metrics['box']['mAP50-95']:.4f}")
    print(f"[INFO] mAP50-95 (pose): {metrics['pose']['mAP50-95']:.4f}")
    print(f"[INFO] 输出目录: {summary['save_dir']}")
    print(f"[INFO] 最佳权重: {summary['best']}")
    print(f"[INFO] 验证示例: python val_pose.py --model {summary['best']} --data {args.data}")
    print(f"[INFO] 推理示例: python predict_pose.py --model {summary['best']} --source your_image.jpg")
    if args.result_json:
        Path(args.result_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[INFO] 结果已写入: {args.result_json}")


if __name__ == "__main__":
    # Windows 多进程兼容
    main()
