"""
labelme → YOLO-Pose 标签转换脚本
================================

labelme 标注约定 (每张图片旁边一个同名 .json):
  - 目标框: shape_type=rectangle, label=类别名   (CUT / ITO_REMOVE / Line_Point)
  - 关键点: shape_type=point,     label=关键点名 (HeadCenter / TailCenter / Center)
  - 同一个目标的框和它的关键点填相同的 group_id, 同一张图内不同目标的 group_id 不能重复

输出 Ultralytics YOLO-Pose 数据集:
  <dst>/
  ├── data.yaml              # 训练配置, 直接传给 train_pose.py --data
  ├── convert.log            # 转换告警明细
  ├── dataset_summary.json   # 转换统计
  ├── Train/images  Train/labels
  └── Val/images    Val/labels

使用:
    python scripts/labelme2yolo_pose.py --src D:/DATA/T6T7/Array/Image_Verify/50_X/Images2 D:/DATA/T6T7/Array/Image_Verify/50_X/Images3 --dst datasets/ito_pose
    python scripts/labelme2yolo_pose.py --src data/batch1 data/batch2 --dst datasets/ito_pose --val-ratio 0.2 --overwrite
    python scripts/labelme2yolo_pose.py --src data --recursive --dst datasets/ito_pose --schema CUT:HeadCenter,TailCenter Line_Point:Center
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
BOX_SHAPES = {"rectangle", "polygon", "rotation"}  # 多边形 / 旋转框取外接矩形
GENERATED = ("Train", "Val", "data.yaml", "convert.log", "dataset_summary.json")

# 类别 → 该类别的关键点名 (按关键点槽位顺序). 类别 id 按书写顺序为 0, 1, 2 ...
# 所有类别共用 kpt_shape=[最多关键点数, 3], 某类别用不到的槽位写 0 0 0 (不可见, 不参与关键点损失)
DEFAULT_SCHEMA = {
    "CUT": ["HeadCenter", "TailCenter"],
    "ITO_REMOVE": ["HeadCenter", "TailCenter"],
    "Line_Point": ["Center"],
}


def parse_schema(items: list[str]) -> dict[str, list[str]]:
    """解析 --schema 参数, 如 ["CUT:HeadCenter,TailCenter", "Line_Point:Center"]."""
    schema: dict[str, list[str]] = {}
    for item in items:
        cls, sep, kpts = item.partition(":")
        if not sep or not cls.strip():
            raise ValueError(f"--schema 格式应为 类别名:关键点1,关键点2, 实际为 {item!r}")
        schema[cls.strip()] = [k.strip() for k in kpts.split(",") if k.strip()]
    return schema


def load_labelme(json_path: Path) -> dict | None:
    """读取 labelme json, 不是 labelme 格式时返回 None."""
    raw = json_path.read_bytes()
    for encoding in ("utf-8-sig", "gbk"):  # 老版本 labelme 在中文 Windows 上可能按 GBK 保存
        try:
            ann = json.loads(raw.decode(encoding))
            break
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    else:
        return None
    return ann if isinstance(ann, dict) and isinstance(ann.get("shapes"), list) else None


def find_image(json_path: Path, ann: dict) -> Path | None:
    """按 imagePath → 同目录同名文件 → json 同名图片 的顺序查找标注对应的图片."""
    image_path = str(ann.get("imagePath") or "").replace("\\", "/")
    candidates = []
    if image_path:
        candidates += [json_path.parent / image_path, json_path.parent / Path(image_path).name]
    candidates += [json_path.with_suffix(ext) for ext in IMG_EXTS + tuple(e.upper() for e in IMG_EXTS)]
    return next((p for p in candidates if p.is_file()), None)


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert_annotation(ann: dict, schema: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    """把一份 labelme 标注转成 YOLO-Pose 标签行.

    Args:
        ann: labelme json 内容, 需含 shapes / imageWidth / imageHeight.
        schema: 类别 → 关键点名列表, 见 DEFAULT_SCHEMA.

    Returns:
        (lines, warnings). 每个目标一行 "cls cx cy w h x1 y1 v1 x2 y2 v2 ...", 坐标按图像宽高归一化到 [0, 1],
        v=2 表示已标注可见, 0 0 0 表示该关键点不存在.
    """
    w, h = float(ann["imageWidth"]), float(ann["imageHeight"])
    classes = list(schema)
    nkpt = max(len(k) for k in schema.values())
    all_kpt_names = {k for kpts in schema.values() for k in kpts}
    warnings: list[str] = []
    boxes: list[tuple[str, object, float, float, float, float]] = []  # (类别, group_id, x1, y1, x2, y2), 保持标注顺序
    points: dict[object, dict[str, tuple[float, float]]] = defaultdict(dict)  # group_id → {关键点名: (x, y)}

    for shape in ann["shapes"]:
        label, gid = str(shape.get("label", "")).strip(), shape.get("group_id")
        stype, pts = shape.get("shape_type") or "polygon", shape.get("points") or []
        tag = f"{label}(group_id={gid})"
        if stype == "point" and pts:
            if label not in all_kpt_names:
                hint = ", 关键点的 label 应填关键点名而不是类别名" if label in schema else ""
                warnings.append(f"{tag}: 未知关键点名, 已忽略{hint}")
            elif gid is None:
                warnings.append(f"{tag}: 关键点缺少 group_id, 无法归属到目标框, 已忽略")
            elif label in points[gid]:
                warnings.append(f"{tag}: 同一 group_id 下关键点重复, 只保留第一个")
            else:
                points[gid][label] = (float(pts[0][0]), float(pts[0][1]))
        elif stype in BOX_SHAPES and len(pts) >= 2:
            if label not in schema:
                warnings.append(f"{tag}: 未知类别, 已忽略")
                continue
            xs, ys = [float(p[0]) for p in pts], [float(p[1]) for p in pts]
            x1, y1, x2, y2 = max(min(xs), 0.0), max(min(ys), 0.0), min(max(xs), w), min(max(ys), h)
            if x2 - x1 < 1 or y2 - y1 < 1:
                warnings.append(f"{tag}: 目标框面积为 0 或在图像外, 已忽略")
                continue
            boxes.append((label, gid, x1, y1, x2, y2))
        else:
            warnings.append(f"{tag}: 不支持的 shape_type={stype}, 已忽略")

    box_count = Counter(gid for _, gid, *_ in boxes)
    lines = []
    for label, gid, x1, y1, x2, y2 in boxes:
        tag = f"{label}(group_id={gid})"
        kpt_names = schema[label]
        kpts = [(0.0, 0.0, 0.0)] * nkpt
        if gid is None:
            if kpt_names:
                warnings.append(f"{tag}: 目标框缺少 group_id, 关键点按不可见写入")
        elif box_count[gid] > 1:
            warnings.append(f"{tag}: 该 group_id 下有 {box_count[gid]} 个目标框, 无法判断关键点归属, 关键点按不可见写入")
        else:
            group = points.get(gid, {})
            for name in sorted(set(group) - set(kpt_names)):
                warnings.append(f"{tag}: {label} 不应有关键点 {name}, 已忽略")
            for slot, name in enumerate(kpt_names):
                if name not in group:
                    warnings.append(f"{tag}: 缺少关键点 {name}, 按不可见写入")
                    continue
                px, py = group[name]
                if not (x1 - 2 <= px <= x2 + 2 and y1 - 2 <= py <= y2 + 2):
                    warnings.append(f"{tag}: 关键点 {name} ({px:.1f}, {py:.1f}) 不在目标框内, 请确认 group_id 是否填错")
                kpts[slot] = (min(max(px / w, 0.0), 1.0), min(max(py / h, 0.0), 1.0), 2.0)
        values = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h, *(v for kp in kpts for v in kp)]
        lines.append(" ".join([str(classes.index(label)), *(f"{v:.6f}" for v in values)]))

    for gid, group in points.items():
        if gid not in box_count:
            warnings.append(f"group_id={gid}: 关键点 {sorted(group)} 找不到同 group_id 的目标框, 已忽略")
    return lines, warnings


def _yaml_str(s: str) -> str:
    return s if re.fullmatch(r"[A-Za-z0-9_.\-]+", s) else json.dumps(s, ensure_ascii=False)


def write_data_yaml(path: Path, schema: dict[str, list[str]], has_val: bool) -> None:
    nkpt = max(len(k) for k in schema.values())
    names = "\n".join(f"  {i}: {_yaml_str(c)}" for i, c in enumerate(schema))
    kpt_names = "\n".join(f"  {i}: [{', '.join(map(_yaml_str, k))}]" for i, k in enumerate(schema.values()))
    text = f"""# YOLO-Pose 数据集配置 (由 scripts/labelme2yolo_pose.py 自动生成)
# 不写 path: Ultralytics 以本文件所在目录为数据集根目录, 整个目录可直接拷贝到其他机器使用
train: Train/images
val: {"Val" if has_val else "Train"}/images

names:
{names}

# 每个目标 {nkpt} 个关键点, 每点 (x, y, visible)
kpt_shape: [{nkpt}, 3]

# 每个类别的关键点名 (按槽位顺序), 训练时写入权重, predict_pose.py 输出关键点名时使用
kpt_names:
{kpt_names}

# 不写 flip_idx: HeadCenter/TailCenter 按 "上→下 / 左→右" 定义, 任何翻转都会破坏这个约定.
# 缺少 flip_idx 时 Ultralytics 会自动关闭 fliplr / flipud 增强.
"""
    path.write_text(text, encoding="utf-8")


def convert(
    src_dirs: list[str | Path],
    dst: str | Path,
    schema: dict[str, list[str]] | None = None,
    val_ratio: float = 0.2,
    seed: int = 42,
    recursive: bool = False,
    overwrite: bool = False,
) -> dict:
    """把一个或多个 labelme 标注目录转换成 YOLO-Pose 数据集, 返回统计信息.

    Args:
        src_dirs: labelme 标注目录列表, 每个目录下是图片和同名 .json.
        dst: 输出数据集目录.
        schema: 类别 → 关键点名列表, 默认 DEFAULT_SCHEMA. 类别 id 按顺序编号, 必须与模型训练时一致.
        val_ratio: 验证集比例, 0 表示不划分 (验证集 = 训练集).
        seed: 划分随机种子, 相同输入 + 相同种子得到相同划分.
        recursive: 是否递归扫描子目录.
        overwrite: dst 已有转换结果时是否覆盖 (只删除本脚本生成的文件).
    """
    schema = schema or DEFAULT_SCHEMA
    nkpt = max((len(k) for k in schema.values()), default=0)
    if nkpt == 0:
        raise ValueError("schema 中没有任何关键点, 不是位姿 (pose) 数据集")
    if not 0 <= val_ratio < 1:
        raise ValueError(f"val_ratio 需在 [0, 1) 内, 实际为 {val_ratio}")

    dst = Path(dst).resolve()
    existing = [dst / name for name in GENERATED if (dst / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"输出目录已有转换结果: {dst}, 如需覆盖请加 --overwrite")
    for p in existing:
        shutil.rmtree(p) if p.is_dir() else p.unlink()

    log: list[str] = []
    samples: list[tuple[Path, str, list[str]]] = []  # (图片, 输出文件名, 标签行)
    seen_md5: dict[str, Path] = {}
    seen_stems: set[str] = set()
    skipped = 0
    for src in map(Path, src_dirs):
        if not src.is_dir():
            raise FileNotFoundError(f"找不到标注目录: {src}")
        for json_path in sorted(src.rglob("*.json") if recursive else src.glob("*.json")):
            ann = load_labelme(json_path)
            image_path = find_image(json_path, ann) if ann else None
            if ann is None or image_path is None:
                reason = "不是 labelme 标注文件" if ann is None else f"找不到对应图片 (imagePath={ann.get('imagePath')})"
                log.append(f"[跳过] {json_path}: {reason}")
                skipped += 1
                continue
            md5 = file_md5(image_path)
            if md5 in seen_md5:
                log.append(f"[跳过] {json_path}: 图片与 {seen_md5[md5]} 内容相同, 视为重复样本")
                skipped += 1
                continue

            with Image.open(image_path) as im:
                real_size = im.size
            json_size = (ann.get("imageWidth"), ann.get("imageHeight"))
            if None in json_size:
                ann["imageWidth"], ann["imageHeight"] = real_size
            elif tuple(json_size) != real_size:
                log.append(f"[告警] {json_path}: json 记录尺寸 {json_size} 与图片实际尺寸 {real_size} 不一致, 按 json 尺寸归一化")

            lines, warnings = convert_annotation(ann, schema)
            log.extend(f"[告警] {json_path}: {msg}" for msg in warnings)
            if not lines and ann["shapes"]:
                log.append(f"[跳过] {json_path}: 没有可用的目标框")
                skipped += 1
                continue

            out_name = image_path.name
            if image_path.stem in seen_stems:  # 不同目录下同名但内容不同的图片, 加目录名前缀
                out_name = f"{json_path.parent.name}__{image_path.name}"
                log.append(f"[告警] {json_path}: 文件名与已有样本重名, 输出改名为 {out_name}")
            seen_md5[md5] = json_path
            seen_stems.add(Path(out_name).stem)
            samples.append((image_path, out_name, lines))

    if not samples:
        raise RuntimeError(f"没有可转换的样本, 请检查 --src 目录与 {dst / 'convert.log'}")

    # 按图片随机划分 train / val
    order = list(range(len(samples)))
    random.Random(seed).shuffle(order)
    n_val = min(max(1, round(len(samples) * val_ratio)), len(samples) - 1) if val_ratio > 0 and len(samples) > 1 else 0
    val_idx = set(order[:n_val])
    if n_val == 0:
        log.append("[告警] 未划分验证集, 验证集与训练集相同, 验证指标会偏乐观")

    instances: Counter = Counter()
    no_kpt = 0
    classes = list(schema)
    for i, (image_path, out_name, lines) in enumerate(samples):
        split = "Val" if i in val_idx else "Train"
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        (dst / split / "labels").mkdir(parents=True, exist_ok=True)
        # 不保留原文件时间戳: 带旧时间戳的副本会被按文件年龄清理的临时目录 (平台工作目录 / %TEMP%) 提前删除
        shutil.copyfile(image_path, dst / split / "images" / out_name)
        with open(dst / split / "labels" / f"{Path(out_name).stem}.txt", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(f"{line}\n" for line in lines)
        for line in lines:
            values = line.split()
            instances[classes[int(values[0])]] += 1
            no_kpt += all(float(v) == 0 for v in values[7::3])
    (dst / "Val").mkdir(exist_ok=True)  # 未划分验证集时保持目录结构一致

    write_data_yaml(dst / "data.yaml", schema, has_val=n_val > 0)
    n_warn = sum(line.startswith("[告警]") for line in log)
    (dst / "convert.log").write_text("\n".join(log) + "\n" if log else "(无告警)\n", encoding="utf-8")

    summary = {
        "dst": str(dst),
        "data_yaml": str(dst / "data.yaml"),
        "classes": classes,
        "kpt_shape": [nkpt, 3],
        "images": {"train": len(samples) - n_val, "val": n_val},
        "background_images": sum(not lines for *_, lines in samples),
        "instances": {c: instances[c] for c in classes},
        "instances_without_kpts": no_kpt,
        "skipped_files": skipped,
        "warnings": n_warn,
    }
    (dst / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="labelme 标注 → YOLO-Pose 数据集")
    parser.add_argument("--src", nargs="+", required=True, help="labelme 标注目录 (图片 + 同名 json), 可传多个")
    parser.add_argument("--dst", required=True, help="输出数据集目录")
    parser.add_argument("--schema", nargs="+", default=None,
                        help="类别与关键点定义, 格式 类别:关键点1,关键点2, 按类别 id 顺序书写. "
                             "默认 CUT:HeadCenter,TailCenter ITO_REMOVE:HeadCenter,TailCenter Line_Point:Center")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例, 0 表示不划分")
    parser.add_argument("--seed", type=int, default=42, help="train/val 划分随机种子")
    parser.add_argument("--recursive", action="store_true", help="递归扫描 --src 的子目录")
    parser.add_argument("--overwrite", action="store_true", help="覆盖 --dst 中已有的转换结果")
    args = parser.parse_args()

    summary = convert(
        src_dirs=args.src,
        dst=args.dst,
        schema=parse_schema(args.schema) if args.schema else None,
        val_ratio=args.val_ratio,
        seed=args.seed,
        recursive=args.recursive,
        overwrite=args.overwrite,
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["warnings"] or summary["skipped_files"]:
        print(f"[WARN] {summary['warnings']} 条告警, {summary['skipped_files']} 个文件被跳过, 详见 {Path(summary['dst']) / 'convert.log'}")
    if summary["instances_without_kpts"]:
        print(f"[WARN] {summary['instances_without_kpts']} 个目标没有任何关键点, 请检查标注规范 (关键点名 / group_id)")
    print(f"[INFO] 训练: python train_pose.py --data {summary['data_yaml']}")


if __name__ == "__main__":
    main()
