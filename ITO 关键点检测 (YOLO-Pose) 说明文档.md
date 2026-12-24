# ITO 关键点检测 (YOLO-Pose) 说明文档

## 1. 整体流程与文件清单

```
labelme 标注 (图片 + 同名 .json)
      │  scripts/labelme2yolo_pose.py    格式转换 + train/val 划分 + 生成 data.yaml
      ▼
YOLO-Pose 数据集 (Train/  Val/  data.yaml)
      │  train_pose.py                   训练, 产出 best.pt / last.pt
      ▼
权重 best.pt ──► val_pose.py             验证: 框 / 关键点指标 + 关键点像素误差
      ├───────► predict_pose.py          预测: 每个目标的类别、置信度、框、关键点
      └───────► export_pose.py           导出 ONNX / TensorRT 等部署格式
```

| 文件 | 功能 | Python 接口 | 命令行结果文件 |
|---|---|---|---|
| [scripts/labelme2yolo_pose.py](scripts/labelme2yolo_pose.py) | labelme → YOLO-Pose 数据集 | `convert(...)` | `<dst>/dataset_summary.json`、`<dst>/convert.log` |
| [train_pose.py](train_pose.py) | 训练 | `train(...)` | `--result-json` |
| [val_pose.py](val_pose.py) | 验证 | `validate(...)` | `--result-json` |
| [predict_pose.py](predict_pose.py) | 预测 | `predict(...)` | `--result-json` |
| [export_pose.py](export_pose.py) | 导出 (已有脚本) | — | 控制台打印导出路径 |

平台可以用两种方式集成:

- **Python 调用 (推荐)**: import 上表中的函数, 返回值都是可直接 `json.dumps` 的字典.
- **命令行子进程**: 每个脚本都支持 `--result-json <路径>`, 平台读取该 JSON 文件即可. 不要解析 stdout: Ultralytics 日志量大, 且 Windows 下中文输出有编码问题.

---

## 2. 运行环境

- Python ≥ 3.8. GPU 训练需要 CUDA 版 PyTorch; 各脚本的 `device` 参数留空时自动选择 (有 GPU 用 GPU, 否则 CPU).
- 依赖: 在仓库根目录执行 `pip install -e .`, 安装本仓库及其全部依赖.
  - **polars 必须安装**: 训练每轮保存权重时会用到, 缺少时报 `ModuleNotFoundError: No module named 'polars'` (验证和预测不需要). 当前这台 Windows 机器就缺 `polars` 和 `ultralytics-thop`, 需要安装后才能训练.
- 这台机器上本仓库没有 pip 安装, `import ultralytics` 依赖 "仓库根目录在 `sys.path` 里". 在仓库根目录直接运行 `python train_pose.py` 没问题; 平台从别的目录 import 时, 需要把仓库根目录加入 `sys.path` / `PYTHONPATH`, 或执行上面的 `pip install -e .`.
- 预训练权重 `yolo26n-pose.pt`、`yolo26s-pose.pt` 已放在仓库根目录, 训练不需要联网.
- 生产环境建议设置两个环境变量:
  - `YOLO_AUTOINSTALL=false`: 禁止 Ultralytics 在缺包时自动 `pip install` (例如导出 ONNX 时缺 onnxslim).
  - `PYTHONUTF8=1`: 平台需要采集 stdout 时设置, 避免中文日志在 Windows 上按 GBK 输出导致乱码.

---

## 3. 标注规范与格式转换 (labelme → YOLO-Pose)

Ultralytics 只能读取 YOLO 格式的标签, labelme 标注需要先用 `scripts/labelme2yolo_pose.py` 转换.

### 3.1 labelme 标注规范 (标注人员请遵守)

每张图片保存一个同名 `.json` (labelme 默认行为). 对每个目标:

1. 用 **矩形 (Create Rectangle)** 框出目标, label 填 **类别名**: `CUT` / `ITO_REMOVE` / `Line_Point`.
2. 用 **点 (Create Point)** 标关键点, label 填 **关键点名**:

   | 类别 | 关键点 |
   |---|---|
   | CUT | `HeadCenter`、`TailCenter` |
   | ITO_REMOVE | `HeadCenter`、`TailCenter` |
   | Line_Point | `Center` (只有一个点) |

3. 同一目标的矩形和它的点填 **相同的 group_id**; 同一张图里不同目标的 group_id 不能重复 (依次填 1、2、3 … 即可).
4. **Head / Tail 方向约定**: 竖直目标 Head 在上、Tail 在下; 水平目标 Head 在左、Tail 在右. 现有训练数据中 200 个 CUT / ITO_REMOVE 目标全部遵守这一约定, 新标注必须保持一致.
5. 没有目标的图片 (负样本) 也要保存一个 shapes 为空的 json (labelme 打开图片后直接保存), 否则转换脚本不会收录它.

### 3.2 labelme 标签格式示例

摘自 `50_X/Images3/20260618_090143_233_NEW_INSPECTION_REQ.json` (保留一个 ITO_REMOVE 和一个 Line_Point, 删去了无关字段, 坐标保留 3 位小数):

```json
{
  "version": "5.5.0",
  "shapes": [
    {"label": "ITO_REMOVE", "shape_type": "rectangle", "group_id": 1,
     "points": [[332.842, 430.526], [430.737, 715.789]]},
    {"label": "HeadCenter", "shape_type": "point", "group_id": 1, "points": [[382.316, 481.053]]},
    {"label": "TailCenter", "shape_type": "point", "group_id": 1, "points": [[380.476, 662.857]]},

    {"label": "Line_Point", "shape_type": "rectangle", "group_id": 4,
     "points": [[559.158, 534.737], [624.421, 554.737]]},
    {"label": "Center", "shape_type": "point", "group_id": 4, "points": [[590.476, 543.810]]}
  ],
  "imagePath": "20260618_090143_233_NEW_INSPECTION_REQ.jpg",
  "imageHeight": 1032,
  "imageWidth": 1032,
  "imageData": "<base64 编码的图片, 转换时不使用>"
}
```

| 字段 | 含义 |
|---|---|
| `shapes` | 全部标注形状. 顺序无关, 框和点靠 `group_id` 关联 |
| `label` | 矩形填类别名, 点填关键点名 |
| `shape_type` | `rectangle` 矩形 / `point` 点 |
| `points` | 像素坐标 `[x, y]`, 原点在图片左上角. 矩形为两个对角点 (顺序任意), 点只有一个坐标 |
| `group_id` | 把同一目标的矩形和点关联起来 |
| `imagePath` | 图片文件名 (相对 json 所在目录) |
| `imageWidth` / `imageHeight` | 图片宽高, 转换时用于坐标归一化 |
| `imageData` | 内嵌的图片 base64, 转换时忽略 |

### 3.3 YOLO-Pose 标签格式示例

上面的图片转换后得到 `labels/20260618_090143_233_NEW_INSPECTION_REQ.txt`. 每行一个目标 (该文件共 4 行, 下面两行对应 §3.2 中的两个目标):

```
1 0.369951 0.555386 0.094859 0.276418 0.370461 0.466136 2.000000 0.368678 0.642303 2.000000
2 0.573439 0.527846 0.063239 0.019380 0.572167 0.526947 2.000000 0.000000 0.000000 0.000000
```

| 列 | 含义 | 第 1 行的值 |
|---|---|---|
| 1 | 类别 id: 0=CUT, 1=ITO_REMOVE, 2=Line_Point | `1` |
| 2–3 | 框中心 `cx cy`, 除以图片宽 / 高, 范围 0~1 | `0.369951 0.555386` |
| 4–5 | 框宽高 `w h`, 除以图片宽 / 高 | `0.094859 0.276418` |
| 6–8 | 关键点槽位 1: `x y v` (CUT / ITO_REMOVE 为 HeadCenter, Line_Point 为 Center) | `0.370461 0.466136 2` |
| 9–11 | 关键点槽位 2: `x y v` (TailCenter) | `0.368678 0.642303 2` |

`v` (可见性): `2` = 已标注可见; `1` = 已标注但被遮挡 (labelme 没有这个概念, 转换脚本不会生成); `0` = 不存在, 此时 x、y 也写 0, 训练时不参与关键点位置损失. Line_Point 只有一个关键点, 第 2 个槽位固定为 `0 0 0`.

类别名、关键点个数等数据集级信息写在 `data.yaml` 中, 见 §3.6.

### 3.4 两种格式对比

| 对比项 | labelme | YOLO-Pose |
|---|---|---|
| 文件 | 每张图一个 `.json`, 与图片放在一起 | 每张图一个同名 `.txt`, 放在与 `images/` 平行的 `labels/` 目录 |
| 类别 | 字符串 (`label`) | 整数 id, 对应 `data.yaml` 中的 `names` |
| 坐标 | 绝对像素坐标 | 除以图片宽 / 高, 归一化到 0~1 |
| 框 | 两个对角点 `[x1, y1]`、`[x2, y2]` | 中心点 + 宽高 `cx cy w h` |
| 关键点归属 | 独立的 point 形状, 用 `group_id` 关联到框 | 与框写在同一行 |
| 关键点身份 | 点的 label (`HeadCenter` / `TailCenter` / `Center`) | 在行内的位置 (槽位 1 / 槽位 2) |
| 缺失的关键点 | 不画 | 写 `0 0 0` |
| 可见性 | 无 | 每个点一个 `v` (0 / 1 / 2) |
| 图像尺寸 | 记录在 json 中 | 不记录 (坐标已归一化) |
| 图片数据 | 可内嵌 (`imageData`) | 不包含, 图片单独存放 |
| 数据集配置 | 无 | `data.yaml`: 划分路径、类别名、`kpt_shape`、`kpt_names` |

### 3.5 转换计算示例

以 §3.2 中的 ITO_REMOVE (group_id=1) 为例, 图片大小 1032×1032:

| 输出 | 计算 | 结果 |
|---|---|---|
| 类别 id | ITO_REMOVE 在类别列表中的序号 | `1` |
| cx | (332.842 + 430.737) / 2 / 1032 | `0.369951` |
| cy | (430.526 + 715.789) / 2 / 1032 | `0.555386` |
| w | (430.737 − 332.842) / 1032 | `0.094859` |
| h | (715.789 − 430.526) / 1032 | `0.276418` |
| 槽位 1 | HeadCenter: 382.316 / 1032, 481.053 / 1032, v=2 | `0.370461 0.466136 2` |
| 槽位 2 | TailCenter: 380.476 / 1032, 662.857 / 1032, v=2 | `0.368678 0.642303 2` |

Line_Point (group_id=4) 的 `Center` 写入槽位 1, 槽位 2 写 `0 0 0`.

表中坐标是保留 3 位小数后的值; 脚本按 json 中的完整精度计算, 用表中数值手算时第 6 位小数可能差 1.

### 3.6 转换脚本 scripts/labelme2yolo_pose.py

**命令行** (在仓库根目录执行):

```bash
# 转换仓库自带的 labelme 测试数据 (§3.8). 仓库中已有这条命令的结果, 再次执行需加 --overwrite
python scripts/labelme2yolo_pose.py --src datasets/ito_pose_50x_labelme --dst datasets/ito_pose_50x

# 多个标注目录合并转换
python scripts/labelme2yolo_pose.py --src D:/labelme/batch1 D:/labelme/batch2 --dst datasets/my_pose
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--src` | 必填 | labelme 标注目录 (图片和同名 json 放在一起), 可以传多个 |
| `--dst` | 必填 | 输出数据集目录 |
| `--schema` | `CUT:HeadCenter,TailCenter ITO_REMOVE:HeadCenter,TailCenter Line_Point:Center` | 类别与关键点定义, 格式 `类别:关键点1,关键点2`. **书写顺序就是类别 id**, 必须与模型训练时一致; 关键点顺序就是槽位顺序 |
| `--val-ratio` | `0.2` | 验证集比例 (按图片划分). `0` 表示不划分, 验证集 = 训练集 |
| `--seed` | `42` | 划分随机种子, 输入和种子相同时划分结果相同 |
| `--recursive` | 关闭 | 递归扫描 `--src` 的子目录 |
| `--overwrite` | 关闭 | `--dst` 已有转换结果时覆盖. 只删除脚本生成的 `Train/`、`Val/`、`data.yaml`、`convert.log`、`dataset_summary.json` |

**Python 调用** (在仓库根目录下):

```python
from scripts.labelme2yolo_pose import convert

summary = convert(
    src_dirs=["datasets/ito_pose_50x_labelme"],   # 可传多个目录
    dst="datasets/ito_pose_50x",
    val_ratio=0.2,
    overwrite=True,
    # schema={"CUT": ["HeadCenter", "TailCenter"], ...},  # 默认即本项目的类别定义
)
```

**生成的 data.yaml** (省略注释):

```yaml
train: Train/images
val: Val/images

names:
  0: CUT
  1: ITO_REMOVE
  2: Line_Point

kpt_shape: [2, 3] # [关键点个数， 每个关键点维度]

kpt_names:
  0: [HeadCenter, TailCenter]
  1: [HeadCenter, TailCenter]
  2: [Center]
```

data.yaml修改点:

- **不写 `path`**: Ultralytics 会以 data.yaml 所在目录作为数据集根目录, 整个目录可以直接在 Windows 和 Linux 训练服务器之间拷贝. 旧 yaml 中写死的 `/data2/autorepair/...` 路径在其他机器上无法使用.
- **增加 `kpt_names`**: 训练时写入权重, `predict_pose.py` 据此输出关键点名; Line_Point 只输出 `Center`.
- **不写 `flip_idx`**: Ultralytics 在缺少 `flip_idx` 时会自动关闭翻转增强. 翻转会破坏 Head/Tail 约定, 见 §9.1.



### 3.7 仓库内附带的测试数据

为方便业务测试, 50_X 中符合规范的标注已拷贝到仓库的 `datasets/` 下, 不依赖 `D:/DATA` 路径:

```
datasets/
├── ito_pose_50x_labelme/          # labelme 原始标注: 11 张 jpg + 11 个同名 json
└── ito_pose_50x/                  # 由上面转换得到的 YOLO-Pose 数据集
    ├── data.yaml
    ├── convert.log                # (无告警)
    ├── dataset_summary.json
    ├── Train/images  Train/labels # 9 张
    └── Val/images    Val/labels   # 2 张
```

**快速测试** (在仓库根目录执行; 训练需要已安装 polars, 见 §2):

```bash
# 1. 转换: 图片、标签、划分与仓库中已有的完全相同 (dataset_summary.json 里的绝对路径随仓库位置变化)
python scripts/labelme2yolo_pose.py --src datasets/ito_pose_50x_labelme --dst datasets/ito_pose_50x --overwrite

# 2. 训练: 只为跑通流程, 轮数可以设小
python train_pose.py --data datasets/ito_pose_50x/data.yaml --epochs 10 --name test_50x --result-json test_50x_train.json

# 3. 验证: best.pt 路径以训练输出 (test_50x_train.json 中的 best) 为准, 同名目录已存在时会自动改名
python val_pose.py --model runs/pose/test_50x/weights/best.pt --data datasets/ito_pose_50x/data.yaml --result-json test_50x_val.json

# 4. 预测
python predict_pose.py --model runs/pose/test_50x/weights/best.pt --source datasets/ito_pose_50x/Val/images --save --result-json test_50x_pred.json
```

---

## 4. 训练接口 train_pose.py

### 4.1 命令行

```bash
# 使用转换得到的数据集训练
python train_pose.py --data datasets/ito_pose_50x/data.yaml

# 平台常用: 指定 GPU、任务名, 结果写入 JSON
python train_pose.py --data datasets/ito_pose_50x/data.yaml --model yolo26s-pose.pt --epochs 300 --batch 8 --device 0 --name job_001 --result-json job_001_train.json

# 断点续训: --model 指向中断任务的 last.pt
python train_pose.py --resume --model runs/pose/job_001/weights/last.pt
```

### 4.2 参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | `yolo26s-pose.pt` | 预训练权重. n / s / m / l / x 规模依次变大, 精度更高、速度更慢. 断点续训时填中断任务的 `last.pt` |
| `--data` | `TEST_DATA_POSE/data.yaml` | 数据集配置, 一般用转换脚本生成的 data.yaml |
| `--epochs` | `300` | 训练轮数 |
| `--imgsz` | `640` | 输入边长: 图片等比缩放到长边为该值后补边成正方形. **训练、验证、预测、导出必须一致** |
| `--batch` | `2` | 批大小. `-1` 表示按 GPU 显存自动选择 (仅 GPU) |
| `--device` | 空 | 留空自动选择; 可填 `0`、`0,1` (多卡)、`cpu` |
| `--workers` | `1` | 数据加载进程数 |
| `--project` | `runs/pose` | 输出根目录 |
| `--name` | `ito_pose` | 任务名, 输出到 `<project>/<name>`. 同名目录已存在且未加 `--exist_ok` 时自动递增为 `ito_pose2`、`ito_pose3` … |
| `--patience` | `50` | 早停: 连续 N 轮验证指标没有提升则提前结束. `0` 关闭 |
| `--lr0` | `1e-3` | 初始学习率. 注意: Ultralytics 默认 `optimizer=auto`, 会自动选择优化器和学习率并忽略 lr0 (训练日志中有提示). 需要固定学习率时, 通过 Python 接口传 `optimizer="SGD"` 或 `"AdamW"` |
| `--lrf` | `1e-2` | 最终学习率 = 初始学习率 × lrf |
| `--degrees` | `0.0` | 随机旋转增强角度 (±度). 工业对位场景建议保持 0 |
| `--fliplr` | `0.0` | 水平翻转概率. **保持 0**, 原因见 §9.1 |
| `--mosaic` | `1.0` | Mosaic 增强概率 (4 张图拼成 1 张) |
| `--close_mosaic` | `10` | 最后 N 轮关闭 Mosaic |
| `--resume` | 关闭 | 断点续训, 必须同时用 `--model` 指向中断任务的 `weights/last.pt`. 只加 `--resume` 而 `--model` 仍是预训练权重时, Ultralytics 只打印警告并重新开始训练 |
| `--exist_ok` | 关闭 | 允许写入已存在的同名任务目录 |
| `--result-json` | 无 | 训练结束后把返回值 (§4.4) 写入该 JSON 文件 |

脚本固定使用 `seed=42`, 并保存训练曲线等图片 (`plots=True`); 这两项可通过 Python 接口覆盖.

### 4.3 Python 接口

```python
from train_pose import train


def report(info: dict) -> None:            # 每个 epoch 验证完成后调用一次
    print(f"{info['epoch']}/{info['epochs']}", info["metrics/mAP50-95(P)"])


summary = train(
    data="datasets/ito_pose_50x/data.yaml",
    epochs=300,
    batch=8,
    device="0",
    project="/data/jobs/job_001",
    name="train",
    exist_ok=True,
    on_epoch_end=report,
    should_stop=lambda: job_is_cancelled(),  # 平台"取消任务"
    cos_lr=True,                              # 其他 Ultralytics 训练参数可直接传
)
```

函数参数名就是 §4.2 的命令行参数去掉 `--` (如 `close_mosaic`、`exist_ok`), 含义相同; `--result-json` 只在命令行中提供. 另外有 3 个仅 Python 可用的参数:

| 参数 | 默认值 | 说明 |
|---|---|---|
| `on_epoch_end` | `None` | 每个 epoch 验证完成后回调一次, 参数为下方的字典, 用于平台展示进度和曲线 |
| `should_stop` | `None` | 无参函数, 每个 batch 结束时调用. 返回 `True` 时在当前 batch 后停止, 仍会验证并保存已训练的权重, 再用 best.pt 做最终验证, `train()` 正常返回 |
| `**overrides` | — | 任意 Ultralytics 训练参数, 原样传给 `model.train()`, 例如 `freeze=10`、`cos_lr=True`、`optimizer="AdamW"`、`hsv_v=0.3`、`cache=True`. 与脚本内置值同名时以传入值为准 |

`on_epoch_end` 收到的字典 (字段与 `results.csv` 的列对应; (B) 为检测框, (P) 为关键点; 数值为示例):

```json
{
  "epoch": 12, "epochs": 300,
  "train/box_loss": 1.454, "train/pose_loss": 0.222, "train/kobj_loss": 0.605,
  "train/cls_loss": 1.698, "train/dfl_loss": 0.005, "train/rle_loss": 3.257,
  "metrics/precision(B)": 0.912, "metrics/recall(B)": 0.884, "metrics/mAP50(B)": 0.931, "metrics/mAP50-95(B)": 0.712,
  "metrics/precision(P)": 0.905, "metrics/recall(P)": 0.871, "metrics/mAP50(P)": 0.924, "metrics/mAP50-95(P)": 0.654,
  "val/box_loss": 1.52, "val/pose_loss": 0.31, "val/kobj_loss": 0.58, "val/cls_loss": 1.75, "val/dfl_loss": 0.006, "val/rle_loss": 3.4,
  "lr/pg0": 0.00098, "lr/pg1": 0.00098, "lr/pg2": 0.00098
}
```

> 多卡训练 (`device="0,1"`) 时 Ultralytics 在子进程中训练, `on_epoch_end` / `should_stop` 不会生效. 这时可以轮询 `<save_dir>/results.csv` 获取进度.

### 4.4 返回值

```json
{
  "save_dir": "D:\\DATA\\T6T7\\Array\\ultralytics\\runs\\pose\\ito_pose2",
  "best": "D:\\DATA\\T6T7\\Array\\ultralytics\\runs\\pose\\ito_pose2\\weights\\best.pt",
  "last": "D:\\DATA\\T6T7\\Array\\ultralytics\\runs\\pose\\ito_pose2\\weights\\last.pt",
  "metrics": {"box": {...}, "pose": {...}, "fitness": 1.81, "per_class": [...], "speed_ms": {...}}
}
```

- `save_dir`: 实际输出目录. 同名任务会自动递增目录名, 请以返回值为准, 不要自己拼接 project/name.
- `best`: 验证集 fitness 最高的权重, 用于验证、预测、导出.
- `metrics`: best.pt 在验证集上的指标, 格式与 `validate()` 相同 (§5.3), 但不含 `kpt_error_px`. 需要关键点像素误差时, 训练后再调用一次 `validate()`.

### 4.5 输出目录

```
runs/pose/<name>/
├── weights/
│   ├── best.pt          # 验证集 fitness (box mAP50-95 + pose mAP50-95) 最高的权重
│   └── last.pt          # 最后一轮的权重, 断点续训用
├── args.yaml            # 本次训练的全部参数
├── results.csv          # 每轮损失与指标
├── results.png          # 训练曲线
├── BoxPR_curve.png、PosePR_curve.png 等   # PR / F1 曲线
├── confusion_matrix.png
├── labels.jpg           # 标注分布统计
├── train_batch*.jpg     # 增强后的训练样本
└── val_batch*_labels.jpg / val_batch*_pred.jpg   # 验证集真值 / 预测对比
```

---

## 5. 验证接口 val_pose.py

在带标注的数据集上评估模型. 训练结束后、模型上线前, 或换了新数据时使用.

### 5.1 命令行

```bash
python val_pose.py --model runs/pose/ito_pose2/weights/best.pt --data datasets/ito_pose_50x/data.yaml --result-json val_result.json

# 导出后的模型同样可以验证
python val_pose.py --model runs/pose/ito_pose2/weights/best.onnx --data datasets/ito_pose_50x/data.yaml
```

### 5.2 参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | 必填 | 待验证的权重: `.pt`, 或导出后的 `.onnx` / `.engine` 等 |
| `--data` | `TEST_DATA_POSE/data.yaml` | 数据集配置 |
| `--split` | `val` | 评估哪个划分: `val` / `test` / `train` (需在 data.yaml 中定义) |
| `--imgsz` | `640` | 输入边长, 与训练一致 |
| `--batch` | `2` | 批大小 |
| `--conf` | `0.001` | 计算 mAP 用的置信度下限. **保持 0.001**, 调高会使 mAP 偏低 |
| `--iou` | `0.7` | NMS 的 IoU 阈值. YOLO26 系列是端到端 (NMS-free) 模型, 不做 NMS, 该参数不生效; 换用 YOLO11 等需要 NMS 的模型时才起作用 |
| `--device` | 空 | 同训练 |
| `--workers` | `1` | 数据加载进程数 |
| `--project` / `--name` | `runs/pose` / `ito_pose_val` | 输出目录 (PR 曲线、混淆矩阵等) |
| `--no-plots` | — | 不保存曲线图 |
| `--no-kpt-error` | — | 不计算关键点像素误差 (该项需要对验证集额外推理一遍) |
| `--kpt-error-conf` | `0.25` | 统计像素误差时的目标置信度阈值, 建议与线上推理阈值一致 |
| `--result-json` | 无 | 把返回值写入该 JSON 文件 |

Python 接口 `validate(model, data, ...)` 的参数与命令行同名 (`plots`、`kpt_error`、`kpt_error_conf`), `**overrides` 可传其他 Ultralytics 验证参数 (如 `half=True`).

```python
from val_pose import validate

result = validate(model="runs/pose/ito_pose2/weights/best.pt", data="datasets/ito_pose_50x/data.yaml")
```

### 5.3 返回值

下面是当前模型 `runs/pose/ito_pose-4/weights/best.pt` 在 `TEST_DATA_POSE` 验证集 (5 张图) 上的实际结果, `per_class` 只保留了一项:

```json
{
  "save_dir": "D:\\DATA\\T6T7\\Array\\ultralytics\\runs\\pose\\ito_pose_val",
  "box":  {"precision": 0.9661, "recall": 0.9668, "mAP50": 0.995, "mAP50-95": 0.9292},
  "pose": {"precision": 0.9661, "recall": 0.9668, "mAP50": 0.995, "mAP50-95": 0.8827},
  "fitness": 1.812,
  "per_class": [
    {
      "class_id": 1, "class_name": "ITO_REMOVE", "images": 4, "instances": 7,
      "box":  {"precision": 0.9927, "recall": 1.0, "mAP50": 0.995, "mAP50-95": 0.979},
      "pose": {"precision": 0.9927, "recall": 1.0, "mAP50": 0.995, "mAP50-95": 0.727}
    }
  ],
  "speed_ms": {"preprocess": 1.44, "inference": 299.48, "loss": 0.0, "postprocess": 2.2},
  "kpt_error_px": {
    "CUT":        {"count": 16, "mean": 5.73,  "median": 3.2,   "p95": 19.19,  "max": 32.84},
    "ITO_REMOVE": {"count": 14, "mean": 44.61, "median": 16.97, "p95": 136.93, "max": 141.14},
    "Line_Point": {"count": 1,  "mean": 0.66,  "median": 0.66,  "p95": 0.66,   "max": 0.66},
    "all":        {"count": 31, "mean": 23.12, "median": 4.07,  "p95": 131.64, "max": 141.14}
  }
}
```

| 字段 | 含义 |
|---|---|
| `save_dir` | 输出目录 (PR 曲线、混淆矩阵等图片) |
| `box.precision` / `box.recall` | 检测框的精确率 / 召回率, 取 F1 最高的置信度下的值 |
| `box.mAP50` | IoU 阈值 0.5 时的平均精度 |
| `box.mAP50-95` | IoU 阈值 0.5~0.95 (步长 0.05) 的平均精度, 越高说明框越准 |
| `pose.*` | 含义同上, 但用 OKS (关键点相似度) 代替 IoU 判断是否命中; 本任务中偏宽松, 见 §5.4 |
| `fitness` | box mAP50-95 + pose mAP50-95, 训练时据此挑选 best.pt |
| `per_class[]` | 逐类别指标: `images` 为含该类目标的图片数, `instances` 为该类目标数. 验证集中没有出现的类别不列出 |
| `speed_ms` | 每张图的平均耗时 (毫秒): 预处理 / 推理 / 损失 / 后处理. 上例是 CPU 上且有其他任务同时运行时的数值, 仅作格式示意 |
| `kpt_error_px` | 关键点像素误差 (原图像素), 按类别统计, 外加 `all` 汇总. 只统计与真值框 IoU ≥ 0.5 且类别相同的预测目标; 漏检的目标不计入 (由 box 召回率体现). 没有任何匹配时为空字典 |
| `kpt_error_px.*.count` / `mean` / `median` / `p95` / `max` | 参与统计的关键点个数 / 平均值 / 中位数 / 95 分位数 / 最大值 |

### 5.4 指标

**pose mAP 在本任务中偏宽松, 判断关键点准不准请看 `kpt_error_px`.**

pose mAP 用 OKS 判断关键点是否命中: OKS = exp(−d² / (2 · 0.53 · 框面积 · (2σ)²)), d 为像素偏差. COCO 人体 17 点有专门标定的 σ; 自定义关键点时 Ultralytics 取 σ = 1/关键点数, 本任务为 0.5, 非常宽松. 例如一个 300×95 像素的水平 ITO_REMOVE 框, 关键点偏差 107 像素时 OKS 仍约 0.69, 在 mAP50 下记为命中.

上面的实际结果就是例子: pose mAP50 为 0.995, 但 ITO_REMOVE 关键点平均偏差 44.6 像素、p95 达 137 像素 (水平目标的两个关键点塌缩到中点, 原因见 §9.1). 平台验收模型时, 建议对 `kpt_error_px` 的 `mean` / `p95` 设置门限.

---

## 6. 预测接口 predict_pose.py

### 6.1 命令行

```bash
# 单张图片
python predict_pose.py --model runs/pose/ito_pose2/weights/best.pt --source test.jpg

# 整个目录, 保存可视化图片, 结果写 JSON
python predict_pose.py --model runs/pose/ito_pose2/weights/best.pt --source D:/images --save --result-json pred.json

# 多个文件
python predict_pose.py --model best.pt --source a.jpg b.jpg c.jpg --conf 0.5
```

### 6.2 参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | 必填 | 权重: `.pt`, 或导出后的 `.onnx` / `.engine` 等 |
| `--source` | 必填 | 图片、目录、通配符 (如 `"D:/imgs/*.jpg"`)、视频, 可以传多个 |
| `--imgsz` | `640` | 输入边长, 与训练一致 |
| `--conf` | `0.25` | 目标置信度阈值, 低于该值的目标不输出 |
| `--iou` | `0.7` | NMS 的 IoU 阈值 (重叠超过该值的同类框只保留置信度最高的). YOLO26 系列是端到端模型, 不做 NMS, 该参数不生效 (实测 0.05 / 0.7 / 0.95 输出完全相同); 换用 YOLO11 等需要 NMS 的模型时才起作用 |
| `--device` | 空 | 同训练 |
| `--max-det` | `300` | 每张图最多输出的目标数 |
| `--kpt-names` | 无 | 关键点名 (所有类别共用), 默认读取权重中记录的名称. 旧权重没有记录时可传 `HeadCenter TailCenter`, 见 §6.5 |
| `--save` | 关闭 | 保存画好框和关键点的可视化图片 |
| `--project` / `--name` | `runs/pose` / `ito_pose_predict` | 可视化图片的输出目录 |
| `--result-json` | 无 | 把返回值写入该 JSON 文件 |

### 6.3 Python 接口

```python
from ultralytics import YOLO
from predict_pose import predict

# 服务启动时加载一次模型, 每次请求复用, 避免重复加载
model = YOLO("runs/pose/ito_pose2/weights/best.pt")
# 导出模型需显式指定任务: model = YOLO("best.onnx", task="pose")

result = predict(model, "D:/images/test.jpg")       # 图片路径
result = predict(model, bgr_image)                  # 内存中的图片 (OpenCV 读出的 BGR numpy 数组)
result = predict(model, ["a.jpg", "b.jpg"], conf=0.5)
```

参数与命令行同名 (`max_det`、`kpt_names`). 与命令行的区别:

| 参数 | 说明 |
|---|---|
| `model` | 权重路径, 或已加载的 `YOLO` 对象 |
| `source` | 除路径外, 还可以是 numpy BGR 数组、PIL.Image 及其列表 |
| `kpt_names` | 列表 (所有类别共用), 或 `{类别id: [关键点名, ...]}` |
| `**overrides` | 其他 Ultralytics 推理参数, 如 `half=True`、`classes=[1]`、`verbose=False` |

一个 `YOLO` 对象不能被多个线程同时使用; 并发服务请每个线程 / 进程各自加载模型.

### 6.4 返回值

下例为用 §3.6 生成的 data.yaml 训练出的模型的输出格式 (数值取自实际预测):

```json
{
  "save_dir": null,
  "results": [
    {
      "image": "D:\\images\\20260622_092744_015_NEW_INSPECTION_REQ.jpg",
      "width": 1032,
      "height": 1032,
      "detections": [
        {
          "class_id": 1,
          "class_name": "ITO_REMOVE",
          "confidence": 0.9541,
          "box": {"x1": 175.84, "y1": 436.92, "x2": 274.58, "y2": 642.47},
          "keypoints": [
            {"name": "HeadCenter", "x": 223.39, "y": 482.88, "conf": 0.8708},
            {"name": "TailCenter", "x": 224.59, "y": 596.73, "conf": 0.8461}
          ]
        },
        {
          "class_id": 2,
          "class_name": "Line_Point",
          "confidence": 0.865,
          "box": {"x1": 218.28, "y1": 498.33, "x2": 238.32, "y2": 549.98},
          "keypoints": [
            {"name": "Center", "x": 228.16, "y": 523.43, "conf": 0.7155}
          ]
        }
      ]
    }
  ]
}
```

| 字段 | 含义 |
|---|---|
| `save_dir` | 可视化图片目录; `save=False` 时为 `null` |
| `results[]` | 每张图 (视频为每一帧) 一项 |
| `image` | 图片路径; 输入为内存图片时为 `image0.jpg` 这类占位名 |
| `width` / `height` | 原图宽高 |
| `detections[]` | 该图检测到的目标, 已按 `conf`、`max_det` 过滤 |
| `class_id` / `class_name` | 类别 |
| `confidence` | 目标置信度 (0~1) |
| `box` | 框的左上角 `(x1, y1)` 和右下角 `(x2, y2)`, 原图像素坐标 |
| `keypoints[]` | 该类别的关键点: `name` 关键点名; `x` / `y` 原图像素坐标; `conf` 关键点置信度 (0~1) |

### 6.5 注意

- 关键点坐标是模型的原始输出, 不会因为 `conf` 低而被置零. 建议把 `conf < 0.5` 的关键点视为不可信.
- 关键点名来自训练时 data.yaml 的 `kpt_names`. 用 §3.6 生成的 data.yaml 训练的模型, CUT / ITO_REMOVE 输出 HeadCenter、TailCenter, Line_Point 只输出 Center.

---

## 7. 模型导出 export_pose.py

把 `.pt` 导出为部署格式 (已有脚本, 未改动):

```bash
python export_pose.py --model runs/pose/ito_pose2/weights/best.pt --format onnx --imgsz 640
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | 一个 Linux 服务器上的路径 | 待导出的 `.pt`. **在其他机器上必须显式指定** |
| `--format` | `onnx` | `onnx` / `engine` (TensorRT) / `openvino` / `coreml` 等 |
| `--imgsz` | `640` | 输入边长, 与训练一致 |
| `--half` | 关闭 | FP16 (仅 GPU 导出 engine / onnx 时有效) |
| `--dynamic` | 关闭 | 动态 batch (ONNX) |
| `--simplify` | 开启 | 用 onnxslim 简化计算图 (脚本中该开关写成了 `store_true` + `default=True`, 命令行无法关闭). 缺 onnxslim 时 Ultralytics 会尝试自动安装; 设置了 `YOLO_AUTOINSTALL=false` 时不会安装, 需事先手动安装 |
| `--opset` | `12` | ONNX opset 版本 |
| `--batch` | `1` | 静态导出时的 batch |

导出的模型可以直接传给 `val_pose.py` / `predict_pose.py` 的 `--model`, 脚本会自动指定 `task=pose`. 类别名和 `kpt_names` 会写入导出模型的元数据, 预测时同样输出关键点名.

---



## 8. 注意事项与已知问题----水平翻转导致关键点塌缩

Head / Tail 的定义与方向有关 (竖直目标 Head 在上, 水平目标 Head 在左). 水平翻转会把水平目标的 Head 换到右边, 与标注约定矛盾. 训练时同一种外观的目标, 一半样本说 "Head 在左", 一半说 "Head 在右", 模型只能把两个点都预测在中间. `flip_idx` 无法解决: 对竖直目标需要 `[0, 1]`, 对水平目标需要 `[1, 0]`.

Ultralytics 默认的 `fliplr=0.5`, 当前模型 `ito_pose-4` 即受此影响. 在 `TEST_DATA_POSE` 上统计预测关键点间距与真值间距之比:

| 目标方向 | Head/Tail 顺序正确率 | 预测间距 / 真值间距 (中位数) |
|---|---|---|
| 竖直 (训练集 101 个) | 100% | 1.02 |
| 水平 (训练集 83 个) | 64% | **0.09** |
| 竖直 (验证集 6 个) | 100% | 0.95 |
| 水平 (验证集 9 个) | 67% | **0.03** |

即水平目标的两个关键点几乎重合在框中心.

**对照实验**: 在 `TEST_DATA_POSE` (训练 55 张 / 验证 5 张) 上训练两次, 只有 `fliplr` 不同 (其余均为 yolo26n-pose、imgsz 480、80 epochs、batch 8、seed 42, CPU 训练):

| 指标 | fliplr=0.5 (旧默认) | fliplr=0 (新默认) |
|---|---|---|
| 水平目标 Head/Tail 顺序正确 (训练集 / 验证集) | 28/31、3/5 | **51/51、8/8** |
| 水平目标 预测间距 / 真值间距, 中位数 (训练集 / 验证集) | 0.36 / 0.31 | **0.94 / 1.00** |
| 验证集关键点像素误差 mean / p95 (全部类别) | 26.1 / 90.4 | **5.4 / 13.2** |
| 验证集 ITO_REMOVE 像素误差 mean / p95 | 37.5 / 90.7 | **6.6 / 12.6** |
| 训练集关键点像素误差 mean / p95 (全部类别) | 20.2 / 102.7 | **5.4 / 14.8** |
| 验证集 pose mAP50-95 | 0.538 | **0.966** |

关闭水平翻转后, 水平目标的塌缩消失, 验证集关键点平均误差从 26.1 降到 5.4 像素. 验证集只有 5 张图, 绝对数值仅供参考, 但训练集 (300 多个关键点) 上的结论一致. 优化后的训练脚本:

- `train_pose.py` 的 `--fliplr` 默认改为 `0.0`;
- 转换脚本生成的 data.yaml 不写 `flip_idx`, 即使有人传了 `fliplr > 0`, Ultralytics 也会自动关闭翻转并给出警告;
- 也不要开启 `flipud` (上下翻转), 它会以同样的方式破坏竖直目标.
