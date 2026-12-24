# ITO 关键点 labelme 标注说明

本文说明 ITO 关键点检测数据在 labelme 里怎么标、标出来的文件是什么样，供部署星舟平台和标注数据时参考。**重点是第 1 节的 Group ID 规则。**

- 截图来自本机的 labelme 5.5.0（`E:\Labelme\Labelme.exe`）。
- 示例图片是仓库里的 `datasets/ito_pose_50x_labelme/20260618_090143_233_NEW_INSPECTION_REQ.jpg`，可以用 labelme 打开这个文件夹对照着看。
- 标注结果怎么转换、训练，见仓库根目录的 [《ITO 关键点检测 (YOLO-Pose) 说明文档》](<../ITO 关键点检测 (YOLO-Pose) 说明文档.md>)。

## 1. 最重要的规则：同一个目标，Group ID 必须相同

> **同一个目标的矩形框和它的关键点，Group ID 填同一个数字；同一张图里，不同目标用不同的数字。**

![同一张图中 4 个目标，每个目标的框和关键点用同一种颜色标出，旁边的数字是 Group ID](images/01_group_rule.png)

- 每张图里从 1 开始按目标编号（1、2、3…）即可，换一张图重新从 1 开始。
- 标注顺序不影响结果：可以标完一个目标再标下一个，也可以先画完所有框再打点，只要编号对得上。
- 转换脚本 [scripts/labelme2yolo_pose.py](../scripts/labelme2yolo_pose.py) **只靠 Group ID** 判断哪个点属于哪个框，不看点的位置，也不看标注顺序。Group ID 漏填或填错，这个目标的关键点就会被丢掉，或者配到别的目标上（见第 5 节）。

## 2. 要标什么

每个目标 = 1 个矩形框 + 它的关键点：

| 类别（框的标签） | 关键点（点的标签） | 每个目标要画的形状 |
|---|---|---|
| `CUT` | `HeadCenter`、`TailCenter` | 1 个框 + 2 个点 |
| `ITO_REMOVE` | `HeadCenter`、`TailCenter` | 1 个框 + 2 个点 |
| `Line_Point` | `Center` | 1 个框 + 1 个点 |

- 标签名区分大小写，必须和上表完全一致（`Headcenter`、`headcenter` 都是错的）。
- 框的标签填类别名，点的标签填关键点名。不要把点的标签写成 `ITO_REMOVE`。
- **Head / Tail 方向**：框高大于框宽的竖直目标，Head 在上、Tail 在下；框宽大于框高的水平目标，Head 在左、Tail 在右。现有标注数据都遵守这个约定，新数据必须保持一致。

![左：竖直目标 HeadCenter 在上；右：水平目标 HeadCenter 在左](images/02_head_tail.png)

## 3. 打开 labelme

### 3.1 推荐用启动脚本打开

本文件夹里的 `labelme_ITO.bat` 核心是下面这一行。labelme 不在 `E:\Labelme\` 时，用记事本打开它，把路径改成自己电脑上 `Labelme.exe` 的位置：

```bat
start "" "E:\Labelme\Labelme.exe" --labels CUT,ITO_REMOVE,Line_Point,HeadCenter,TailCenter,Center --nosortlabels --validatelabel exact
```

双击它打开 labelme，比直接打开多两个好处：

- 填标签的对话框里预先列出这 6 个标签名，可以直接点选；
- 输入不在列表里的标签名（比如拼错成 `Headcenter`）时会弹出 Invalid label 提示，不接受这个标签：

![标签名拼错时 labelme 弹出 Invalid label 提示](images/10_invalid_label.png)

直接双击 `Labelme.exe` 也能标，只是没有拼写检查。

### 3.2 界面

打开后点 ① **Open Dir**，选择图片所在的文件夹。

![labelme 主界面，编号对应下表](images/03_labelme_window.png)

| 编号 | 名称 | 作用 |
|---|---|---|
| ① | Open Dir | 打开图片文件夹（Ctrl+U） |
| ② | Prev Image / Next Image | 上一张 / 下一张（A / D） |
| ③ | Save | 保存（Ctrl+S），在图片旁边生成同名 `.json` |
| ④ | 画布 | 画框、打点。Ctrl + 滚轮缩放，Ctrl+F 适应窗口 |
| ⑤ | Polygon Labels | 当前图片的所有形状，一行一个，显示为「标签名 (Group ID)」。**检查 Group ID 就看这里** |
| ⑥ | File List | 文件夹里的图片，打勾的表示已经有同名 json |

右侧默认还有 Flags、Label List 两个面板，本项目用不到，截图里已经关掉（点面板右上角的 ×，View 菜单里可以重新打开）。

## 4. 标注一个目标

下面以示例图中的目标 2（水平的 ITO_REMOVE）为例。画框和打点的命令在 **Edit** 菜单里：

![Edit 菜单中的 Create Rectangle、Create Point、Edit Polygons、Edit Label](images/04_edit_menu.png)

工具栏上的 Create Polygons 是画多边形的，画框要用 Create Rectangle。

### 4.1 画框

1. 按 **Ctrl+R**（或 Edit → Create Rectangle）。
2. 在目标的一个角单击，移动鼠标到对角再单击，框住整个目标。
3. 自动弹出对话框：左边填类别名 `ITO_REMOVE`，右边 **Group ID** 填这个目标的编号（这里是 2），点 OK 或按回车。

![画框后弹出的对话框：左边是类别名，右边是 Group ID](images/05_rect_dialog.png)

### 4.2 打关键点

1. 点 **Edit → Create Point**（默认没有快捷键）。
2. 在 HeadCenter 的位置单击，弹出对话框。
3. **对话框会自动带出上一个形状的标签名（这里是 `ITO_REMOVE`），而 Group ID 每次都是空的。** 把标签改成 `HeadCenter`，Group ID 填和框一样的 2，点 OK。
4. 接着在 TailCenter 的位置单击，同样填 `TailCenter` 和 2。

![打点时弹出的对话框：沿用上一个标签名、Group ID 为空，需要改成 HeadCenter 并填 2](images/06_point_dialog.png)

Group ID 漏填基本都发生在这一步：labelme 不会记住上一次的 Group ID，每个点都要重新输入。

画完一个形状后 labelme 停在当前模式，可以连续打点；要选中、移动或删除形状时，按 Ctrl+J 回到编辑模式。

### 4.3 检查

看右侧 Polygon Labels：同一个目标的框和点，括号里的数字应该一样；后面没有括号数字的形状就是漏填了 Group ID。

![左：标好的目标 2；中：三行括号里都是 (2)；右：漏填时 HeadCenter 后面没有数字](images/07_check_list.png)

列表按标注先后排列，同一个目标的几行不一定挨在一起（3.2 节截图里就是先画完 4 个框再打的点），对照括号里的数字即可。

### 4.4 保存

- 按 Ctrl+S 保存，图片旁边会生成同名的 `.json`。也可以勾选 File → Save Automatically，每次修改后自动保存。
- 没有目标的图片如果要作为负样本参与训练，也要有一个空的 json：按 Ctrl+Shift+S（File → Save As），文件名默认就是同名 `.json`，直接点保存。图片没有任何改动时 Ctrl+S 是灰的，按了不会保存。

## 5. 为什么必须靠 Group ID

### 5.1 只看位置分不出关键点属于哪个框

ITO_REMOVE 的框里经常套着 CUT 的框，CUT 的关键点同时落在两个框里，所以转换脚本不按位置判断归属，只认 Group ID。

![ITO_REMOVE 的框里套着两个 CUT，6 个关键点都在 ITO_REMOVE 框内](images/08_nested_targets.png)

### 5.2 填错的后果

![四种情况：正确、关键点漏填、两个目标共用编号、关键点填成别的目标的编号](images/09_wrong_cases.png)

图中的"丢掉""作废"，指转换时这个关键点按"不存在"写入，训练时等于没标。转换脚本会把每个问题写进 `convert.log`（格式为 `[告警] json 路径: 标签(group_id=编号): 说明`）。常见告警和改法：

| convert.log 中的说明 | 原因 | 改法 |
|---|---|---|
| `关键点缺少 group_id, 无法归属到目标框, 已忽略` | 点没填 Group ID | 给点填上所属框的 Group ID |
| `目标框缺少 group_id, 关键点按不可见写入` | 框没填 Group ID | 给框填上 Group ID |
| `该 group_id 下有 2 个目标框, 无法判断关键点归属, 关键点按不可见写入` | 两个目标用了同一个 Group ID | 把其中一个目标的框和点改成新编号 |
| `同一 group_id 下关键点重复, 只保留第一个` | 同一编号下有两个同名的点，通常是某个点填成了别的目标的编号 | 找到填错的点，改回正确编号 |
| `关键点 HeadCenter (x, y) 不在目标框内, 请确认 group_id 是否填错` | 点的编号对应的框不包含这个点 | 同上 |
| `关键点 [...] 找不到同 group_id 的目标框, 已忽略` | 点的编号在这张图里没有对应的框 | 改成所属框的编号 |
| `缺少关键点 HeadCenter, 按不可见写入` | 框缺少某个关键点：漏标，或者这个点因为上面的原因被丢掉了 | 补点或修正编号 |
| `未知关键点名, 已忽略` | 点的标签名拼错 | 改成第 2 节表中的名字 |
| `未知关键点名, 已忽略, 关键点的 label 应填关键点名而不是类别名` | 点的标签填成了类别名 | 改成 `HeadCenter` 等关键点名 |
| `未知类别, 已忽略` | 框的标签名拼错 | 改成类别名 |

## 6. 修改已有形状的 Group ID

1. 按 Ctrl+J 进入编辑模式。
2. 在右侧 Polygon Labels 里双击要改的那一行（或在画布上选中形状后按 Ctrl+E），弹出和新建时一样的对话框，显示当前的标签名和 Group ID。
3. 改好后点 OK，再按 Ctrl+S 保存。

删除形状：编辑模式下选中，按 Delete。

## 7. 标注结果文件（平台对接参考）

每张图片对应一个同名 `.json`，和图片放在同一个文件夹。下面是示例图中目标 2 的三个形状（省略了其他目标，`imageData` 用占位文字代替）：

```json
{
  "version": "5.5.0",
  "flags": {},
  "shapes": [
    {"label": "ITO_REMOVE", "points": [[468.632, 605.263], [789.684, 702.105]],
     "group_id": 2, "description": "", "shape_type": "rectangle", "flags": {}, "mask": null},
    {"label": "HeadCenter", "points": [[518.105, 654.737]],
     "group_id": 2, "description": "", "shape_type": "point", "flags": {}, "mask": null},
    {"label": "TailCenter", "points": [[739.048, 654.286]],
     "group_id": 2, "description": "", "shape_type": "point", "flags": {}, "mask": null}
  ],
  "imagePath": "20260618_090143_233_NEW_INSPECTION_REQ.jpg",
  "imageData": "<base64 编码的图片>",
  "imageHeight": 1032,
  "imageWidth": 1032
}
```

- `shapes` 是一个平铺的列表，框和点各占一项，相互之间没有嵌套。**把它们连成一个目标的只有 `group_id`。**
- `points`：像素坐标 `[x, y]`，原点在图片左上角。矩形是两个对角点，点只有一个坐标。
- `group_id`：整数，没填时是 `null`。
- `imageData`：labelme 默认把图片以 base64 存进 json（File → Save With Image Data，每个文件约 170 KB）。转换时不使用，取消勾选可以让 json 变小。

转换脚本把 `group_id` 相同的框和点合成 YOLO 标签里的一行：

```
1 0.609649 0.633415 0.311098 0.093839 0.502040 0.634435 2.000000 0.716131 0.633998 2.000000
```

依次是类别 id（1 = ITO_REMOVE）、框的中心和宽高、HeadCenter 的 `x y 可见性`、TailCenter 的 `x y 可见性`，坐标都除以了图片宽高。格式细节见《ITO 关键点检测 (YOLO-Pose) 说明文档》§3.3。

平台如果自己生成或修改 labelme json，需要满足：

1. 同一个目标的框和点 `group_id` 相同；
2. 同一个 json 里，一个 `group_id` 只对应一个框，同一 `group_id` 下同名的点只有一个；
3. 同一个 json 里不同目标的 `group_id` 不同，不同 json 之间可以重复；
4. 标签名与第 2 节完全一致。

## 8. 交付前检查

在仓库根目录用转换脚本跑一遍：

```bash
python scripts/labelme2yolo_pose.py --src <标注文件夹> --dst <输出文件夹>
```

- 屏幕上打印的统计里，`warnings`（告警条数）和 `instances_without_kpts`（一个关键点都没有的目标数）都应该是 0。
- 不为 0 时打开 `<输出文件夹>/convert.log`，按 5.2 节的表逐条修改，再加 `--overwrite` 重新转换。
- 平台集成时，可以读 `<输出文件夹>/dataset_summary.json` 里的这两个字段做同样的判断，不为 0 就把 `convert.log` 展示给标注人员。

## 9. 常用快捷键

| 操作 | 快捷键 |
|---|---|
| 打开图片文件夹 | Ctrl+U |
| 下一张 / 上一张 | D / A |
| 画矩形框 | Ctrl+R |
| 打关键点 | Edit → Create Point（无快捷键） |
| 编辑模式（选中、移动、删除） | Ctrl+J |
| 修改选中形状的标签和 Group ID | Ctrl+E，或双击 Polygon Labels 中的行 |
| 删除选中的形状 | Delete |
| 撤销 | Ctrl+Z |
| 保存 / 另存为 | Ctrl+S / Ctrl+Shift+S |
| 缩放 / 适应窗口 | Ctrl + 滚轮 / Ctrl+F |
