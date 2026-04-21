# Ball-Detection：智能感知与信息融合期末作业

- [Ball-Detection：智能感知与信息融合期末作业](#ball-detection智能感知与信息融合期末作业)
  - [任务描述](#任务描述)
  - [任务分析](#任务分析)
  - [管线搭建 v0.1](#管线搭建-v01)
    - [代码框架](#代码框架)
    - [启动与可视化：`app.py`](#启动与可视化apppy)
    - [检测：`src/detection.py`](#检测srcdetectionpy)
    - [预测：`src/kalman_filter.py`](#预测srckalman_filterpy)
- [\\end{bmatrix}](#endbmatrix)
    - [关联：`src/data_association.py`](#关联srcdata_associationpy)
    - [轨迹：`src/track.py` + `src/tracker.py`](#轨迹srctrackpy--srctrackerpy)
  - [推荐阅读顺序（便于消化代码）](#推荐阅读顺序便于消化代码)
  - [运行说明](#运行说明)
  - [参考文献](#参考文献)

---

## 任务描述

本质要求是一个**多目标视觉跟踪任务**。在一个三维空间中有多个特定颜色的圆形球做不规则的运动，经过位置和航向角不固定的相机映射成二维视频作为跟踪模型的输入（仅有二维数据）。需要构建一个跟踪模型，要求能够：

1. 能够识别多目标，使用检测框表示识别出的目标位置（仅在二维映射中）
2. 能够进行多目标分辨，对每一个目标分配一个id，保证前后语义一致
3. 能够进行目标跟踪，保证在目标仅依靠视觉处理方式无法识别时（例如：有遮挡；距离过远，特征丢失）依然能够保持跟踪，不会丢失目标。

**现有资源**：

- 测试视频 `datasets/test0.mp4`（多个固定绿球，相机运动）、`datasets/test1.mp4`（单个运动黄球，相机运动）
- 已标注绿球数据集：`datasets/yolo_train_set/`

---

## 任务分析

本质上是一个MOT（Multi-Object Tracking, 多目标视觉跟踪）任务。在这个领域的经典方法是Tracking by Detection，我将其步骤分为Detection、Track、Association。一些经典模型如下：

1. SORT (Simple Online and Realtime Tracking)
SORT 是这个范式的奠基之作，它的核心理念是“简单粗暴且极速”。

   - Detection（检测）： * 原论文中使用了 Faster R-CNN。但 SORT 的框架是解耦的，这意味着你可以把检测器换成 YOLO 或 SSD，只要能输出边界框（Bounding Box）就行。

   - Track（跟踪/状态预测）： * 使用标准的 线性卡尔曼滤波 (Kalman Filter, KF)。状态空间通常包括框的中心坐标、面积、宽高比及其速度。KF 负责根据上一帧的状态，预测目标在当前帧应该出现在哪里。

   - Association（数据关联）： * 使用 匈牙利算法 (Hungarian Algorithm)。

     核心代价矩阵 (Cost Metric)： 仅使用 IoU (交并比)。它计算卡尔曼滤波“预测出的框”与检测器“实际检测到的框”之间的重合度。

  存在的问题： 因为只看重合度，一旦目标交错遮挡，或者检测器漏检了一帧，ID 就会立刻丢失或发生跳变（ID Switch）。

2. DeepSORT (SORT with a Deep Association Metric)
DeepSORT 的出现就是为了解决 SORT 频繁发生 ID Switch 的问题。它在 SORT 的基础上引入了“外观特征”。

   - Detection（检测）： * 论文中依然是 Faster R-CNN，但实际工程中大家通常会用 YOLO 系列替换它以满足实时性。

   - Track（跟踪/状态预测）： * 依然是 卡尔曼滤波 (KF)。

   - Association（数据关联）： * 依然是 匈牙利算法，但匹配逻辑发生了重大升级。

     - 特征提取 (Re-ID)： 引入了一个深度学习网络（通常是一个轻量级的 CNN），提取每个检测框的视觉特征向量（类似于计算目标的“指纹”）。

     - 核心代价矩阵： 结合了 运动特征（马氏距离，衡量 KF 预测位置和实际检测位置的距离）和 外观特征（余弦距离，衡量两个框里的人长得像不像）。

     - 级联匹配 (Cascade Matching)： 优先匹配那些刚刚还在视野里的目标，然后再匹配消失了比较久的目标，进一步增强了对遮挡的鲁棒性。

  存在的问题： 引入了 Re-ID 网络，计算量骤增；而且在极端拥挤场景下，Re-ID 特征容易被背景或其他人污染。

3. ByteTrack (Multi-Object Tracking by Associating Every Detection Box)
ByteTrack 重新审视了检测器的输出。以前的算法（包括 SORT 和 DeepSORT）为了减少误检，会直接丢弃检测置信度低（低分）的框。但 ByteTrack 认为：低分的框往往是被遮挡的目标，直接丢弃会导致跟踪断裂。

   - Detection（检测）： * 原论文采用了 YOLOX（一个非常强悍的无锚框检测器）。

   - Track（跟踪/状态预测）： * 依然是 卡尔曼滤波 (KF)。

   - Association（数据关联）： * 依然是 匈牙利算法，但提出了颠覆性的 BYTE 数据关联方法（二次匹配机制）。

     - 第一次匹配： 只拿高分检测框与 KF 预测的轨迹进行匹配（使用 IoU 或 Re-ID 均可，但纯净版 ByteTrack 只用 IoU 和运动特征就能达到 SOTA）。

     - 第二次匹配（核心创新）： 拿出被丢弃的低分检测框，与第一次没有匹配上的轨迹进行二次匹配。因为被遮挡的目标检测分数通常很低，这个操作成功把它们“捞”了回来。

     - 核心代价矩阵： 重新回归到纯运动学匹配（主要依赖 IoU），证明了只要把低分框利用好，甚至不需要耗时的 Re-ID 网络也能做到极低的 ID 跳变。

ref:[Tracking by Detection Overview](https://miguel-mendez-ai.com/2023/11/08/tracking-by-detection-overview)

根据这些调查，我确定的方案如下：

- 检测：可以使用yolo或者自己搭建的CNN或Transformer等等目标检测模型。我首先决定使用yolo模型加上数据集训练。
- 预测：可以使用卡尔曼滤波或者在其基础上发展的其他类型的滤波器。我尝试使用UKF（Unscented Kalman Filter，五级卡尔曼滤波）。
- 数据关联：可以使用匈牙利方法。需要注意的是，在这个案例中的多目标识别里，每一个目标的外观特征都是一样的，因此类似DeepSORT那样的方案就行不通了，即匈牙利方法中的外观代价不能使用（或者说仍然可以使用，加上无妨，只不过很接近零而已）
- traker生命周期：首先采用“试用期”+“超时帧”的方式。

---

## 管线搭建 v0.1

### 代码框架

```plaintext
ball-detection/
│
├── app.py                          # 项目入口：读取视频、调用检测+跟踪、显示/保存结果
├── requirements.txt
├── datasets/
├── runs/
│
└── src/
    ├── __init__.py
    ├── detection.py               # 检测模块（YOLO 推理封装调用）
    ├── kalman_filter.py           # UKF 运动模型（CV）与滤波封装
    ├── data_association.py        # 代价矩阵 + 匈牙利匹配
    ├── track.py                   # 单轨迹对象（状态、尺寸、生命周期）
    ├── tracker.py                 # 多轨迹调度器（predict/associate/update/manage）
    │
    ├── tools/
    │   ├── __init__.py
    │   ├── types.py               # Detection / TrackState 数据结构
    │   ├── box_ops.py             # IoU、坐标变换、框裁剪
    │   ├── yolo_infer.py          # YOLOInferencer 推理适配层
    │   ├── visualization.py       # 追踪结果绘制
    │   └── color_filter.py        # 颜色过滤工具（默认不启用）
    │
    └── yolo/
        ├── yolo_train.py          # YOLO 训练脚本
        └── yolo_test.py           # YOLO 推理测试脚本
```

### 启动与可视化：`app.py`

- 在文件顶部集中管理超参数（视频路径、模型路径、UKF参数、关联参数等）。
- 每帧执行：`detector.detect(frame)` → `tracker.update(detections, dt)`。
- 使用 `draw_tracking_overlay` 在图像上叠加检测框、轨迹框和 ID。

### 检测：`src/detection.py`

- `BallDetector` 负责前处理 + YOLO 推理。
- 可选灰度输入（`run_yolo_on_gray=True`），再转回 BGR 喂给模型。
- 当前版本直接输出检测结果，不做颜色过滤。

### 预测：`src/kalman_filter.py`

状态向量采用恒速模型：$x=[u, v, \dot{u}, \dot{v}]^T$。

- 状态转移 `fx_cv`：

$$
\begin{bmatrix}
u_k \\
v_k \\
\dot{u}_k \\
\dot{v}_k
\end{bmatrix}
=
\begin{bmatrix}
1 & 0 & \Delta t & 0 \\
0 & 1 & 0 & \Delta t \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1
\end{bmatrix}
\begin{bmatrix}
u_{k-1} \\
v_{k-1} \\
\dot{u}_{k-1} \\
\dot{v}_{k-1}
\end{bmatrix}
$$

- 观测映射 `hx_cv`：$z=[u,v]^T$。
- 过程噪声 `Q` 使用分段白噪声模型，与 $\Delta t$ 动态相关。

### 关联：`src/data_association.py`

- 先计算马氏距离门控，超阈值直接拒配。
- 对候选对计算融合代价：
  - 归一化马氏距离代价
  - IoU 代价（$1-\mathrm{IoU}$）
- 用 `linear_sum_assignment`（Hungarian）求全局最优匹配。

### 轨迹：`src/track.py` + `src/tracker.py`

- `Track`：维护单目标 UKF 状态、bbox 尺寸平滑、`hits`、`time_since_update`。
- `MultiObjectTracker`：负责整体调度：
  1. 预测所有轨迹；
  2. 数据关联；
  3. 匹配轨迹更新；
  4. 未匹配检测新建轨迹；
  5. 超时轨迹删除（`max_coast_frames`）。

---

## 推荐阅读顺序（便于消化代码）

如果你想快速理解这套实现，建议按下面顺序看：

1. `app.py`：先看主流程与超参数入口；
2. `src/detection.py`：理解检测输出是什么；
3. `src/tracker.py`：看多目标调度骨架；
4. `src/track.py`：看单轨迹状态管理；
5. `src/kalman_filter.py`：看预测/更新数学细节；
6. `src/data_association.py`：看关联代价如何构建。

---

## 运行说明

在项目根目录运行：

```bash
python app.py
```

在 `app.py` 顶部直接修改主要参数：

- 输入与输出路径：`VIDEO_PATH`、`MODEL_PATH`、`OUTPUT_VIDEO_PATH`
- 检测参数：`CONF_THRESHOLD`、`IOU_THRESHOLD`、`IMG_SIZE`、`DEVICE`
- 跟踪参数：`MAX_COAST_FRAMES`、`MIN_CONFIRM_HITS`
- 关联参数：`W_MAHALANOBIS`、`W_IOU`、`MAHALANOBIS_GATE`
- UKF 参数：`PROCESS_NOISE_SIGMA`、`MEASUREMENT_VAR` 等

---

## 参考文献

[1] Bewley, A., Ge, Z., Ott, L., Ramos, F., & Upcroft, B. (2016, September). Simple online and realtime tracking. In 2016 IEEE international conference on image processing (ICIP) (pp. 3464-3468). IEEE.

[2] Wojke, N., Bewley, A., & Paulus, D. (2017, September). Simple online and realtime tracking with a deep association metric. In 2017 IEEE international conference on image processing (ICIP) (pp. 3645-3649). IEEE.

[3] Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., … & Wang, X. (2022, October). Bytetrack: Multi-object tracking by associating every detection box. In European Conference on Computer Vision (pp. 1-21). Cham: Springer Nature Switzerland.

[4] Aharon, N., Orfaig, R., & Bobrovsky, B. Z. (2022). BoT-SORT: Robust associations multi-pedestrian tracking. arXiv preprint arXiv:2206.14651.