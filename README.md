# Ball-Detection：智能感知与信息融合期末作业

- [Ball-Detection：智能感知与信息融合期末作业](#ball-detection智能感知与信息融合期末作业)
  - [任务描述](#任务描述)
  - [任务分析](#任务分析)
  - [管线搭建](#管线搭建)
    - [检测器](#检测器)
    - [](#)
  - [参考文献](#参考文献)

## 任务描述

本质要求是一个**多目标视觉跟踪任务**。在一个三维空间中有多个特定颜色的圆形球做不规则的运动，经过位置和航向角不固定的相机映射成二维视频作为跟踪模型的输入（仅有二维数据）。需要构建一个跟踪模型，要求能够：

1. 能够识别多目标，使用检测框表示识别出的目标位置（仅在二维映射中）
2. 能够进行多目标分辨，对每一个目标分配一个id，保证前后语义一致
3. 能够进行目标跟踪，保证在目标仅依靠视觉处理方式无法识别时（例如：有遮挡；距离过远，特征丢失）依然能够保持跟踪，不会丢失目标。

**现有资源**：

- 测试视频 `datasets/test0.mp4`（多个固定绿球，相机运动）、`datasets/test1.mp4`（单个运动黄球，相机运动）
- 已标注绿球数据集：`datasets/yolo_train_set/`

## 任务分析

本质上是一个MOT（Multi-Object Tracking, 多目标视觉跟踪）任务。在这个领域的经典方法是Tracking by Detection，其具体方法有：

| Method    | using methods                                                                                        |
| --------- | ---------------------------------------------------------------------------------------------------- |
| SORT      | Kalman Filter + Hungarian Algorithm                                                                  |
| DeepSORT  | Kalman Filter + Hungarian Algorithm + Appearance Feature                                             |
| ByteTrack | Kalman Filter + Hungarian Algorithm + Appearance Feature + using all  detections despite confidences |
| BoT-SORT  | Kalman Filter + Hungarian Algorithm + Appearance Feature + KF Update + CMC + IoU and ReID fusion     |

ref:[Tracking by Detection Overview](https://miguel-mendez-ai.com/2023/11/08/tracking-by-detection-overview)

- 检测器上，可以使用yolo或者自己搭建的CNN或Transformer等等目标检测模型。
- 数据关联方面，可以使用匈牙利方法。需要注意的是，在这个案例中的多目标识别里，每一个目标的外观特征都是一样的，因此类似DeepSORT那样的方案就行不通了，即匈牙利方法中的外观代价不能使用（或者说仍然可以使用，加上无妨，只不过很接近零而已）
- traker生命周期上，采用“试用期”+“超时帧”的方式。
- 针对跟踪问题，可以使用卡尔曼滤波或者在其基础上发展的其他类型的滤波器。

## 管线搭建

### 检测器

### 

## 初始化代码框架（已完成）

当前已按 Tracking-by-Detection 基础方案完成代码骨架：

```plaintext
mot_tracker/
├── core/
│   ├── color_filter.py
│   ├── data_assoc.py
│   ├── train_yolo.py
│   ├── types.py
│   └── yolo_infer.py
├── tracker/
│   ├── multi_tracker.py
│   └── track.py
└── main.py
main.py
requirements.txt
docs/YOLO26部署与项目接入.md
```

说明：

- 当前阶段重点是“可运行骨架 + 可扩展接口”；
- 默认状态量采用 $[u,v,\dot{u},\dot{v}]^T$，便于后续平滑升级；
- 数据关联为“马氏距离门控 + 匈牙利匹配 + IoU 融合”。

## 后续工作安排（Roadmap）

1. 接入并验证测试视频 `test0.mp4`、`test1.mp4` 的端到端流程
2. 训练/微调球类检测模型（先用 `yolo26n/s` 做基线）
3. 调参：`Q/R`、门控阈值、`max_coast_frames`、颜色阈值
4. 增加评估指标：IDF1、MOTA、轨迹丢失率
5. 在遮挡和相机运动场景下做鲁棒性对比（后续再考虑 CMC）

## YOLO26 部署与接入

详见：`docs/YOLO26部署与项目接入.md`

## 运行与训练入口

- 跟踪入口（统一）：`main.py`（默认视频 `datasets/test0.mp4`）
- YOLO 训练入口：`mot_tracker/core/train_yolo.py`
- 数据集配置：`datasets/yolo_train_set/data.yaml`（当前类别：`ballon`）

## 参考文献

[1] Bewley, A., Ge, Z., Ott, L., Ramos, F., & Upcroft, B. (2016, September). Simple online and realtime tracking. In 2016 IEEE international conference on image processing (ICIP) (pp. 3464-3468). IEEE.

[2] Wojke, N., Bewley, A., & Paulus, D. (2017, September). Simple online and realtime tracking with a deep association metric. In 2017 IEEE international conference on image processing (ICIP) (pp. 3645-3649). IEEE.

[3] Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., … & Wang, X. (2022, October). Bytetrack: Multi-object tracking by associating every detection box. In European Conference on Computer Vision (pp. 1-21). Cham: Springer Nature Switzerland.

[4] Aharon, N., Orfaig, R., & Bobrovsky, B. Z. (2022). BoT-SORT: Robust associations multi-pedestrian tracking. arXiv preprint arXiv:2206.14651.