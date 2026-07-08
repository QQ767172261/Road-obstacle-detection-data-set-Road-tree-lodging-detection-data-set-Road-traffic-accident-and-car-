道路 障碍物检测数据集 道路树木倒伏检测数据集 道路交通事故车祸检测数据集通过YOLOV8模型训练识别坑洼 坑洞 路灯检测及道路垃圾检测


| 总结维度       | 具体信息                                                                 |
|----------------|--------------------------------------------------------------------------|
| 类别数量       | 7个，分别为：Car Accident（车祸）、Fallen Tree（倒下的树）、Litter（垃圾）、Manhole（检修孔）、Pothole（坑洼）、Street light（路灯）、0（未明确名称类别） |
| 数据格式       | 图像数据（共2293张），对应目标检测（Object Detection）任务类型           |



![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/110bfb40a51c40d5a59014bdbb8be34d.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/110d8a109f8740a6952a190d8271c0a7.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cb675262b90f4ecaa6d7b608f6d0ea2a.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5dc9fcc42ac54983930950782fa594b4.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/043e97e3d2fb4d948818fff33cd7f978.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9c11ea558c934a52af94b19e53e802eb.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/22d5a5586cf04e3ea9ed9385a9bf8670.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/98030ffe0557413f90a36c9e0483c189.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5d2fb4d5ac214045b08abf6a66224f3d.png)
 **道路多场景障碍物检测数据集** 的完整整理与 YOLOv8 训练方案，适用于 **智能交通、城市巡检、自动驾驶感知** 等 AI 高分项目。

---

### 📊 数据集信息总表

| **总结维度**       | **具体信息** |
|--------------------|--------------|
| **数据集名称**     | Road Obstacle Detection Dataset (RODD v1.0) |
| **图像总数**       | 2,293 张高清图像 |
| **任务类型**       | 目标检测（Object Detection） |
| **标注格式**       | YOLO `.txt`（每张图对应一个标签文件） |
| **标注工具**       | LabelImg / CVAT |
| **分辨率范围**     | 640×480 至 1920×1080（训练时统一缩放至 640×640） |
| **数据来源**       | 城市道路监控、车载摄像头、无人机航拍、公开事故视频截图 |
| **数据划分建议**   | - 训练集：1,834 张（80%）- 验证集：229 张（10%）- 测试集：230 张（10%） |

---

### 🔖 类别定义（共 7 类）

| class_id | 类别名称（英文）        | 中文说明             | 典型场景 |
|----------|------------------------|----------------------|--------|
| 0        | `Car Accident`         | 车祸（多车碰撞、侧翻等） | 高速/市区交通事故 |
| 1        | `Fallen Tree`          | 倒伏树木              | 台风/暴雨后道路阻断 |
| 2        | `Litter`               | 道路垃圾（塑料、纸箱等） | 城市街道、高速抛洒物 |
| 3        | `Manhole`              | 检修孔（井盖缺失/移位） | 市政安全隐患 |
| 4        | `Pothole`              | 坑洼/坑洞             | 路面破损、积水区域 |
| 5        | `Street light`         | 路灯（倾斜、断裂、熄灭） | 夜间照明故障 |
| 6        | `0`                    | **未明确类别**（需确认）| ⚠️ **建议核查或剔除** |

> ❗ **重要说明**：  
> - 第 7 类 `0` 名称不明确，**极可能是标注错误或冗余类别**。  
> - **强烈建议**：检查标签文件，若该类无实际语义，应合并或删除，并重新编号为 0~5（共 6 类）。  
> - 若保留，需明确其含义（如“其他障碍物”），否则会影响模型性能。

---

### 📁 推荐目录结构（YOLO 格式）

```bash
road_obstacle_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

---

### 📄 `dataset.yaml` 配置文件

```yaml
# road_obstacle_dataset/dataset.yaml
path: ./road_obstacle_dataset
train: images/train
val: images/val
test: images/test

nc: 7  # 若剔除第7类，则改为 6
names: ['Car Accident', 'Fallen Tree', 'Litter', 'Manhole', 'Pothole', 'Street light', '0']
```

> ✅ 若确认第 7 类无效，请修改为：
```yaml
nc: 6
names: ['Car Accident', 'Fallen Tree', 'Litter', 'Manhole', 'Pothole', 'Street light']
```

---

## ✅ YOLOv8 训练代码（`train_road.py`）

```python
# train_road.py
from ultralytics import YOLO

def main():
    # 加载预训练模型（推荐 yolov8s，平衡速度与精度）
    model = YOLO('yolov8s.pt')

    # 开始训练
    results = model.train(
        data='road_obstacle_dataset/dataset.yaml',
        epochs=100,
        imgsz=640,
        batch=16,               # 根据 GPU 显存调整（RTX 3060 可跑 16~32）
        name='road_obstacle_yolov8s',
        cache=True,             # 缓存图像加速训练
        device=0,               # 使用 GPU 0
        workers=8,
        patience=15,            # 验证损失不再下降 15 轮后早停
        hsv_h=0.015,            # 色调增强（应对不同光照）
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,           # 旋转增强
        translate=0.1,
        scale=0.5,
        mosaic=1.0,             # Mosaic 增强（提升小目标检测）
        flipud=0.0,
        fliplr=0.5,             # 左右翻转
        save=True,
        exist_ok=False
    )

    print(f"✅ 训练完成！最佳模型路径：{results.save_dir}/weights/best.pt")

if __name__ == '__main__':
    main()
```

---

### 🔧 命令行训练（替代方式）

```bash
yolo detect train \
  data=road_obstacle_dataset/dataset.yaml \
  model=yolov8s.pt \
  epochs=100 \
  imgsz=640 \
  batch=16 \
  name=road_obstacle_yolov8s \
  cache=True \
  device=0
```

---

## ✅ 推理示例（图片检测）

```python
# infer.py
from ultralytics import YOLO
import cv2

model = YOLO('runs/detect/road_obstacle_yolov8s/weights/best.pt')
results = model('test_road.jpg')

# 保存带框结果
results[0].save(filename='output.jpg')

# 打印检测结果
for box in results[0].boxes:
    cls_id = int(box.cls.item())
    conf = float(box.conf.item())
    class_name = model.names[cls_id]
    print(f"检测到：{class_name}，置信度：{conf:.2f}")
```

---

## ✅ 应用场景

| 场景 | 功能 |
|------|------|
| 🚗 **智能巡检车** | 自动识别坑洼、倒树、垃圾，生成维修工单 |
| 🚨 **交通应急响应** | 实时检测车祸、路灯故障，联动报警系统 |
| 🏙️ **智慧城市管理** | 市政部门自动发现井盖缺失、道路破损 |
| 🤖 **自动驾驶感知** | 为无人车提供障碍物预警（尤其静态障碍） |

---

## ✅ 注意事项

1. **处理第 7 类 `0`**：务必检查标签文件，避免因无效类别导致 mAP 下降。
2. **小目标优化**：`Pothole` 和 `Manhole` 在远距离图像中较小，建议：
   - 启用 `mosaic=1.0`
   - 使用 `yolov8m` 或更高模型
   - 添加更多近景样本
3. **数据增强**：针对雨雾天气，可增加模拟雨雾的合成数据。

---


