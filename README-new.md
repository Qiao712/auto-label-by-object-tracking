加速标注小工具: 使用 OpenCV 的单目标跟踪器（如 CSRT、KCF 等）为视频帧序列生成后续标注。配合LabelImg食用。

### 安装
* 解压代码
* 在环境中安装opencv-contrib-python、pillow即可
```bash
pip install opencv-contrib-python==4.13.0.90 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install pillow -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 配合LabelImg的工作流
0. 延续之前的文件配置LabelImg，或使用exe版本的。
1. LabelImg中打开一个需要标注的子文件夹如 ./钢卷尺/train/images
2. 完成第一帧的标注，保存为YOLO格式
![alt text](image.png)
3. 使用命令处理正在标注的文件夹: `python object_track_5.py --frame_dir ./钢卷尺/train/images --begin_frame 1`。将生成以起始帧目标框为基础的后续帧，可以再LabelImg中点击并查看标注情况。若不想覆盖原有标签，请务必指定 `--output_label_dir` 和 `--output_vis_dir`，先检查结果再决定是否替换原文件。 
![alt text](image-1.png)
4. 逐张检查!并修正标注不好的帧。修正完成后，可尝试通过--begin_frame [改该编号] 执行命令以继续跟踪，重新生成后续的标注。 `python object_track_5.py --frame_dir ./钢卷尺/train/images --begin_frame 6`。
4. 如果从某一帧物体位置发生较大变化导致，可以手动修正该帧标注，执行通过--begin_frame [改该编号] 执行命令以继续跟踪，生成标注。 `python object_track_5.py --frame_dir ./钢卷尺/train/images --begin_frame 6`。（也可以加上--end_frame [编号] 指定在哪一帧结束）

### 参数说明:
```
python object_track_5.py [-h] --frame_dir FRAME_DIR [--begin_frame BEGIN_FRAME] [--end_frame END_FRAME]
                         [--init_bbox INIT_BBOX] [--class_id CLASS_ID] [--output_label_dir OUTPUT_LABEL_DIR]
                         [--output_vis_dir OUTPUT_VIS_DIR]
```

- `--frame_dir`：帧图片所在目录（必须指定）  
- `--begin_frame`：开始跟踪的帧编号（默认为 1）  
- `--end_frame`：结束跟踪的帧编号（可选，默认处理到最后）  
- `--init_bbox`：初始边界框，格式为 "x,y,w,h"（像素坐标，左上角+宽高）。若不提供，则从起始帧对应的 .txt 文件中读取 YOLO 标注作为初始位置  
- `--class_id`：目标类别 ID（仅在手动指定 --init_bbox 时生效；若从 .txt 读取初始框，则使用标注中的类别）  
- `--output_label_dir`：标注输出目录（**默认为 frame_dir，会覆盖原标签**）  
- `--output_vis_dir`：可视化结果输出目录（可选，用于预览跟踪效果）  
- `--tracker`：跟踪器类型，可选 CSRT（默认）、KCF、MIL、GOTURN  

### 注意事项：
- 标注完成后请逐帧检查，手动修复不合理的标注！！！
- 仅支持单目标跟踪，不支持多目标。  
- 若不想覆盖原有标签，请务必指定 `--output_label_dir` 和 `--output_vis_dir`，先检查结果再决定是否替换原文件。  
- 帧文件需按 `xxx_N.jpg` 格式命名（如 frame_1.jpg），程序通过下划线后的数字识别帧序号。
- 如果标注效果不好可以切换不同的实现:
    python object_track_5.py ... <- 一般这个应该效果最好
    python object_track_4.py ...
    python object_track_3.py ...