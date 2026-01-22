import os
import re
import cv2
from pathlib import Path

# 配置路径
input_dir = Path('outputs_vis-安全标识-安全出口指示2')          # 输入目录
output_video = Path('output_2.mp4')  # 输出视频路径

# 创建输出目录（如果不存在）
output_video.parent.mkdir(parents=True, exist_ok=True)

# 获取所有 .jpg / .jpeg 文件
image_files = [f for f in input_dir.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg')]

if not image_files:
    raise FileNotFoundError("No .jpg or .jpeg files found in the input directory.")

# 提取帧索引：匹配文件名中最后一个 "_" 后面的数字（支持任意前缀）
def extract_frame_index(filepath: Path) -> int:
    name = filepath.stem  # 不含扩展名的文件名
    # 使用正则查找末尾的 _数字 模式（数字必须紧接在下划线后，并以非数字或结尾结束）
    match = re.search(r'_(\d+)$', name)
    if match:
        return int(match.group(1))
    else:
        # 如果没有匹配到 _数字，默认返回一个很大的数（或可选择跳过/报错）
        raise ValueError(f"Filename does not contain a valid frame index: {filepath.name}")

# 按帧索引排序
try:
    sorted_files = sorted(image_files, key=extract_frame_index)
except ValueError as e:
    print(f"Error: {e}")
    exit(1)

# 读取第一帧以获取尺寸
first_frame = cv2.imread(str(sorted_files[0]))
if first_frame is None:
    raise IOError(f"Cannot read image: {sorted_files[0]}")
height, width, layers = first_frame.shape

# 设置视频编码器和输出
fps = 30  # 帧率，可按需修改
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # MP4 编码
video_writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))

if not video_writer.isOpened():
    raise RuntimeError("Failed to open VideoWriter. Check codec and file path.")

# 写入每一帧
for img_path in sorted_files:
    frame = cv2.imread(str(img_path))
    if frame is None:
        print(f"Warning: Skipping unreadable image: {img_path}")
        continue
    # 如果尺寸不一致，可选择 resize（这里假设所有图尺寸相同）
    if frame.shape[:2] != (height, width):
        frame = cv2.resize(frame, (width, height))
    video_writer.write(frame)

# 释放资源
video_writer.release()
print(f"✅ Video saved to: {output_video}")