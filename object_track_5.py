import os
import argparse
from PIL import Image
import cv2
import numpy as np

# 从新文件导入SiamRPN++相关类
# https://github.com/opencv/opencv/blob/4.x/samples/dnn/siamrpnpp.py
from siamrpn_tracker_models import ModelBuilder, SiamRPNTracker

def pil_to_cv2(pil_img):
    """将PIL图像转换为OpenCV格式（BGR）"""
    if pil_img.mode != 'RGB':
        pil_img = pil_img.convert('RGB')
    cv2_img = np.array(pil_img)
    cv2_img = cv2.cvtColor(cv2_img, cv2.COLOR_RGB2BGR)
    return cv2_img

def draw_bbox_on_image(img, x, y, w, h, class_id=0, color=(0, 255, 0), thickness=2):
    """在图像上绘制边界框（归一化左上角坐标输入）"""
    h_img, w_img = img.shape[:2]
    x1 = int(x * w_img)
    y1 = int(y * h_img)
    x2 = int((x + w) * w_img)
    y2 = int((y + h) * h_img)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(img, str(class_id), (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return img

def read_init_bbox_from_txt(txt_path, img_width, img_height):
    """从YOLO格式的txt文件中读取第一个目标的边界框（中心点格式），并转换为像素坐标 (x, y, w, h)，返回 (x, y, w, h) 和 class_id"""
    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            line = f.readline().strip()
            if not line:
                raise ValueError("标注文件为空")
            parts = line.split()
            if len(parts) < 5:
                raise ValueError("标注格式错误：应包含 class_id norm_center_x norm_center_y norm_w norm_h")
            class_id = int(parts[0])
            norm_cx, norm_cy, norm_w, norm_h = map(float, parts[1:5])
            # 转换为中心点到左上角
            norm_x = norm_cx - norm_w / 2
            norm_y = norm_cy - norm_h / 2
            x = norm_x * img_width
            y = norm_y * img_height
            w = norm_w * img_width
            h = norm_h * img_height
            return (x, y, w, h), class_id
    except Exception as e:
        raise RuntimeError(f"读取初始标注文件失败 {txt_path}: {e}")

def process_video_frames(frame_dir, begin_frame=1, end_frame=None, init_bbox=None, class_id=None,
                         output_label_dir=None, output_vis_dir=None, target_net=None, search_net=None, rpn_head=None):
    """
    使用SiamRPN++进行单目标跟踪。
    init_bbox: (x, y, w, h) in pixel coordinates (can be float or int)
    class_id: 如果为 None，则从初始帧标注中读取
    """
    if output_label_dir is None:
        output_label_dir = frame_dir

    os.makedirs(output_label_dir, exist_ok=True)
    if output_vis_dir:
        os.makedirs(output_vis_dir, exist_ok=True)

    # 获取所有帧文件
    frame_files = [f for f in os.listdir(frame_dir) if f.lower().endswith('.jpg')]

    def get_frame_index(filename):
        try:
            return int(filename.split('_')[-1].split('.')[0])
        except (ValueError, IndexError):
            return float('inf')

    frame_files.sort(key=get_frame_index)

    if not frame_files:
        print("未找到JPG格式的帧文件")
        return

    # 推断 base_name（假设命名格式如 'frame_1.jpg'）
    first_file = frame_files[0]
    parts = first_file.split('_')
    if len(parts) < 2:
        raise ValueError(f"帧文件命名不符合预期格式（需包含下划线和数字，如 'frame_1.jpg'）: {first_file}")
    base_name = '_'.join(parts[:-1])
    begin_frame_file = f"{base_name}_{begin_frame}.jpg"

    if begin_frame_file not in frame_files:
        raise FileNotFoundError(f"起始帧 {begin_frame_file} 不存在于目录中！请检查帧命名或 --begin_frame 参数。")

    # 加载SiamRPN++模型
    try:
        target_net = cv2.dnn.readNetFromONNX(target_net)
        search_net = cv2.dnn.readNetFromONNX(search_net)
        rpn_head = cv2.dnn.readNetFromONNX(rpn_head)
    except Exception as e:
        raise RuntimeError(f"加载模型失败: {e}")

    # 创建SiamRPN++跟踪器
    model = ModelBuilder(target_net, search_net, rpn_head)
    tracker = SiamRPNTracker(model)

    # 如果end_frame未指定，则处理到最后一个帧
    if end_frame is None:
        end_frame = float('inf')

    # 遍历所有帧
    for frame_file in frame_files:
        frame_idx = get_frame_index(frame_file)
        if frame_idx < begin_frame or frame_idx > end_frame:
            continue

        frame_path = os.path.join(frame_dir, frame_file)
        try:
            pil_img = Image.open(frame_path)
            img = pil_to_cv2(pil_img)
        except Exception as e:
            print(f"无法读取图像: {frame_path}, 错误: {e}")
            continue

        img_height, img_width = img.shape[:2]
        label_output_path = os.path.join(output_label_dir, f"{os.path.splitext(frame_file)[0]}.txt")

        if frame_idx == begin_frame:
            # 尝试获取初始边界框
            if init_bbox is None:
                # 自动从同名txt文件读取
                txt_path = os.path.join(frame_dir, os.path.splitext(frame_file)[0] + ".txt")
                if not os.path.isfile(txt_path):
                    raise FileNotFoundError(f"未提供 --init_bbox 且找不到初始标注文件: {txt_path}")
                init_bbox, auto_class_id = read_init_bbox_from_txt(txt_path, img_width, img_height)
                
                # 使用标注中的类别ID
                if class_id is None:
                    class_id = auto_class_id 

            if len(init_bbox) != 4:
                raise ValueError("初始边界框必须包含4个值: x, y, w, h")

            x0, y0, w0, h0 = init_bbox
            x0, y0, w0, h0 = float(x0), float(y0), float(w0), float(h0)

            # 确保 bbox 不越界
            x = max(0, x0)
            y = max(0, y0)
            w = min(w0, img_width - x)
            h = min(h0, img_height - y)

            # 计算归一化左上角坐标和宽高
            norm_x = x / img_width
            norm_y = y / img_height
            norm_w = w / img_width
            norm_h = h / img_height

            # 写入标注（YOLO中心点格式）
            norm_cx = (norm_x + norm_w / 2)
            norm_cy = (norm_y + norm_h / 2)
            with open(label_output_path, 'w', encoding='utf-8') as f:
                f.write(f"{class_id} {norm_cx:.6f} {norm_cy:.6f} {norm_w:.6f} {norm_h:.6f}\n")

            # 初始化SiamRPN++跟踪器（使用像素坐标）
            tracker.init(img, (int(x), int(y), int(w), int(h)))

            print(f"已使用初始框 {x},{y},{w},{h} 初始化SiamRPN++跟踪器于帧: {frame_file}")

            if output_vis_dir:
                viz_img = draw_bbox_on_image(img.copy(), norm_x, norm_y, norm_w, norm_h, class_id)
                # 转为 PIL Image 并保存，避免中文路径乱码
                pil_viz = Image.fromarray(cv2.cvtColor(viz_img, cv2.COLOR_BGR2RGB))
                pil_viz.save(os.path.join(output_vis_dir, frame_file))

        else:
            # 使用SiamRPN++进行跟踪
            outputs = tracker.track(img)
            bbox = list(map(int, outputs['bbox']))
            x, y, w, h = bbox
            
            # 计算归一化左上角坐标和宽高
            norm_x = x / img_width
            norm_y = y / img_height
            norm_w = w / img_width
            norm_h = h / img_height

            print(f"跟踪成功: {frame_file} {x},{y},{w},{h}")

            # 写入标注（YOLO中心点格式）
            norm_cx = (norm_x + norm_w / 2)
            norm_cy = (norm_y + norm_h / 2)
            with open(label_output_path, 'w', encoding='utf-8') as f:
                f.write(f"{class_id} {norm_cx:.6f} {norm_cy:.6f} {norm_w:.6f} {norm_h:.6f}\n")

            if output_vis_dir:
                viz_img = draw_bbox_on_image(img.copy(), norm_x, norm_y, norm_w, norm_h, class_id)
                # 转为 PIL Image 并保存，避免中文路径乱码
                pil_viz = Image.fromarray(cv2.cvtColor(viz_img, cv2.COLOR_BGR2RGB))
                pil_viz.save(os.path.join(output_vis_dir, frame_file))

def main():
    parser = argparse.ArgumentParser(description='使用SiamRPN++进行单目标跟踪并生成YOLO格式标注')
    parser.add_argument('--frame_dir', type=str, required=True, help='帧图片目录地址')
    parser.add_argument('--begin_frame', type=int, default=1, help='开始跟踪的起始帧，默认为1')
    parser.add_argument('--end_frame', type=int, default=None, help='结束跟踪的终止帧，默认为最后帧')
    parser.add_argument('--init_bbox', type=str, default=None,
                        help='初始边界框，格式: "x,y,w,h"（像素坐标，例如: "100,150,80,120"）。若未提供，则从起始帧对应的.txt文件中读取（YOLO中心点格式）')
    parser.add_argument('--class_id', type=int, default=None, help='目标类别ID（若未指定否则从初始标注继承）')
    parser.add_argument('--output_label_dir', type=str, default=None, help='标注文件输出目录（默认为frame_dir，将覆盖原标签）')
    parser.add_argument('--output_vis_dir', type=str, default=None, help='可视化输出目录（可选）')

    args = parser.parse_args()

    if not os.path.isdir(args.frame_dir):
        print(f"错误：帧图片目录不存在: {args.frame_dir}")
        return

    # 设置 output_label_dir 默认值为 frame_dir（覆盖原标签）
    if args.output_label_dir is None:
        args.output_label_dir = args.frame_dir

    # 解析 init_bbox（如果提供）
    bbox = None
    if args.init_bbox is not None:
        try:
            bbox = list(map(float, args.init_bbox.split(',')))
            if len(bbox) != 4:
                raise ValueError
        except Exception:
            raise ValueError("无效的 --init_bbox 格式。应为 'x,y,w,h'，例如 '100,150,80,120'")

    print(f"帧图片目录: {args.frame_dir}")
    print(f"起始帧: {args.begin_frame}")
    if args.end_frame is not None:
        print(f"终止帧: {args.end_frame}")
    if bbox is not None:
        print(f"初始边界框 (x,y,w,h): {bbox}")
        if args.class_id is not None:
            print(f"类别ID: {args.class_id}")
        else:
            print("未指定 --class_id，将使用默认值 0")
    else:
        print("未提供 --init_bbox，将尝试从起始帧对应的 .txt 文件中读取初始标注（YOLO中心点格式）")
        if args.class_id is not None:
            print(f"注意：--class_id 在自动读取标注时将被忽略，使用标注中的类别ID")

    print(f"标注输出目录: {args.output_label_dir}（将覆盖原有标签）")
    if args.output_vis_dir:
        print(f"可视化输出目录: {args.output_vis_dir}")

    # 若手动指定 init_bbox 但未指定 class_id，则默认为 0
    effective_class_id = args.class_id
    if bbox is not None and effective_class_id is None:
        effective_class_id = 0

    try:
        process_video_frames(
            frame_dir=args.frame_dir,
            begin_frame=args.begin_frame,
            end_frame=args.end_frame,
            init_bbox=bbox,
            class_id=effective_class_id,
            output_label_dir=args.output_label_dir,
            output_vis_dir=args.output_vis_dir,
            target_net="siam_rpn_plus_plus/target_net.onnx",
            search_net="siam_rpn_plus_plus/search_net.onnx",
            rpn_head="siam_rpn_plus_plus/rpn_head.onnx"
        )
        print("✅ SiamRPN++跟踪与标注生成完成！")
    except Exception as e:
        print(f"❌ 处理过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()