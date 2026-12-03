import csv
import os

import cv2
import numpy as np

from benchmark.utils import get_frame_indices as get_frame_indices
from benchmark.utils import load_video


def detect_flicker(video_path, block_size=16, threshold_s=0.1):
    """
    检测视频中的闪烁现象
    
    参数:
        video_path (str): 视频文件路径
        block_size (int): 局部区域的大小（默认16x16像素）
        threshold_s (int): 闪烁判定阈值（差异绝对值之和超过此值则认为闪烁）
    
    返回:
        flicker_report (dict): 闪烁统计结果，包括总闪烁区域数和各帧的闪烁区域数
    """
    images = load_video(video_path, return_tensor=False)
    if len(images) < 2:
        raise ValueError(f'Flickering severity requires at least two frames: {video_path}')
    total_frames = len(images)
    width = images[0].shape[1]
    height = images[0].shape[0]

    prev_frame_yuv = None
    prev_frame_hsv = None
    flicker_cnt = 0
    block_cnt = 0

    for frame_idx in range(total_frames):
        frame = images[frame_idx]
        frame_yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        if frame_idx > 0:
        # 初始化当前帧的闪烁区域计数器       
            # 将帧划分为block_size x block_size的块
            for y in range(0, height, block_size):
                for x in range(0, width, block_size):
                    # 获取当前块
                    block_end_y = min(y + block_size, height)
                    block_end_x = min(x + block_size, width)
                    block_cnt += 1
                    # 计算YUV差异 
                    block_prev_yuv = prev_frame_yuv[y:block_end_y, x:block_end_x]
                    block_curr_yuv = frame_yuv[y:block_end_y, x:block_end_x]
                    diff_yuv =   np.abs(block_curr_yuv.astype(np.int16) - block_prev_yuv.astype(np.int16)) / 255.0
                    diff_yuv = np.max(diff_yuv) # / (block_size*block_size*3)

                    # 计算HSV差异 (V分量)
                    rgb_max = max(1, int(np.max(frame[y:block_end_y, x:block_end_x])))
                    block_prev_hsv = prev_frame_hsv[y:block_end_y, x:block_end_x]
                    block_curr_hsv = frame_hsv[y:block_end_y, x:block_end_x]
                    diff_hsv = np.abs(block_curr_hsv.astype(np.int16) - block_prev_hsv.astype(np.int16))
                    diff_hsv[:,:,0] =  diff_hsv[:,:,0] / 360.0
                    diff_hsv[:,:,1] =  diff_hsv[:,:,0] 
                    diff_hsv[:,:,2] =  diff_hsv[:,:,0] / rgb_max
                    diff_hsv = np.max(diff_hsv) # / (block_size*block_size*3)
                    
                    # 合并差异
                    total_diff = (diff_yuv + diff_hsv) / 2
                    
                    # 判断是否闪烁
                    if total_diff > threshold_s:
                        flicker_cnt += 1
        # 更新前一帧
        prev_frame_yuv = frame_yuv.copy()
        prev_frame_hsv = frame_hsv.copy()

    video_results = flicker_cnt/block_cnt

    return video_results

def calculate_flicker_for_directory(root_dir, output_csv):
    # 打开 CSV 文件以写入结果
    with open(output_csv, mode='w', newline='') as file:
        writer = csv.writer(file)
        # 写入表头
        writer.writerow(['video_id', '1f', '24f', '36f', '48f'])

        # 遍历generate_onescene目录中的所有子目录
        for scene_dir in os.listdir(root_dir):
            scene_path = os.path.join(root_dir, scene_dir)
            if os.path.isdir(scene_path):  # 如果是目录（即每个onescene_xxxx目录）
                video_ids = sorted([f for f in os.listdir(scene_path) if f.endswith('.mp4')])
                flicker_rates = []

                # 对每个视频文件调用 detect_flicker 函数并计算 flickering_rate
                for video_file in video_ids:
                    video_path = os.path.join(scene_path, video_file)
                    flicker_rate = detect_flicker(video_path)
                    flicker_rates.append(flicker_rate)
                
                # 获取视频id（如 onescene_0001）
                video_id = scene_dir[:-7]
                writer.writerow([video_id] + flicker_rates)


if __name__ == "__main__":
    # 主程序调用
    root_dir = '/home/export/base/ycsc_chenkh/hitici_07/online1/Evaluation/opensora_twoscene'  # 你的generate_onescene目录路径
    output_csv = '/home/export/base/ycsc_chenkh/hitici_07/online1/Evaluation/opensora_twoscene_flickerseverity_result.csv'  # 输出的CSV文件路径
    calculate_flicker_for_directory(root_dir, output_csv)

    print(f"Results have been saved to {output_csv}")
