import cv2
import os
import csv
import numpy as np
import sys
from PIL import Image, ImageSequence
import torch
import random
import decord
from decord import VideoReader, cpu

def get_frame_indices(num_frames, vlen, sample='rand', fix_start=None, input_fps=1, max_num_frames=-1):
    if sample in ["rand", "middle"]: # uniform sampling
        acc_samples = min(num_frames, vlen)
        # split the video into `acc_samples` intervals, and sample from each interval.
        intervals = np.linspace(start=0, stop=vlen, num=acc_samples + 1).astype(int)
        ranges = []
        for idx, interv in enumerate(intervals[:-1]):
            ranges.append((interv, intervals[idx + 1] - 1))
        if sample == 'rand':
            try:
                frame_indices = [random.choice(range(x[0], x[1])) for x in ranges]
            except:
                frame_indices = np.random.permutation(vlen)[:acc_samples]
                frame_indices.sort()
                frame_indices = list(frame_indices)
        elif fix_start is not None:
            frame_indices = [x[0] + fix_start for x in ranges]
        elif sample == 'middle':
            frame_indices = [(x[0] + x[1]) // 2 for x in ranges]
        else:
            raise NotImplementedError

        if len(frame_indices) < num_frames:  # padded with last frame
            padded_frame_indices = [frame_indices[-1]] * num_frames
            padded_frame_indices[:len(frame_indices)] = frame_indices
            frame_indices = padded_frame_indices
    elif "fps" in sample:  # fps0.5, sequentially sample frames at 0.5 fps
        output_fps = float(sample[3:])
        duration = float(vlen) / input_fps
        delta = 1 / output_fps  # gap between frames, this is also the clip length each frame represents
        frame_seconds = np.arange(0 + delta / 2, duration + delta / 2, delta)
        frame_indices = np.around(frame_seconds * input_fps).astype(int)
        frame_indices = [e for e in frame_indices if e < vlen]
        if max_num_frames > 0 and len(frame_indices) > max_num_frames:
            frame_indices = frame_indices[:max_num_frames]
            # frame_indices = np.linspace(0 + delta / 2, duration + delta / 2, endpoint=False, num=max_num_frames)
    else:
        raise ValueError
    return frame_indices


def load_video(video_path, data_transform=None, num_frames=None, return_tensor=True, width=None, height=None):
    """
    Load a video from a given path and apply optional data transformations.

    The function supports loading video in GIF (.gif), PNG (.png), and MP4 (.mp4) formats.
    Depending on the format, it processes and extracts frames accordingly.
    
    Parameters:
    - video_path (str): The file path to the video or image to be loaded.
    - data_transform (callable, optional): A function that applies transformations to the video data.
    
    Returns:
    - frames (torch.Tensor): A tensor containing the video frames with shape (T, C, H, W),
      where T is the number of frames, C is the number of channels, H is the height, and W is the width.
    
    Raises:
    - NotImplementedError: If the video format is not supported.
    
    The function first determines the format of the video file by its extension.
    For GIFs, it iterates over each frame and converts them to RGB.
    For PNGs, it reads the single frame, converts it to RGB.
    For MP4s, it reads the frames using the VideoReader class and converts them to NumPy arrays.
    If a data_transform is provided, it is applied to the buffer before converting it to a tensor.
    Finally, the tensor is permuted to match the expected (T, C, H, W) format.
    """
    if video_path.endswith('.gif'):
        frame_ls = []
        img = Image.open(video_path)
        for frame in ImageSequence.Iterator(img):
            frame = frame.convert('RGB')
            frame = np.array(frame).astype(np.uint8)
            frame_ls.append(frame)
        buffer = np.array(frame_ls).astype(np.uint8)
    elif video_path.endswith('.png'):
        frame = Image.open(video_path)
        frame = frame.convert('RGB')
        frame = np.array(frame).astype(np.uint8)
        frame_ls = [frame]
        buffer = np.array(frame_ls)
    elif video_path.endswith('.mp4'):
        decord.bridge.set_bridge('native')
        if width:
            video_reader = VideoReader(video_path, width=width, height=height, num_threads=1)
        else:
            video_reader = VideoReader(video_path, num_threads=1)
        frame_indices = range(len(video_reader))
        if num_frames:
            frame_indices = get_frame_indices(
            num_frames, len(video_reader), sample="middle"
            )
        frames = video_reader.get_batch(frame_indices)  # (T, H, W, C), torch.uint8
        buffer = frames.asnumpy().astype(np.uint8)
    else:
        raise NotImplementedError
    
    frames = buffer
    if num_frames and not video_path.endswith('.mp4'):
        frame_indices = get_frame_indices(
        num_frames, len(frames), sample="middle"
        )
        frames = frames[frame_indices]
    
    if data_transform:
        frames = data_transform(frames)
    elif return_tensor:
        frames = torch.Tensor(frames)
        frames = frames.permute(0, 3, 1, 2)  # (T, C, H, W), torch.uint8

    return frames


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
    images = load_video(os.path.join(video_path, video_path),return_tensor=False)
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
                    rgb_max = np.max(frame[y:block_end_y, x:block_end_x])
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

# 主程序调用
root_dir = '/home/export/base/ycsc_chenkh/hitici_07/online1/Evaluation/opensora_twoscene'  # 你的generate_onescene目录路径
output_csv = '/home/export/base/ycsc_chenkh/hitici_07/online1/Evaluation/opensora_twoscene_flickerseverity_result.csv'  # 输出的CSV文件路径
calculate_flicker_for_directory(root_dir, output_csv)

print(f"Results have been saved to {output_csv}")
