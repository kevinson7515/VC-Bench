import cv2
import numpy as np
import os
import csv
from pathlib import Path
from skimage.metrics import structural_similarity as ssim
from collections import defaultdict

def calculate_ssim_rgb(frame1, frame2):
    """计算两帧之间的RGB-SSIM"""
    frame1_rgb = cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)
    frame2_rgb = cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)
    
    ssim_channels = []
    for channel in range(3):  # 遍历 R、G、B 通道
        ch1 = frame1_rgb[:, :, channel]
        ch2 = frame2_rgb[:, :, channel]
        score = ssim(ch1, ch2, data_range=int(ch1.max() - ch1.min()) or 255)
        ssim_channels.append(score)
    
    return np.mean(ssim_channels)

def extract_frames(video_path):
    """提取视频的所有帧"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    
    cap.release()
    return frames

def score_head_tail_ssim(head_frames, tail_frames, generated_frames):
    head_count = min(len(head_frames), len(generated_frames))
    tail_count = min(len(tail_frames), len(generated_frames))
    if not head_count or not tail_count:
        return None

    head_scores = [calculate_ssim_rgb(ref, gen)
                   for ref, gen in zip(head_frames[:head_count], generated_frames[:head_count])]
    tail_scores = [calculate_ssim_rgb(ref, gen)
                   for ref, gen in zip(tail_frames[:tail_count], generated_frames[-tail_count:])]
    return (np.mean(head_scores) + np.mean(tail_scores)) / 2


def calculate_head_tail_ssim(true_head_path, true_tail_path, generated_path):
    """计算头尾视频与生成视频对应部分的SSIM"""
    # 提取所有视频帧
    try:
        head_frames = extract_frames(true_head_path)
        tail_frames = extract_frames(true_tail_path)
        generated_frames = extract_frames(generated_path)
        
        if not head_frames or not tail_frames or not generated_frames:
            print(f"警告: 视频帧提取为空 - {true_head_path}, {true_tail_path}, 或 {generated_path}")
            return None
        
        return score_head_tail_ssim(head_frames, tail_frames, generated_frames)
    except Exception as e:
        print(f"处理视频时出错: {e} - {true_head_path}, {true_tail_path}, {generated_path}")
        return None

def batch_evaluate_ssim(true_dir, generate_dir, output_csv):
    # 获取所有onescene目录中的视频和图像文件
    true_scenes = sorted(os.listdir(true_dir))  # 真实视频头尾部分的目录
    generate_scenes = sorted(os.listdir(generate_dir))  # generate生成视频的目录
    
    ssim_results = []  # 用于存储SSIM评估结果
    
    # 遍历每个场景
    for scene in true_scenes:
        scene_id = scene.split('_')[1]  # 获取场景ID
        
        # 获取对应的true_onescene的头尾视频/图片
        true_head_files = {}
        true_tail_files = {}
        
        for file in os.listdir(os.path.join(true_dir, scene)):
            if "first" in file:
                head_key = file.split('first')[1].split('.')[0]  # 获取头部的时间点（如1f, 24f等）
                true_head_files[head_key] = os.path.join(true_dir, scene, file)
            elif "last" in file:
                tail_key = file.split('last')[1].split('.')[0]  # 获取尾部的时间点
                true_tail_files[tail_key] = os.path.join(true_dir, scene, file)

        # 获取对应的generate_onescene的视频文件
        generate_video_files = {}

        for file in os.listdir(os.path.join(generate_dir, scene)):
            if file.endswith(".mp4"):
                frame_key = file.split('_')[2].split('.')[0]  # 获取视频的时间点（如1f, 24f等）
                generate_video_files[frame_key] = os.path.join(generate_dir, scene, file)

        # 存储当前场景的SSIM结果
        ssim_scores = [scene_id]

        # 对于每个指定的时间点（1f, 24f, 36f, 48f），计算SSIM
        for frame_key in ['1f', '24f', '36f', '48f']:
            try:
                # 获取真实视频的头尾片段路径
                true_head_path = true_head_files.get(frame_key)
                true_tail_path = true_tail_files.get(frame_key)
                
                # 获取生成视频路径
                generated_path = generate_video_files.get(frame_key)
                
                # 如果匹配到的文件存在，计算SSIM
                if true_head_path and true_tail_path and generated_path:
                    avg_ssim = calculate_head_tail_ssim(true_head_path, true_tail_path, generated_path)
                    print(f"{generated_path[-21:]}, {avg_ssim}")
                else:
                    avg_ssim = None
                
                # 将计算的SSIM结果添加到场景的结果中
                ssim_scores.append(avg_ssim)
            except Exception as e:
                print(f"Error processing {scene_id} at {frame_key}: {e}")
                ssim_scores.append(None)
        
        # 将当前场景的结果添加到总结果列表中
        ssim_results.append(ssim_scores)
    
    # 将所有结果保存到CSV文件
    with open(output_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        # 写入表头
        writer.writerow(['Scene_ID', '1f', '24f', '36f', '48f'])
        
        # 写入每个场景的SSIM结果
        writer.writerows(ssim_results)

    print(f"SSIM evaluation completed and saved to {output_csv}")


if __name__ == "__main__":
    # 使用示例：
    true_dir = '/home/export/base/ycsc_chenkh/hitici_07/online1/Evaluation/true_twoscene'  # 真实视频头尾部分目录路径
    generate_dir = '/home/export/base/ycsc_chenkh/hitici_07/online1/Evaluation/opensora_twoscene'  # generate生成视频目录路径
    output_csv = '/home/export/base/ycsc_chenkh/hitici_07/online1/Evaluation/opensora_twoscene_ssim_result.csv'  # 结果保存的CSV文件路径

    batch_evaluate_ssim(true_dir, generate_dir, output_csv)
