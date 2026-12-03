import cv2 
from functools import lru_cache
import os 
import csv 
import numpy as np 
import torch 
import torch.nn as nn 
import torchvision.models as models 
import torchvision.transforms as transforms 
from pathlib import Path

def load_vgg16(device, weights_path):
    vgg = models.vgg16()
    vgg.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
    return vgg.features[:16].to(device).eval().requires_grad_(False)


@lru_cache(maxsize=1)
def _default_vgg16():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return load_vgg16(device, Path(__file__).resolve().parents[1] / 'models' / 'vgg16-397923af.pth')

# 图像预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 定义函数：计算感知损失 (LP)
def compute_perceptual_loss(frame1, frame2, vgg=None):
    if vgg is None:
        vgg = _default_vgg16()
    device = next(vgg.parameters()).device
    frame1 = transform(frame1).unsqueeze(0).to(device)
    frame2 = transform(frame2).unsqueeze(0).to(device)
    
    feat1 = vgg(frame1)
    feat2 = vgg(frame2)
    
    loss = torch.nn.functional.l1_loss(feat1, feat2).item()
    return loss

# 计算 tLP
def compute_tLP(generated_frames, vgg=None):
    num_frames = len(generated_frames)
    
    if num_frames < 2:
        # raise ValueError("视频帧数少于 2 帧，无法计算tLP！")
        return None
    
    tLP_values = []
    
    # 获取帧的尺寸（假设所有帧尺寸相同）
    height, width = generated_frames[0].shape[:2]  # 提取高度和宽度
    
    # 逐对帧计算
    for t in range(1, num_frames):
        gen_frame_t1, gen_frame_t = generated_frames[t-1], generated_frames[t]
        
        # 计算感知损失
        gen_lp = compute_perceptual_loss(gen_frame_t1, gen_frame_t, vgg)
        
        # 计算感知相似度
        tLP = abs(1 - gen_lp)
        tLP_values.append(tLP)
    
    # 取平均值
    avg_tLP = np.mean(tLP_values)
    
    return avg_tLP

# 从视频中提取帧
def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    
    cap.release()
    return frames

# 批量计算tLP并保存到CSV
def batch_compute_tLP(video_dir, output_csv):
    # 获取目录下所有子文件夹（视频）
    video_folders = [f for f in os.listdir(video_dir) if os.path.isdir(os.path.join(video_dir, f))]
    
    results = []
    
    for folder in video_folders:
        video_path_1f = os.path.join(video_dir, folder, f"{folder}_1f.mp4")
        video_path_24f = os.path.join(video_dir, folder, f"{folder}_24f.mp4")
        video_path_36f = os.path.join(video_dir, folder, f"{folder}_36f.mp4")
        video_path_48f = os.path.join(video_dir, folder, f"{folder}_48f.mp4")
        
        # 提取帧
        frames_1f = extract_frames(video_path_1f)
        frames_24f = extract_frames(video_path_24f)
        frames_36f = extract_frames(video_path_36f)
        frames_48f = extract_frames(video_path_48f)
        
        # 计算时间感知相似性
        tLP_1f = compute_tLP(frames_1f)
        tLP_24f = compute_tLP(frames_24f)
        tLP_36f = compute_tLP(frames_36f)
        tLP_48f = compute_tLP(frames_48f)

        # 保存结果
        results.append([folder, tLP_1f, tLP_24f, tLP_36f, tLP_48f])
    
    # 将结果写入CSV文件
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Video ID', '1f', '24f', '36f', '48f'])
        writer.writerows(results)


if __name__ == "__main__":
    # 计算并保存结果
    video_dir = '/home/export/base/ycsc_chenkh/hitici_07/online1/Evaluation/opensora_twoscene'  # 修改为实际的视频目录路径
    output_csv = '/home/export/base/ycsc_chenkh/hitici_07/online1/Evaluation/opensora_twoscene_tLP_result.csv'
    batch_compute_tLP(video_dir, output_csv)
