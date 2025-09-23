import cv2
import os
import csv
import numpy as np
from collections import defaultdict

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

def compute_optical_flow(frame1, frame2):
    """计算两帧之间的光流"""
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    patch_size = flow.getPatchSize()
    
    flow_map = flow.calc(gray1, gray2, None)
    
    return flow_map

def compute_tOF(generated_frames, real_frames):
    """计算tOF指标"""
    num_frames = min(len(generated_frames), len(real_frames))
    
    if num_frames < 2:
        print("警告：视频帧数少于2帧，无法计算tOF！")
        return None
    
    tOF_values = []
    
    # 获取帧的尺寸（假设所有帧尺寸相同）
    height, width = generated_frames[0].shape[:2]  # 提取高度和宽度
    
    # 逐对帧计算
    for t in range(1, num_frames):
        try:
            gen_frame_t1, gen_frame_t = generated_frames[t-1], generated_frames[t]
            real_frame_t1, real_frame_t = real_frames[t-1], real_frames[t]
            
            # 计算光流
            gen_flow = compute_optical_flow(gen_frame_t1, gen_frame_t)
            real_flow = compute_optical_flow(real_frame_t1, real_frame_t)
            
            # 计算 tOF（光流的 L1 差，归一化到像素总数）
            tOF = np.abs(gen_flow - real_flow).sum() / (height * width)  # 除以像素总数
            tOF_values.append(tOF)
        except Exception as e:
            print(f"计算第{t}帧光流时出错: {e}")
            continue
       
    # 取平均值
    if tOF_values:
        avg_tOF = np.mean(tOF_values)
        return avg_tOF
    else:
        return None

def calculate_head_tail_tOF(true_head_path, true_tail_path, generated_path):
    """计算头尾视频与生成视频对应部分的tOF"""
    try:
        # 提取所有视频帧
        head_frames = extract_frames(true_head_path)
        tail_frames = extract_frames(true_tail_path)
        generated_frames = extract_frames(generated_path)
        
        if not head_frames or not tail_frames or not generated_frames or len(head_frames) < 2 or len(tail_frames) < 2 or len(generated_frames) < 2:
            # print(f"警告: 视频帧提取为空或帧数过少 - {true_head_path}, {true_tail_path}, 或 {generated_path}")
            return None
        
        # 计算头部视频的tOF（与生成视频的开头部分比较）
        head_gen_frames = generated_frames[:len(head_frames)]
        head_tOF = compute_tOF(head_gen_frames, head_frames)
        
        # 计算尾部视频的tOF（与生成视频的结尾部分比较）
        tail_gen_frames = generated_frames[-len(tail_frames):]
        tail_tOF = compute_tOF(tail_gen_frames, tail_frames)
        
        # 计算平均tOF
        if head_tOF is not None and tail_tOF is not None:
            avg_tOF = (head_tOF + tail_tOF) / 2

            # 归一化
            avg_tOF = avg_tOF / 16

            return avg_tOF
        elif head_tOF is not None:
            return head_tOF
        elif tail_tOF is not None:
            return tail_tOF
        else:
            return None
    except Exception as e:
        print(f"处理视频时出错: {e} - {true_head_path}, {true_tail_path}, {generated_path}")
        return None

def batch_evaluate_tOF(true_dir, generate_dir, output_csv):
    # 获取所有onescene目录中的视频和图像文件
    true_scenes = sorted(os.listdir(true_dir))  # 真实视频头尾部分的目录
    generate_scenes = sorted(os.listdir(generate_dir))  # generate生成视频的目录
    
    tOF_results = []  # 用于存储tOF评估结果
    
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
        
        # scenegenerate = scene + "_output"

        for file in os.listdir(os.path.join(generate_dir, scene)):
            if file.endswith(".mp4"):
                frame_key = file.split('_')[2].split('.')[0]  # 获取视频的时间点（如1f, 24f等）
                generate_video_files[frame_key] = os.path.join(generate_dir, scene, file)

        # 存储当前场景的tOF结果
        tOF_scores = [scene_id]

        # 对于每个指定的时间点（1f, 24f, 36f, 48f），计算tOF
        for frame_key in ['1f', '24f', '36f', '48f']:
            try:
                # 获取真实视频的头尾片段路径
                true_head_path = true_head_files.get(frame_key)
                true_tail_path = true_tail_files.get(frame_key)
                
                # 获取生成视频路径
                generated_path = generate_video_files.get(frame_key)
                
                # 如果匹配到的文件存在，计算tOF
                if true_head_path and true_tail_path and generated_path:
                    avg_tOF = calculate_head_tail_tOF(true_head_path, true_tail_path, generated_path)
                    print(f"{generated_path[-21:]}, {avg_tOF}")
                else:
                    avg_tOF = None
                
                # 将计算的tOF结果添加到场景的结果中
                tOF_scores.append(avg_tOF)
            except Exception as e:
                print(f"Error processing {scene_id} at {frame_key}: {e}")
                tOF_scores.append(None)
        
        # 将当前场景的结果添加到总结果列表中
        tOF_results.append(tOF_scores)
    
    # 将所有结果保存到CSV文件
    with open(output_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        # 写入表头
        writer.writerow(['Scene_ID', '1f', '24f', '36f', '48f'])
        
        # 写入每个场景的tOF结果
        writer.writerows(tOF_results)

    print(f"tOF evaluation completed and saved to {output_csv}")

# 使用示例：
true_dir = '/home/export/base/ycsc_chenkh/hitici_07/online1/Evaluation/true_twoscene'  # 真实视频头尾部分目录路径
generate_dir = '/home/export/base/ycsc_chenkh/hitici_07/online1/Evaluation/opensora_twoscene'  # generate生成视频目录路径
output_csv = '/home/export/base/ycsc_chenkh/hitici_07/online1/Evaluation/opensora_twoscene_tOF_result.csv'  # 结果保存的CSV文件路径

batch_evaluate_tOF(true_dir, generate_dir, output_csv)
