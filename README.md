# VC-Bench: Video Connecting Bench



## 🔥 Updates

- [09/2025] Release Evaluation Dataset on [Hugging Face]([Kevinson-lzp/VC-Bench · Datasets at Hugging Face](https://huggingface.co/datasets/Kevinson-lzp/VC-Bench))
- [05/2025] Create 🔥[VC-Bench]([kevinson7515/VC-Bench: Video Connecting Bench](https://github.com/kevinson7515/VC-Bench))🔥 repository



## 📣 Overview

### VC-Bench

<img src=".\asset\overview.png" style="zoom:48%;" />

We propose **VC-Bench**, a novel benchmark specifically designed for video connecting. It includes **1,579 high-quality videos** collected from public platforms, covering **15 main categories and 72 subcategories** to ensure diversity and structure. VC-Bench focuses on three core aspects: **Video Quality Score** $VQS$, **Start-End Consistency Score** $SECS$, and **Transition Smoothness Score** $TSS$. Additionally, we employed Qwen2-VL to equip each video with detailed and expressive **textual descriptions**. We also conduct **Human Alignment** for the generated videos for each metrics, and show that VC-Bench evaluation results are **well aligned with human perceptions**. VC-Bench can provide valuable insights from multiple perspectives. **VC-Bench** supports a wide range of video generation tasks, including Text-to-Video(T2V), Image-to-Video(I2V) and First-Last-Frame-to-Video(FLF2V), with an adaptive Image Suite for fair evaluation across different settings. It evaluates not only technical quality but also the trustworthiness of generative models, offering a comprehensive view of model performance. We expect that VC-Bench will serve as a pioneering benchmark to inspire and guide future research in video connecting.



## 🎓 Evaluation Results

<img src=".\asset\auto_evaluation.png" style="zoom:48%;" />

Additionally, we present radar charts separately for the evaluation results of multiple models. The results are normalized per dimension for clearer comparisons.



## 📽️ Model Info

| Model              | Video Resolution | Suport Task         | Model Size | Number of Frames                               | Inference Precision | Frame Rate |
| ------------------ | ---------------- | ------------------- | ---------- | ---------------------------------------------- | ------------------- | ---------- |
| Wan-2.1 (1.3B)     | 480P ✔️           | T2V, I2V, FLF2V, VC | 1.3B       | (default 81)                                   | FP8                 | 16fps      |
| Wan-2.1 (14B)      | 480P ✔️ 720P ✔️    | T2V, I2V, FLF2V, VC | 14B        | (default 81)                                   | FP8                 | 16fps      |
| CogVideoX (2B)     | 480P ✔️           | T2V, I2V, FLF2V, VC | 2B         | Should be **8N + 1** where N <= 6 (default 49) | FP16                | 8fps       |
| CogVideX (5B)      | 480P ✔️           | T2V, I2V, FLF2V, VC | 5B         | Should be **8N + 1** where N <= 6 (default 49) | BF16                | 8fps       |
| OpenSora-2.0 (11B) | 256P ✔️ 768P ✔️    | T2V, I2V, FLF2V, VC | 11B        | (default 120)                                  | FP16                | 24fps      |
| Ruyi (7B)          | 480P ✔️ 720P ✔️    | T2V, I2V, FLF2V, VC | 7B         | (default 120)                                  | FP16                | 24fps      |



## 🔨 Installation

```bash
git clone https://github.com/kevinson7515/VC-Bench.git
cd VC-Bench
python -m pip install torch torchvision opencv-python-headless numpy pillow pandas tqdm scikit-image openai-clip pyiqa
```

Metrics that use pretrained models download their weights on the first run. Set `--cache_dir` or `VBENCH_CACHE_DIR` to use a different cache from `~/.cache/vc-bench`. When Decord is installed, the evaluator uses it to read MP4 files. OpenCV handles other video containers and serves as the default MP4 decoder.


## 💎 Usage

#### Evaluate Your Own Videos

Pass a single video file or a directory. The evaluator searches directories recursively and runs the six metrics that use generated videos alone. For the default run, use videos with at least two decodable frames. Supported extensions are `.mp4`, `.avi`, `.mov`, `.mkv`, `.flv`, `.wmv`, `.webm`, `.m4v`, and `.gif`.

```bash
python evaluate.py --videos_path /path/to/folder_or_video
```

Supply reference videos to run all nine metrics. For a directory, place each reference at the same relative path as its generated video. For a single generated video, `--reference_path` can point directly to its reference file. Reference metrics require matching frame sizes and compare frames by index, so paired videos should use the same frame rate. Pixel consistency and optical flow use up to `--endpoint_frames` frames at each end (24 by default). Optical flow needs at least two frames at each end. Connecting distance uses the first and last 24 frames and requires at least 48 reference frames and 49 generated frames.

```bash
python evaluate.py --videos_path /path/to/generated --reference_path /path/to/references
```

The default output is `evaluation_results.json`. Use `--output_path` to change it. The JSON contains per-video scores and the arithmetic mean across videos for each metric. Lower values indicate better results for flickering severity, optical flow error, and connecting distance.

The evaluator defaults to CUDA when available and otherwise uses the CPU. Pass `--device cpu` to force CPU evaluation. For multi-GPU evaluation, use a CUDA-enabled PyTorch build and launch one worker per GPU.

```bash
torchrun --standalone --nproc_per_node=2 evaluate.py --videos_path /path/to/videos --device cuda
```



#### How to Calculate Total Score

Use the per-metric means from the JSON and your chosen weights to calculate the **Total Score**.

1. **Normalization**:
   To standardize evaluations, we converted negative metrics to positive by subtracting from 1

2. **Video Quality Score**:
   The `Video Quality Score` is a weighted average of the following dimensions:
   **subject consistency**, **background consistency**, **flickering severity**, **aesthetic score**, and **imaging quality**.

3. **Start-End Consistency Score**:
   The `Start-End Consistency Score` is a weighted average of the following dimensions:
   **pixel consistency** and **optical flow error**.

4. **Transition Smoothness Score**:

   The `Transition Smoothness Score` is a weighted average of the following dimensions:

   **video connecting distance** and **local perceptual consistency**.

5. **Total Score for VC-Bench**

   The **Total Score** is a weighted average of the `Video Quality Score`, `Start-End Consistency Score` and `Transition Smoothness Score`:

   ```
   Total Score = w1 * Video Quality Score + w2 * Start-End Consistency Score + w3 * Transition Smoothness Score
   ```




## 📑 Sampled Videos

<img src=".\asset\huggingface.png" style="zoom:5%;" />**Hugging Face**

To facilitate future research and to ensure full transparency, we release all the videos we sampled and used for VC-Bench evaluation. You can download them on [Hugging Face]([Kevinson-lzp/VC-Bench · Datasets at Hugging Face](https://huggingface.co/datasets/Kevinson-lzp/VC-Bench)).



## 🏄 Evaluation Method Suite

- Use `--dimensions` to evaluate one or more dimensions.

```bash
python evaluate.py --videos_path /path/to/videos --dimensions flickering_severity
```

- The complete list of dimensions:

  ```
  ['subject_consistency', 'background_consistency', 'flickering_severity', 'aesthetic_score', 'imaging_quality', 'pixel_consistency', 'optical_flow_error', 'connecting_distance', 'local_perceptual_consistency']
  ```


## ✒️ Citation

If you find our repo useful for your research, please consider citing our paper:

```

```



## ♥️ Acknowledgement

#### 💪 VBench Contributors

Order is based on the time joining the project:

> 

#### 🤗 Open-Sourced Repositories

This project wouldn't be possible without the following open-sourced repositories: [VBench](https://github.com/Vchitect/VBench), [CLIP](https://github.com/openai/CLIP), [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch/), and [LAION Aesthetic Predictor](https://github.com/LAION-AI/aesthetic-predictor).
