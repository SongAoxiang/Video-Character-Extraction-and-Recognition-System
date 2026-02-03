# 视频人物提取与识别系统

本项目实现了一个基于 AI 的影视短剧人物自动化提取系统，能够精准识别每一帧中的人物，并生成结构化的出场时间轴。

## 1. 核心功能与亮点

- **SOTA 级精度**: 采用 **InsightFace (RetinaFace + ArcFace)** 算法，有效处理**侧脸、遮挡、光照变化**等复杂场景。
- **轨迹追踪 (Tracklet-based)**: 引入追踪算法，解决单帧模糊导致的误识别问题，大幅提升视频处理的连贯性。
- **无监督聚类**: 使用 DBSCAN 算法自动聚类，无需预设人物数量，自动过滤噪声。
- **结构化输出**: 输出 JSON 格式的时间轴，精确到毫秒。

## 2. 项目结构

- `main.py`: 核心源码，包含视频处理、人脸追踪、特征聚类和时间轴生成逻辑。
- `REPORT.md`: 技术调研与评估报告。
- `requirements.txt`: Python 依赖列表（已针对 CUDA 11.8 优化）。
- `sample_output.json`: 结果文件示例。

## 3. 安装与环境配置 (重要)

### 3.1 推荐环境

- **Python**: 3.10 或 3.11
- **显卡支持**: NVIDIA RTX 3060 或更高，需安装 CUDA 11.8。

### 3.2 配置豆瓣源 (加速下载)

建议先执行以下命令永久设置豆瓣源，以提高国内下载速度：

```powershell
pip config set global.index-url https://pypi.doubanio.com/simple/
```

### 3.3 安装依赖

```powershell
# 如果之前安装过普通版，请先卸载
pip uninstall onnxruntime onnxruntime-gpu -y

# 安装本项目依赖
pip install -r requirements.txt
```

### 3.4 显卡驱动补齐 (如果 GPU 无法启动)

如果运行中出现 `Error 126` 或 `CUDA wasn't able to be loaded`，请尝试以下 Pip 方案：

```powershell
pip install nvidia-cuda-runtime-cu11 -i https://pypi.doubanio.com/simple
pip install "nvidia-cudnn-cu11>=8.0,<9.0" -i https://pypi.doubanio.com/simple
```

**注意**: `main.py` 已内置 DLL 路径自动修复逻辑，安装完上述包后直接运行即可。

## 4. 使用说明

```powershell
python main.py --video "你的视频路径.mp4" --output "结果.json"
```

**参数说明:**

- `--video`: 输入视频文件路径。
- `--output`: 输出 JSON 文件路径。
- `--sample_rate`: 采样率，每 N 帧处理一次 (默认 3)。
- `--ctx_id`: 运行设备 ID。`0` 表示 GPU (推荐)，`-1` 表示 CPU。

## 5. 输出结果示例

```json
[
  {
    "character_id": "Person_0",
    "segments": [
      {
        "start_ms": 1200.0,
        "end_ms": 15400.0,
        "start_time_str": "00:00:01",
        "end_time_str": "00:00:15"
      }
    ],
    "total_appearance_ms": 14200.0,
    "total_appearance_str": "00:00:14"
  }
]
```
