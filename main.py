import os
import sys

# --- 自动修复 CUDA/cuDNN DLL 路径问题 (Windows) ---
if sys.platform.startswith('win'):
    import sys
    import ctypes
    
    # 1. 尝试添加当前 Conda 环境的 Library/bin 到 PATH (Conda 安装的 cudatoolkit/cudnn/zlib 通常在这里)
    # 获取 python.exe 的路径
    python_dir = os.path.dirname(sys.executable)
    conda_lib_bin = os.path.join(python_dir, 'Library', 'bin')
    base_prefix = getattr(sys, 'base_prefix', sys.prefix)
    base_lib_bin = os.path.join(base_prefix, 'Library', 'bin')
    conda_exe = os.environ.get('CONDA_EXE', '')
    conda_root = os.path.dirname(os.path.dirname(conda_exe)) if conda_exe else ''
    
    # 2. 尝试添加 site-packages 下的 nvidia 库路径 (pip 安装的 nvidia-*)
    site_packages = [p for p in sys.path if 'site-packages' in p]
    pip_cuda_paths = []
    if site_packages:
        base_path = site_packages[0]
        # 强制添加所有可能的 nvidia 子目录 bin
        nvidia_path = os.path.join(base_path, 'nvidia')
        if os.path.exists(nvidia_path):
            for root, dirs, files in os.walk(nvidia_path):
                if 'bin' in dirs:
                    bin_path = os.path.join(root, 'bin')
                    pip_cuda_paths.append(bin_path)

    # 合并所有可能的路径
    candidate_paths = [conda_lib_bin, base_lib_bin] + pip_cuda_paths
    
    # 将有效路径加入 PATH 和 DLL 搜索目录
    for p in candidate_paths:
        if os.path.exists(p):
            # 添加到环境变量
            os.environ['PATH'] = p + os.pathsep + os.environ.get('PATH', '')
            # 添加到 DLL 搜索路径 (Python 3.8+)
            if hasattr(os, 'add_dll_directory'):
                try:
                    os.add_dll_directory(p)
                    # print(f"DEBUG: Added DLL directory: {p}")
                except Exception:
                    pass
    
    # 3. [关键修复] 显式加载 zlibwapi.dll (解决 cuDNN 8.x Error 126 的核心)
    try:
        # 尝试从 candidate_paths 中找到 zlibwapi.dll 并加载
        zlib_loaded = False
        for p in candidate_paths:
            zlib_path = os.path.join(p, 'zlibwapi.dll')
            if os.path.exists(zlib_path):
                ctypes.CDLL(zlib_path)
                zlib_loaded = True
                print(f"DEBUG: Successfully loaded zlibwapi.dll from {zlib_path}")
                break
        
        # [新增] 尝试从 Anaconda pkgs 缓存中借用 zlibwapi.dll (如果 Conda 环境没装好)
        if not zlib_loaded:
            conda_bases = [os.path.dirname(os.path.dirname(python_dir)), base_prefix, sys.prefix, conda_root]
            seen = set()
            for conda_base in conda_bases:
                if not conda_base or conda_base in seen:
                    continue
                seen.add(conda_base)
                pkgs_dir = os.path.join(conda_base, 'pkgs')
                if os.path.exists(pkgs_dir):
                    for root, dirs, files in os.walk(pkgs_dir):
                        if 'zlibwapi.dll' in files:
                            zlib_path = os.path.join(root, 'zlibwapi.dll')
                            try:
                                ctypes.CDLL(zlib_path)
                                zlib_loaded = True
                                print(f"DEBUG: Borrowed zlibwapi.dll from {zlib_path}")
                                os.environ['PATH'] = os.path.dirname(zlib_path) + os.pathsep + os.environ.get('PATH', '')
                                if hasattr(os, 'add_dll_directory'):
                                    os.add_dll_directory(os.path.dirname(zlib_path))
                                break
                            except:
                                continue
                        if zlib_loaded:
                            break
                if zlib_loaded:
                    break

        # 如果没找到 zlibwapi.dll，尝试从 nvidia-cublas 库里找（pip 安装的 cublas 可能包含它）
        if not zlib_loaded and site_packages:
            cublas_path = os.path.join(site_packages[0], 'nvidia', 'cublas', 'bin')
            zlib_path = os.path.join(cublas_path, 'zlibwapi.dll')
            if os.path.exists(zlib_path):
                 ctypes.CDLL(zlib_path)
                 zlib_loaded = True
                 print(f"DEBUG: Successfully loaded zlibwapi.dll from {zlib_path}")

        # 如果没找到，尝试加载 cudart 和 cublas (有时候加载顺序也很重要)
        ctypes.cdll.LoadLibrary('cudart64_110.dll')
        ctypes.cdll.LoadLibrary('cublas64_11.dll')
        ctypes.cdll.LoadLibrary('cublasLt64_11.dll')
        ctypes.cdll.LoadLibrary('cudnn64_8.dll')
    except Exception as e:
        # print(f"DEBUG: Pre-loading DLLs failed (non-fatal if paths are correct): {e}")
        pass
# --------------------------------------------------

import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
from sklearn.cluster import DBSCAN
import json
from tqdm import tqdm
import argparse
import glob
from collections import defaultdict

# -------------------------------------------------------------------------
# 高级视频人物提取系统 (Advanced Video Character Extraction System)
# -------------------------------------------------------------------------
# 核心思路:
# 1. 视频帧检测 -> 提取人脸特征 (Embedding)
# 2. 轨迹追踪 (Tracking): 将相邻帧的同一人脸关联成“轨迹片段 (Tracklet)”
# 3. 质量过滤: 剔除模糊、侧脸严重的低质量帧
# 4. 轨迹聚类: 对每个轨迹片段选出最佳代表特征进行全局聚类
# 5. 结果回填与平滑: 生成最终时间轴
# -------------------------------------------------------------------------

class Tracklet:
    """
    轨迹片段类：存储同一个人物在连续帧中的出现信息
    """
    def __init__(self, track_id):
        self.track_id = track_id
        self.faces = [] # 存储 (frame_idx, timestamp, embedding, bbox, score)
        self.best_face = None # 该片段中质量最高的一张脸
        self.cluster_id = -1 # 全局聚类ID
        self.missing_count = 0

    def add_face(self, face_data):
        self.faces.append(face_data)
        self.missing_count = 0
        # 更新最佳人脸 (基于检测置信度 det_score)
        if self.best_face is None or face_data['det_score'] > self.best_face['det_score']:
            self.best_face = face_data

    def get_representative_embedding(self):
        # 简单策略：返回质量最高的那张脸的特征
        # 进阶策略：可以计算所有脸的平均特征并归一化
        if not self.faces:
            return None
        embeddings = np.array([f['embedding'] for f in self.faces])
        return embeddings.mean(axis=0)

class VideoCharacterExtractor:
    def __init__(self, model_name='buffalo_l', ctx_id=0, det_size=(640, 640), use_yolo=False, yolo_model='yolov8n'):
        """
        初始化 InsightFace 模型
        model_name: 'buffalo_l' (精度高) 或 'buffalo_s' (速度快)
        ctx_id: 运行设备 ID (0 为 GPU, -1 为 CPU)
        """
        # 检查环境，如果指定GPU但不可用，自动回退到CPU
        if ctx_id >= 0:
            try:
                import onnxruntime
                if 'CUDAExecutionProvider' not in onnxruntime.get_available_providers():
                    print("未检测到 CUDA，自动切换至 CPU 模式。")
                    ctx_id = -1
            except:
                ctx_id = -1
        
        providers = ['CUDAExecutionProvider'] if ctx_id >= 0 else ['CPUExecutionProvider']
        
        # 初始化 FaceAnalysis
        self.app = FaceAnalysis(name=model_name, providers=providers)
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)
        print(f"模型加载成功，运行设备: {providers}")
        self.use_yolo = use_yolo
        self.yolo = None
        if use_yolo:
            try:
                from ultralytics import YOLO
                self.yolo = YOLO(yolo_model)
            except Exception:
                self.use_yolo = False
        
    def process_video_and_track(self, video_path, sample_rate=2, iou_thresh=0.5, sim_thresh=0.6, max_missing=3, min_det_score=0.6, min_tracklet_len=3, scene_thresh=0.85):
        """
        处理视频并生成轨迹片段 (Tracklets)
        sample_rate: 采样率，每隔N帧处理一次 (降低计算量)
        iou_thresh: 追踪时的 IOU 阈值
        sim_thresh: 追踪时的特征相似度阈值
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        tracklets = []
        active_tracklets = [] # 当前活跃的轨迹片段
        track_id_counter = 0
        
        print(f"开始处理视频: {total_frames} 帧, FPS: {fps:.2f}")
        pbar = tqdm(total=total_frames)
        
        frame_idx = 0
        prev_frame = None
        prev_hist = None
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # 仅处理采样帧
            if frame_idx % sample_rate == 0:
                try:
                    scene_cut = False
                    if prev_frame is not None:
                        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                        hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
                        cv2.normalize(hist, hist)
                        if prev_hist is not None:
                            corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                            scene_cut = corr < scene_thresh
                        prev_hist = hist
                    else:
                        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                        prev_hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
                        cv2.normalize(prev_hist, prev_hist)
                    
                    if scene_cut and active_tracklets:
                        tracklets.extend(active_tracklets)
                        active_tracklets = []
                    
                    # 1. 检测与特征提取
                    faces = self.app.get(frame)
                    timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)
                    
                    current_faces = []
                    for face in faces:
                        if float(face.det_score) < min_det_score:
                            continue
                        current_faces.append({
                            'frame_idx': frame_idx,
                            'timestamp': timestamp,
                            'embedding': face.embedding,
                            'bbox': face.bbox,
                            'det_score': float(face.det_score)
                        })
                    
                    if not current_faces and self.use_yolo and self.yolo is not None:
                        try:
                            res = self.yolo.predict(source=frame, verbose=False)
                            boxes = []
                            for b in res[0].boxes:
                                cls = int(b.cls)
                                if cls == 0:
                                    x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())
                                    boxes.append([x1, y1, x2, y2])
                            for box in boxes:
                                current_faces.append({
                                    'frame_idx': frame_idx,
                                    'timestamp': timestamp,
                                    'embedding': None,
                                    'bbox': np.array(box),
                                    'det_score': 0.5
                                })
                        except Exception:
                            pass
                    
                    # 2. 简单追踪逻辑 (Greedy Match)
                    # 将当前帧的人脸与上一帧活跃的轨迹进行匹配
                    # 匹配依据：位置重叠 (IOU) + 特征相似度 (Cosine Similarity)
                    
                    matched_track_indices = set()
                    matched_face_indices = set()
                    
                    # 遍历上一帧的活跃轨迹
                    for t_idx, tracklet in enumerate(active_tracklets):
                        last_face = tracklet.faces[-1]
                        best_iou = -1
                        best_sim = -1
                        best_face_idx = -1
                        
                        # 在当前帧找最佳匹配
                        for f_idx, face in enumerate(current_faces):
                            if f_idx in matched_face_indices:
                                continue
                                
                            # 计算 IOU
                            iou = self.compute_iou(last_face['bbox'], face['bbox'])
                            sim = -1
                            if last_face['embedding'] is not None and face['embedding'] is not None:
                                sim = self.compute_sim(last_face['embedding'], face['embedding'])
                            else:
                                sim = 1.0
                            
                            if iou > iou_thresh and (sim > sim_thresh or last_face['embedding'] is not None and face['embedding'] is None):
                                if sim > best_sim: # 优先匹配相似度最高的
                                    best_sim = sim
                                    best_iou = iou
                                    best_face_idx = f_idx
                        
                        if best_face_idx != -1:
                            # 匹配成功，加入轨迹
                            matched_face = current_faces[best_face_idx]
                            if matched_face['embedding'] is None:
                                matched_face['embedding'] = last_face['embedding']
                            tracklet.add_face(matched_face)
                            matched_track_indices.add(t_idx)
                            matched_face_indices.add(best_face_idx)
                    
                    # 3. 处理未匹配的活跃轨迹 -> 结束它们
                    new_active_tracklets = []
                    for t_idx, tracklet in enumerate(active_tracklets):
                        if t_idx in matched_track_indices:
                            new_active_tracklets.append(tracklet)
                        else:
                            tracklet.missing_count += 1
                            if tracklet.missing_count <= max_missing:
                                new_active_tracklets.append(tracklet)
                            else:
                                tracklets.append(tracklet)
                    
                    # 4. 处理未匹配的新人脸 -> 开启新轨迹
                    for f_idx, face in enumerate(current_faces):
                        if f_idx not in matched_face_indices:
                            new_track = Tracklet(track_id_counter)
                            new_track.add_face(face)
                            new_active_tracklets.append(new_track)
                            track_id_counter += 1
                            
                    active_tracklets = new_active_tracklets

                except Exception as e:
                    print(f"帧 {frame_idx} 处理出错: {e}")
            
            frame_idx += 1
            pbar.update(1)
            
        # 视频结束，归档剩余轨迹
        tracklets.extend(active_tracklets)
        
        cap.release()
        pbar.close()
        
        # 过滤过短的轨迹 (例如少于3帧的可能是误检)
        valid_tracklets = [t for t in tracklets if len(t.faces) >= min_tracklet_len]
        print(f"轨迹提取完成: 原始轨迹 {len(tracklets)} 条 -> 有效轨迹 {len(valid_tracklets)} 条")
        return valid_tracklets, fps

    def cluster_tracklets(self, tracklets, eps=0.55, min_samples=2, merge_sim_thresh=0.8):
        """
        对轨迹片段进行聚类，识别同一人物
        eps: DBSCAN 距离阈值 (越小越严格)
        """
        if not tracklets:
            return []
            
        print(f"正在对 {len(tracklets)} 条轨迹进行聚类...")
        
        # 提取每个轨迹的代表特征
        rep_embs = []
        for t in tracklets:
            emb = t.get_representative_embedding()
            rep_embs.append(emb if emb is not None else np.zeros((512,), dtype=np.float32))
        embeddings = np.array(rep_embs)
        
        # 归一化 (用于余弦距离等价计算)
        norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norm + 1e-10)
        
        # DBSCAN 聚类
        # metric='euclidean' 在归一化向量上等价于 余弦距离排序
        clustering = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean', n_jobs=-1)
        labels = clustering.fit_predict(embeddings)
        
        # 将聚类结果写回 Tracklet
        for idx, label in enumerate(labels):
            tracklets[idx].cluster_id = int(label)
            
        # 合并近似簇
        centroids = {}
        for cid in set(labels):
            if cid == -1:
                continue
            idxs = [i for i, l in enumerate(labels) if l == cid]
            if idxs:
                cemb = embeddings[idxs].mean(axis=0)
                cemb = cemb / (np.linalg.norm(cemb) + 1e-10)
                centroids[cid] = cemb
        to_merge = {}
        cids = list(centroids.keys())
        for i in range(len(cids)):
            for j in range(i+1, len(cids)):
                ci, cj = cids[i], cids[j]
                sim = float(np.dot(centroids[ci], centroids[cj]))
                if sim >= merge_sim_thresh:
                    to_merge[cj] = ci
        if to_merge:
            for t in tracklets:
                if t.cluster_id in to_merge:
                    t.cluster_id = to_merge[t.cluster_id]
        
        # 统计
        unique_ids = set(t.cluster_id for t in tracklets if t.cluster_id != -1)
        print(f"聚类完成，共识别出 {len(unique_ids)} 位独立人物 (Cluster ID != -1)")
        return tracklets
        

    def generate_timeline(self, tracklets, fps, sample_rate=2, gap_threshold_sec=2.0):
        """
        生成最终的时间轴结构化数据
        """
        frame_ms = (1000.0 / fps) * sample_rate if fps > 0 else 100.0
        gap_threshold_ms = max(gap_threshold_sec * 1000.0, frame_ms * 2)

        # 按 Cluster ID 分组
        clusters = defaultdict(list)
        for t in tracklets:
            if t.cluster_id == -1:
                continue # 忽略噪声
            
            if not t.faces:
                continue
            start_ts = t.faces[0]['timestamp']
            end_ts = t.faces[-1]['timestamp']
            if end_ts < start_ts:
                start_ts, end_ts = end_ts, start_ts
            clusters[t.cluster_id].append((start_ts, end_ts))
        
        timeline_output = []
        
        for cid, timestamps in clusters.items():
            timestamps.sort(key=lambda x: x[0])
            if not timestamps:
                continue
            
            segments = []
            start, prev_end = timestamps[0]
            
            for s, e in timestamps[1:]:
                if s - prev_end > gap_threshold_ms:
                    segments.append((start, prev_end))
                    start, prev_end = s, e
                else:
                    if e > prev_end:
                        prev_end = e
            segments.append((start, prev_end))
            
            # 格式化输出
            seg_formatted = []
            total_duration = 0
            
            for s, e in segments:
                # 单帧补齐一点时间以便显示
                if s == e:
                    e += frame_ms
                
                duration = e - s
                total_duration += duration
                
                seg_formatted.append({
                    "start_ms": round(s, 2),
                    "end_ms": round(e, 2),
                    "start_time_str": self.ms_to_time(s),
                    "end_time_str": self.ms_to_time(e)
                })
            
            timeline_output.append({
                "character_id": f"Person_{cid}",
                "segments": seg_formatted,
                "total_appearance_ms": round(total_duration, 2),
                "total_appearance_str": self.ms_to_time(total_duration)
            })
            
        # 按出场总时长排序 (主角在前)
        timeline_output.sort(key=lambda x: x['total_appearance_ms'], reverse=True)
        return timeline_output

    @staticmethod
    def compute_iou(boxA, boxB):
        # box: [x1, y1, x2, y2]
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

        iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
        return iou

    @staticmethod
    def compute_sim(emb1, emb2):
        # 计算余弦相似度
        return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-10)

    @staticmethod
    def ms_to_time(ms):
        seconds = int(ms / 1000)
        m, s = divmod(seconds, 60)
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI 视频人物提取与识别系统")
    parser.add_argument("--video", type=str, required=True, help="输入视频文件路径")
    parser.add_argument("--output", type=str, default="output.json", help="输出 JSON 结果路径")
    parser.add_argument("--sample_rate", type=int, default=2, help="采样率 (每隔N帧处理)")
    parser.add_argument("--iou_thresh", type=float, default=0.5, help="追踪 IOU 阈值")
    parser.add_argument("--sim_thresh", type=float, default=0.6, help="追踪相似度阈值")
    parser.add_argument("--max_missing", type=int, default=3, help="轨迹最大丢失帧数")
    parser.add_argument("--min_det_score", type=float, default=0.6, help="最小检测置信度")
    parser.add_argument("--min_tracklet_len", type=int, default=3, help="最小轨迹长度")
    parser.add_argument("--cluster_eps", type=float, default=0.55, help="聚类 eps")
    parser.add_argument("--cluster_min_samples", type=int, default=2, help="聚类最小样本数")
    parser.add_argument("--merge_sim_thresh", type=float, default=0.8, help="聚类后合并相似度阈值")
    parser.add_argument("--gap_threshold_sec", type=float, default=2.0, help="时间段合并阈值(秒)")
    parser.add_argument("--scene_thresh", type=float, default=0.85, help="镜头切分相似度阈值")
    parser.add_argument("--use_yolo", action="store_true", help="人脸缺失时启用 YOLO 兜底")
    parser.add_argument("--yolo_model", type=str, default="yolov8n", help="YOLO 模型名称或路径")
    parser.add_argument("--ctx_id", type=int, default=0, help="运行设备: 0 代表 GPU, -1 代表 CPU")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print(f"错误: 视频文件 '{args.video}' 不存在。")
        sys.exit(1)
    
    extractor = VideoCharacterExtractor(ctx_id=args.ctx_id, use_yolo=args.use_yolo, yolo_model=args.yolo_model)
    
    # 1. 处理视频并生成轨迹 (Tracking)
    tracklets, fps = extractor.process_video_and_track(
        args.video,
        sample_rate=args.sample_rate,
        iou_thresh=args.iou_thresh,
        sim_thresh=args.sim_thresh,
        max_missing=args.max_missing,
        min_det_score=args.min_det_score,
        min_tracklet_len=args.min_tracklet_len,
        scene_thresh=args.scene_thresh
    )
    
    if not tracklets:
        print("视频中未检测到有效的人脸轨迹。")
        sys.exit(0)

    # 2. 轨迹聚类 (Clustering)
    # eps=0.55 是 ArcFace 常用的经验阈值
    clustered_tracklets = extractor.cluster_tracklets(
        tracklets,
        eps=args.cluster_eps,
        min_samples=args.cluster_min_samples,
        merge_sim_thresh=args.merge_sim_thresh
    )
    
    # 3. 生成时间轴 (Timeline)
    timeline = extractor.generate_timeline(
        clustered_tracklets,
        fps,
        sample_rate=args.sample_rate,
        gap_threshold_sec=args.gap_threshold_sec
    )
    
    # 4. 保存结果
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(timeline, f, indent=2, ensure_ascii=False)
        
    print(f"处理成功！结果已保存至 {args.output}")
