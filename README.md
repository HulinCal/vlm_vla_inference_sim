# 轻量化 VLM/VLA 本地仿真推理系统

针对**具身智能入门缺少机器人硬件**的痛点，搭建一套 PC 端纯软件的轻量化量化仿真链路：
无需实体机械臂即可跑通「视觉感知 → 跨模态对齐 → VLM 图文问答 / VLA 动作预测 → 软件仿真」全流程。

## 系统架构

```
┌──────────────┐   ┌──────────────────┐   ┌─────────────────────────┐
│  输入图像     │──▶│  视觉端 (SigLIP)  │──▶│  对齐层 (MLP 跨模态投影) │
│  + 自然语言   │   │  动态分辨率分块   │   │  像素重组 4× + 12288→960 │
└──────────────┘   └──────────────────┘   └────────────┬────────────┘
                                                        │
                       ┌────────────────────────────────┴────────┐
                       ▼                                         ▼
              ┌─────────────────┐                      ┌──────────────────┐
              │  VLM 分支        │                      │  VLA 分支         │
              │  Qwen2.5-VL GGUF │                      │  SmolVLA         │
              │  (IQ4_XS 量化)   │                      │  流匹配动作采样  │
              │  图文问答 + 抗幻觉│                      │  50×7 动作块     │
              └────────┬────────┘                      └────────┬─────────┘
                       │                                        │
                       ▼                                        ▼
              ┌─────────────────┐                      ┌──────────────────┐
              │  Gradio 文本输出 │                      │  7-DoF 软件仿真器 │
              │  (VQA 回答)      │                      │  正向运动学可视化 │
              └─────────────────┘                      └──────────────────┘
```

## 项目结构

```
vlm-vla-sim/
├── app.py                       # Gradio UI（VLM 问答 / VLA 仿真 / 关于 三标签页）
├── run.sh                       # 启动脚本（修复 conda libstdc++ 冲突）
├── config.py                    # 模型路径、架构常量、归一化统计
├── requirements.txt             # 依赖清单
├── vision/                      # 视觉端
│   ├── siglip_encoder.py        #   SigLIP ViT (patch16, 512×512, 12层) + 动态分辨率 resize_with_pad
│   └── projection.py            #   MLP 跨模态投影 (像素重组 4× → Linear 12288→960)
├── vlm/                         # VLM 分支
│   └── qwen_backend.py          #   Qwen2.5-VL GGUF (IQ4_XS) via llama-cpp-python，含幻觉抑制
├── vla/                         # VLA 分支
│   └── model.py                 #   SmolVLA 离线复现：流匹配动作采样
└── simulator/                   # 软件机器人仿真
    └── robot_sim.py             #   7-DoF 机械臂正向运动学 + PIL 轨迹可视化
```

## 模型说明

| 模块 | 模型 | 路径 | 说明 |
|------|------|------|------|
| VLM | Qwen2.5-VL-7B-Instruct | `/usr/models/Qwen2.5-VL-7B-Instruct-IQ4_XS.gguf` | GGUF IQ4_XS 量化，配 `mmproj-F16.gguf` 视觉投影器 |
| VLA | SmolVLA (lerobot/smolvla_libero) | `/usr/models/smolvla_libero/` | safetensors 权重 + 配置 + 归一化统计 |
| 分词器 | SmolVLM2-500M-Video-Instruct | `/usr/models/SmolVLM2-500M-Video-Instruct` | 本地预置，VLA 分支使用 |

## 关键实现细节

### 视觉端 — SigLIP + 动态分辨率分块
- 12 层 SigLIP ViT，patch 16×16，输入 512×512，输出 1024 个 patch 特征（768-d）。
- `resize_with_pad`：任意分辨率图像按长宽比缩放后填充至 512×512，保持 patch 网格稳定。

### 对齐层 — MLP 跨模态投影
- 4×4 像素重组（pixel-unshuffle）将 1024 patch → 64 token（12288-d）。
- 单层 Linear 投影到 960-d 语言模型嵌入空间，缓解视觉-语言模态鸿沟。

### VLM 分支 — Qwen2.5-VL 量化推理 + 幻觉优化
- llama-cpp-python 加载 GGUF IQ4_XS 量化模型，支持 CUDA 加速。
- 幻觉优化三重策略：
  1. **接地系统提示**：强制只描述图中直接可见内容，不可推测/捏造。
  2. **低温度采样**：temperature=0.2，top_p=0.8。
  3. **重复惩罚**：frequency_penalty=0.3、presence_penalty=0.2，抑制重复性幻觉 token。

### VLA 分支 — SmolVLA 流匹配动作预测
- 忠实复现 lerobot SmolVLA 架构（仅推理路径），权重从 `model.safetensors` 直接映射加载：
  - **SmolVLM2 文本解码器**：16 层 Llama，960-d，15 注意力头 / 5 KV 头 / head_dim 64。
  - **动作专家**：16 层，720-d，自注意力（偶数层）与交叉注意力（奇数层，从 VLM K/V 投影）交替。
  - **流匹配采样**：10 步去噪，从高斯噪声生成 50 步 × 7-DoF 动作块。
- 输入：3 路摄像头图像（256×256）+ 自然语言指令（SmolLM2 分词，max_len=48）+ 8-d 状态。
- 输出：unnormalized 7-DoF 动作（6 关节弧度 + 1 夹爪），用 libero 数据集的 mean/std 反归一化。

### 软件机器人仿真
- 7-DoF 机械臂：6 关节角度 + 1 夹爪开合。
- 简化平面正向运动学渲染（4 连杆），PIL 绘制关键帧与末端轨迹。
- 接收动作块逐帧步进，无硬件依赖。

## 安装与运行

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> 注：`llama-cpp-python` 需带 CUDA 支持。若已装为 CPU 版，重装：
> `CMAKE_ARGS="-DGGML_CUDA=on" pip install --force-reinstall --no-cache-dir llama-cpp-python`

### 2. 准备模型文件

确保以下模型文件已放置在 `/usr/models/` 下（见上表）：
- `Qwen2.5-VL-7B-Instruct-IQ4_XS.gguf` + `mmproj-F16.gguf`
- `smolvla_libero/`（含 `model.safetensors`、`config.json`、归一化统计）
- `SmolVLM2-500M-Video-Instruct/`（含分词器与配置文件）

### 3. 启动应用

```bash
cd vlm-vla-sim
./run.sh
```

浏览器打开 **http://localhost:7860**。

> ⚠️ **必须用 `run.sh` 启动**，不要直接 `python3 app.py`。
> 原因：conda 自带的 `libstdc++.so.6` (6.0.29) 缺 `GLIBCXX_3.4.30`，会导致 llama_cpp 的 CUDA 库加载失败。
> `run.sh` 通过 `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6` 强制加载系统新版（6.0.33）解决此冲突。

注：如果conda环境安装了相应的库，请做相应的修改（这里libstdc++.so.6的库安装在了/usr/lib/x86_64-linux-gnu/目录下）。

## 使用说明

### VLM 图文问答
1. 切到「VLM 图文问答」标签页。
2. 上传图像，输入问题（如「图中可见哪些物体？」）。
3. 调节温度滑块（低=少幻觉），点击「推理」获取接地回答。

### VLA 仿真控制
1. 切到「VLA 仿真控制」标签页。
2. 上传场景图像，输入自然语言指令（如 `pick up the red cup`）。
3. 点击「预测动作并仿真」：
   - 模型预测 50 步 × 7-DoF 动作块。
   - 仿真器逐帧执行，展示关键帧画廊与末端轨迹图。
4. 点击「重置仿真器」回到 home 位姿。

## 环境要求

- Python 3.12
- PyTorch 2.x（CUDA 可选；GPU 不可用时自动回退 CPU）
- 模型文件需预先放置在 `/usr/models/`（见上表）
- 首次启动会延迟加载模型，请耐心等待

## 技术栈

- **PyTorch** — VLA 模型实现与推理
- **transformers** — SmolVLM2 分词器
- **llama-cpp-python** — Qwen2.5-VL GGUF 量化推理
- **safetensors** — SmolVLA 权重加载
- **Gradio** — Web UI
- **PIL** — 仿真可视化

## 已知限制

- 软件仿真器为简化正向运动学，仅用于演示控制闭环，非物理精确。
- VLA 单次推理在 CPU 上约几十秒；GPU 可用时自动用 bfloat16 加速。
- VLA 仿真页将同一张上传图像作为 3 路摄像头输入（演示简化）。
