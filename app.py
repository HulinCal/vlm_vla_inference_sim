"""Gradio app: lightweight VLM/VLA local simulation inference system.

Tabs:
  1. VLM 问答   — upload an image, ask a question, get a grounded answer (Qwen2.5-VL GGUF).
  2. VLA 仿真   — upload a scene image + instruction, predict a 7-DoF action chunk,
                   step the software robot simulator, and visualize the trajectory.

Models are loaded lazily on first use to keep startup fast.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# Make local modules importable when running `python app.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr
import numpy as np
import torch
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("app")

def _pick_device() -> str:
    """Detect CUDA but verify a tiny allocation actually works (some environments
    report cuda.is_available()=True yet fail to open a context). Falls back to CPU."""
    if not torch.cuda.is_available():
        return "cpu"
    try:
        torch.zeros(1, device="cuda")
        return "cuda"
    except Exception as e:
        log.warning("CUDA detected but unusable (%s); falling back to CPU.", e)
        return "cpu"


DEVICE = _pick_device()

# Lazily-instantiated singletons.
_VLM: "QwenVLBackend | None" = None
_VLA: "SmolVLA | None" = None
_SIM = None  # RobotSimulator, created per-session


def get_vlm():
    global _VLM
    if _VLM is None:
        from vlm import QwenVLBackend
        log.info("Initializing Qwen2.5-VL backend ...")
        _VLM = QwenVLBackend(n_gpu_layers=-1 if DEVICE == "cuda" else 0)
    return _VLM


def get_vla():
    global _VLA
    if _VLA is None:
        from vla import SmolVLA
        log.info("Loading SmolVLA on %s ...", DEVICE)
        _VLA = SmolVLA().to(DEVICE).to(torch.bfloat16 if DEVICE == "cuda" else torch.float32)
        _VLA.load_pretrained()
        _VLA.eval()
        log.info("SmolVLA ready.")
    return _VLA


def get_sim():
    global _SIM
    if _SIM is None:
        from simulator import RobotSimulator
        _SIM = RobotSimulator()
    return _SIM


# --------------------------------------------------------------------------- #
# VLM tab
# --------------------------------------------------------------------------- #
def vlm_chat(image: Image.Image, question: str, temperature: float):
    if image is None:
        return "请上传一张图像。"
    if not question.strip():
        return "请输入问题。"
    try:
        ans = get_vlm().chat(image, question, temperature=float(temperature))
        return ans or "(模型未返回内容)"
    except Exception as e:
        log.exception("VLM chat failed")
        return f"[错误] {e}"


# --------------------------------------------------------------------------- #
# VLA tab
# --------------------------------------------------------------------------- #
def vla_predict(image: Image.Image, instruction: str):
    if image is None:
        return None, "请上传场景图像。", ""
    if not instruction.strip():
        return None, "请输入自然语言指令。", ""
    try:
        vla = get_vla()
        sim = get_sim()
        state = torch.from_numpy(sim.get_state_vector()).float()
        # Use the uploaded image as all 3 cameras (demo simplification).
        imgs = [image, image, image]
        dtype = next(vla.parameters()).dtype
        with torch.autocast(DEVICE, dtype=dtype, enabled=(DEVICE == "cuda")):
            actions = vla.predict_actions(imgs, instruction, state, device=DEVICE)
        actions = actions.float().cpu().numpy()
        # Execute the chunk in the simulator, capturing frames.
        frames: list[Image.Image] = []
        sim.reset()
        sim.execute_chunk(actions, callback=lambda im, _: frames.append(im))
        # Build a compact text summary.
        summary = (
            f"指令: {instruction}\n"
            f"预测动作块形状: {actions.shape} (chunk_size × action_dim)\n"
            f"首帧动作: {np.round(actions[0], 3).tolist()}\n"
            f"末帧动作: {np.round(actions[-1], 3).tolist()}\n"
            f"已仿真步数: {len(frames)}"
        )
        traj = sim.render_trajectory()
        # Return first frame, last frame, trajectory, and an animated gif-like gallery.
        gallery = [frames[0], frames[len(frames) // 2], frames[-1]] if len(frames) >= 3 else frames
        return gallery, summary, traj
    except Exception as e:
        log.exception("VLA predict failed")
        return None, f"[错误] {e}", None


def vla_reset():
    sim = get_sim()
    sim.reset()
    return sim.render(), "仿真器已重置到 home 位姿。"


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
CSS = """
.gradio-container {max-width: 1100px !important}
.title {text-align: center; margin-bottom: 6px}
"""

with gr.Blocks(title="轻量化 VLM/VLA 本地仿真推理系统") as demo:
    gr.Markdown("# 轻量化 VLM/VLA 本地仿真推理系统\n"
                "视觉端 SigLIP + 动态分辨率分块 · MLP 跨模态投影 · "
                "VLM: Qwen2.5-VL (GGUF IQ4_XS) · VLA: SmolVLA 流匹配动作预测 · 纯软件仿真")
    with gr.Tab("VLM 图文问答"):
        with gr.Row():
            with gr.Column():
                vlm_img = gr.Image(label="图像", type="pil", sources=["upload", "webcam"])
                vlm_q = gr.Textbox(label="问题", placeholder="图中可见哪些物体？")
                vlm_temp = gr.Slider(0.0, 1.0, 0.2, step=0.05, label="温度 (低=少幻觉)")
                vlm_btn = gr.Button("推理", variant="primary")
            with gr.Column():
                vlm_out = gr.Textbox(label="回答", lines=8)
        vlm_btn.click(vlm_chat, [vlm_img, vlm_q, vlm_temp], vlm_out)
        gr.Markdown(
            "*幻觉优化*: 系统提示强制只描述图中可见内容；低温度 + frequency/presence penalty 抑制重复。"
        )

    with gr.Tab("VLA 仿真控制"):
        with gr.Row():
            with gr.Column():
                vla_img = gr.Image(label="场景图像", type="pil", sources=["upload", "webcam"])
                vla_inst = gr.Textbox(label="自然语言指令",
                                      placeholder="例如: pick up the red cup",
                                      value="pick up the object")
                vla_btn = gr.Button("预测动作并仿真", variant="primary")
                vla_reset_btn = gr.Button("重置仿真器")
            with gr.Column():
                vla_gallery = gr.Gallery(label="仿真关键帧", columns=3, height=300)
                vla_traj = gr.Image(label="末端轨迹")
                vla_log = gr.Textbox(label="状态", lines=8)
        vla_btn.click(vla_predict, [vla_img, vla_inst], [vla_gallery, vla_log, vla_traj])
        vla_reset_btn.click(vla_reset, None, [vla_traj, vla_log])

    with gr.Tab("关于"):
        gr.Markdown(
            "## 架构\n"
            "- **视觉端**: SigLIP ViT (patch 16, 512×512, 1024 patches) + 动态分辨率 resize-with-pad\n"
            "- **对齐层**: 像素重组 (4×) + MLP 投影 12288→960\n"
            "- **VLM 分支**: Qwen2.5-VL GGUF (IQ4_XS) via llama-cpp-python (CUDA)\n"
            "- **VLA 分支**: SmolVLA = SmolVLM2 文本解码器 (16层) + 动作专家 (16层, 720-d), "
            "流匹配 (10 步) 生成 50 步 × 7-DoF 动作块\n"
            "- **仿真**: 纯软件 7-DoF 机械臂正向运动学可视化\n\n"
            "## 模型路径\n"
            "- `/usr/models/Qwen2.5-VL-7B-Instruct-IQ4_XS.gguf`\n"
            "- `/usr/models/smolvla_libero/`\n"
        )


if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860, share=False, css=CSS)
