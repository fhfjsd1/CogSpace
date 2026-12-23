# 🧠 CogSpace: Unleashing Spatial Intelligence in MLLMs via Decoupled Cognitive Agent

📖 **[Paper](https://arxiv.org/abs/2612.20859)**

CogSpace is a human-cognition-inspired 3D spatial-reasoning agent framework built upon Multimodal Large Language Models (MLLMs). It deeply decouples **perception, reasoning, and computation**. The interactively constructed **Spatial Mirror** provides an external, globally consistent, metric-level 3D representation, while **spatial cognitive primitives** abstract low-level geometry into reusable reasoning abilities. Given a video scene and a spatial VQA question, the pipeline outputs the predicted answer. With motion-aware, spatially uniform keyframe sampling for effective multi-view observation, CogSpace achieves highly competitive results across several benchmarks.

---

## 📰 News

- 🎉 **[Dec. 2026]** Our paper has been accepted by the **AAAI 2027 Main Technical Track**. We warmly welcome questions, feedback, and discussions through GitHub Issues!

---

## 📑 Contents

- [Method](#method)
- [Engineering Highlights](#engineering-highlights)
- [Getting Started](#getting-started)
- [Main Results](#main-results)
- [Discussion](#discussion)
- [Citation](#citation)
- [License](#license)

---

## 🔬 Method

![CogSpace Pipeline](assets/image.png)

The pipeline is implemented as a **LangGraph state machine** (`workflow/`). GPU-heavy stages run as isolated **Ray Serve** deployments sharing a single GPU. LLM calls go through a unified client factory (`llm_config.py`) that supports both cloud API (Alibaba DashScope / OpenAI-compatible) and a local **vLLM** server, switchable via `LLM_MODE`.

---

## 🛠️ Engineering Highlights

CogSpace is not only a research prototype; it is also designed to make a multi-model agent pipeline easier to run, inspect, and extend.

- **Explicit workflow orchestration.** The complete process is organized as a LangGraph state machine in `workflow/`. The control flow is visible in one place, and each stage can be modified or replaced independently.
- **Shared-GPU model serving.** Pi3X, SAM3, and Orient-Anything-V2 run as isolated Ray Serve deployments in `entrypoint/serve_models.py`. Each deployment is configured with a fractional GPU allocation, allowing vision services to coexist on one GPU while keeping their model-loading logic separate.
- **Interchangeable LLM backends.** `llm_config.py` wraps cloud APIs and local vLLM servers behind the same OpenAI-compatible client. Model settings can be managed through environment variables.
- **Inspectability by default.** Reconstruction arrays, selected keyframes, segmentation masks, instance geometry, generated pseudocode, and executable scripts are all saved as intermediate artifacts. Users can inspect the pipeline stage by stage rather than treating the agent as a black box.

---

## 🚀 Getting Started

The demo targets Linux and Python 3.10+. A CUDA-capable GPU is recommended. You will need either a DashScope/OpenAI-compatible API key for the default cloud mode or a locally served model through vLLM.

### 1. Get the source code

```bash
git clone https://github.com/fhfjsd1/CogSpace.git
cd CogSpace

# Pi3X — multi-view 3D reconstruction
git clone https://github.com/yyfz233/Pi3X.git pi3

# Orient-Anything-V2 — per-instance orientation estimation
# (vggt is already bundled inside, no separate clone needed)
git clone https://github.com/SpatialVision/Orient-Anything-V2.git Orient-Anything-V2-main
```

### 2. Install dependencies

```bash
conda create -n cogspace python=3.10 -y && conda activate cogspace

# Core package + Ray Serve + LangGraph (all declared in pyproject.toml)
pip install -e .
pip install -e ".[serve]"

# SAM3 requires the transformers dev branch (maybe not on PyPI)
pip install --force-reinstall "git+https://github.com/huggingface/transformers.git"
```

> For local vLLM inference add `pip install -e ".[vllm]"`.

### 3. Download model checkpoints

Place all weights under `ckpt/` in the project root:

| Model                        | Where to get it                                                                                   | Local path                                             |
| ---------------------------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| **SAM3** (gated)       | Request access at [facebook/sam3](https://huggingface.co/facebook/sam3), then download             | `ckpt/sam3/`                                         |
| **Pi3X**               | [yyfz233/Pi3X](https://huggingface.co/yyfz233/Pi3X) — place manually                              | `ckpt/pi3x/`                                         |
| **Orient-Anything-V2** | [Viglong/OriAnyV2_ckpt](https://huggingface.co/Viglong/OriAnyV2_ckpt) — place manually            | `ckpt/orianyv2/demo_ckpts/rotmod_realrotaug_best.pt` |
| **DINOv2**             | Auto-downloaded (backbone shared by Pi3X and OrientV2)                                            | HF cache                                               |
| **Depth Anything V3**  | [LiheYoung/depth-anything-v3](https://huggingface.co/LiheYoung) — only needed for `query_depth` | Set via `set_da3_model_dir()`                        |

### 4. Configure the LLM

Set the following environment variables before running:

```bash
# --- Cloud API (default, recommended) ---
export LLM_MODE=api
export DASHSCOPE_API_KEY=sk-your-key-here   # or OPENAI_API_KEY for OpenAI

# --- Local vLLM (optional) ---
# export LLM_MODE=local
# export VLLM_BASE_URL=http://127.0.0.1:8100/v1
# export VLLM_MODEL_NAME=Qwen/Qwen2.5-7B-Instruct   # must match what vLLM is serving
# export VLLM_MODEL_PATH=/path/to/your/model
```

In API mode, planning and code generation default to `qwen3.5-plus`. Point recall and instance selection use `qwen-vl-plus`. If you use another API provider, set `LLM_CHAT_MODEL`, `LLM_CODE_MODEL`, and `LLM_VLM_MODEL` to model IDs it supports. Use `LLM_API_BASE_URL` for a custom endpoint. In local mode every call uses the single model named by `VLLM_MODEL_NAME`.

### 5. Run

A bundled ARKitScenes test case (scene `41069025`, question id `957`) is pre-configured in `entrypoint/run_graph.py`. Its raw frames are provided in `raw_frames/raw_frames.zip`; extract them from the project root before the first run:

```bash
unzip raw_frames/raw_frames.zip
python START.py run
```

The second command starts a Ray head node, deploys all three vision models on Ray Serve, and runs the full LangGraph inference pipeline.

Other useful commands:

```bash
python START.py deploy-models  # Deploy services and keep them alive
python START.py run-only       # Run inference when services are already available
python START.py stop           # Stop Ray and vLLM services
```

Run `python START.py --help` for all options, including local LLM configuration.

---

## 📊 Main Results

We evaluate CogSpace on seven benchmarks—VSI-Bench, MindCube-tiny, MMSI-Bench, BLINK, 3DSRBench, RoboSpatial, and CV-Bench—covering numerical reasoning, multi-view understanding, relative direction, object localization, orientation, and general 3D understanding. CogSpace achieves competitive and balanced performance compared with open-source MLLMs, proprietary models, 3D-specific models, and other spatial agents.

![Experimental Results](assets/exp.png)

---

## 💬 Discussion

We refactored our experimental code into this demo to show how CogSpace works in practice. It covers engineering details we left out of the [paper](https://arxiv.org/abs/2612.20859). Before release, we tested the demo on a small set of examples. We adjusted some settings to make the demo more reliable. The paper describes the settings and results for the benchmark evaluations.

Whether you are adapting the pipeline to your own data or building a new spatial agent, we hope this repository gives you a friendly and practical starting point for further development. We welcome questions, bug reports, and ideas for new tasks in [GitHub Issues](https://github.com/fhfjsd1/CogSpace/issues). Pull requests are welcome too!

We thank GPT for helping us create and polish this project.

---

## 📝 Citation

If CogSpace is useful for your research or applications, please consider citing our paper:

```bibtex
@inproceedings{cogspace2027,
  title     = {CogSpace: Unleashing Spatial Intelligence in MLLMs via Decoupled Cognitive Agent},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

---

## 📄 License

This project is released under the [MIT License](LICENSE). The vendored third-party code retains its original licenses.
