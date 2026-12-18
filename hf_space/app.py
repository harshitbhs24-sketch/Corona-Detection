"""Hugging Face Space entry point (Gradio SDK).

Serves the MLEE Scan Lab website (FastAPI backend + static frontend, see website/) on port 7860.
A tiny Gradio page is mounted at /gradio so the Space also satisfies the Gradio SDK / ZeroGPU checks;
all inference runs on CPU (the models are small) - no GPU is needed.

Run locally:  python app.py   ->  http://localhost:7860
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TORCH_HOME", os.path.join(HERE, "torch_hub"))      # ImageNet ResNet-18 weights shipped in torch_hub/ (works offline)
os.environ.setdefault("MLEE_MODEL_VERSION", "v2")                         # robust models; "v1" = standard models (not shipped here)
sys.path.insert(0, os.path.join(HERE, "website", "backend"))

import gradio as gr

try:                                    # present on Hugging Face Spaces; harmless locally
    import spaces
    _gpu = spaces.GPU
except Exception:
    _gpu = lambda fn: fn

import server                            # website/backend/server.py  (FastAPI app: /api/* + static frontend)


@_gpu
def _gpu_ping():
    """Trivial GPU-decorated function so a ZeroGPU Space finds one at start-up. The real models run on CPU."""
    return "ok"


with gr.Blocks(title="MLEE Medical Image AI") as demo:
    gr.Markdown(
        "# MLEE Medical Image AI\n"
        "## ⚠️ Research demo for coursework — NOT a medical diagnosis\n"
        "Do not upload real patient images you are not allowed to share, and do not use any result for a health decision.\n\n"
        "👉 **[Open the full website](/)** (Analyze, Results, Training, Metrics explained, Methods)."
    )
    gr.Button("Health check").click(_gpu_ping, outputs=gr.Textbox(label="status"))

# Gradio (and, on ZeroGPU, the platform) must own the server process, so we launch the Gradio demo normally and then put the
# website on the same server: Gradio's own landing page at "/" is removed and the FastAPI site is mounted at "/".
port = int(os.environ.get("GRADIO_SERVER_PORT", os.environ.get("PORT", "7860")))
demo.launch(server_name="0.0.0.0", server_port=port, prevent_thread_lock=True, show_error=True, quiet=True,
            ssr_mode=False)      # no Node SSR front server: it would sit on 7860 and swallow every non-Gradio route (/api/*, /app.js ...)
_app = demo.app
_app.router.routes = [r for r in _app.router.routes if getattr(r, "path", None) not in ("/", "", "/{path:path}")]
_app.mount("/", server.app)
print(f"MLEE website ready on port {port}", flush=True)
demo.block_thread()
