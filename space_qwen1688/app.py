import os
import torch
import time
import secrets
import gradio as gr
import uvicorn
import spaces
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen3-4B"
ADAPTER_REPO = "ntquang0410/qwen4b-tiki-campaign-1792"
ADAPTER_SUBFOLDER = "legacy/qwen4b_a_natural_s42"
BASE_LOCAL = "/tmp/qwen_base"
ADAPTER_LOCAL = "/tmp/qwen_adapter"

SYSTEM = (
    "You are a professional Vietnamese-to-Simplified Chinese e-commerce translator. "
    "Translate the user text into Simplified Chinese. Preserve numbers, units and brand names. "
    "Return only the translation, no explanation."
)

_MODEL = None
_TOKENIZER = None


def _ensure_downloaded():
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "Thiếu secret HF_TOKEN. Vào Settings → Variables and secrets, thêm HF_TOKEN "
            "(read token đọc repo ntquang0410/qwen4b-tiki-campaign-1792)."
        )
    snapshot_download(
        BASE_MODEL, token=token, local_dir=BASE_LOCAL,
        allow_patterns=["*.json", "*.safetensors", "*.model", "tokenizer*", "*.txt"],
    )
    snapshot_download(
        ADAPTER_REPO, repo_type="model", token=token, local_dir=ADAPTER_LOCAL,
        allow_patterns=[f"{ADAPTER_SUBFOLDER}/*"],
    )


def _load():
    global _MODEL, _TOKENIZER
    if _MODEL is not None:
        return
    _ensure_downloaded()
    _TOKENIZER = AutoTokenizer.from_pretrained(BASE_LOCAL, local_files_only=True, trust_remote_code=True)
    if _TOKENIZER.pad_token is None:
        _TOKENIZER.pad_token = _TOKENIZER.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        BASE_LOCAL, local_files_only=True, torch_dtype=torch.float16,
        device_map="cuda", trust_remote_code=True,
    )
    adapter_dir = os.path.join(ADAPTER_LOCAL, ADAPTER_SUBFOLDER)
    _MODEL = PeftModel.from_pretrained(base, adapter_dir).eval()


@spaces.GPU(duration=30)
def translate(text: str, field: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    if not torch.cuda.is_available():
        return "⚠️ ZeroGPU chưa cấp GPU. Thử lại sau vài giây."
    try:
        _load()
    except Exception as e:
        return f"⚠️ {e}"
    max_new = {"title": 64, "attribute": 256, "description": 768}.get(field, 256)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": text}]
    prompt = _TOKENIZER.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = _TOKENIZER(prompt, return_tensors="pt", truncation=True, max_length=1792).to(_MODEL.device)
    with torch.inference_mode():
        out = _MODEL.generate(
            **enc, max_new_tokens=max_new, do_sample=False,
            eos_token_id=_TOKENIZER.eos_token_id, pad_token_id=_TOKENIZER.pad_token_id)
    return _TOKENIZER.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True).strip()


with gr.Blocks(title="Qwen3-4B — 1688 Translator") as demo:
    gr.Markdown(
        "# Qwen3-4B — Dịch Việt → Trung cho 1688\n"
        "Adapter: **Qwen3-4B A-natural s42** (legacy, COMET-da 1688 **0.8584**). "
        "Lần gọi đầu sẽ tải model (~8 GB) nên có thể chậm."
    )
    with gr.Row():
        inp = gr.Textbox(label="Tiếng Việt", lines=6, placeholder="Nhập tên/mô tả sản phẩm...")
        out = gr.Textbox(label="中文", lines=6)
    field = gr.Dropdown(["title", "attribute", "description"], value="title", label="Loại trường")
    btn = gr.Button("Dịch", variant="primary")
    btn.click(translate, [inp, field], out)
    gr.Examples(
        examples=[["Áo thun nam cotton form rộng", "title"],
                  ["Chất liệu: cotton; Xuất xứ: Việt Nam", "attribute"]],
        inputs=[inp, field],
    )
    gr.Markdown(
        "⚠️ Space dùng **ZeroGPU**; nếu hết quota, thử lại sau. "
        "Cần secret `HF_TOKEN` để đọc adapter private."
    )



# ---------------- OpenAI-compatible API ----------------
app = FastAPI()
MODEL_ID = "qwen4b-1688-translator"
_API_KEY = os.environ.get("API_KEY", "")


def _auth_ok(request: Request) -> bool:
    if not _API_KEY:
        return True
    auth = request.headers.get("authorization", "")
    return auth == f"Bearer {_API_KEY}"


def _error(msg: str, code: int = 400, typ: str = "invalid_request_error"):
    return JSONResponse({"error": {"message": msg, "type": typ, "code": code}}, status_code=code)


def _field_from(body: dict) -> str:
    f = str(body.get("field") or "").lower()
    if f in ("title", "attribute", "description"):
        return f
    m = str(body.get("model") or "").lower()
    if "title" in m:
        return "title"
    if "desc" in m:
        return "description"
    if "attr" in m:
        return "attribute"
    return "attribute"


def _max_new(body: dict, field: str) -> int:
    mt = body.get("max_tokens") or body.get("max_completion_tokens")
    if mt:
        return max(1, min(int(mt), 768))
    return {"title": 64, "attribute": 256, "description": 768}.get(field, 256)


app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": MODEL_ID, "object": "model", "created": int(time.time()),
                  "owned_by": "ntquang0410"}],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    if not _auth_ok(request):
        return _error("Invalid API key", 401, "authentication_error")
    try:
        body = await request.json()
    except Exception:
        return _error("Invalid JSON body")
    if body.get("stream"):
        return _error("stream=true chưa hỗ trợ; dùng stream=false", 400)
    msgs = body.get("messages") or []
    user = [m for m in msgs if m.get("role") == "user"]
    if not user:
        return _error("messages phải có ít nhất một role=user")
    content = user[-1].get("content", "")
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    text = str(content or "").strip()
    if not text:
        return _error("user content rỗng")
    field = _field_from(body)
    max_new = _max_new(body, field)
    try:
        out = await run_in_threadpool(translate, text, field)
    except Exception as e:
        return _error(f"{type(e).__name__}: {e}", 500, "server_error")
    if out.startswith("⚠️"):
        return _error(out, 503, "server_error")
    created = int(time.time())
    pt = max(1, len(text) // 2)
    ct = max(1, len(out) // 2)
    return {
        "id": f"chatcmpl-{secrets.token_hex(8)}",
        "object": "chat.completion",
        "created": created,
        "model": body.get("model") or MODEL_ID,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": out},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
        # Tương thích adapter extension yêu cầu mảng translations
        "translations": [out],
        "translation": out,
        "data": [{"translation": out}],
    }


@app.post("/v1/completions")
async def completions(request: Request):
    if not _auth_ok(request):
        return _error("Invalid API key", 401, "authentication_error")
    try:
        body = await request.json()
    except Exception:
        return _error("Invalid JSON body")
    text = str(body.get("prompt") or "").strip()
    if not text:
        return _error("prompt rỗng")
    field = _field_from(body)
    try:
        out = await run_in_threadpool(translate, text, field)
    except Exception as e:
        return _error(f"{type(e).__name__}: {e}", 500, "server_error")
    if out.startswith("⚠️"):
        return _error(out, 503, "server_error")
    return {
        "id": f"cmpl-{secrets.token_hex(8)}", "object": "text_completion",
        "created": int(time.time()), "model": body.get("model") or MODEL_ID,
        "choices": [{"index": 0, "text": out, "finish_reason": "stop"}],
        "translations": [out],
        "translation": out,
        "data": [{"translation": out}],
    }


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID, "gpu": torch.cuda.is_available()}


try:
    _ensure_downloaded()
except Exception as e:
    print("pre-download skipped:", e)

app = gr.mount_gradio_app(app, demo, path="/")
uvicorn.run(app, host="0.0.0.0", port=7860)
