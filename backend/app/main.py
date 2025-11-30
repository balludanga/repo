from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from dotenv import load_dotenv
from typing import List, Dict, Any, Optional
import json
from pathlib import Path
import logging
import traceback
import importlib
import threading
import time
import re
import hashlib
from collections import OrderedDict

# Optional/soft imports: make heavy deps optional so the module can be
# imported in environments that don't have faiss/numpy/requests installed.
try:
    import numpy as np
except Exception:
    np = None

try:
    import faiss
except Exception:
    faiss = None

try:
    import requests
except Exception:
    requests = None

try:
    from google.auth.transport.requests import Request as GoogleRequest
    from google.oauth2 import service_account
except Exception:
    GoogleRequest = None
    service_account = None

# Sentence-transformers is optional for local embedding; defer heavy import
# until needed. `sbert` will be set at runtime when first used.
sbert = None

# Simple in-memory LRU cache for embeddings computed via subprocess.
# Key: sha256(text) -> numpy array (or list). Protect with a lock.
_EMB_CACHE = OrderedDict()
_EMB_CACHE_LOCK = threading.Lock()
_EMB_CACHE_MAX = int(os.environ.get('EMBEDDING_CACHE_MAX', '1024'))

load_dotenv('backend/.env')

app = FastAPI(title="UPSC Chat - Backend")


@app.on_event('startup')
def _prewarm_llama_on_startup():
    """Prewarm the local Llama model on FastAPI startup if configured.

    This blocks startup until the model is loaded so the first request
    doesn't pay the load penalty. If you prefer background loading, we can
    change this to spawn a thread instead.
    """
    logger = logging.getLogger('backend.app')
    if ANYTHINGLLM_LOCAL_ENABLED and ANYTHINGLLM_LOCAL_MODEL_PATH:
        try:
            logger.info('Prewarming local Llama model from %s', ANYTHINGLLM_LOCAL_MODEL_PATH)
            # get_llama() initializes and caches the model instance
            get_llama()
            logger.info('Prewarm complete: Llama model ready')
        except Exception as e:
            logger.exception('Failed to prewarm Llama model: %s', e)


@app.on_event('shutdown')
def _close_llama_on_shutdown():
    """Attempt to close the cached Llama instance on shutdown to avoid
    destructor warnings and release resources cleanly.
    """
    logger = logging.getLogger('backend.app')
    global _LLAMA_INSTANCE
    try:
        if _LLAMA_INSTANCE is not None:
            logger.info('Closing cached Llama instance')
            try:
                close_fn = getattr(_LLAMA_INSTANCE, 'close', None)
                if callable(close_fn):
                    close_fn()
            except Exception as e:
                logger.exception('Error while closing Llama: %s', e)
            _LLAMA_INSTANCE = None
            logger.info('Llama instance closed')
    except Exception as e:
        logger.exception('Unexpected error in shutdown handler: %s', e)

OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')
GOOGLE_SERVICE_ACCOUNT = os.environ.get('GOOGLE_APPLICATION_CREDENTIALS')
GEMINI_MODEL = os.environ.get('GEMINI_MODEL', 'models/text-bison-001')
ANYTHINGLLM_API_KEY = os.environ.get('ANYTHINGLLM_API_KEY')
ANYTHINGLLM_URL = os.environ.get('ANYTHINGLLM_URL')
ANYTHINGLLM_LOCAL_ENABLED = os.environ.get('ANYTHINGLLM_LOCAL_ENABLED', 'false').lower() in ('1','true','yes')
ANYTHINGLLM_LOCAL_MODEL_PATH = os.environ.get('ANYTHINGLLM_LOCAL_MODEL_PATH')
# Allow overriding the absolute local generation cap via env var for testing/tuning
try:
    ANYTHINGLLM_LOCAL_MAX_GEN = int(os.environ.get('ANYTHINGLLM_LOCAL_MAX_GEN', '2048'))
except Exception:
    ANYTHINGLLM_LOCAL_MAX_GEN = 2048


class ChatRequest(BaseModel):
    query: str
    top_k: int = 4
    debug: bool = False


class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]] = []
    # Optional debug fields: returned only when `debug` is requested.
    prompt: Optional[str] = None
    context_block: Optional[str] = None

def load_index(index_path: str = 'vector-db/index'):
    index_dir = Path(index_path)
    meta_file = index_dir / 'meta.json'
    faiss_file = index_dir / 'faiss.index'
    np_file = index_dir / 'embeddings.npy'

    meta = []
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding='utf-8'))
        except Exception:
            meta = []

    # Prefer faiss index if both faiss and an index file are available.
    if faiss is not None and faiss_file.exists():
        try:
            idx = faiss.read_index(str(faiss_file))
            return {'type': 'faiss', 'index': idx, 'meta': meta}
        except Exception:
            # Fall through to numpy fallback if available
            pass

    # Numpy-based fallback when embeddings.npy exists and numpy is available
    if np is not None and np_file.exists():
        try:
            embeddings = np.load(str(np_file))
            return {'type': 'numpy', 'embeddings': embeddings, 'meta': meta}
        except Exception:
            return None

    # No suitable index/embeddings available
    return None
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding='utf-8'))

    if faiss and faiss_file.exists():
        idx = faiss.read_index(str(faiss_file))
        return {'type': 'faiss', 'index': idx, 'meta': meta}
    elif np_file.exists():
        embeddings = np.load(str(np_file))
        return {'type': 'numpy', 'embeddings': embeddings, 'meta': meta}
    else:
        return None


def embed_text(text: str):
    """
    Compute an embedding for `text`.

    This function avoids importing heavy libraries (torch/transformers)
    into the main process where they can cause crashes under uvicorn's
    reload/watchdog. If a quick in-process `sentence-transformers` is
    available (cached in `sbert`), use it. Otherwise, run the embedding
    inside a short-lived subprocess using the same Python interpreter so
    any native crashes are isolated.
    """
    global sbert
    # Fast path: cached in-process model
    if sbert is not None:
        try:
            return sbert.encode([text], convert_to_numpy=True)[0]
        except Exception:
            # If the cached instance misbehaves, drop back to subprocess path
            pass

    # Check LRU cache for subprocess embeddings
    try:
        key = hashlib.sha256(text.encode('utf-8')).hexdigest()
        with _EMB_CACHE_LOCK:
            if key in _EMB_CACHE:
                # move to end to mark as recently used
                val = _EMB_CACHE.pop(key)
                _EMB_CACHE[key] = val
                return val
    except Exception:
        # don't fail on cache errors; fall back to computing embedding
        pass

    # Subprocess path: run a short script that imports sentence-transformers
    # and prints a JSON list embedding to stdout. This isolates native deps.
    try:
        import sys, subprocess, json

        py = sys.executable or 'python'
        script = (
            "import sys, json\n"
            "from sentence_transformers import SentenceTransformer\n"
            "s = SentenceTransformer('all-MiniLM-L6-v2')\n"
            "t = sys.stdin.read()\n"
            "emb = s.encode([t], convert_to_numpy=True)[0].tolist()\n"
            "print(json.dumps(emb))\n"
        )

        proc = subprocess.run([py, '-c', script], input=text.encode('utf-8'), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"Embedding subprocess failed: {proc.stderr.decode('utf-8', errors='ignore')[:1000]}")

        out = proc.stdout.decode('utf-8')
        emb_list = json.loads(out)
        try:
            import numpy as _np
            arr = _np.array(emb_list, dtype='float32')
            # store in cache
            try:
                with _EMB_CACHE_LOCK:
                    _EMB_CACHE[key] = arr
                    # evict oldest if needed
                    while len(_EMB_CACHE) > _EMB_CACHE_MAX:
                        _EMB_CACHE.popitem(last=False)
            except Exception:
                pass
            return arr
        except Exception:
            # store raw list in cache as fallback
            try:
                with _EMB_CACHE_LOCK:
                    _EMB_CACHE[key] = emb_list
                    while len(_EMB_CACHE) > _EMB_CACHE_MAX:
                        _EMB_CACHE.popitem(last=False)
            except Exception:
                pass
            return emb_list
    except Exception as e:
        raise RuntimeError('No embedding model available or failed to compute embedding: ' + str(e))


def retrieve(query: str, top_k: int = 4):
    # Try the standard embedding+faiss/numpy retrieval path, but fall back to a
    # lightweight lexical retrieval over the processed JSONL if anything goes
    # wrong (e.g., sentence-transformers / torch segmentation fault on import,
    # missing libraries, or corrupted index files). This keeps the API usable
    # for development and testing.
    try:
        idx_obj = load_index()
        if not idx_obj:
            raise RuntimeError('No index available')

        q_emb = embed_text(query)

        results = []
        if idx_obj['type'] == 'faiss':
            # faiss expects float32 arrays
            D, I = idx_obj['index'].search(np.array([q_emb]).astype('float32'), top_k)
            for dist, i in zip(D[0], I[0]):
                if i < 0 or i >= len(idx_obj['meta']):
                    continue
                results.append({'score': float(dist), 'meta': idx_obj['meta'][i]})
        else:
            # brute-force L2
            embs = idx_obj['embeddings']
            dists = np.linalg.norm(embs - q_emb, axis=1)
            idxs = np.argsort(dists)[:top_k]
            for i in idxs:
                results.append({'score': float(dists[i]), 'meta': idx_obj['meta'][i]})

        return results
    except Exception as e:
        # Log the error and run a safe lexical fallback
        logger = logging.getLogger('backend.app')
        logger.warning('Embedding/faiss retrieval failed (%s) -- using lexical fallback', str(e))

        # Fallback: read processed JSONL and score by shared token overlap
        fallback_file = Path('data/processed/news.jsonl')
        docs = []
        if fallback_file.exists():
            try:
                with fallback_file.open('r', encoding='utf-8') as fh:
                    for line in fh:
                        try:
                            obj = json.loads(line)
                            docs.append(obj)
                        except Exception:
                            continue
            except Exception:
                return []
        else:
            return []

        q_tokens = set(re.findall(r"\w+", query.lower()))
        scored = []
        for d in docs:
            text = d.get('text') or d.get('content') or ''
            tkns = set(re.findall(r"\w+", text.lower()))
            if not tkns:
                continue
            score = len(q_tokens & tkns)
            scored.append((score, d))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for s, d in scored[:top_k]:
            results.append({'score': float(s), 'meta': d})
        return results


def call_gemini(prompt: str, model: str = GEMINI_MODEL):
    """
    Call Gemini (Generative API) using a service account JSON pointed by
    GOOGLE_APPLICATION_CREDENTIALS. Returns generated text.

    NOTE: This implementation uses the Generative API REST endpoint.
    Ensure the service account has the `cloud-platform` scope and the
    Generative AI API enabled on the project.
    """
    sa_path = GOOGLE_SERVICE_ACCOUNT
    if not sa_path or not Path(sa_path).exists():
        raise RuntimeError('GOOGLE_APPLICATION_CREDENTIALS not set or file not found')
    if GoogleRequest is None or service_account is None or requests is None:
        raise RuntimeError('Required google auth or requests libraries not available in this environment')

    # Temporary: request a broader set of scopes to see if the Generative API
    # returns different token scopes (useful for debugging ACCESS_TOKEN_SCOPE_INSUFFICIENT).
    # NOTE: This is a temporary diagnostic change — proper fix is enabling the
    # API and assigning the correct IAM role to the service account.
    extra_scopes = [
        "https://www.googleapis.com/auth/cloud-platform",
        "https://www.googleapis.com/auth/cloud-platform.read-only",
        "https://www.googleapis.com/auth/userinfo.email",
        "https://www.googleapis.com/auth/iam",
        # Best-effort scope (may not be required/available):
        "https://www.googleapis.com/auth/assistant"
    ]

    creds = service_account.Credentials.from_service_account_file(sa_path, scopes=extra_scopes)
    creds.refresh(GoogleRequest())
    token = creds.token

    url = f'https://generativelanguage.googleapis.com/v1beta2/{model}:generateText'
    headers = {'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'}
    body = {
        'prompt': {
            'text': prompt
        },
        'temperature': 0.0,
        'maxOutputTokens': 1200
    }

    r = requests.post(url, headers=headers, json=body, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f'Gemini call failed: {r.status_code} {r.text}')

    data = r.json()
    # Response shape may vary; try to extract sensible field
    text = ''
    if 'candidates' in data and len(data['candidates']) > 0:
        text = data['candidates'][0].get('content', '')
    elif 'output' in data and 'text' in data['output']:
        text = data['output']['text']
    else:
        # Fallback: stringify
        text = json.dumps(data)

    return text


def call_anythingllm(prompt: str):
    """
    Generic adapter for an "AnythingLLM"-style REST API.

    Requires two env vars:
      - ANYTHINGLLM_API_KEY: bearer token or API key
      - ANYTHINGLLM_URL: full URL for the generation endpoint (e.g. https://api.anythingllm.example/v1/generate)

    The request JSON uses a conservative shape: {"prompt": "...", "max_tokens": 512, "temperature": 0.2}
    The response parser looks for common fields: `text`, `result`, `output`, or `choices[0].text`.
    """
    url = ANYTHINGLLM_URL
    key = ANYTHINGLLM_API_KEY
    if not url or not key:
        raise RuntimeError('ANYTHINGLLM_URL or ANYTHINGLLM_API_KEY not configured')
    if requests is None:
        raise RuntimeError('requests library not available in this environment')

    headers = {
        'Authorization': f'Bearer {key}',
        'Content-Type': 'application/json'
    }
    body = {
        'prompt': prompt,
        'max_tokens': 1024,
        'temperature': 0.0
    }

    r = requests.post(url, headers=headers, json=body, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f'AnythingLLM call failed: {r.status_code} {r.text}')

    data = r.json()

    # Try common response shapes
    if isinstance(data, dict):
        if 'text' in data and isinstance(data['text'], str):
            return data['text']
        if 'result' in data and isinstance(data['result'], str):
            return data['result']
        if 'output' in data and isinstance(data['output'], str):
            return data['output']
        if 'choices' in data and isinstance(data['choices'], list) and len(data['choices']) > 0:
            first = data['choices'][0]
            if isinstance(first, dict) and 'text' in first:
                return first['text']

    # Fallback: return JSON dump
    return json.dumps(data)


def call_anythingllm_local(prompt: str):
    """
    Attempt to use a locally installed `anythingllm` Python library (if present).

    The function tries several common call patterns and returns a string result.
    This is intentionally defensive because different local LLM wrappers expose
    different APIs.
    """
    logger = logging.getLogger('backend.app')

    # 1) Prefer llama-cpp local path and return its result directly if available.
    if ANYTHINGLLM_LOCAL_MODEL_PATH:
        try:
            return call_llama_cpp_local(prompt)
        except Exception as e:
            # Log full traceback for diagnostics and raise a clear error so the
            # caller (FastAPI) won't attempt a blind fallback import that may
            # itself raise and obscure the original problem.
            logger.exception('Local llama-cpp generation failed: %s', e)
            raise RuntimeError('Local llama-cpp generation failed; see server logs for details')

    # 2) If no local model path is configured, only attempt to use a local
    # `anythingllm` library if it's actually installed. Use importlib to
    # check availability without raising ImportError.
    spec = importlib.util.find_spec('anythingllm')
    if spec is None:
        raise RuntimeError('No local LLM configured: set ANYTHINGLLM_LOCAL_MODEL_PATH or install anythingllm')

    # 3) Import and attempt to call common interfaces on the installed library.
    try:
        anythingllm = importlib.import_module('anythingllm')

        # Preferred: anythingllm.generate
        if hasattr(anythingllm, 'generate'):
            out = anythingllm.generate(prompt, max_tokens=512, temperature=0.2)
            if isinstance(out, str):
                return out
            if isinstance(out, dict):
                for k in ('text', 'result', 'output'):
                    if k in out and isinstance(out[k], str):
                        return out[k]
                if 'choices' in out and isinstance(out['choices'], list) and len(out['choices']) > 0:
                    c = out['choices'][0]
                    if isinstance(c, dict) and 'text' in c:
                        return c['text']

        # anythingllm.Client pattern
        if hasattr(anythingllm, 'Client'):
            client = anythingllm.Client()
            if hasattr(client, 'generate'):
                out = client.generate(prompt, max_tokens=512, temperature=0.2)
                if isinstance(out, str):
                    return out
                if isinstance(out, dict):
                    for k in ('text', 'result', 'output'):
                        if k in out and isinstance(out[k], str):
                            return out[k]

        # Last resort: run/run_inference style
        if hasattr(anythingllm, 'run'):
            out = anythingllm.run(prompt)
            return str(out)

    except Exception as e:
        logger.exception('Local anythingllm generation error: %s', e)
        raise RuntimeError('Local anythingllm generation error; see server logs for details')


    # end of generic anythingllm local attempts


def call_llama_cpp_local(prompt: str):
    """
    Use `llama-cpp-python` (ggml) for local inference when a model path is
    provided via `ANYTHINGLLM_LOCAL_MODEL_PATH`.
    """
    # Use a cached llama instance (singleton) to avoid reloading the model on
    # every request. This significantly improves latency and memory churn.
    if not ANYTHINGLLM_LOCAL_MODEL_PATH:
        raise RuntimeError('ANYTHINGLLM_LOCAL_MODEL_PATH not set for local llama-cpp usage')

    try:
        llama = get_llama()
    except Exception as e:
        raise RuntimeError('llama_cpp not available or failed to initialize: ' + str(e))

    # Diagnostic: log a few attributes to help detect where the binding
    # exposes runtime n_ctx (if any). This helps debugging on machines
    # where the native backend reports a smaller runtime allocation than
    # the GGUF-trained n_ctx value embedded in metadata.
    try:
        attrs = [a for a in dir(llama) if any(x in a for x in ('n_ctx', 'ctx', 'model', 'meta'))]
        print('LLAMA_DEBUG_ATTRS', attrs)
        try:
            print('LLAMA_DEBUG_n_ctx', getattr(llama, 'n_ctx', None))
        except Exception:
            pass
    except Exception:
        pass

    try:
        # Token-aware budgeting: prefer the model tokenizer when available
        # and iteratively truncate/reduce generation until prompt+gen fits
        # within the runtime `n_ctx`. This mirrors the safe behaviour used in
        # the isolated e2e script and avoids `Requested tokens exceed` errors.
        try:
            # Start with the best-effort model metadata probe
            model_n_ctx = get_model_n_ctx(llama)
            if model_n_ctx is not None:
                model_n_ctx = int(model_n_ctx)
            # Prefer any runtime-exposed attribute on the binding if present
            runtime_override = None
            for attr in ('n_ctx', 'n_ctx_per_seq', 'n_ctx_per_sequence', 'ctx', 'context_size'):
                try:
                    v = getattr(llama, attr, None)
                    if callable(v):
                        try:
                            vv = v()
                        except Exception:
                            vv = None
                    else:
                        vv = v

                    if isinstance(vv, int) and 32 <= vv <= 131072:
                        runtime_override = int(vv)
                        break
                except Exception:
                    continue

            if runtime_override is not None:
                model_n_ctx = runtime_override

            # Final safe default: prefer explicit env var override or a conservative 512
            if model_n_ctx is None:
                model_n_ctx = int(os.environ.get('ANYTHINGLLM_LOCAL_N_CTX', '512'))
        except Exception:
            model_n_ctx = int(os.environ.get('ANYTHINGLLM_LOCAL_N_CTX', '512'))

        # Initial prompt token estimate using tokenizer or fallback.
        # If the loaded GGUF model provides a `tokenizer.chat_template` we
        # attempt to render a best-effort version of that template using our
        # single `prompt` as the user message. Then we ask the model's
        # tokenizer for the exact token count of the rendered prompt so we
        # account for any template tokens (special tokens, BOS/EOS, etc.) the
        # binding will actually feed into the context window.
        try:
            tokenizer_available = True
            rendered = None
            model_meta = None
            try:
                model_meta = getattr(llama, 'model_meta', None) or None
                if model_meta is None:
                    mdl = getattr(llama, 'model', None)
                    if mdl is not None:
                        model_meta = getattr(mdl, 'meta', None) or getattr(mdl, 'model_meta', None) or None
            except Exception:
                model_meta = None

            chat_template = None
            if isinstance(model_meta, dict):
                chat_template = model_meta.get('tokenizer.chat_template') or model_meta.get('chat_template')
            # Some bindings expose bytes/string meta
            if chat_template is None and isinstance(model_meta, (str, bytes, bytearray)):
                try:
                    mm = json.loads(model_meta.decode('utf-8') if isinstance(model_meta, (bytes, bytearray)) else model_meta)
                    if isinstance(mm, dict):
                        chat_template = mm.get('tokenizer.chat_template') or mm.get('chat_template')
                except Exception:
                    pass

            if chat_template:
                # Best-effort rendering: the typical gguf chat_template iterates
                # over `messages` and emits special tokens like '<|im_start|>'.
                # We'll approximate that rendering so we can measure exact
                # tokenizer token counts. Use a single user message built from
                # our `prompt` string.
                try:
                    msgs = [{'role': 'user', 'content': prompt}]
                    pieces = []
                    # If first message is not system, many templates inject a
                    # default system instruction. Replicate a common default.
                    if msgs and msgs[0].get('role') != 'system':
                        pieces.append("<|im_start|>system\nYou are a helpful AI assistant<|im_end|>\n")
                    for m in msgs:
                        r = m.get('role', 'user')
                        c = m.get('content', '')
                        pieces.append(f"<|im_start|>{r}\n{c}<|im_end|>\n")
                    # Some templates append an assistant start token when
                    # `add_generation_prompt` is true.
                    pieces.append("<|im_start|>assistant\n")
                    rendered = ''.join(pieces)
                except Exception:
                    rendered = None

            # If we rendered an approximate template, ask the tokenizer for
            # the exact token count; otherwise fall back to basic tokenize.
            if rendered is not None:
                try:
                    prompt_tokens = len(llama.tokenize(rendered))
                except Exception:
                    prompt_tokens = len(llama.tokenize(prompt))
            else:
                prompt_tokens = len(llama.tokenize(prompt))
        except Exception:
            # Tokenizer not available; fall back to a word-based estimate
            tokenizer_available = False
            prompt_tokens = len(prompt.split())

        # Reserve tokens for the assistant's answer and a small safety margin
        reserved_answer = min(512, max(128, int(model_n_ctx * 0.2)))
        safety_margin = 8

        # Start with a conservative generation target, then adjust below.
        # Increase caps to allow longer outputs when model/context permits.
        # Allow an environment override (`ANYTHINGLLM_LOCAL_MAX_GEN`) to tune
        # absolute max generation for local models during testing.
        desired_gen = min(reserved_answer, ANYTHINGLLM_LOCAL_MAX_GEN, max(64, int(model_n_ctx * 0.25)))

        # Iteratively reduce generation size or truncate prompt until fits
        # prompt_tokens + desired_gen + safety_margin <= model_n_ctx
        attempt = 0
        while prompt_tokens + desired_gen + safety_margin > model_n_ctx and attempt < 6:
            # First try reducing generation size
            excess = (prompt_tokens + desired_gen + safety_margin) - model_n_ctx
            # Reduce desired_gen by excess, but not below 8
            desired_gen = max(8, desired_gen - excess)

            # If still doesn't fit, truncate prompt approximately
            if prompt_tokens + desired_gen + safety_margin > model_n_ctx:
                allowed_prompt = max(1, model_n_ctx - desired_gen - safety_margin)
                if allowed_prompt < prompt_tokens:
                    # Prefer tokenizer-aware truncation when possible
                    if tokenizer_available:
                        # Estimate average chars/token and cut text accordingly
                        avg_chars = max(1, int(len(prompt) / max(1, prompt_tokens)))
                        approx_chars = int(allowed_prompt * avg_chars)
                        prompt = prompt[:approx_chars]
                    else:
                        prompt = truncate_text_by_tokens(prompt, allowed_prompt)

                    # Recompute token estimate after truncation
                    try:
                        prompt_tokens = len(llama.tokenize(prompt))
                    except Exception:
                        prompt_tokens = len(prompt.split())

            attempt += 1

        # Final defensive caps and derived max_gen
        available = model_n_ctx - prompt_tokens - safety_margin
        if available <= 0:
            raise ValueError(f'Requested tokens ({prompt_tokens}) exceed model context window of {model_n_ctx}')

        # Allow the absolute max generation to be controlled via
        # `ANYTHINGLLM_LOCAL_MAX_GEN`. Previously this was hard-capped
        # to 256 which prevented longer outputs even when env override
        # requested more — use that env-configured cap here.
        max_gen = min(desired_gen, available, ANYTHINGLLM_LOCAL_MAX_GEN)
        max_gen = int(max_gen)

        # Final safety clamp: ensure prompt + max_gen + safety_margin <= model_n_ctx
        try:
            # Allow an increased margin for any chat/template tokens the binding may add
            template_margin = 192

            # Recompute token count on the exact prompt string we will pass
            try:
                prompt_tokens = len(llama.tokenize(prompt))
            except Exception:
                prompt_tokens = estimate_tokens(prompt)

            final_allowed = model_n_ctx - prompt_tokens - safety_margin - template_margin
            if final_allowed < 8:
                # Attempt to truncate the prompt to leave room for a tiny generation
                allowed_prompt = max(1, model_n_ctx - 8 - safety_margin - template_margin)
                prompt = truncate_text_by_tokens(prompt, allowed_prompt)
                try:
                    prompt_tokens = len(llama.tokenize(prompt))
                except Exception:
                    prompt_tokens = estimate_tokens(prompt)
                final_allowed = model_n_ctx - prompt_tokens - safety_margin - template_margin

            # Clamp generation tokens to final_allowed and configured caps
            if final_allowed <= 0:
                raise ValueError(f'Requested tokens ({prompt_tokens}) exceed model context window of {model_n_ctx}')

                # Cap generation with the configured maximum for local models.
                max_gen = int(max(8, min(max_gen, final_allowed, ANYTHINGLLM_LOCAL_MAX_GEN)))

            # Final safety: ensure we still respect absolute runtime capacity
            if prompt_tokens + max_gen + safety_margin + template_margin > model_n_ctx:
                # As a last resort, shrink generation to a minimal safe value
                max_gen = max(8, model_n_ctx - prompt_tokens - safety_margin - template_margin)

            # Log accounting so we can debug remaining mismatches between our
            # estimates and the binding's reported requested tokens.
            logger = logging.getLogger('backend.app')
            logger.info('llama token accounting: model_n_ctx=%s prompt_tokens=%s max_gen=%s safety=%s template_margin=%s', model_n_ctx, prompt_tokens, max_gen, safety_margin, template_margin)
            # (debug stdout removed) -- rely on structured logging above

            resp = llama.create_completion(prompt=prompt, max_tokens=int(max_gen), temperature=0.0)
            try:
                logger.info('raw llama resp (truncated): %s', json.dumps(resp)[:2000])
            except Exception:
                try:
                    logger.info('raw llama resp (repr): %s', repr(resp)[:2000])
                except Exception:
                    pass
        except ValueError as e:
            msg = str(e)
            # If the model complains about context window, attempt a single
            # safe retry by truncating the prompt further and reducing gen size.
            if 'exceed context' in msg or 'Requested tokens' in msg or 'context window' in msg:
                try:
                    max_gen = min(ANYTHINGLLM_LOCAL_MAX_GEN, max(8, model_n_ctx // 8))
                    allowed_prompt_tokens = max(1, model_n_ctx - max_gen - 8)
                    prompt = truncate_text_by_tokens(prompt, allowed_prompt_tokens)
                    prompt_tokens = estimate_tokens(prompt)
                    resp = llama.create_completion(prompt=prompt, max_tokens=int(max_gen), temperature=0.0)
                    try:
                        logger.info('raw llama resp (retry, truncated): %s', json.dumps(resp)[:2000])
                    except Exception:
                        try:
                            logger.info('raw llama resp (retry, repr): %s', repr(resp)[:2000])
                        except Exception:
                            pass
                except Exception as e2:
                    raise RuntimeError('llama-cpp generation error after retry: ' + str(e2))
            else:
                raise

        # Typical response: {'choices': [{'text': '...'}], ...}
        # Extract text safely and, if response is very short, attempt a
        # deterministic continuation generation when token budget permits.
        extracted = None
        if isinstance(resp, dict) and 'choices' in resp and len(resp['choices'])>0:
            first = resp['choices'][0]
            if isinstance(first, dict) and 'text' in first:
                extracted = first['text']
        if extracted is None:
            # Fallback: stringify response
            extracted = json.dumps(resp)

        # If the local model returned an unusually short answer, attempt a
        # deterministic one-shot continuation so we can obtain a longer
        # reply. This helps when small local models stop early but more
        # tokens are available in the context window.
        try:
            # Conservative threshold: if fewer than ~80 words, consider a continuation
            if ANYTHINGLLM_LOCAL_ENABLED and extracted and len(extracted.split()) < 80:
                logger = logging.getLogger('backend.app')
                logger.info('Local model returned short output (%d words); attempting continuation', len(extracted.split()))
                # Compute tokens used by prompt and the first extract to decide continuation budget
                try:
                    prompt_tokens_now = len(llama.tokenize(prompt))
                except Exception:
                    prompt_tokens_now = estimate_tokens(prompt)
                try:
                    first_tok = len(llama.tokenize(extracted))
                except Exception:
                    first_tok = estimate_tokens(extracted)

                # Recompute final allowed considering template margin used earlier
                template_margin = 192
                safety_margin = 8
                final_allowed = model_n_ctx - prompt_tokens_now - safety_margin - template_margin
                # Allow continuation tokens up to the configured max and final_allowed - some headroom
                cont_budget = max(0, min(ANYTHINGLLM_LOCAL_MAX_GEN, final_allowed) - first_tok - 4)
                if cont_budget >= 64:
                    # Build a concise continuation prompt to avoid re-including the whole prompt
                    cont_prompt = (
                        prompt + "\n\nAssistant partial reply:" + extracted + "\n\nContinue the answer from where it left off, using only the Context provided above. Continue in the same style."
                    )
                    try:
                        more = llama.create_completion(prompt=cont_prompt, max_tokens=int(cont_budget), temperature=0.0)
                    except Exception:
                        more = None
                    # Parse continuation result
                    more_text = None
                    if isinstance(more, dict) and 'choices' in more and len(more['choices'])>0:
                        c0 = more['choices'][0]
                        if isinstance(c0, dict) and 'text' in c0:
                            more_text = c0['text']
                    if more_text:
                        # Append continuation and return combined text
                        combined = extracted + '\n' + more_text
                        return combined
        except Exception:
            # Never fail hard on continuation attempts; fall back to extracted
            pass

        return extracted
    except Exception as e:
        raise RuntimeError('llama-cpp generation error: ' + str(e))


# Module-level cached llama instance and synchronization
_LLAMA_INSTANCE = None
_LLAMA_LOCK = threading.Lock()


def get_llama():
    """Return a cached Llama instance, initializing it on first use.

    This function is thread-safe.
    """
    global _LLAMA_INSTANCE
    if _LLAMA_INSTANCE is not None:
        return _LLAMA_INSTANCE

    with _LLAMA_LOCK:
        if _LLAMA_INSTANCE is not None:
            return _LLAMA_INSTANCE

        try:
            from llama_cpp import Llama
        except Exception as e:
            raise RuntimeError('llama_cpp import failed: ' + str(e))

        model_path = ANYTHINGLLM_LOCAL_MODEL_PATH
        if not model_path:
            raise RuntimeError('ANYTHINGLLM_LOCAL_MODEL_PATH not set')

        # Initialize and cache the model instance
        inst = Llama(model_path=model_path)
        _LLAMA_INSTANCE = inst
        return _LLAMA_INSTANCE


def _extract_n_ctx_from_meta_dict(meta: dict):
    """Try to find a context-length / n_ctx value inside a metadata dict.

    This is defensive: different model exporters name the field differently
    (e.g. `llama.context_length`, `context_length`, `n_ctx`, etc.). We
    therefore scan keys for substrings like 'context' or 'n_ctx' and try to
    convert any matching value to int.
    """
    if not meta or not isinstance(meta, dict):
        return None

    # Direct checks for common keys first
    for k in ('llama.context_length', 'context_length', 'n_ctx', 'max_context', 'context_window', 'max_seq_len'):
        if k in meta:
            try:
                return int(meta[k])
            except Exception:
                pass

    # Fallback: scan all keys for tokens that indicate context length
    for k, v in meta.items():
        if not isinstance(k, str):
            continue
        low = k.lower()
        if 'context' in low or 'ctx' in low or 'n_ctx' in low or 'max' in low:
            try:
                return int(v)
            except Exception:
                # Some metadata values may be bytes or nested structures
                try:
                    if isinstance(v, (bytes, bytearray)):
                        sval = v.decode('utf-8', errors='ignore')
                        return int(sval)
                except Exception:
                    pass

    # Look into nested dicts
    for v in meta.values():
        if isinstance(v, dict):
            n = _extract_n_ctx_from_meta_dict(v)
            if n:
                return n

    return None


def get_model_n_ctx(instance=None):
    """Return the model context window for a Llama instance if available.

    Tries multiple strategies:
      1. Check instance attribute `n_ctx`.
      2. Inspect `instance.model_meta` or `instance.model.meta` for common keys.
      3. Fall back to None if not found.
    """
    inst = instance or _LLAMA_INSTANCE
    if inst is None:
        return None

    # 1) Direct attribute — validate the value is reasonable
    try:
        val = getattr(inst, 'n_ctx', None)
        if val is not None:
            try:
                ival = int(val)
                if 32 <= ival <= 131072:
                    return ival
            except Exception:
                pass
    except Exception:
        pass

    # 2) Try common attribute names (with validation)
    for attr in ('n_ctx', 'ctx', 'context_size', 'context_length'):
        try:
            v = getattr(inst, attr, None)
            if v is not None:
                try:
                    ival = int(v)
                    if 32 <= ival <= 131072:
                        return ival
                except Exception:
                    pass
        except Exception:
            pass

    # 3) Model meta fields (llama-cpp may expose `model_meta` or .model.meta)
    try:
        meta = getattr(inst, 'model_meta', None) or None
        if meta is None:
            # Some bindings attach a nested .model object
            mdl = getattr(inst, 'model', None)
            if mdl is not None:
                meta = getattr(mdl, 'meta', None) or getattr(mdl, 'model_meta', None) or None
    except Exception:
        meta = None

    # If meta looks like JSON string, try to parse
    try:
        if isinstance(meta, (str, bytes, bytearray)):
            try:
                meta_str = meta.decode('utf-8') if isinstance(meta, (bytes, bytearray)) else meta
                meta = json.loads(meta_str)
            except Exception:
                # leave as-is
                pass
    except Exception:
        pass

    if isinstance(meta, dict):
        n = _extract_n_ctx_from_meta_dict(meta)
        if n:
            return int(n)

    # 4) Not found
    # 5) As a last resort, if we have a GGUF file path, try to parse it
    try:
        model_path = ANYTHINGLLM_LOCAL_MODEL_PATH
        if model_path and Path(model_path).exists():
            gguf_n = parse_gguf_n_ctx(model_path)
            if gguf_n is not None and 32 <= gguf_n <= 131072:
                return int(gguf_n)
    except Exception:
        pass

    # 6) Environment override: allow explicit n_ctx via env var for testing
    try:
        env_n = os.environ.get('ANYTHINGLLM_LOCAL_N_CTX')
        if env_n:
            try:
                ival = int(env_n)
                if 32 <= ival <= 131072:
                    return ival
            except Exception:
                pass
    except Exception:
        pass

    return None


def parse_gguf_n_ctx(gguf_path: str):
    """Lightweight GGUF probe: read first 1MB and search for common n_ctx keys.

    This is intentionally simple and defensive — GGUF is a binary format, but
    many exporters include ASCII metadata near the header which we can scan
    for numeric context-length values like `llama.context_length` or
    `n_ctx_train`.
    """
    logger = logging.getLogger('backend.app')
    try:
        p = Path(gguf_path)
        if not p.exists() or not p.is_file():
            return None
        # Read a prefix where GGUF stores metadata (usually near the start)
        with p.open('rb') as f:
            data = f.read(1024 * 1024)
    except Exception:
        return None

    # Fast path: if ASCII keys + ASCII digits are present, the old heuristic
    # will work; keep it as a convenience.
    try:
        text = data.decode('utf-8', errors='ignore')
        patterns = [r"(?i)llama\.context_length\D{0,40}(\d{2,6})",
                    r"(?i)n_ctx_train\D{0,40}(\d{2,6})",
                    r"(?i)context_length\D{0,40}(\d{2,6})",
                    r"(?i)n_ctx\D{0,40}(\d{2,6})"]
        for pat in patterns:
            m = re.search(pat, text)
            if m:
                try:
                    return int(m.group(1))
                except Exception:
                    pass
    except Exception:
        # ignore decoding errors and continue with binary probe
        text = None

    # Binary-aware probe: look for the ASCII key and then scan the following
    # bytes for a little-endian or big-endian 32-bit integer that looks like
    # a sensible context length (>=512 and <=131072). We ignore tiny integers
    # which are often unrelated small fields embedded in the header.
    keys = [b'llama.context_length', b'n_ctx_train', b'context_length', b'n_ctx', b'max_context']
    max_scan = 256  # bytes to scan after the key for a binary integer
    for key in keys:
        idx = data.find(key)
        if idx == -1:
            continue
        start = idx + len(key)
        end = min(len(data) - 4, start + max_scan)
        for j in range(start, end):
            try:
                chunk = data[j:j+4]
                if len(chunk) < 4:
                    continue
                val_le = int.from_bytes(chunk, 'little')
                if 512 <= val_le <= 131072:
                    logger.debug('parse_gguf_n_ctx: found %s (little) after key %s', val_le, key)
                    return val_le
                val_be = int.from_bytes(chunk, 'big')
                if 512 <= val_be <= 131072:
                    logger.debug('parse_gguf_n_ctx: found %s (big) after key %s', val_be, key)
                    return val_be
            except Exception:
                continue

    # Last-resort: scan the prefix for any 4-byte sequence that decodes to a
    # plausible n_ctx value, but prefer those that appear near ASCII key names
    # (we'll scan only the first 64KB to keep this fast).
    try:
        scan_len = min(len(data), 64 * 1024)
        candidates = []
        for j in range(0, scan_len - 4):
            try:
                v = int.from_bytes(data[j:j+4], 'little')
            except Exception:
                continue
            if 512 <= v <= 131072:
                # score by proximity to an ASCII key string
                score = 0
                for k in keys:
                    ki = data.find(k)
                    if ki != -1:
                        dist = abs(j - ki)
                        score += max(0, 10000 - dist)
                candidates.append((score, v, j))
        if candidates:
            # pick highest score (closest to keys) and prefer larger contexts
            candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
            logger.debug('parse_gguf_n_ctx: candidates %s', candidates[:5])
            return candidates[0][1]
    except Exception:
        pass

    return None


def estimate_tokens(text: str):
    """Estimate tokens for a piece of text.

    Prefer llama tokenizer when available; otherwise fall back to word count.
    """
    try:
        llama = _LLAMA_INSTANCE
        if llama is not None:
            try:
                return len(llama.tokenize(text))
            except Exception:
                pass
    except Exception:
        pass
    # Fallback: simple word-based estimate
    return max(1, len(text.split()))


def truncate_text_by_tokens(text: str, allowed_tokens: int):
    """Truncate text approximately to `allowed_tokens` tokens.

    This uses a simple characters-per-token heuristic when an exact tokenizer
    decode is not available. Heuristic: 4 characters per token.
    """
    if allowed_tokens <= 0:
        return ''
    try:
        llama = _LLAMA_INSTANCE
        if llama is not None:
            # If llama has a tokenizer that returns tokens, we can attempt a
            # more exact truncation by tokenizing and then re-joining text.
            toks = llama.tokenize(text)
            if len(toks) <= allowed_tokens:
                return text
            # Otherwise approximate by characters: use a more conservative
            # estimate (~3 chars/token) to avoid under-truncation when the
            # tokenizer adds extra template tokens.
            approx_chars = int(allowed_tokens * 3)
            return text[:approx_chars]
    except Exception:
        pass

    approx_chars = int(allowed_tokens * 3)
    return text[:approx_chars]


@app.get('/')
def root():
    return {"status": "ok", "service": "upsc-chat-backend"}


@app.get('/model_status')
def model_status():
    """Return status for the local Llama model (if configured).

    Fields:
      - loaded: bool (whether cached model instance is present)
      - model_path: configured `ANYTHINGLLM_LOCAL_MODEL_PATH` (may be None)
      - n_ctx: model context window (if loaded), else None
      - loaded_time: approximate start time if instance has attribute, else None
    """
    loaded = False
    n_ctx = None
    loaded_time = None
    model_meta = None

    try:
        if _LLAMA_INSTANCE is not None:
            loaded = True
            try:
                n_ctx = get_model_n_ctx(_LLAMA_INSTANCE)
                if n_ctx is not None:
                    n_ctx = int(n_ctx)
            except Exception:
                n_ctx = None

            # Some Llama instances expose metadata; attempt to include if present
            try:
                model_meta = getattr(_LLAMA_INSTANCE, 'model_meta', None) or None
                if model_meta is None:
                    mdl = getattr(_LLAMA_INSTANCE, 'model', None)
                    if mdl is not None:
                        model_meta = getattr(mdl, 'meta', None) or getattr(mdl, 'model_meta', None) or None
                # If model_meta is bytes/str try to parse JSON
                if isinstance(model_meta, (bytes, bytearray)):
                    try:
                        model_meta = json.loads(model_meta.decode('utf-8'))
                    except Exception:
                        pass
                elif isinstance(model_meta, str):
                    try:
                        model_meta = json.loads(model_meta)
                    except Exception:
                        pass
            except Exception:
                model_meta = None

            # As an additional diagnostic, attempt to probe the GGUF file directly
            # and report that value separately. This helps when the Python binding
            # does not expose metadata to the runtime instance.
            try:
                gguf_n = None
                model_path = ANYTHINGLLM_LOCAL_MODEL_PATH
                if model_path:
                    gguf_n = parse_gguf_n_ctx(model_path)
                    if gguf_n is not None:
                        try:
                            gguf_n = int(gguf_n)
                        except Exception:
                            gguf_n = None
                # If we didn't get an n_ctx from the instance, prefer the GGUF value
                if n_ctx is None and gguf_n is not None:
                    n_ctx = gguf_n
            except Exception:
                gguf_n = None

    except Exception:
        loaded = False

    return {
        'loaded': loaded,
        'model_path': ANYTHINGLLM_LOCAL_MODEL_PATH,
        'n_ctx': n_ctx,
        'n_ctx_gguf': (gguf_n if 'gguf_n' in locals() else None),
        'model_meta': model_meta,
        'local_enabled': ANYTHINGLLM_LOCAL_ENABLED,
    }


@app.post('/chat', response_model=ChatResponse)
async def chat(req: ChatRequest, debug: bool = False):
    if not req.query:
        raise HTTPException(status_code=400, detail="Query is required")
    # Prefer an explicit query-parameter `debug` if provided; otherwise
    # fall back to the boolean in the JSON payload. This makes it easy to
    # trigger debug dumps from simple `curl` or browser requests like
    # `/chat?debug=true` without changing the request body.
    req_debug = getattr(req, 'debug', False)
    debug_flag = bool(debug) or bool(req_debug)
    # Print to stdout so the nohup log captures these values regardless of
    # python logging configuration.
    try:
        print(f'CHAT_INVOCATION: req.debug={req_debug!r} query_debug_param={debug!r} computed_debug_flag={debug_flag!r}')
    except Exception:
        pass
    logging.getLogger('backend.app').info('chat request payload parsed: %s debug=%s', getattr(req, 'dict', lambda: str(req))(), debug_flag)

    # 1) Retrieve context
    retrieved = retrieve(req.query, top_k=req.top_k)

    # Build context text with token-aware truncation so we don't exceed
    # the model context window. We try to estimate tokens for each
    # retrieved document and include as many as fit within the allowed
    # context budget (reserving tokens for the answer).
    context_parts = []
    sources = []
    # Determine model context window (prefer local llama if present)
    try:
        # If a live Llama instance is available prefer its runtime n_ctx.
        # If the instance is not yet loaded (e.g. first request) be conservative
        # and assume a smaller runtime context to avoid over-including context
        # based on GGUF metadata which may show a larger training n_ctx.
        if _LLAMA_INSTANCE is not None:
            try:
                mn = get_model_n_ctx(_LLAMA_INSTANCE)
                model_n_ctx = int(mn) if mn is not None else 512
            except Exception:
                model_n_ctx = 512
        else:
            # Conservative default for runtime n_ctx when instance not loaded
            model_n_ctx = int(os.environ.get('ANYTHINGLLM_LOCAL_N_CTX', '512'))
    except Exception:
        model_n_ctx = 512

    # Reserve tokens for the assistant's answer and some overhead
    reserved_answer = min(512, max(128, int(model_n_ctx * 0.2)))
    overhead_tokens = 64
    query_tokens = estimate_tokens(req.query)
    available_tokens = model_n_ctx - reserved_answer - overhead_tokens - query_tokens
    if available_tokens < 32:
        available_tokens = 32

    used_tokens = 0
    for r in retrieved:
        meta = r.get('meta', {})
        text = meta.get('text') or meta.get('content') or ''
        src = meta.get('source') or meta.get('id') or None
        if src:
            sources.append({'source': src, 'score': r.get('score')})

        # Estimate tokens for this document and include whole or truncated
        doc_tokens = estimate_tokens(text)
        # Cap per-document tokens to avoid a single doc taking entire budget
        per_doc_cap = min(512, available_tokens)
        if doc_tokens > per_doc_cap:
            # truncate approximately
            truncated = truncate_text_by_tokens(text, per_doc_cap)
            include_text = truncated
            include_tokens = per_doc_cap
        else:
            include_text = text
            include_tokens = doc_tokens

        # If adding this doc exceeds remaining tokens, truncate to remaining
        remaining = available_tokens - used_tokens
        if include_tokens > remaining:
            include_text = truncate_text_by_tokens(include_text, remaining)
            include_tokens = remaining

        used_tokens += include_tokens
        # Last-mile sanitize the included document text so the chat context
        # never begins with ingestion artifacts (files, banners, emails, etc.).
        clean_include = _drop_leading_artifacts(include_text)
        clean_include = _normalize_whitespace(clean_include)
        context_parts.append(f"Source: {src}\n" + clean_include)

        if used_tokens >= available_tokens:
            break

    context_block = "\n\n---\n\n".join(context_parts)

    prompt = (
        "You are an expert UPSC assistant. Produce an accurate, well-referenced, contextual answer that uses ONLY the provided context and does not hallucinate. Follow these rules exactly:\n"
        "1) Base your answer strictly on the Context below — do NOT invent facts.\n"
        "2) Provide a structured response: start with a short Executive Summary (2-3 sentences), then a numbered list of detailed points, each with a supporting sentence or two.\n"
        "3) At the end, include a 'Sources' section listing numeric source ids in square brackets (e.g., [1], [2]) that correspond to the provided `sources` array.\n"
        "4) Aim for at least 500 words in total, and use clear headings where helpful.\n"
        "5) Use neutral, exam-oriented language suitable for UPSC prep.\n\n"
        f"Context:\n{context_block}\n\nUser question: {req.query}\n\nAnswer:"
    )

    # 2) Prefer OpenAI if API key present, else call Gemini if service account is set
    answer = None
    try:
        # Strict preference: when local AnythingLLM is enabled, use it first.
        if ANYTHINGLLM_LOCAL_ENABLED:
            # Use deterministic generation locally
            answer = call_anythingllm_local(prompt)
        elif ANYTHINGLLM_API_KEY and ANYTHINGLLM_URL:
            # Prefer HTTP AnythingLLM when configured (fallback)
            answer = call_anythingllm(prompt)
        elif OPENAI_API_KEY:
            # Use the OpenAI REST API directly with requests to avoid client library
            # compatibility issues in different environments.
            headers = {
                'Authorization': f'Bearer {OPENAI_API_KEY}',
                'Content-Type': 'application/json',
            }
            body = {
                'model': 'gpt-3.5-turbo',
                'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': 1024,
                'temperature': 0.0,
            }
            or_url = 'https://api.openai.com/v1/chat/completions'
            r = requests.post(or_url, headers=headers, json=body, timeout=30)
            if r.status_code != 200:
                raise RuntimeError(f'OpenAI call failed: {r.status_code} {r.text}')
            data = r.json()
            answer = data['choices'][0]['message']['content']
        elif GOOGLE_SERVICE_ACCOUNT:
            # Gemini: prefer deterministic sampling
            answer = call_gemini(prompt)
        else:
            answer = (
                "(Scaffold) Retrieval ran, but no LLM configured. Set GOOGLE_APPLICATION_CREDENTIALS to use Gemini or OPENAI_API_KEY for OpenAI."
            )
    except Exception as e:
        answer = f"Error generating answer: {str(e)}"

    # If debug requested, include prompt and context_block to aid verification
    resp = ChatResponse(answer=answer, sources=sources)
    if debug_flag:
        # attach verbose debug fields and return raw dict so the HTTP response
        # includes the full prompt and context_block for inspection.
        resp.prompt = prompt
        resp.context_block = context_block
        # DEV-ONLY: write a debug dump file containing the prompt, context,
        # answer and source list to help offline inspection. Filename uses a
        # unix timestamp to avoid races.
        try:
            ts = int(time.time())
            dump = {
                'timestamp': ts,
                'query': req.query,
                'prompt': prompt,
                'context_block': context_block,
                'answer': answer,
                'sources': sources,
                'env': {
                    'ANYTHINGLLM_LOCAL_MAX_GEN': ANYTHINGLLM_LOCAL_MAX_GEN,
                    'ANYTHINGLLM_LOCAL_N_CTX': os.environ.get('ANYTHINGLLM_LOCAL_N_CTX')
                }
            }
            # Use an absolute path derived from this module's location to
            # avoid surprises when the FastAPI process has a different CWD.
            try:
                base_dir = Path(__file__).resolve().parent.parent
            except Exception:
                base_dir = Path('backend')
            dump_path = base_dir / f'debug_chat_prompt_{ts}.json'
            try:
                dump_path.write_text(json.dumps(dump, ensure_ascii=False, indent=2), encoding='utf-8')
                # log and print a short notice so the nohup log contains a visible
                # marker even when logging configuration suppresses INFO-level
                # backend logs.
                logging.getLogger('backend.app').info('Wrote debug prompt dump: %s', str(dump_path))
                print(f'WROTE_DEBUG_DUMP: {str(dump_path)}')
            except Exception:
                logging.getLogger('backend.app').exception('Failed to write debug prompt dump')
        except Exception:
            logging.getLogger('backend.app').exception('Unexpected error preparing debug dump')
        return resp.dict()
    return resp


def _normalize_whitespace(s: str) -> str:
    if not s:
        return s
    # replace various unicode spaces and zero-width with normal space
    s = re.sub(r"[\u200B\u200C\u200D\uFEFF\u00A0\t]+", " ", s)
    # collapse multiple spaces/newlines
    s = re.sub(r"\r\n|\r", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \f\v]{2,}", " ", s)
    return s.strip()


def _drop_leading_artifacts(text: str) -> str:
    """Deterministically drop common ingestion-artifact leading lines.

    Removes lines starting with 'Source:', filename-only lines, publisher
    banners (all-caps tokens or ampersand banners), emails, and phone-like
    lines. Stops at the first line that looks like normal sentence text.
    """
    if not text:
        return text

    text = _normalize_whitespace(text)
    lines = text.split('\n')

    # Defensive: handle cases where the first line begins with 'Source:' but
    # contains both a filename (e.g. ending in .pdf) and the useful content
    # on the same line. In those cases strip the file/path portion up to the
    # extension and keep whatever follows on the same line so we don't lose
    # the actual content.
    if lines:
        first_line_for_source = lines[0]
        m_src_inline = re.match(r'(?is)^\s*Source\b.*?\.(pdf|docx|doc|txt|html?|pptx?|ppt)\b(.*)$', first_line_for_source)
        if m_src_inline:
            rest = m_src_inline.group(2).strip()
            if rest:
                lines[0] = rest
            else:
                # drop the source-only line
                lines = lines[1:]

    # Defensive: strip inline banner prefixes on the first line when they contain
    # obvious publisher/rights markers separated by '|' or many tabs. This handles
    # cases like "VAJIRAM & RAVI | DO NOT COPY... | Page 2 Examples..." where the
    # banner and the useful content share a single line.
    if lines:
        first = lines[0]
        if '|' in first or '\t' in first:
            prefix = first.split('|')[0]
            # If prefix is mostly uppercase words or contains 'DO NOT', strip it
            if (len(re.findall(r"[A-Za-z]+", prefix)) >= 1 and prefix.upper() == prefix) or re.search(r'DO NOT', prefix, flags=re.I):
                # keep everything after the first '|' if present
                if '|' in first:
                    rest = '|'.join(first.split('|')[1:]).strip()
                    if rest:
                        lines[0] = rest
                else:
                    # fallback: remove up to last tab and keep remainder
                    parts = re.split(r'\t+', first)
                    if len(parts) > 1:
                        lines[0] = parts[-1].strip()
        # Additional defensive pass: if the start of the first line contains an
        # uppercase/banner fragment followed by content (lowercase), strip the
        # leading fragment up to the first lowercase character.
        try:
            # Find the first likely sentence/content start: a capitalized word
            # followed by lowercase letters (e.g. 'Anthropology', 'Examples').
            m = re.search(r'\b[A-Z][a-z]{2,}\b', lines[0])
            if m and m.start() > 4:
                prefix = lines[0][:m.start()]
                if (re.search(r'[A-Z]{2,}', prefix) or re.search(r'DO NOT', prefix, flags=re.I) or len(re.findall(r'[^A-Za-z0-9\s]', prefix)) >= 3):
                    lines[0] = lines[0][m.start():].lstrip(' :|,-\t')
        except Exception:
            pass

    def is_artifact_line(ln: str) -> bool:
        l = ln.strip()
        if not l:
            return True
        # Source: or Source - patterns
        if re.match(r'^(?i)source\b\s*[:\-]', l):
            return True
        # paths or filename-like: absolute paths, user paths, or ends with common extension
        if re.match(r'^[/\\]|\\Users\\|/Users/|~\\|~/', l):
            return True
        if re.search(r'\b\S+\.(pdf|docx|doc|txt|html?|pptx?|ppt)\b', l, flags=re.I):
            return True
        # emails, urls or phone numbers
        if re.search(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}', l):
            return True
        if re.search(r'http[s]?://|\bwww\.', l, flags=re.I):
            return True
        if re.search(r'\b\d{7,15}\b', l):
            return True
        # publisher/banner: lots of ALL CAPS words or repeated separators
        # collapse common separators for analysis
        sep_count = len(re.findall(r'[|\-=_]{2,}|\|', l))
        words = [w for w in re.findall(r"[A-Za-z]+", l)]
        if len(words) >= 2:
            up = sum(1 for w in words if w.isupper())
            # if most words are uppercase, or separators are abundant, treat as banner
            if up >= max(2, int(len(words) * 0.6)) or sep_count >= 1:
                return True
        # also detect spaced-out banners like 'V A J I R A M & R A V I' by collapsing non-letters
        compact = re.sub(r'[^A-Za-z]', '', l)
        if len(compact) >= 4 and compact.isupper() and len(re.findall(r'[A-Za-z]', l)) >= 4 and (len(compact) / max(1, len(l)) > 0.4):
            return True
        # explicit phrases common in publisher banners or rights notices
        if re.search(r'\bDO NOT COPY\b|\bDO NOT SHARE\b|\bDO NOT REPRODUCE\b|COPYRIGHT|ALL RIGHTS RESERVED', l, flags=re.I):
            return True
        # lines that are short (<=4 chars) and non-sentence-like
        if len(l) <= 4 and not re.search(r'[a-z]', l):
            return True
        # lines that are short and mostly punctuation (e.g., "--- | --- | ---")
        if len(l) <= 60:
            non_alnum = len([c for c in l if not c.isalnum() and not c.isspace()])
            if non_alnum / max(1, len(l)) > 0.45:
                return True
        return False

    i = 0
    for i, ln in enumerate(lines):
        if not is_artifact_line(ln):
            break
    else:
        # all lines classified as artifacts. As a fallback, attempt a
        # conservative inline-strip: find the first likely content token
        # (capitalized word with lowercase letters) and return the text
        # from there onward. This handles cases where banners and page
        # markers occupy the leading lines but content is appended on the
        # same or subsequent artifact-marked lines.
        try:
            # Remove a leading Source: line if present
            tmp = re.sub(r'(?is)^\s*Source\b.*?\n', '', text)
            # Remove leading email prefixes like 'email@example.com | '
            tmp = re.sub(r'^(?:\s*[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\s*\|\s*)+', '', tmp)
            # Remove repeated banner fragments separated by '|' or long tab runs
            tmp = re.sub(r'^(?:[^\n]*?\|\s*)+', '', tmp)
            # Trim and check for plausible content start
            cleaned_try = tmp.strip()
            if cleaned_try:
                # If the cleaned_try still begins with publisher banners or
                # email-like prefixes, attempt a second inline-strip pass to
                # remove leading banner fragments separated by '|' or long
                # tab runs. This is intentionally aggressive to satisfy the
                # acceptance criterion that extracted facts and previews must
                # not begin with ingestion artifacts.
                # Collapse repeated leading banner fragments separated by '|',
                # and strip common email-prefix fragments that may appear with
                # trailing '|' separators. Then try to find the first plausible
                # sentence/token (capitalized word + lowercase) and return from
                # there — this handles cases like spaced/tabbed banners where
                # the useful content follows the banner on the same line.
                cleaned_try2 = re.sub(r'^(?:[^\n]*?\|\s*)+', '', cleaned_try).strip()
                cleaned_try2 = re.sub(r'^(?:\s*[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\s*\|\s*)+', '', cleaned_try2).strip()

                # Normalize repeated whitespace left from tabs/spaces collapsed earlier
                cleaned_try2 = re.sub(r"[\t\s]{2,}", " ", cleaned_try2).strip()

                # If we can find a clear content-start token (capitalized word
                # followed by lowercase letters), return substring from there.
                m = re.search(r'\b[A-Z][a-z]{2,}\b', cleaned_try2)
                if m:
                    return cleaned_try2[m.start():].lstrip(' :|,-\t')

                # If no token found in cleaned_try2, try the original cleaned_try
                m2 = re.search(r'\b[A-Z][a-z]{2,}\b', cleaned_try)
                if m2:
                    return cleaned_try[m2.start():].lstrip(' :|,-\t')

                # If second pass produced something that no longer looks like
                # a 'Source:' or email prefix, prefer it.
                if cleaned_try2 and not re.match(r'(?i)^(source\b|\S+@)', cleaned_try2):
                    return cleaned_try2
                # Fallback: if the original cleaned_try looks reasonable and
                # doesn't start with an obvious artifact token, return it.
                if not re.match(r'(?i)^(source\b|\S+@)', cleaned_try):
                    return cleaned_try
        except Exception:
            pass
        # If we couldn't salvage, return original text
        return text

    cleaned = '\n'.join(lines[i:]).strip()
    return cleaned


def _first_sentence(text: str, max_chars: int = 220) -> str:
    if not text:
        return ''
    # simple sentence splitter: split on .!? newline
    # respect max_chars to keep facts concise
    t = text.strip()
    # try to find a sentence end
    m = re.search(r'([^.?!]{10,}?[.?!])\s', t)
    if m:
        sent = m.group(1).strip()
    else:
        # fallback: take up to first newline or max_chars
        parts = re.split(r'\n', t, maxsplit=1)
        sent = parts[0].strip()
    if len(sent) > max_chars:
        sent = sent[:max_chars].rstrip()
        # trim to last space
        if ' ' in sent:
            sent = sent.rsplit(' ', 1)[0]
        sent = sent + '...'
    return sent


def programmatic_extract(query: str, context_parts: List[str], max_facts: int = 8):
    """Lightweight deterministic extractor for debug/hardening.

    For each context part (string starting with "Source: <src>\n<text>"),
    produces a single-sentence fact and a numeric source index (1-based).
    This is intentionally conservative and deterministic to aid testing.
    """
    facts = []
    sources = []

    for idx, part in enumerate(context_parts):
        if len(facts) >= max_facts:
            break
        # part may be like "Source: id\n<text>"
        # try to split off the Source: prefix
        src = None
        body = part
        m = re.match(r'(?i)^\s*Source\s*[:\-]\s*(.+?)\s*\n', part)
        if m:
            src = m.group(1).strip()
            body = part[m.end():]
        else:
            # try to detect a leading id line
            lines = part.split('\n', 1)
            first = lines[0].strip()
            if re.match(r'^[\w \-.,]{1,80}\.(pdf|docx|doc|txt|html?)$', first, flags=re.I):
                src = first
                body = lines[1] if len(lines) > 1 else ''

        body = _drop_leading_artifacts(body)
        body = _normalize_whitespace(body)
        fact_sent = _first_sentence(body)
        if not fact_sent:
            continue

        # Normalized numeric source: map to index+1 deterministically
        src_id = str(idx + 1)
        facts.append(fact_sent)
        sources.append({'source': src_id, 'orig': src or ''})

    # Build a compact ctx_preview: first sentence of each cleaned context part
    ctx_preview = []
    for part in context_parts[:8]:
        # strip leading "Source:" if present
        body = part
        m = re.match(r'(?i)^\s*Source\s*[:\-]\s*(.+?)\s*\n', part)
        if m:
            body = part[m.end():]
        body = _drop_leading_artifacts(body)
        body = _normalize_whitespace(body)
        ctx_preview.append(_first_sentence(body, max_chars=300))

    return facts, sources, ctx_preview


def _force_trim_to_first_content(s: str) -> str:
    """Aggressively trim any leading artifact-like tokens until the first
    plausible content token (capitalized word + lowercase). This is a
    last-mile defensive measure to ensure extracted facts / previews do not
    begin with ingestion artifacts such as publisher banners or emails.
    """
    if not s:
        return s
    s2 = _normalize_whitespace(s)
    # If the string already looks clean, return it
    if not re.search(r'\b(source\b|do not\b|\S+@|/Users/|\\Users\\)', s2, flags=re.I):
        return s2
    # Find first capitalized word that looks like real content
    m = re.search(r'\b[A-Z][a-z]{2,}\b', s2)
    if m and m.start() > 0 and m.start() < 300:
        return s2[m.start():].lstrip(' :|,-\t')
    # As a fallback, try to remove up-to-first 'Page' token or numeric page markers
    m2 = re.search(r'\bPage\b\s*\d+', s2, flags=re.I)
    if m2 and m2.start() < 200:
        return s2[m2.start():].lstrip(' :|,-\t')
    return s2


@app.post('/debug/extractor')
def debug_extractor(req: ChatRequest):
    if not req.query:
        raise HTTPException(status_code=400, detail='query required')

    retrieved = retrieve(req.query, top_k=req.top_k)
    context_parts = []
    for r in retrieved:
        meta = r.get('meta', {})
        text = meta.get('text') or meta.get('content') or ''
        src = meta.get('source') or meta.get('id') or 'unknown'
        context_parts.append(f"Source: {src}\n" + text)

    programmatic_facts, sources, ctx_preview = programmatic_extract(req.query, context_parts, max_facts=req.top_k)

    # Final defensive last-mile: ensure no fact or ctx preview begins with artifact.
    # Apply both the normal artifact drop and a final aggressive trim to
    # handle stubborn banners that may still remain.
    programmatic_facts = [ _force_trim_to_first_content(_drop_leading_artifacts(_normalize_whitespace(f))) for f in programmatic_facts ]
    ctx_preview = [ _force_trim_to_first_content(_drop_leading_artifacts(_normalize_whitespace(p))) for p in ctx_preview ]

    return {
        'programmatic_facts': programmatic_facts,
        'sources': sources,
        'ctx_preview': ctx_preview,
        'raw_context': context_parts,
    }
