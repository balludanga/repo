import json, time, re, traceback
from pathlib import Path

MODEL = '/Users/balveerdanga/models/SmolLM2-360M/smollm2-360m-instruct-q8_0.gguf'
print('Isolated E2E: lexical retrieval + direct llama_cpp generation')
print('Model path:', MODEL)

# 1) Lexical retrieval
q = 'Give three concise strategies for structuring answers in UPSC mains.'
print('\nQuery:', q)

docs = []
pf = Path('data/processed/news.jsonl')
if pf.exists():
    with pf.open('r', encoding='utf-8') as fh:
        for line in fh:
            try:
                obj = json.loads(line)
                docs.append(obj)
            except Exception:
                continue
else:
    print('No processed JSONL at', pf)

q_tokens = set(re.findall(r"\w+", q.lower()))
scored = []
for d in docs:
    text = d.get('text') or d.get('content') or ''
    tkns = set(re.findall(r"\w+", text.lower()))
    score = len(q_tokens & tkns)
    scored.append((score, d))

scored.sort(key=lambda x: x[0], reverse=True)
selected = [d for s,d in scored[:2]]
print('\nSelected documents (top 2):')
for i,doc in enumerate(selected):
    print(i+1, 'score=', len(set(re.findall(r"\w+", (doc.get('text') or doc.get('content') or '').lower())) & q_tokens))
    print('source:', doc.get('source') or doc.get('id'))
    print((doc.get('text') or doc.get('content') or '')[:300].replace('\n',' '))
    print('---')

# 2) Build prompt
context_block = '\n\n---\n\n'.join([f"Source: {d.get('source') or d.get('id')}\n" + (d.get('text') or d.get('content') or '') for d in selected])
prompt = (
    "You are an expert UPSC assistant. Use the provided context (if any) to answer the question concisely, and cite sources.\n\n"
    f"Context:\n{context_block}\n\nUser question: {q}\n\nAnswer:"
)
print('\nPrompt built (truncated 800 chars):\n')
print(prompt[:800].replace('\n',' '))

# 3) Call llama_cpp directly
try:
    from llama_cpp import Llama
except Exception as e:
    print('llama_cpp not available:', e)
    raise SystemExit(1)

print('\nLoading Llama model (this may take a few seconds)...')
try:
    t0 = time.time()
    llama = Llama(model_path=MODEL)
    t1 = time.time()
    print('Loaded in %.2f s' % (t1-t0))
    n_ctx = None
    try:
        n_ctx = getattr(llama,'n_ctx',None)
        if callable(n_ctx):
            n_ctx = n_ctx()
        if n_ctx is None:
            n_ctx = getattr(llama,'context_length',None)
            if callable(n_ctx):
                n_ctx = n_ctx()
    except Exception:
        n_ctx = None
    print('llama reported n_ctx (attr):', n_ctx)

    # Use the model tokenizer to get accurate prompt token count and
    # iteratively truncate the prompt (by characters) until it fits.
    desired_gen = 200
    margin = 8
    allowed_gen = desired_gen

    if n_ctx is not None:
        try:
            prompt_tokens = len(llama.tokenize(prompt))
        except Exception:
            # fallback to conservative char estimate
            prompt_tokens = max(1, len(prompt) // 4)

        # If the prompt + desired_gen + margin doesn't fit, iteratively shorten
        # the prompt (by reducing chars) and re-tokenize until it fits.
        if prompt_tokens + desired_gen + margin > int(n_ctx):
            # start by setting prompt to a fraction of its length and retry
            frac = 0.6
            truncated = prompt
            while True:
                keep_chars = max(64, int(len(truncated) * frac))
                truncated = truncated[:keep_chars]
                try:
                    prompt_tokens = len(llama.tokenize(truncated))
                except Exception:
                    prompt_tokens = max(1, len(truncated) // 4)
                if prompt_tokens + desired_gen + margin <= int(n_ctx) or keep_chars <= 128:
                    prompt = truncated
                    break
                # reduce further
                frac *= 0.6

        # final allowed generation tokens
        allowed_gen = max(8, min(desired_gen, int(n_ctx) - prompt_tokens - margin))

    print('\nGenerating... (max_tokens=', allowed_gen, ')')
    t0 = time.time()
    resp = llama.create_completion(prompt=prompt, max_tokens=int(allowed_gen), temperature=0.2)
    t1 = time.time()
    print('Generation took %.2f s' % (t1-t0))
    print('\nRaw response snippet:')
    try:
        print(resp.get('choices',[{}])[0].get('text','')[:1000])
    except Exception:
        print(str(resp)[:1000])
except Exception as e:
    print('Error during llama load/generate:', e)
    traceback.print_exc()

print('\n--- isolated E2E complete')
