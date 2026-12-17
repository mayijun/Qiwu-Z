'SigLIP2 文本 tokenizer 的轻量加载器（只依赖 `tokenizers`）。\n\n**为什么不用 `transformers`/`data_prepare.hf_datasets`**：本机 `transformers`\n导入极慢（曾出现 >300 s 无输出），而 CPU 上的特征/锚审计只需要分词，\n不需要模型。这里直接从 HF 缓存读 `tokenizer.json`，在毫秒级完成。\n\n用法::\n\n    from dev.common.siglip_tokenizer import load_siglip_tokenizer\n    tok, pad = load_siglip_tokenizer("google/siglip2-base-patch16-224")\n'
from __future__ import annotations
import glob; from pathlib import Path
def _cached_tokenizer_json(model: str) -> str:
    root = Path.home() / '.cache/huggingface/hub' / f"models--{model.replace('/', '--')}"; hits = sorted(glob.glob(str(root / 'snapshots' / '*' / 'tokenizer.json')))
    if not hits: raise FileNotFoundError(f'未找到 {model} 的本地 tokenizer.json；请先下载或显式给出路径')
    return hits[-1]
def load_siglip_tokenizer(model_or_path: str='google/siglip2-base-patch16-224'):
    from tokenizers import Tokenizer; path = model_or_path
    if not Path(path).is_file(): path = _cached_tokenizer_json(model_or_path)
    tok = Tokenizer.from_file(path); tok.no_padding(); tok.no_truncation(); pad = tok.token_to_id('<pad>'); return (tok, int(0 if pad is None else pad))
def encode_fixed(tok, pad: int, captions, text_len: int):
    out = []
    for cap in captions: ids = tok.encode(str(cap), add_special_tokens=True).ids[:int(text_len)]; out.append(list(ids) + [int(pad)] * (int(text_len) - len(ids)))
    return out
