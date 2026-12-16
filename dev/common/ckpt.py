'共享 checkpoint / tokenizer / 数据加载原语（dev 只读诊断复用）。\n\n行为与原各脚本内联定义逐字一致；仅消除重复。依赖 model 与 data_prepare，\n因此使用方需在 repo 根目录下以 PYTHONPATH=. 运行（所有 in-repo 诊断脚本本就如此）。\n';import json,torch,numpy as np;from model import MultimodalJEPA;from model.config import config_from_checkpoint;from data_prepare.hf_datasets import LLaDATokenizer,SigLIPTokenizer,mixture_iterator,real_batch_fn;from data_prepare.synthetic import CharTokenizer
def load_feature_blob(path):
	"""Load either a real np.savez archive or torch.save feature dict.

	Some historical exporters use the ``.npz`` suffix for torch serialization.
	ZIP member inspection distinguishes them without trusting the suffix.
	Local feature artifacts are trusted, as with ``torch.load(weights_only=False)``.
	"""
	path=str(path)
	try:
		with np.load(path,allow_pickle=True) as archive:
			is_torch_zip=any(name=="data.pkl" or name.endswith("/data.pkl")
			                  for name in archive.files)
			if not is_torch_zip:
				out={}
				for key in archive.files:
					value=archive[key]
					if isinstance(value,np.ndarray):
						out[key]=(torch.from_numpy(value)
						          if value.dtype.kind in "biuf" else value)
					else:out[key]=value
				return out
	except (ValueError,OSError,EOFError):
		pass
	blob=torch.load(path,map_location="cpu",weights_only=False)
	if not isinstance(blob,dict):raise ValueError(f"{path} 不是特征字典")
	return blob

def feature_tensor(value):
	return value if torch.is_tensor(value) else torch.from_numpy(np.asarray(value))

def feature_rows(value):
	return value.tolist() if hasattr(value,"tolist") else list(value)

def feature_meta(blob):
	if "meta" not in blob:return None
	meta=blob["meta"]
	if torch.is_tensor(meta):meta=meta.detach().cpu().numpy()
	if isinstance(meta,np.ndarray):meta=meta.item() if meta.ndim==0 else meta.tolist()
	if isinstance(meta,(str,bytes)):return json.loads(meta)
	return meta

def claim_from_meta(meta,tap):
	"""从导出 meta 构造声明三元组（v134/v135）：帧 + 预处理协议 + tap。

	缺字段直接报错——v133 实测"声明帧正确、预处理协议不同"的批 top1 从 .0977
	掉到 .0049，而分数验证只识破一半，所以旧导出（没有 frame_id/preprocessing_id）
	**不能被声明式读取**，必须重新导出。返回可直接喂给
	`readout_routing.FrameClaim(**claim)`。
	"""
	if not isinstance(meta,dict):raise ValueError("claim: meta 不是字典")
	if not str(tap or "").strip():raise ValueError("claim: 缺少声明字段 ['tap']")
	fid=meta.get("frame_id");pid=meta.get("preprocessing_id")
	if not (str(fid or "").strip() and str(pid or "").strip()):
		# 旧导出：事实都在，只是没有规范化的两个 ID；按**与导出器相同的公式**派生，
		# 缺任何一项（如没有 ckpt_sha256）才拒绝——派生值与重新导出会写出的值一致。
		need=("ckpt_sha256","text_protocol","image_size","text_len","tokenizer")
		missing=[k for k in need if meta.get(k) in (None,"")]
		if missing:
			raise ValueError(f"claim: 缺少声明字段 {missing}；该导出无法声明式读取")
		fid=str(meta["ckpt_sha256"])
		_eff=meta.get("text_protocol_effective")
		_eff_s="unrecorded" if _eff is None else str(bool(_eff))
		pid=(f"text={meta['text_protocol']};eff={_eff_s}"
		     f";img={int(meta['image_size'])};len={int(meta['text_len'])}"
		     f";aug=0;tok={meta['tokenizer']}")
	taps=meta.get("taps")
	if isinstance(taps,list) and tap not in taps:
		raise ValueError(f"claim: tap {tap!r} 不在该导出的 taps {sorted(map(str,taps))} 里")
	return {"frame_version":str(fid),"preprocessing":str(pid),"tap":str(tap)}
def load_blob(path,*,mmap=True):
	"""mmap 让权重留在 page cache（多进程共享、可回收），不再占匿名内存。"""
	try:
		return torch.load(path,map_location='cpu',weights_only=False,mmap=mmap)
	except RuntimeError:
		# 旧的非 zip 序列化格式不支持 mmap，退回整份读入。
		return torch.load(path,map_location='cpu',weights_only=False)
def _heavy_estimate_gib(blob):
	weights=blob.get('model')or{}
	total=sum(int(v.numel())for v in weights.values()if hasattr(v,'numel'))
	return total*4/(1<<30)
def _acquire_heavy(blob,what):
	"""按 fp32 建模型的实际体量申请重内存 slot：ckpt 有多少参数，就要多少内存。"""
	import os
	raw=os.environ.get('JEPA_HEAVY_MODEL_GIB','1').strip()
	try:threshold=float(raw)if raw else 1.0
	except ValueError:threshold=1.0
	if threshold<=0:return
	est=_heavy_estimate_gib(blob)
	if est<threshold:return
	from dev.common.memguard import acquire_heavy_slot;acquire_heavy_slot(f'{what} 预计 fp32 {est:.2f}GiB')
def restore_tok(blob):
	A=blob.get('tokenizer_meta')or{}
	if A.get('type')=='llada':return LLaDATokenizer(A['model'])
	if A.get('type')=='siglip_text':return SigLIPTokenizer(A['model'],mask_id=A.get('mask_id',4))
	if A.get('type')=='char':return CharTokenizer.from_itos(A['itos'])
	return None
def text_content_mask(ids,tokenizer,pad_id):
	valid=ids!=pad_id;B=getattr(tokenizer,'tok',None);A=set(getattr(B,'all_special_ids',[])or[]);A.update({int(pad_id),int(tokenizer.mask_id)})
	if not A:return valid
	C=torch.tensor(sorted(A),dtype=ids.dtype,device=ids.device);return valid&~torch.isin(ids,C)
def cfg_dict(blob):
	cfg=blob.get('cfg')or blob.get('config')or blob.get('model_cfg')
	if cfg is None:return None
	return cfg.__dict__ if hasattr(cfg,'__dict__')else dict(cfg)
def step_of(blob):return blob.get('step')or blob.get('global_step')or blob.get('train_state',{}).get('step')
def build_model(blob,device,*,strict=False,eval_mode=True,disable_gauge=False):
	_acquire_heavy(blob,'build_model')
	cfg=config_from_checkpoint(blob['cfg']);tok=restore_tok(blob);model=MultimodalJEPA(cfg,blob['vocab_size']).to(device);model.load_state_dict_for_restore(blob['model'],strict=strict);model.restore_missing_targets_from_online(blob['model'])
	# DEV (10p)：恢复训练时跟踪到的最终 gauge 帧（非持久属性），导出才用正确的坐标。
	_frame=blob.get('image_gauge_frame')
	if _frame is not None and getattr(model,'_gauge_R',None) is not None:
		import torch as _t;model._gauge_R=_frame.to(device=device,dtype=_t.float32);model._gauge_cache=None;model._apply_gauge_frame(None)
	if disable_gauge:
		# 消融：去掉外部帧，导出编码器原始坐标（内容对齐），用于分离 frame vs content。
		model._gauge_R=None;model._gauge_cache=None
		for _m in ('image_online','image_target'):
			if hasattr(getattr(model,_m,None),'gauge_R'):delattr(getattr(model,_m),'gauge_R')
		cfg.image_gauge_fix=False
	if eval_mode:model.eval()
	return cfg,tok,model
def make_batch_fn(cfg,tok,manifest,batch_size,device,*,seed=42):
	if manifest:m=json.load(open(manifest));A=mixture_iterator(m['train'],tok,tok.pad_id,cfg.text_len,cfg.image_size,seed=seed,shuffle_buffer=2000);return real_batch_fn(A,batch_size,device),tok
	from data_prepare.synthetic import build_dataset as B,synthetic_batch_fn as C;D,E,G,F=B(batch_size*2,cfg.image_size,cfg.text_len,seed=seed);return C(D,E,batch_size,device),F