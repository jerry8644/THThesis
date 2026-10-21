import json,sys,numpy as np,torch
from pathlib import Path
from transformers import GPT2LMHeadModel
from huggingface_hub import snapshot_download
sys.path.insert(0,'YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/python_pipeline/formal')
from evaluate_gpt2_zk_gelu import next_token_nll
p=Path('YCThesisRepo-macos/results/gpt2_thesis_aligned/2026-09-22');ids=json.loads((p/'token_ids.json').read_text());old=json.loads(Path('YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/results/gpt2_eval/gpt2_wikitext2_erf_baseline_full_eval.json').read_text())
torch.set_num_threads(4)
for mode in ['eager']:
 m=GPT2LMHeadModel.from_pretrained(snapshot_download('gpt2',local_files_only=True),attn_implementation=mode,local_files_only=True).double().eval()
 for b in m.transformer.h:b.mlp.act=torch.nn.GELU(approximate='none')
 delta=[]
 with torch.inference_mode():
  for i in range(100):
   x=torch.tensor([ids[i]]);v=next_token_nll(m(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits,x)
   delta.append(v-old['samples'][i]['baseline_nll'])
 print(mode,np.mean(delta),np.min(delta),np.max(delta),flush=True)
