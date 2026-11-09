"""Fixed-storage, B-weighted shared cubic Hermite tables; numerical study only.

No proofs, model perplexities, or overview edits. Never overwrite an output run.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import struct
from zoneinfo import ZoneInfo

import mpmath as mp
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.special import ndtr
import torch
from transformers import GPT2LMHeadModel

import run as runner

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'output/gelu-hermite-remez-proof-benchmark-2026-11-02'
HELDOUT = ROOT/'output/gelu-u1-strategy-replication-2026-10-27/heldout/token_ids.json'
S, C = 1 << 24, 1 << 40
HEADER = struct.Struct('<4sBBBBii')
TABLE_BYTES = 400
SEED = 20261104


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def stamp():
    return datetime.now(ZoneInfo('Asia/Taipei')).isoformat()


def hermite_float(nodes):
    a, b = np.asarray(nodes[:-1]), np.asarray(nodes[1:])
    h = b-a
    fa, fb = a*ndtr(a), b*ndtr(b)
    da = ndtr(a)+a*np.exp(-a*a/2)/np.sqrt(2*np.pi)
    db = ndtr(b)+b*np.exp(-b*b/2)/np.sqrt(2*np.pi)
    return np.stack([fa, da, 3*(fb-fa)/h**2-(2*da+db)/h,
                     2*(fa-fb)/h**3+(da+db)/h**2], axis=1)


def hermite_high(nodes_q):
    rows, ideals = [], []
    with mp.workdps(100):
        def f(x): return x*(1+mp.erf(x/mp.sqrt(2)))/2
        def df(x): return (1+mp.erf(x/mp.sqrt(2)))/2+x*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
        for qa, qb in zip(nodes_q[:-1], nodes_q[1:]):
            a, b = mp.mpf(int(qa))/S, mp.mpf(int(qb))/S
            h = b-a
            fa, fb, da, db = f(a), f(b), df(a), df(b)
            co = [fa, da, 3*(fb-fa)/h**2-(2*da+db)/h,
                  2*(fa-fb)/h**3+(da+db)/h**2]
            assert abs(sum(co[k]*h**k for k in range(4))-fb) < mp.mpf('1e-90')
            assert abs(sum(k*co[k]*h**(k-1) for k in range(1,4))-db) < mp.mpf('1e-90')
            rows.append([int(mp.nint(v*C)) for v in co])
            ideals.append([mp.nstr(v,100) for v in co])
    assert max(abs(v) for r in rows for v in r) < 1 << 63
    return rows, ideals


def evaluate(inputs, nodes_q, rows):
    indices = np.minimum(np.searchsorted(nodes_q, inputs, side='right')-1, len(rows)-1)
    assert np.all((inputs >= nodes_q[0]) & (inputs <= nodes_q[-1]))
    answer = []
    for q, j in zip(inputs, indices):
        t = int(q)-int(nodes_q[j]); a = rows[int(j)]
        numerator = ((a[3]*t+a[2]*S)*t+a[1]*S*S)*t+a[0]*S**3
        answer.append(numerator//S**3)
    return np.asarray(answer, dtype=np.int64)


def encode(nodes_q, rows, mode):
    n = len(rows)
    data = HEADER.pack(b'HWT1', mode, n, 24, 40, int(nodes_q[0]), int(nodes_q[-1]))
    data += struct.pack('<'+'q'*(n*4), *[v for r in rows for v in r])
    if mode == 1:
        data += struct.pack('<'+'i'*(n-1), *map(int,nodes_q[1:-1]))
    else:
        assert np.all(np.diff(nodes_q) == (nodes_q[-1]-nodes_q[0])//n)
    effective = len(data)
    assert effective <= TABLE_BYTES
    return data + bytes(TABLE_BYTES-effective), effective


def decode(data):
    assert len(data) == TABLE_BYTES
    magic, mode, n, se, ce, left, right = HEADER.unpack_from(data)
    assert magic == b'HWT1' and (se,ce) == (24,40) and mode in (0,1)
    values = struct.unpack_from('<'+'q'*(n*4), data, HEADER.size)
    rows = [list(values[k:k+4]) for k in range(0,n*4,4)]
    offset = HEADER.size+n*32
    if mode == 0:
        assert (right-left)%n == 0
        nodes = [left+j*((right-left)//n) for j in range(n+1)]
    else:
        nodes = [left]+list(struct.unpack_from('<'+'i'*(n-1),data,offset))+[right]
        offset += 4*(n-1)
    assert all(x == 0 for x in data[offset:])
    assert np.all(np.diff(nodes)>0)
    return np.asarray(nodes,dtype=np.int64), rows


def sample_arrays(captured, selected=None, count=16384):
    flat = np.concatenate([captured[i].reshape(-1) for i in range(12)])
    if selected is None:
        eligible = np.flatnonzero((flat >= -4) & (flat <= 2))
        selected = eligible[np.linspace(0,len(eligible)-1,count,dtype=np.int64)]
    raw = flat[selected].astype(np.float64)
    q = np.rint(raw*S).astype(np.int64)
    layer = selected//captured[0].size
    channel = selected % captured[0].shape[-1]
    token = selected % captured[0].size // captured[0].shape[-1]
    return dict(raw=raw, quantized=q, flattened_indices=selected, layer=layer,channel=channel,token=token)


def score_float(nodes, x, truth, weights):
    if np.min(np.diff(nodes)) <= 1e-5:
        return 1.+float(np.sum(np.maximum(1e-5-np.diff(nodes),0)))
    co = np.rint(hermite_float(nodes)*C)/C
    j = np.minimum(np.searchsorted(nodes,x,side='right')-1,len(co)-1)
    t = x-nodes[j]; c = co[j]
    y = np.floor((((c[:,3]*t+c[:,2])*t+c[:,1])*t+c[:,0])*C)/C
    return float(np.sum(weights*np.abs(y-truth))/np.sum(weights))


def make_starts(x, weights, rng, number=12):
    uniform = np.linspace(-4,2,11)
    edges = np.linspace(-4,2,385); center = (edges[:-1]+edges[1:])/2
    hist = np.histogram(x,bins=edges,weights=weights)[0]
    freq = gaussian_filter1d(hist,2)+np.mean(hist)*0.005
    g4 = np.abs((-center**4+7*center**2-4)*np.exp(-center**2/2)/np.sqrt(2*np.pi))
    density = (freq*(g4+0.005))**.2
    cumul = np.r_[0,np.cumsum(density)]
    weighted = np.interp(np.linspace(0,cumul[-1],11),cumul,edges)
    starts = [uniform, weighted]
    for k in range(number-2):
        if k % 2 == 0:
            nodes = weighted.copy()
            nodes[1:-1] += rng.uniform(-.12,.12,9)
            nodes[1:-1] = np.sort(nodes[1:-1])
        else:
            widths = rng.dirichlet(np.full(10,4.))
            nodes = np.r_[-4.,-4+6*np.cumsum(widths)]; nodes[-1]=2.
        starts.append(nodes)
    return starts


def search(out, name, starts, x, truth, weights):
    raw = []
    for k, initial in enumerate(starts):
        def full(v): return np.r_[-4.,v,2.]
        opt = minimize(lambda v:1e5*score_float(full(v),x,truth,weights), initial[1:-1],
            method='SLSQP', bounds=[(-3.98,1.98)]*9,
            constraints=[dict(type='ineq',fun=lambda v:np.diff(full(v))-.03125)],
            options=dict(maxiter=250,ftol=1e-9,eps=1e-5))
        nq = np.rint(full(opt.x)*S).astype(np.int64)
        valid = bool(nq[0] == -4*S and nq[-1] == 2*S and np.all(np.diff(nq)>0))
        result = dict(id=f'{name}_{k:02}',initial_nodes=initial.tolist(),success=bool(opt.success),
                      message=str(opt.message),nit=int(opt.nit),nfev=int(opt.nfev),valid=valid,
                      nodes_q=nq.tolist(),search_float_score=float(opt.fun/1e5))
        if valid:
            rows, ideal = hermite_high(nq)
            y = evaluate(np.rint(x*S).astype(np.int64),nq,rows)
            result.update(coefficients=rows,ideal_coefficients=ideal,
                exact_integer_output_score=float(np.sum(weights*np.abs(y/C-truth))/np.sum(weights)))
        raw.append(result)
        save(out/'search_raw'/f'{name}.json',raw)
        print(name,k,result.get('exact_integer_output_score'),opt.success,flush=True)
    good = [r for r in raw if r['valid']]
    winner = min(good,key=lambda r:r['exact_integer_output_score'])
    return winner, raw


def high_reference(q):
    with mp.workdps(70):
        return np.array([float((mp.mpf(int(v))/S)*(1+mp.erf((mp.mpf(int(v))/S)/mp.sqrt(2)))/2) for v in q])


def metrics(y, truth, sumabs, maxabs, sumsq):
    e = y/C-truth
    return dict(activation_mean_abs=float(np.mean(abs(e))),activation_max_abs=float(np.max(abs(e))),
        product_mean_abs=float(np.sum(sumabs*abs(e))/(len(e)*768)),
        product_max_abs=float(np.max(maxabs*abs(e))),
        product_mean_square=float(np.sum(sumsq*e*e)/(len(e)*768)),
        weighted_activation_mean_abs=float(np.sum(sumabs*abs(e))/np.sum(sumabs)),
        activation_signed_mean=float(np.mean(e)))


def evaluate_dataset(out, name, data, tables, norms):
    q = data['quantized']; layer = data['layer']; channel = data['channel']
    factors = {k:v[layer,channel] for k,v in norms.items()}
    truth = high_reference(q)
    results = {}
    archive = dict(**data,exact_gelu_at_quantized_input=truth,**factors)
    for key, (nq,co) in tables.items():
        y = evaluate(q,nq,co); archive[key+'_outputs']=y
        results[key] = metrics(y,truth,factors['sumabs'],factors['maxabs'],factors['sumsq'])
    np.savez_compressed(out/'datasets'/f'{name}.npz',**archive)
    return dict(name=name,count=len(q),pair_count=len(q)*768,metrics=results,
                data_sha256=sha(out/'datasets'/f'{name}.npz'))


def main(out):
    assert not out.exists(), 'Output must be new'
    ref = runner.DEFAULT_REFERENCE
    manifest = json.loads((ref/'manifest.json').read_text())
    modelpath = runner.verified_model_path(manifest)
    hashes = json.loads((BASE/'artifact_hashes.json').read_text())
    needed = ['H05.json','selected_inputs.npz','all_layer_inputs.npz','input_manifest.json']
    for n in needed:
        assert sha(BASE/n) == hashes[n],n
    baseline = json.loads((BASE/'H05.json').read_text())
    old = np.load(BASE/'selected_inputs.npz')
    capture = np.load(BASE/'all_layer_inputs.npz')
    captured = {i:capture[f'layer_{i}'] for i in range(12)}
    assert all(v.shape == (1,64,3072) for v in captured.values())
    train = sample_arrays(captured,old['flattened_indices'])
    assert np.array_equal(train['raw'],old['raw'])
    assert train['quantized'].tolist() == baseline['inputs']
    # Choose the validation rule before searching; do not read validation activations yet.
    out.mkdir(parents=True)
    for n in ['source','datasets','search_raw','tables','checks']:(out/n).mkdir()
    plan = dict(created_at=stamp(),scope=[-4,2],input_scale=S,coefficient_and_output_scale=C,
        input_rounding='nearest-even',coefficient_rounding='nearest-even',output_rounding='single final floor',
        baseline='Archived H05: 12 uniform cubic Hermite cells, true GELU endpoint values and derivatives',
        candidates=['W10 B-weighted shared nonuniform Hermite','U10 unweighted shared nonuniform control'],
        objective='sum_i(sum_j abs(B[j,i]))*abs(H_quantized(x_i)-GELU(x_i_quantized)) / sum_i sum_j abs(B[j,i])',
        product_metric='mean over all 768 outgoing product terms per sampled activation; exact-real multiplication by archived float32 weights; no new B or product output quantizer',
        common_table_bytes=400,table_header_format='<4sBBBBii',header_fields=['magic','mode','cells','input_scale_log2','coefficient_scale_log2','left_int32','right_int32'],
        baseline_payload='12*4 signed int64 coefficients=384 bytes; uniform step derived from range/cell count',
        candidate_payload='10*4 signed int64 coefficients + 9 signed int32 internal nodes=356 bytes; 28 zero padding bytes',
        header_bytes=16,uniform_mode=0,nonuniform_mode=1,coefficient_basis='t=x-left',
        search=dict(seed=SEED,starts_per_objective=12,method='SLSQP',maxiter=250,ftol=1e-9,eps=1e-5,min_search_width=.03125,node_quantum=1/S,
                    optimization='float64 quantized-coefficient/output surrogate; final ranking uses high-precision coefficients and exact integer outputs'),
        candidate_selection='lowest search metric among all valid runs including non-success solver returns; freeze before any validation forward or score',
        training_source=str(BASE),source_sha256={n:sha(BASE/n) for n in needed},
        heldout_tokens=str(HELDOUT),heldout_tokens_sha256=sha(HELDOUT),heldout_rule='first four length-64 paragraphs, 16384 evenly spaced in-range activations per paragraph; evaluate only after candidate freeze',
        heldout_limit='validation corpus used in earlier research; unused in this table design, not research-first unseen data; only four paragraphs',
        model_path=str(modelpath),model_files=manifest['model_files'],
        no_new_model_ppl=True,no_proof_measurements=True,no_overview_changes=True,script_sha256=sha(__file__))
    save(out/'plan.json',plan);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    shutil.copy2(__file__,out/'source'/Path(__file__).name)
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    model = GPT2LMHeadModel.from_pretrained(modelpath,local_files_only=True,attn_implementation='eager').eval()
    model.requires_grad_(False)
    weight_arrays = [block.mlp.c_proj.weight.detach().numpy().copy() for block in model.transformer.h]
    assert all(w.shape == (3072,768) and w.dtype == np.float32 for w in weight_arrays)
    norms = dict(sumabs=np.stack([np.sum(abs(w.astype(np.float64)),axis=1) for w in weight_arrays]),
                 maxabs=np.stack([np.max(abs(w.astype(np.float64)),axis=1) for w in weight_arrays]),
                 sumsq=np.stack([np.sum(w.astype(np.float64)**2,axis=1) for w in weight_arrays]))
    np.savez_compressed(out/'weight_norms.npz',**norms)
    save(out/'weight_manifest.json',dict(axis='GPT2 Conv1D weight[input_channel,output_channel], conceptual B[j,i]=weight[i,j]',
        shapes=[list(w.shape) for w in weight_arrays],dtype='float32',
        tensor_sha256=[hashlib.sha256(w.tobytes(order='C')).hexdigest() for w in weight_arrays],
        norm_formula={k:v for k,v in [('sumabs','sum_j abs(Bji)'),('maxabs','max_j abs(Bji)'),('sumsq','sum_j Bji^2')]},
        norms_sha256=sha(out/'weight_norms.npz'),public_fixed_weights=True,extra_weight_quantization=False))
    x = train['quantized']/S;truth = x*ndtr(x)
    sw = norms['sumabs'][train['layer'],train['channel']]
    starts = dict(W10=make_starts(x,sw,np.random.default_rng(SEED)),
                  U10=make_starts(x,np.ones_like(x),np.random.default_rng(SEED)))
    save(out/'initial_nodes.json',{k:[v.tolist() for v in a] for k,a in starts.items()})
    (out/'initial_nodes.sha256').write_text(sha(out/'initial_nodes.json')+'\n')
    winners = {}
    for name,weight in [('W10',sw),('U10',np.ones_like(x))]:
        winners[name], _ = search(out,name,starts[name],x,truth,weight)
    tables = dict(H05=(np.arange(-4*S,2*S+1,S//2,dtype=np.int64),baseline['coefficients']))
    for name,w in winners.items():tables[name]=(np.array(w['nodes_q'],dtype=np.int64),w['coefficients'])
    rows0,_ = hermite_high(tables['H05'][0]);assert rows0 == baseline['coefficients']
    frozen = {}
    for name,(nq,co) in tables.items():
        data,effective = encode(nq,co,0 if name=='H05' else 1)
        (out/'tables'/f'{name}.bin').write_bytes(data)
        dn,dc = decode(data);assert np.array_equal(dn,nq) and dc == co
        save(out/'tables'/f'{name}.json',dict(id=name,nodes_q=nq.tolist(),nodes=(nq/S).tolist(),coefficients=co,
            cells=len(co),allocated_bytes=400,effective_bytes=effective,padding_bytes=400-effective,
            coefficient_bytes=len(co)*32,internal_node_bytes=0 if name=='H05' else (len(co)-1)*4,
            source_run=None if name=='H05' else winners[name]['id']))
        frozen[name] = dict(table_sha256=sha(out/'tables'/f'{name}.bin'),metadata_sha256=sha(out/'tables'/f'{name}.json'))
    freeze = dict(created_at=stamp(),tables=frozen,selected_candidate='W10',unweighted_control='U10',
        plan_sha256=sha(out/'plan.json'),initial_nodes_sha256=sha(out/'initial_nodes.json'),
        raw_search_hashes={p.name:sha(p) for p in (out/'search_raw').glob('*.json')},
        no_validation_forward_or_metrics_before_this_file=True,selection_scores={n:w['exact_integer_output_score'] for n,w in winners.items()})
    save(out/'candidate_freeze.json',freeze);(out/'candidate_freeze.sha256').write_text(sha(out/'candidate_freeze.json')+'\n')
    print('CANDIDATES FROZEN; evaluating training and heldout',flush=True)
    results = [evaluate_dataset(out,'train',train,tables,norms)]
    # Historical H05 outputs must remain bit-identical.
    train_saved = np.load(out/'datasets/train.npz')
    assert train_saved['H05_outputs'].tolist() == baseline['expected_outputs']
    held_ids = json.loads(HELDOUT.read_text())
    selected_paragraphs = [i for i,ids in enumerate(held_ids) if len(ids)==64][:4]
    training_ids = json.loads((ref/'token_ids.json').read_text())
    train_set = {tuple(v) for v in training_ids}
    assert all(tuple(held_ids[i]) not in train_set for i in selected_paragraphs)
    save(out/'heldout_manifest.json',dict(created_after_freeze=stamp(),freeze_sha256=sha(out/'candidate_freeze.json'),
        paragraph_indices=selected_paragraphs,token_ids=[held_ids[i] for i in selected_paragraphs],
        source_sha256=sha(HELDOUT),no_identical_sequence_in_archived_search_corpus=True))
    for paragraph in selected_paragraphs:
        captured = {};handles=[]
        for layer,block in enumerate(model.transformer.h):
            block.mlp.act = torch.nn.GELU(approximate='none')
            def capture_fn(module,inp,output,layer=layer):captured[layer]=inp[0].detach().contiguous().numpy().copy()
            handles.append(block.mlp.act.register_forward_hook(capture_fn))
        ids = torch.tensor([held_ids[paragraph]])
        with torch.inference_mode():
            model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
        for handle in handles:handle.remove()
        name=f'validation_{paragraph:04}'
        np.savez_compressed(out/'datasets'/f'{name}_all_layers.npz',**{f'layer_{i}':v for i,v in captured.items()})
        dataset=sample_arrays(captured)
        results.append(evaluate_dataset(out,name,dataset,tables,norms))
        print('EVALUATED',name,flush=True)
    held_results = results[1:]
    aggregate = {name:{metric: (max(r['metrics'][name][metric] for r in held_results) if metric.endswith('max_abs')
                  else float(np.mean([r['metrics'][name][metric] for r in held_results])))
                   for metric in held_results[0]['metrics'][name]} for name in tables}
    # weighted_activation MAE requires the sum of actual weights, not a mean of ratios.
    for name in tables:
        numerator=denominator=0.
        for r in held_results:
            ds=np.load(out/'datasets'/f"{r['name']}.npz")
            numerator+=float(np.sum(ds['sumabs']*abs(ds[name+'_outputs']/C-ds['exact_gelu_at_quantized_input'])))
            denominator+=float(np.sum(ds['sumabs']))
        aggregate[name]['weighted_activation_mean_abs']=numerator/denominator
    summary=dict(created_at=stamp(),candidate_freeze_sha256=sha(out/'candidate_freeze.json'),datasets=results,
        heldout_aggregate=dict(count=65536,pair_count=65536*768,metrics=aggregate),
        comparisons={},scope='sampled local activation/product errors, not full summed-layer output or model PPL',
        table_budget='400-byte standalone serialized tables including endpoints, format and all lookup metadata; not Halo2 expanded columns or proving process RSS',
        proof_time_measured=False,proof_memory_measured=False,
        reference='exact erf GELU at same quantized x, multiplied in real arithmetic by original public float32 B values')
    for name in ['W10','U10']:
        summary['comparisons'][name]={}
        for split,met in [('train',results[0]['metrics']),('heldout',aggregate)]:
            summary['comparisons'][name][split]={m:dict(ratio=met[name][m]/met['H05'][m],
                reduction_percent=100*(1-met[name][m]/met['H05'][m])) for m in ['product_mean_abs','product_max_abs','product_mean_square']}
    save(out/'results.json',summary)
    lines=['# 共享加權非均勻 Hermite：同400 bytes比較','',
        '所有表均為400 bytes的獨立可解碼容器。H05為12格；W10/U10為10格，含內部節點。',
        'W10以公開B加權，U10為相同容量的未加權非均勻對照。候選先凍結，之後才計算4段validation。',
        'B使用原模型float32權重的精確實數值，未另外量化B或乘積輸出；輸入2^24、係數/輸出2^40，Hermite最後floor一次。','',
        '|資料|方法|乘B後平均絕對誤差|乘B後最大絕對誤差|','|---|---|---:|---:|']
    for split,met in [('搜尋',results[0]['metrics']),('獨立4段',aggregate)]:
        for name in tables:lines.append(f"|{split}|{name}|{met[name]['product_mean_abs']:.12e}|{met[name]['product_max_abs']:.12e}|")
    lines += ['', '## 實際表格', '|方法|格數|係數bytes|節點bytes|header bytes|padding bytes|總bytes|',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name,(nq,co) in tables.items():
        m=json.loads((out/'tables'/f'{name}.json').read_text())
        lines.append(f"|{name}|{len(co)}|{m['coefficient_bytes']}|{m['internal_node_bytes']}|16|{m['padding_bytes']}|400|")
    lines += ['', '## 限制',
        '- 這是實際量化Hermite輸出、再乘原始B的數值比較；沒有建立新ZKP電路，不能聲稱proving time或memory相同。',
        '- 全層加總的誤差可能抵消或累積；此處是所有單項Bji*GELU(xi)的誤差，不是完整Y向量誤差。',
        '- 搜尋只有一段中的16384個輸入；validation為另外四段65536個輸入。validation曾用於其他研究，不稱首次未知資料。',
        '- 範圍只比較[-4,2]；沒有變更模型、正式雙圖或PPL。未搜尋全域最佳。',
        '- 未加權非均勻對照用於分辨改善來自節點重排或B加權；不能把兩者混為一談。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    save(out/'completion.json',dict(completed_at=stamp(),numerical_study_complete=True,independent_audit_pending=True,
        fingerprints={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}))
    print(json.dumps(summary['comparisons'],indent=2),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();main(a.output.resolve())
