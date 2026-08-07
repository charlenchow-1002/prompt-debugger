import openpyxl, json, itertools, statistics as st
import os
from collections import Counter
P=os.environ.get('XLSX', '__1_v4___merge.xlsx')
wb = openpyxl.load_workbook(P, read_only=True, data_only=True)

HUM = ['是否信息前置','是否重点加粗','是否标题充分明确','是否合理分点','是否合理插入表格']
MDL = ['核心信息前置-得分','重点加粗-得分','分点标题-得分','结构分点-得分','表格插入-得分']
DIMS= ['核心信息前置','重点加粗','分点标题','结构分点','表格插入']
MODELS = ['GPT5.6sol','GPT5.4mini','sonnet-5 M','opus-5 H','ds-V4pro']

def load(name, maxr=51):
    ws = wb[name]; hdr=None; out=[]
    for i,row in enumerate(ws.iter_rows(min_row=1, max_row=maxr, values_only=True), start=1):
        if i==1: hdr=list(row); continue
        if all(v is None or str(v).strip()=='' for v in row): continue
        out.append(dict(zip(hdr,row)))
    return out
def num(v):
    try: return int(float(v))
    except: return None

raw={s:load(s) for s in MODELS}
N=len(raw['GPT5.6sol'])
queries=[r['query'] for r in raw['GPT5.6sol']]
human_dims=[[num(r[c]) for c in HUM] for r in raw['GPT5.6sol']]
human_tot =[num(r['加总']) for r in raw['GPT5.6sol']]

model_tot={}; model_dims={}
for s in MODELS:
    if s=='ds-V4pro':
        ojs=[json.loads(r['output_json']) for r in raw[s]]
        model_tot[s]=[num(o['总分']) for o in ojs]
        model_dims[s]=[[num(o[c]) for c in MDL] for o in ojs]
    else:
        model_tot[s]=[num(r['总分']) for r in raw[s]]
        model_dims[s]=[[num(r[c]) for c in MDL] for r in raw[s]]

out={'N':N,'queries':queries,'human_tot':human_tot,'human_dims':human_dims,
     'model_tot':model_tot,'model_dims':model_dims,'models':MODELS,'dims':DIMS}

# ---------- metrics helpers ----------
def metrics(pred, truth=human_tot):
    n=len(truth)
    exact=sum(p==t for p,t in zip(pred,truth))
    within1=sum(abs(p-t)<=1 for p,t in zip(pred,truth))
    mae=sum(abs(p-t) for p,t in zip(pred,truth))/n
    bias=sum(p-t for p,t in zip(pred,truth))/n
    # >=4 conclusion
    P=[p>=4 for p in pred]; T=[t>=4 for t in truth]
    tp=sum(a and b for a,b in zip(P,T)); tn=sum((not a) and (not b) for a,b in zip(P,T))
    fp=sum(a and (not b) for a,b in zip(P,T)); fn=sum((not a) and b for a,b in zip(P,T))
    acc=(tp+tn)/n
    prec=tp/(tp+fp) if tp+fp else float('nan')
    rec=tp/(tp+fn) if tp+fn else float('nan')
    f1=2*prec*rec/(prec+rec) if (prec==prec and rec==rec and prec+rec>0) else float('nan')
    # Cohen's kappa on binary >=4
    po=acc
    pe=((tp+fp)*(tp+fn)+(fn+tn)*(fp+tn))/(n*n)
    kappa=(po-pe)/(1-pe) if pe!=1 else float('nan')
    return dict(exact=exact, exact_rate=exact/n, within1=within1, within1_rate=within1/n,
                mae=mae, bias=bias, acc4=acc, tp=tp, tn=tn, fp=fp, fn=fn,
                prec=prec, rec=rec, f1=f1, kappa=kappa, mean=sum(pred)/n)

# ---------- 1. per-model ----------
print('#'*90); print('# 1. 单模型 vs 人工')
print(f"{'model':<12}{'①完全拟合':>10}{'率':>8}{'②≥4拟合':>10}{'率':>8}{'MAE':>7}{'偏差':>7}{'±1内':>7}{'均分':>7}{'kappa':>7}")
per_model={}
for s in MODELS:
    m=metrics(model_tot[s]); per_model[s]=m
    print(f"{s:<12}{m['exact']:>10}{m['exact_rate']*100:>7.1f}%{int(m['acc4']*N):>10}{m['acc4']*100:>7.1f}%{m['mae']:>7.2f}{m['bias']:>+7.2f}{m['within1_rate']*100:>6.0f}%{m['mean']:>7.2f}{m['kappa']:>7.3f}")
print(f"{'人工(基准)':<12}{'-':>10}{'-':>8}{'-':>10}{'-':>8}{'-':>7}{'-':>7}{'-':>7}{sum(human_tot)/N:>7.2f}")
out['per_model']=per_model
out['human_mean']=sum(human_tot)/N
print('\n人工分布:', dict(sorted(Counter(human_tot).items())))
for s in MODELS: print(f'{s:<12}分布:', dict(sorted(Counter(model_tot[s]).items())))
out['dist_human']=dict(sorted(Counter(human_tot).items()))
out['dist_model']={s:dict(sorted(Counter(model_tot[s]).items())) for s in MODELS}
print('\n人工 ≥4 占比: %d/%d = %.1f%%'%(sum(t>=4 for t in human_tot),N,sum(t>=4 for t in human_tot)/N*100))
out['human_ge4']=sum(t>=4 for t in human_tot)
for s in MODELS:
    out.setdefault('model_ge4',{})[s]=sum(t>=4 for t in model_tot[s])

# ---------- 2. per-dimension ----------
print('\n'+'#'*90); print('# 2. 分维度一致率 (逐模型 x 5维度)')
dim_agree={}
print(f"{'model':<12}"+''.join(f'{d:>12}' for d in DIMS))
for s in MODELS:
    row=[]
    for j in range(5):
        a=sum(model_dims[s][i][j]==human_dims[i][j] for i in range(N))/N
        row.append(a)
    dim_agree[s]=row
    print(f"{s:<12}"+''.join(f'{v*100:>11.1f}%' for v in row))
avg=[sum(dim_agree[s][j] for s in MODELS)/len(MODELS) for j in range(5)]
print(f"{'平均':<12}"+''.join(f'{v*100:>11.1f}%' for v in avg))
out['dim_agree']=dim_agree; out['dim_agree_avg']=avg
# per-dim bias
dim_bias={s:[sum(model_dims[s][i][j]-human_dims[i][j] for i in range(N))/N for j in range(5)] for s in MODELS}
print('\n分维度偏差 (模型-人工, 正=模型更松):')
print(f"{'model':<12}"+''.join(f'{d:>12}' for d in DIMS))
for s in MODELS:
    print(f"{s:<12}"+''.join(f'{v:>+12.2f}' for v in dim_bias[s]))
out['dim_bias']=dim_bias
out['human_dim_mean']=[sum(human_dims[i][j] for i in range(N))/N for j in range(5)]
out['model_dim_mean']={s:[sum(model_dims[s][i][j] for i in range(N))/N for j in range(5)] for s in MODELS}

json.dump(out, open('data.json','w'), ensure_ascii=False)
print('\nsaved data.json')
