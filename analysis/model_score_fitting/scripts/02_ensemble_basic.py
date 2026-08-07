import json, itertools, statistics as st
from collections import Counter
d=json.load(open('data.json'))
N=d['N']; human=d['human_tot']; hdim=d['human_dims']
MT=d['model_tot']; MD=d['model_dims']
ALL5=['GPT5.6sol','GPT5.4mini','sonnet-5 M','opus-5 H','ds-V4pro']
DISTINCT=['GPT5.6sol','sonnet-5 M','opus-5 H','ds-V4pro']   # GPT5.4mini == GPT5.6sol (identical dup)

def ev(pred, truth=human):
    n=len(truth)
    ex=sum(p==t for p,t in zip(pred,truth))
    P=[p>=4 for p in pred]; T=[t>=4 for t in truth]
    tp=sum(a and b for a,b in zip(P,T)); tn=sum(not a and not b for a,b in zip(P,T))
    fp=sum(a and not b for a,b in zip(P,T)); fn=sum(not a and b for a,b in zip(P,T))
    acc=(tp+tn)/n
    prec=tp/(tp+fp) if tp+fp else float('nan'); rec=tp/(tp+fn) if tp+fn else float('nan')
    f1=2*prec*rec/(prec+rec) if prec==prec and rec==rec and prec+rec>0 else float('nan')
    mae=sum(abs(p-t) for p,t in zip(pred,truth))/n
    return dict(exact=ex, exact_rate=ex/n, acc4=acc, n4=tp+tn, mae=mae,
                bias=sum(p-t for p,t in zip(pred,truth))/n, prec=prec, rec=rec, f1=f1,
                tp=tp,tn=tn,fp=fp,fn=fn)

def rnd(x): 
    import math
    return int(math.floor(x+0.5))

RULES={
 '最大值 max':        lambda v: max(v),
 '最小值 min':        lambda v: min(v),
 '均值四舍五入 mean':   lambda v: rnd(sum(v)/len(v)),
 '均值向下取整 floor':  lambda v: int(sum(v)/len(v)),
 '中位数 median':     lambda v: rnd(st.median(v)),
 '众数 mode(低)':     lambda v: sorted(Counter(v).items(), key=lambda kv:(-kv[1],kv[0]))[0][0],
 '众数 mode(高)':     lambda v: sorted(Counter(v).items(), key=lambda kv:(-kv[1],-kv[0]))[0][0],
 '次小值 2nd-min':    lambda v: sorted(v)[1] if len(v)>1 else v[0],
 '次大值 2nd-max':    lambda v: sorted(v)[-2] if len(v)>1 else v[0],
}

print('#'*100)
print('# 3A. 集成策略 — 5张表全用 (注意 GPT5.6sol 与 GPT5.4mini 完全重复，GPT观点被双计权)')
print(f"{'策略':<20}{'①完全拟合':>12}{'②≥4拟合':>12}{'MAE':>8}{'偏差':>8}{'F1(≥4)':>9}")
res5={}
for name,fn in RULES.items():
    pred=[fn([MT[s][i] for s in ALL5]) for i in range(N)]
    m=ev(pred); res5[name]=m
    print(f"{name:<20}{m['exact']:>4}/{N} {m['exact_rate']*100:>5.1f}%{m['n4']:>4}/{N} {m['acc4']*100:>5.1f}%{m['mae']:>8.2f}{m['bias']:>+8.2f}{m['f1']:>9.3f}")

print()
print('#'*100)
print('# 3B. 集成策略 — 4个去重模型 (GPT5.6sol / sonnet-5 M / opus-5 H / ds-V4pro)')
print(f"{'策略':<20}{'①完全拟合':>12}{'②≥4拟合':>12}{'MAE':>8}{'偏差':>8}{'F1(≥4)':>9}")
res4={}
for name,fn in RULES.items():
    pred=[fn([MT[s][i] for s in DISTINCT]) for i in range(N)]
    m=ev(pred); res4[name]=m
    print(f"{name:<20}{m['exact']:>4}/{N} {m['exact_rate']*100:>5.1f}%{m['n4']:>4}/{N} {m['acc4']*100:>5.1f}%{m['mae']:>8.2f}{m['bias']:>+8.2f}{m['f1']:>9.3f}")

json.dump({'res5':res5,'res4':res4}, open('ens_basic.json','w'), ensure_ascii=False)
