import json, itertools, statistics as st, math
from collections import Counter
d=json.load(open('data.json'))
N=d['N']; human=d['human_tot']; hdim=d['human_dims']
MT=d['model_tot']; MD=d['model_dims']
DISTINCT=['GPT5.6sol','sonnet-5 M','opus-5 H','ds-V4pro']
SHORT={'GPT5.6sol':'GPT','sonnet-5 M':'SON','opus-5 H':'OPU','ds-V4pro':'DSV','GPT5.4mini':'GPTm'}

def rnd(x): return int(math.floor(x+0.5))
def exact_rate(pred): return sum(p==t for p,t in zip(pred,human))/N
def acc4(pred, thr=4): return sum((p>=thr)==(t>=4) for p,t in zip(pred,human))/N

RULES={'max':max,'min':min,'mean':lambda v:rnd(sum(v)/len(v)),'floor':lambda v:int(sum(v)/len(v)),
       'median':lambda v:rnd(st.median(v)),
       'mode_lo':lambda v:sorted(Counter(v).items(),key=lambda kv:(-kv[1],kv[0]))[0][0],
       'mode_hi':lambda v:sorted(Counter(v).items(),key=lambda kv:(-kv[1],-kv[0]))[0][0],
       '2nd_min':lambda v:sorted(v)[1] if len(v)>1 else v[0],
       '2nd_max':lambda v:sorted(v)[-2] if len(v)>1 else v[0]}

print('#'*100); print('# 4. 穷举所有子集 x 所有聚合规则 (4个去重模型) — 目标①完全拟合')
rows=[]
for k in range(1,5):
    for sub in itertools.combinations(DISTINCT,k):
        for rn,fn in RULES.items():
            if k==1 and rn!='max': continue
            pred=[fn([MT[s][i] for s in sub]) for i in range(N)]
            rows.append(('+'.join(SHORT[s] for s in sub), rn if k>1 else 'single', exact_rate(pred), acc4(pred), pred))
rows.sort(key=lambda r:(-r[2],-r[3]))
print(f"{'组合':<22}{'规则':<10}{'①完全拟合':>12}{'②≥4拟合':>12}")
for r in rows[:15]: print(f"{r[0]:<22}{r[1]:<10}{r[2]*100:>11.1f}%{r[3]*100:>11.1f}%")

print('\n# 目标②≥4结论拟合 排序')
rows2=sorted(rows,key=lambda r:(-r[3],-r[2]))
print(f"{'组合':<22}{'规则':<10}{'②≥4拟合':>12}{'①完全拟合':>12}")
for r in rows2[:15]: print(f"{r[0]:<22}{r[1]:<10}{r[3]*100:>11.1f}%{r[2]*100:>11.1f}%")

print('\n'+'#'*100); print('# 5. 阈值调优：模型分≥T 预测 人工≥4 (模型普遍偏松，试T=4/5)')
print(f"{'方案':<26}{'T=4':>10}{'T=5':>10}")
cands={s:MT[s] for s in DISTINCT}
cands['median(4模型)']=[rnd(st.median([MT[s][i] for s in DISTINCT])) for i in range(N)]
cands['mean(4模型)']=[rnd(sum(MT[s][i] for s in DISTINCT)/4) for i in range(N)]
cands['min(4模型)']=[min(MT[s][i] for s in DISTINCT) for i in range(N)]
cands['max(4模型)']=[max(MT[s][i] for s in DISTINCT) for i in range(N)]
thr_res={}
for nm,pred in cands.items():
    a4=acc4(pred,4); a5=acc4(pred,5); thr_res[nm]=(a4,a5)
    print(f"{nm:<26}{a4*100:>9.1f}%{a5*100:>9.1f}%")

print('\n'+'#'*100); print('# 6. 二值投票：先各模型判 ≥4，再投票')
T=[t>=4 for t in human]
vote_res={}
for nm,sub in [('4个去重模型',DISTINCT)]:
    B={s:[MT[s][i]>=4 for i in range(N)] for s in sub}
    for vname,vfn in [('任一≥4 (any/OR)',lambda c,k:c>=1),('过半≥4 (majority)',lambda c,k:c>k/2),
                      ('≥3票',lambda c,k:c>=3),('全部≥4 (all/AND)',lambda c,k:c==k)]:
        pred=[vfn(sum(B[s][i] for s in sub),len(sub)) for i in range(N)]
        acc=sum(p==t for p,t in zip(pred,T))/N
        tp=sum(p and t for p,t in zip(pred,T)); fp=sum(p and not t for p,t in zip(pred,T))
        fn_=sum((not p) and t for p,t in zip(pred,T)); tn=sum((not p) and (not t) for p,t in zip(pred,T))
        prec=tp/(tp+fp) if tp+fp else 0; rec=tp/(tp+fn_) if tp+fn_ else 0
        f1=2*prec*rec/(prec+rec) if prec+rec else 0
        vote_res[vname]=dict(acc=acc,prec=prec,rec=rec,f1=f1,tp=tp,fp=fp,fn=fn_,tn=tn)
        print(f"{vname:<22}准确率={acc*100:>5.1f}%  P={prec:.3f} R={rec:.3f} F1={f1:.3f}  (TP{tp} FP{fp} FN{fn_} TN{tn})")

json.dump({'subset_scan':[(r[0],r[1],r[2],r[3]) for r in rows],
           'thr_res':thr_res,'vote_res':vote_res}, open('ens2.json','w'), ensure_ascii=False)
