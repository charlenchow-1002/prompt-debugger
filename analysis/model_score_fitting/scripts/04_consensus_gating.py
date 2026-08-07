import json, itertools, statistics as st, math
from collections import Counter
d=json.load(open('data.json'))
N=d['N']; human=d['human_tot']; hdim=d['human_dims']; DIMS=d['dims']
MT=d['model_tot']; MD=d['model_dims']; queries=d['queries']
DISTINCT=['GPT5.6sol','sonnet-5 M','opus-5 H','ds-V4pro']
def rnd(x): return int(math.floor(x+0.5))

print('#'*100); print('# 7. “相等值”共识门控 — 模型完全一致时是否更可信？')
res={}
for k,sub in [(4,DISTINCT),(3,['GPT5.6sol','opus-5 H','ds-V4pro']),(2,['GPT5.6sol','ds-V4pro'])]:
    idx_ag=[i for i in range(N) if len({MT[s][i] for s in sub})==1]
    idx_di=[i for i in range(N) if len({MT[s][i] for s in sub})>1]
    cov=len(idx_ag)/N
    acc_ex=sum(MT[sub[0]][i]==human[i] for i in idx_ag)/len(idx_ag) if idx_ag else 0
    acc_4 =sum((MT[sub[0]][i]>=4)==(human[i]>=4) for i in idx_ag)/len(idx_ag) if idx_ag else 0
    # on disagreement subset, best single model
    ex_di=sum(MT['GPT5.6sol'][i]==human[i] for i in idx_di)/len(idx_di) if idx_di else 0
    a4_di=sum((MT['GPT5.6sol'][i]>=4)==(human[i]>=4) for i in idx_di)/len(idx_di) if idx_di else 0
    res[f'{k}模型全等']=dict(cov=cov,n=len(idx_ag),acc_ex=acc_ex,acc_4=acc_4,ex_di=ex_di,a4_di=a4_di,n_di=len(idx_di))
    print(f'{k}模型总分全相等: 覆盖 {len(idx_ag)}/{N} ({cov*100:.0f}%) → ①完全拟合 {acc_ex*100:.1f}%  ②≥4拟合 {acc_4*100:.1f}%')
    print(f'   不一致的 {len(idx_di)} 条 (用GPT5.6sol): ①{ex_di*100:.1f}%  ②{a4_di*100:.1f}%')

print('\n# 7B. “≥4结论”层面的共识门控 (只要求≥4标签一致，不要求分数相同)')
res4={}
for k,sub in [(4,DISTINCT),(3,['GPT5.6sol','opus-5 H','ds-V4pro'])]:
    idx_ag=[i for i in range(N) if len({MT[s][i]>=4 for s in sub})==1]
    idx_di=[i for i in range(N) if len({MT[s][i]>=4 for s in sub})>1]
    acc=sum((MT[sub[0]][i]>=4)==(human[i]>=4) for i in idx_ag)/len(idx_ag) if idx_ag else 0
    a4_di=sum((MT['GPT5.6sol'][i]>=4)==(human[i]>=4) for i in idx_di)/len(idx_di) if idx_di else 0
    res4[f'{k}模型≥4标签一致']=dict(cov=len(idx_ag)/N,n=len(idx_ag),acc=acc,n_di=len(idx_di),a4_di=a4_di)
    print(f'{k}模型≥4标签一致: 覆盖 {len(idx_ag)}/{N} ({len(idx_ag)/N*100:.0f}%) → ②≥4拟合 {acc*100:.1f}%')
    print(f'   标签冲突的 {len(idx_di)} 条 (用GPT5.6sol): ②{a4_di*100:.1f}%')

print('\n'+'#'*100); print('# 8. 维度级多数投票后再求和')
dimvote={}
for nm,sub in [('4去重模型',DISTINCT),('3模型GPT+OPU+DSV',['GPT5.6sol','opus-5 H','ds-V4pro'])]:
    pred=[]
    for i in range(N):
        s_=0
        for j in range(5):
            v=[MD[m][i][j] for m in sub]
            s_+= 1 if sum(v)*2>len(v) else (1 if sum(v)*2==len(v) else 0)  # tie->1
        pred.append(s_)
    ex=sum(p==t for p,t in zip(pred,human))/N; a4=sum((p>=4)==(t>=4) for p,t in zip(pred,human))/N
    dimvote[nm+' (平票取1)']=dict(ex=ex,a4=a4)
    print(f'{nm} 维度多数投票(平票→1): ①{ex*100:.1f}%  ②{a4*100:.1f}%')
    pred=[]
    for i in range(N):
        s_=0
        for j in range(5):
            v=[MD[m][i][j] for m in sub]
            s_+= 1 if sum(v)*2>len(v) else 0   # tie->0
        pred.append(s_)
    ex=sum(p==t for p,t in zip(pred,human))/N; a4=sum((p>=4)==(t>=4) for p,t in zip(pred,human))/N
    dimvote[nm+' (平票取0)']=dict(ex=ex,a4=a4)
    print(f'{nm} 维度多数投票(平票→0): ①{ex*100:.1f}%  ②{a4*100:.1f}%')

print('\n'+'#'*100); print('# 9. 误差按人工分档分布 (GPT5.6sol / median4)')
med=[rnd(st.median([MT[s][i] for s in DISTINCT])) for i in range(N)]
band={}
for lo in range(1,6):
    idx=[i for i in range(N) if human[i]==lo]
    if not idx: continue
    g=sum(MT['GPT5.6sol'][i]==human[i] for i in idx)/len(idx)
    m=sum(med[i]==human[i] for i in idx)/len(idx)
    gb=sum(MT['GPT5.6sol'][i]-human[i] for i in idx)/len(idx)
    band[lo]=dict(n=len(idx),gpt=g,med=m,gpt_bias=gb)
    print(f'人工={lo}分 (n={len(idx):>2}): GPT完全拟合 {g*100:>5.1f}%  median4 {m*100:>5.1f}%  GPT平均偏差 {gb:+.2f}')

print('\n'+'#'*100); print('# 10. 各维度对总分误差的贡献 (模型-人工 不一致次数)')
contrib={}
for s in DISTINCT:
    c=[sum(MD[s][i][j]!=hdim[i][j] for i in range(N)) for j in range(5)]
    contrib[s]=c
tot=[sum(contrib[s][j] for s in DISTINCT) for j in range(5)]
print(f"{'维度':<14}"+''.join(f'{s[:9]:>11}' for s in DISTINCT)+f"{'合计':>9}{'占比':>9}")
for j,dn in enumerate(DIMS):
    print(f'{dn:<14}'+''.join(f'{contrib[s][j]:>11}' for s in DISTINCT)+f'{tot[j]:>9}{tot[j]/sum(tot)*100:>8.1f}%')

json.dump({'consensus':res,'consensus4':res4,'dimvote':dimvote,'band':band,
           'contrib':contrib,'contrib_tot':tot,'median4':med}, open('ens3.json','w'), ensure_ascii=False)
