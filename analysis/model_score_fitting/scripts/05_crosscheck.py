import json, math, statistics as st, itertools
import os
from collections import Counter
import openpyxl
d=json.load(open('data.json'))
N=d['N']; human=d['human_tot']; hdim=d['human_dims']; queries=d['queries']
MT=d['model_tot']; MD=d['model_dims']
DISTINCT=['GPT5.6sol','sonnet-5 M','opus-5 H','ds-V4pro']
def rnd(x): return int(math.floor(x+0.5))

# --- cross-check 人工打分 sheet vs merged human columns ---
P=os.environ.get('XLSX', '__1_v4___merge.xlsx')
wb=openpyxl.load_workbook(P, read_only=True, data_only=True)
ws=wb['人工打分']; hdr=None; hs=[]
for i,row in enumerate(ws.iter_rows(min_row=1,max_row=36,values_only=True),start=1):
    if i==1: hdr=list(row); continue
    if row[0] is None: continue
    hs.append(dict(zip(hdr,row)))
qmap={q:i for i,q in enumerate(queries)}
match=miss=mismatch=0
for r in hs:
    q=r['query']
    if q not in qmap: miss+=1; continue
    if int(r['加总'])==human[qmap[q]]: match+=1
    else: mismatch+=1
print(f'人工打分表 {len(hs)} 行: 与合并列一致 {match}, 不一致 {mismatch}, 未找到 {miss}')
print(f'合并列覆盖全部 {N} 条; 人工打分表仅含其中 {len(hs)} 条 (子集)')

# --- correlation ---
def pearson(a,b):
    ma,mb=sum(a)/len(a),sum(b)/len(b)
    num=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den=math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
    return num/den if den else float('nan')
def rank(v):
    s=sorted(range(len(v)),key=lambda i:v[i]); r=[0]*len(v)
    i=0
    while i<len(v):
        j=i
        while j+1<len(v) and v[s[j+1]]==v[s[i]]: j+=1
        avg=(i+j)/2+1
        for k in range(i,j+1): r[s[k]]=avg
        i=j+1
    return r
med4=[rnd(st.median([MT[s][i] for s in DISTINCT])) for i in range(N)]
corr={}
print('\n相关系数 (与人工总分):')
for nm,v in list({s:MT[s] for s in DISTINCT}.items())+[('median(4模型)',med4)]:
    p=pearson(v,human); sp=pearson(rank(v),rank(human)); corr[nm]=(p,sp)
    print(f'  {nm:<16} Pearson={p:.3f}  Spearman={sp:.3f}')

# --- Wilson CI ---
def wilson(k,n,z=1.96):
    if n==0: return (0,0)
    p=k/n; den=1+z*z/n
    c=(p+z*z/(2*n))/den; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return (max(0,c-h),min(1,c+h))
print('\n关键指标 95% Wilson 置信区间 (N=50):')
ci={}
for nm,k in [('GPT5.6sol ①',34),('GPT5.6sol ②',37),('median4 ②',38),('opus-5 H ②',35),('sonnet-5 M ①',22)]:
    lo,hi=wilson(k,50); ci[nm]=(k/50,lo,hi)
    print(f'  {nm:<16} {k}/50 = {k/2:.0f}%  CI=[{lo*100:.1f}%, {hi*100:.1f}%]')
print('  → 50条样本下，±1条差异≈2个百分点，34/50 与 38/50 的差异不显著')

# --- worst cases ---
print('\n严重分歧案例 (|median4 - 人工| >= 2):')
bad=[]
for i in range(N):
    if abs(med4[i]-human[i])>=2:
        bad.append(dict(q=queries[i], human=human[i], med=med4[i],
                        scores={s:MT[s][i] for s in DISTINCT}))
for b in sorted(bad,key=lambda x:-abs(x['med']-x['human'])):
    print(f"  {b['q'][:26]:<28} 人工={b['human']} 集成={b['med']} 各模型={list(b['scores'].values())}")

# --- rows where ALL models over-score (systematic leniency) ---
allover=[i for i in range(N) if all(MT[s][i]>human[i] for s in DISTINCT)]
allunder=[i for i in range(N) if all(MT[s][i]<human[i] for s in DISTINCT)]
print(f'\n全部4模型高于人工: {len(allover)} 条 ({len(allover)/N*100:.0f}%)')
print(f'全部4模型低于人工: {len(allunder)} 条 ({len(allunder)/N*100:.0f}%)')

json.dump({'corr':corr,'ci':ci,'bad':bad,'med4':med4,
           'allover':len(allover),'allunder':len(allunder),
           'human_sheet_rows':len(hs),'human_sheet_match':match},
          open('final.json','w'), ensure_ascii=False)
