import openpyxl, json, os, re
from collections import Counter
P=os.environ.get('XLSX')
wb=openpyxl.load_workbook(P, read_only=True, data_only=True)
HUM=['是否信息前置','是否重点加粗','是否标题充分明确','是否合理分点','是否合理插入表格']
MDL=['核心信息前置-得分','重点加粗-得分','分点标题-得分','结构分点-得分','表格插入-得分']
RSN=['核心信息前置-理由','重点加粗-理由','分点标题-理由','结构分点-理由','表格插入-理由']
DIMS=['核心信息前置','重点加粗','分点标题','结构分点','表格插入']
MODELS=['GPT5.6sol','sonnet-5 M','opus-5 H','ds-V4pro']
def load(name,maxr=51):
    ws=wb[name];hdr=None;out=[]
    for i,row in enumerate(ws.iter_rows(min_row=1,max_row=maxr,values_only=True),start=1):
        if i==1: hdr=list(row);continue
        if all(v is None or str(v).strip()=='' for v in row): continue
        out.append(dict(zip(hdr,row)))
    return out
def num(v):
    try:return int(float(v))
    except:return None
raw={s:load(s) for s in MODELS}
N=len(raw['GPT5.6sol'])
queries=[str(r['query']) for r in raw['GPT5.6sol']]
answers=[str(r['answer']).replace('\\n','\n') for r in raw['sonnet-5 M']]
human=[[num(r[c]) for c in HUM] for r in raw['GPT5.6sol']]
md,rs={},{}
for s in MODELS:
    if s=='ds-V4pro':
        o=[json.loads(r['output_json']) for r in raw[s]]
        md[s]=[[num(x[c]) for c in MDL] for x in o]; rs[s]=[[str(x[c]) for c in RSN] for x in o]
    else:
        md[s]=[[num(r[c]) for c in MDL] for r in raw[s]]; rs[s]=[[str(r[c]) for c in RSN] for r in raw[s]]

print('='*100);print('H. 理由模板化程度: 去掉数字后, 重复出现的理由句式 TOP')
for s in ['GPT5.6sol','opus-5 H','sonnet-5 M','ds-V4pro']:
    print(f'\n--- {s} · 结构分点理由 ---')
    norm=[re.sub(r'\d+','N',rs[s][i][3]) for i in range(N)]
    for t,c in Counter(norm).most_common(4):
        if c>1: print(f'  x{c:>2}  {t[:95]}')
    uniq=len(set(norm)); print(f'  去数字后唯一理由数 {uniq}/{N}  =>  模板复用率 {(N-uniq)/N*100:.0f}%')

print('\n'+'='*100);print('I. 「N个同层要点」理由中的 N 是否与答案实际结构数一致 (GPT)')
mism=0;tot=0
for i in range(N):
    m=re.search(r'以(\d+)个同层要点', rs['GPT5.6sol'][i][3])
    if not m: continue
    tot+=1
    claim=int(m.group(1))
    a=answers[i]
    real=len(re.findall(r'^\s*(?:#{1,4}\s+|\d+[\.、]\s|[-*]\s)',a,re.M))
    if abs(claim-real)>1:
        mism+=1
        print(f'  [{i+1}] 声称{claim}个 / 实际约{real}个  Q:{queries[i][:40]}')
print(f'  => 使用该模板 {tot} 条, 其中数量与实际结构明显不符 {mism} 条 ({mism/max(tot,1)*100:.0f}%)')

print('\n'+'='*100);print('J. 重点加粗: 人工得分 vs 加粗数量/密度')
for i in range(N):
    pass
buckets={}
for i in range(N):
    nb=len(re.findall(r'\*\*[^*\n]+\*\*',answers[i]))
    k=('0个' if nb==0 else '1-2个' if nb<=2 else '3-6个' if nb<=6 else '7-12个' if nb<=12 else '13+个')
    buckets.setdefault(k,[]).append(human[i][1])
print(f"{'加粗数量':<10}{'样本':>6}{'人工判1率':>10}")
for k in ['0个','1-2个','3-6个','7-12个','13+个']:
    if k in buckets:
        v=buckets[k];print(f'{k:<10}{len(v):>6}{sum(v)/len(v)*100:>9.0f}%')

print('\n'+'='*100);print('K. 结构分点: 人工得分 vs 答案是否有真实结构 / 答案长度')
b2={}
for i in range(N):
    a=answers[i]
    nstruct=len(re.findall(r'^\s*(?:#{1,4}\s+|\d+[\.、]\s|[-*]\s)',a,re.M))
    k=('无结构' if nstruct==0 else '1-2处' if nstruct<=2 else '3-5处' if nstruct<=5 else '6+处')
    b2.setdefault(k,[]).append(human[i][3])
print(f"{'结构单元数':<10}{'样本':>6}{'人工判1率':>10}")
for k in ['无结构','1-2处','3-5处','6+处']:
    if k in b2:
        v=b2[k];print(f'{k:<10}{len(v):>6}{sum(v)/len(v)*100:>9.0f}%')

print('\n'+'='*100);print('L. 人工 结构分点=0 的全部 19 条: 结构形态')
for i in range(N):
    if human[i][3]==0:
        a=answers[i]
        heads=re.findall(r'^\s*(#{1,4}\s*.+|\d+[\.、]\s*\*{0,2}[^\n]{0,26})',a,re.M)
        agree=sum(md[s][i][3]==0 for s in MODELS)
        print(f'[{i+1:>2}] 模型判0数{agree}/4 | Q:{queries[i][:32]:<32} | 结构: {" / ".join(h.strip()[:22] for h in heads[:5]) or "(无标题分点)"}')
