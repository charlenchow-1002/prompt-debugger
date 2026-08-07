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
answers=[str(r['answer']) for r in raw['sonnet-5 M']]  # markdown preserved sheet
human=[[num(r[c]) for c in HUM] for r in raw['GPT5.6sol']]
md,rs={},{}
for s in MODELS:
    if s=='ds-V4pro':
        o=[json.loads(r['output_json']) for r in raw[s]]
        md[s]=[[num(x[c]) for c in MDL] for x in o]; rs[s]=[[str(x[c]) for c in RSN] for x in o]
    else:
        md[s]=[[num(r[c]) for c in MDL] for r in raw[s]]; rs[s]=[[str(r[c]) for c in RSN] for r in raw[s]]

print('='*100);print('C. 基准率: 人工判1的比例 vs 各模型判1的比例')
print(f"{'维度':<10}{'人工':>8}"+''.join(f"{m:>13}" for m in MODELS))
for d in range(5):
    h=sum(human[i][d] for i in range(N))/N
    line=f"{DIMS[d]:<10}{h*100:>7.0f}%"
    for s in MODELS:
        line+=f"{sum(md[s][i][d] for i in range(N))/N*100:>12.0f}%"
    print(line)

print('\n'+'='*100);print('D. 结构分点: 四模型全判1 而人工判0 的样本 (系统性偏松, 最高优先级)')
d=3
cases=[i for i in range(N) if human[i][d]==0 and all(md[s][i][d]==1 for s in MODELS)]
print(f'共 {len(cases)} 条 / 人工判0共 {sum(1 for i in range(N) if human[i][d]==0)} 条\n')
for i in cases:
    print(f'[{i+1}] Q: {queries[i][:60]}')
    a=answers[i].replace('\\n','\n')
    heads=re.findall(r'^\s*(#{1,4}\s*.+|\d+[\.、]\s*\*?\*?[^\n]{0,30}|[-*]\s+\*\*[^\n]{0,30})',a,re.M)
    print(f'    结构: {" | ".join(h.strip()[:26] for h in heads[:9])}')
    print(f'    GPT理由: {rs["GPT5.6sol"][i][d][:150]}')
    print()

print('='*100);print('E. 分点标题: 四模型全判1 而人工判0')
d=2
cases=[i for i in range(N) if human[i][d]==0 and all(md[s][i][d]==1 for s in MODELS)]
print(f'共 {len(cases)} 条 / 人工判0共 {sum(1 for i in range(N) if human[i][d]==0)} 条')
for i in cases:
    print(f'[{i+1}] Q: {queries[i][:55]} || GPT: {rs["GPT5.6sol"][i][d][:130]}')

print('\n'+'='*100);print('F. 重点加粗: 四模型全判1 而人工判0')
d=1
cases=[i for i in range(N) if human[i][d]==0 and all(md[s][i][d]==1 for s in MODELS)]
print(f'共 {len(cases)} 条 / 人工判0共 {sum(1 for i in range(N) if human[i][d]==0)} 条')
for i in cases:
    print(f'[{i+1}] Q: {queries[i][:55]} || GPT: {rs["GPT5.6sol"][i][d][:130]}')

print('\n'+'='*100);print('G. 核心信息前置: 双向错误 (松/严 各自案例)')
d=0
loose=[i for i in range(N) if human[i][d]==0 and sum(md[s][i][d] for s in MODELS)>=3]
strict=[i for i in range(N) if human[i][d]==1 and sum(md[s][i][d] for s in MODELS)<=1]
print(f'多数模型偏松 {len(loose)} 条:')
for i in loose: print(f'  [{i+1}] {queries[i][:45]} || {rs["GPT5.6sol"][i][d][:110]}')
print(f'多数模型偏严 {len(strict)} 条:')
for i in strict: print(f'  [{i+1}] {queries[i][:45]} || {rs["GPT5.6sol"][i][d][:110]}')
