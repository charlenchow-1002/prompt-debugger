import openpyxl, json, os
from collections import Counter, defaultdict
P=os.environ.get('XLSX')
wb=openpyxl.load_workbook(P, read_only=True, data_only=True)
HUM=['是否信息前置','是否重点加粗','是否标题充分明确','是否合理分点','是否合理插入表格']
MDL=['核心信息前置-得分','重点加粗-得分','分点标题-得分','结构分点-得分','表格插入-得分']
APP=['核心信息前置-适用','重点加粗-适用','分点标题-适用','结构分点-适用','表格插入-适用']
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
def boo(v):
    s=str(v).strip().lower()
    return True if s in('true','1','是','yes') else (False if s in('false','0','否','no') else None)
raw={s:load(s) for s in MODELS}
N=len(raw['GPT5.6sol'])
queries=[r['query'] for r in raw['GPT5.6sol']]
human=[[num(r[c]) for c in HUM] for r in raw['GPT5.6sol']]
md,ap,rs={},{},{}
for s in MODELS:
    if s=='ds-V4pro':
        o=[json.loads(r['output_json']) for r in raw[s]]
        md[s]=[[num(x[c]) for c in MDL] for x in o]
        ap[s]=[[boo(x[c]) for c in APP] for x in o]
        rs[s]=[[str(x[c]) for c in RSN] for x in o]
    else:
        md[s]=[[num(r[c]) for c in MDL] for r in raw[s]]
        ap[s]=[[boo(r[c]) for c in APP] for r in raw[s]]
        rs[s]=[[str(r[c]) for c in RSN] for r in raw[s]]

print('='*100);print('A. 分维度 一致 / 偏松(模型1人工0) / 偏严(模型0人工1)')
print(f"{'维度':<10}"+''.join(f"{m:>26}" for m in MODELS))
tot_loose=Counter();tot_strict=Counter()
for d in range(5):
    line=f"{DIMS[d]:<10}"
    for s in MODELS:
        agree=sum(md[s][i][d]==human[i][d] for i in range(N))
        loose=sum(md[s][i][d]==1 and human[i][d]==0 for i in range(N))
        strict=sum(md[s][i][d]==0 and human[i][d]==1 for i in range(N))
        tot_loose[DIMS[d]]+=loose; tot_strict[DIMS[d]]+=strict
        line+=f"{agree/N*100:>10.0f}% 松{loose:>3} 严{strict:>3}"
    print(line)
print('\n四模型合计: 偏松', dict(tot_loose), '\n            偏严', dict(tot_strict))
print('总偏松',sum(tot_loose.values()),'总偏严',sum(tot_strict.values()))

print('\n'+'='*100);print('B. 「适用=false」使用率 + 该情形下与人工的一致率  (不适用 => 自动得1)')
for d in range(5):
    print(f'\n--- {DIMS[d]} ---')
    for s in MODELS:
        naf=[i for i in range(N) if ap[s][i][d] is False]
        if not naf: print(f'  {s:<12} 判不适用 0 条'); continue
        wrong=[i for i in naf if human[i][d]==0]
        print(f'  {s:<12} 判不适用 {len(naf):>2} 条 ({len(naf)/N*100:>4.0f}%)  其中人工给0分 = {len(wrong):>2} 条  => 白送分 {len(wrong)/max(len(naf),1)*100:.0f}%')
print('\n全部维度合计「不适用」次数与其中人工判0的次数:')
for s in MODELS:
    naf=sum(1 for i in range(N) for d in range(5) if ap[s][i][d] is False)
    bad=sum(1 for i in range(N) for d in range(5) if ap[s][i][d] is False and human[i][d]==0)
    print(f'  {s:<12} 不适用 {naf:>3} 次, 其中人工判0 {bad:>3} 次 ({bad/max(naf,1)*100:.0f}%)')
