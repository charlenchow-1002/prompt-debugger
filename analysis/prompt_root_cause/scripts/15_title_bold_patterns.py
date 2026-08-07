import openpyxl, json, os, re
P=os.environ.get('XLSX')
wb=openpyxl.load_workbook(P, read_only=True, data_only=True)
HUM=['是否信息前置','是否重点加粗','是否标题充分明确','是否合理分点','是否合理插入表格']
MDL=['核心信息前置-得分','重点加粗-得分','分点标题-得分','结构分点-得分','表格插入-得分']
RSN=['核心信息前置-理由','重点加粗-理由','分点标题-理由','结构分点-理由','表格插入-理由']
MODELS=['GPT5.6sol','sonnet-5 M','opus-5 H','ds-V4pro']
def load(n,maxr=51):
    ws=wb[n];hdr=None;out=[]
    for i,row in enumerate(ws.iter_rows(min_row=1,max_row=maxr,values_only=True),start=1):
        if i==1: hdr=list(row);continue
        if all(v is None or str(v).strip()=='' for v in row): continue
        out.append(dict(zip(hdr,row)))
    return out
BOLD=r'\*\*[^*\n]+\*\*'
def num(v):
    try:return int(float(v))
    except:return None
raw={s:load(s) for s in MODELS}
N=50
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
NAMED=['赘婿','桂林北','推免','淋巴','亚隆','司帕沙星','传世','崔氏','国补','调血脂','深圳中考','香港',
       '五号特工组','失速','芦溪','世界杯','销售秘密','专科','寄语','温州','听雨卡','元素','僵尸校园','IPO','身冠','朋友圈','文案']
unnamed=[i for i in range(N) if not any(k in queries[i] for k in NAMED)]

for di,name in [(2,'分点标题'),(1,'重点加粗')]:
    print('='*100);print(f'O. 【{name}】未点名样本中 多数模型偏松(判1/人工0) 的案例')
    cs=[i for i in unnamed if human[i][di]==0 and sum(md[s][i][di] for s in MODELS)>=3]
    for i in cs:
        a=answers[i]
        bolds=re.findall(r'\*\*([^*\n]{1,26})\*\*',a)
        heads=re.findall(r'^\s*(?:#{1,4}\s*|\d+[\.、]\s*)\*{0,2}([^\n*]{1,24})',a,re.M)
        print(f'\n[{i+1}] Q: {queries[i][:46]}')
        print(f'     标题: {" / ".join(heads[:6]) or "(无)"}')
        nb=len(re.findall(BOLD,a))
        print('     加粗: '+(" / ".join(bolds[:8]) or "(无)")+'  共%d处'%nb)
        for s in ['GPT5.6sol','ds-V4pro']:
            print(f'     {s:<11}判{md[s][i][di]} · {rs[s][i][di][:110]}')

print('\n'+'='*100);print('P. 加粗「只加粗Query原词/对象名」的检出 — 人工0 且 加粗词与query高度重合')
for i in range(N):
    if human[i][1]==0:
        a=answers[i]; bolds=re.findall(r'\*\*([^*\n]{1,30})\*\*',a)
        if not bolds: continue
        q=queries[i]
        overlap=sum(1 for b in bolds if b.strip() in q or q.strip() in b)
        if overlap:
            mj=sum(md[s][i][1] for s in MODELS)
            print(f'  [{i+1:>2}] 模型判1数{mj}/4 Q:{q[:30]:<32} 与Query重合的加粗: {[b for b in bolds if b.strip() in q or q.strip() in b][:3]}')
