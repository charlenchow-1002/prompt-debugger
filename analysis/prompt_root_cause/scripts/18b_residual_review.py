import openpyxl, json, os
P=os.environ.get('XLSX')
wb=openpyxl.load_workbook(P, read_only=True, data_only=True)
HUM=['是否信息前置','是否重点加粗','是否标题充分明确','是否合理分点','是否合理插入表格']
MDL=['核心信息前置-得分','重点加粗-得分','分点标题-得分','结构分点-得分','表格插入-得分']
RSN=['核心信息前置-理由','重点加粗-理由','分点标题-理由','结构分点-理由','表格插入-理由']
DIMS=['核心信息前置','重点加粗','分点标题','结构分点','表格插入']
MODELS=['GPT5.6sol','sonnet-5 M','opus-5 H','ds-V4pro']
def load(n,maxr=51):
    ws=wb[n];hdr=None;out=[]
    for i,row in enumerate(ws.iter_rows(min_row=1,max_row=maxr,values_only=True),start=1):
        if i==1: hdr=list(row);continue
        if all(v is None or str(v).strip()=='' for v in row): continue
        out.append(dict(zip(hdr,row)))
    return out
def num(v):
    try:return int(float(v))
    except:return None
raw={s:load(s) for s in MODELS}
N=50
q=[str(r['query']) for r in raw['GPT5.6sol']]
ans=[str(r['answer']).replace('\\n','\n') for r in raw['sonnet-5 M']]
human=[[num(r[c]) for c in HUM] for r in raw['GPT5.6sol']]
md,rs={},{}
for s in MODELS:
    if s=='ds-V4pro':
        o=[json.loads(r['output_json']) for r in raw[s]]
        md[s]=[[num(x[c]) for c in MDL] for x in o]; rs[s]=[[str(x[c]) for c in RSN] for x in o]
    else:
        md[s]=[[num(r[c]) for c in MDL] for r in raw[s]]; rs[s]=[[str(r[c]) for c in RSN] for r in raw[s]]
GATES={'D-G1':(3,[33]),'D-G2':(3,[42]),'D-G3':(3,[43,46,47,48,50,14,30]),'D-G4':(3,[40,47,49]),
       'C-G1':(2,[31,33,34,37]),'C-G2':(2,[49,40,47]),'B-G1':(1,[39,46,50])}
tgt=set()
for g,(d,idxs) in GATES.items():
    for i in idxs: tgt.add((i-1,d))

print('='*98)
print('V. 门槛生效后，四模型「全体一致」但与人工相反的 (样本,维度) —— 人工标注复核候选')
print('='*98)
cand=[]
for i in range(N):
    for d in range(5):
        vals=[0 if (i,d) in tgt else md[s][i][d] for s in MODELS]
        if len(set(vals))==1 and vals[0]!=human[i][d]:
            cand.append((i,d,vals[0],human[i][d]))
print(f'共 {len(cand)} 处（占残余误差 {len(cand)}/{70+57} = {len(cand)/(70+57)*100:.0f}%）\n')
for i,d,mv,hv in cand:
    print(f'  [{i+1:>2}] {DIMS[d]:<8} 四模型均判{mv} / 人工{hv} | {q[i][:34]}')
    print(f'       模型理由: {rs["GPT5.6sol"][i][d][:104]}')

print('\n'+'='*98)
print('W. 上限估算：若这些一致分歧全部按模型判定（即假设人工标注有误）')
htot=[sum(human[i]) for i in range(N)]
adj=[list(human[i]) for i in range(N)]
for i,d,mv,hv in cand: adj[i][d]=mv
atot=[sum(x) for x in adj]
for s in MODELS:
    new=[sum(0 if (i,d) in tgt else md[s][i][d] for d in range(5)) for i in range(N)]
    e_h=sum(new[i]==htot[i] for i in range(N))/N
    e_a=sum(new[i]==atot[i] for i in range(N))/N
    a_h=sum((new[i]>=4)==(htot[i]>=4) for i in range(N))/N
    a_a=sum((new[i]>=4)==(atot[i]>=4) for i in range(N))/N
    print(f'{s:<12} ①对原人工 {e_h*100:>3.0f}% → 对复核后 {e_a*100:>3.0f}%   ②对原人工 {a_h*100:>3.0f}% → 对复核后 {a_a*100:>3.0f}%')
