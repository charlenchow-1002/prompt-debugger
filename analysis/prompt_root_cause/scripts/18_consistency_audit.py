import openpyxl, json, os
P=os.environ.get('XLSX')
wb=openpyxl.load_workbook(P, read_only=True, data_only=True)
HUM=['是否信息前置','是否重点加粗','是否标题充分明确','是否合理分点','是否合理插入表格']
MDL=['核心信息前置-得分','重点加粗-得分','分点标题-得分','结构分点-得分','表格插入-得分']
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
human=[[num(r[c]) for c in HUM] for r in raw['GPT5.6sol']]
htot=[num(r['加总']) for r in raw['GPT5.6sol']]
md,mtot={},{}
for s in MODELS:
    if s=='ds-V4pro':
        o=[json.loads(r['output_json']) for r in raw[s]]
        md[s]=[[num(x[c]) for c in MDL] for x in o]; mtot[s]=[num(x['总分']) for x in o]
    else:
        md[s]=[[num(r[c]) for c in MDL] for r in raw[s]]; mtot[s]=[num(r['总分']) for r in raw[s]]
def find(kw): 
    h=[i for i,x in enumerate(q) if kw in x]
    return h[0] if h else None

GATES={'D-G1':(3,[33]),'D-G2':(3,[42]),'D-G3':(3,[43,46,47,48,50,14,30]),'D-G4':(3,[40,47,49]),
       'C-G1':(2,[31,33,34,37]),'C-G2':(2,[49,40,47]),'B-G1':(1,[39,46,50])}
fired={}
for g,(d,idxs) in GATES.items():
    for i in idxs: fired.setdefault((i-1,d),[]).append(g)

# v7 中保留的、断言 score=1 的校准示例 (来源, 维度index, query关键词)
POS=[('GPT',0,'赘婿'),('GPT',0,'亚隆'),('GPT',1,'桂林北'),('GPT',1,'文案'),('GPT',1,'崔氏'),
     ('GPT',2,'国补'),('GPT',3,'香港'),('GPT',4,'桂林北'),('GPT',4,'失速'),
     ('DS',0,'世界杯'),('DS',0,'销售秘密'),('DS',0,'芦溪'),('DS',0,'专科'),('DS',0,'深圳中考'),
     ('DS',0,'寄语'),('DS',0,'司帕沙星'),('DS',1,'世界杯'),('DS',1,'温州'),('DS',1,'推免'),('DS',1,'崔氏'),
     ('DS',2,'身冠'),('DS',2,'国补'),('DS',2,'传世'),('DS',2,'推免'),('DS',2,'亚隆'),('DS',2,'五号特工组'),
     ('DS',3,'传世'),('DS',3,'调血脂'),('DS',3,'深圳中考'),('DS',3,'失速'),('DS',4,'桂林北'),('DS',4,'失速')]
print('='*94);print('S. 一致性审计：保留的「得1」校准示例 是否会被新门槛推翻')
clash=0
for src,d,kw in POS:
    i=find(kw)
    if i is None: continue
    g=fired.get((i,d))
    h=human[i][d]
    flag='★矛盾' if g else ('' if h==1 else '☆示例与人工不符')
    if g: clash+=1
    if flag: print(f'  [{src}] {DIMS[d]:<8}「{q[i][:24]}」 示例断言1 / 人工{h} / 门槛{g or "-"}  {flag}')
print(f'  => 门槛与保留示例的直接矛盾: {clash} 处')

print('\n'+'='*94);print('T. 门槛全部生效后的「剩余误差」构成（还有多少可改进空间）')
tgt=set(fired.keys())
for s in MODELS:
    resid_l={d:0 for d in range(5)}; resid_s={d:0 for d in range(5)}
    for i in range(N):
        for d in range(5):
            v=0 if (i,d) in tgt else md[s][i][d]
            if v==1 and human[i][d]==0: resid_l[d]+=1
            if v==0 and human[i][d]==1: resid_s[d]+=1
    tl=sum(resid_l.values()); ts=sum(resid_s.values())
    print(f'{s:<12} 残余偏松 {tl:>2} (' + ' '.join(f'{DIMS[d][:4]}{resid_l[d]}' for d in range(5) if resid_l[d]) + f')  残余偏严 {ts:>2} (' + ' '.join(f'{DIMS[d][:4]}{resid_s[d]}' for d in range(5) if resid_s[d]) + ')')
tot_l=sum(1 for s in MODELS for i in range(N) for d in range(5) if (0 if (i,d) in tgt else md[s][i][d])==1 and human[i][d]==0)
tot_s=sum(1 for s in MODELS for i in range(N) for d in range(5) if (0 if (i,d) in tgt else md[s][i][d])==0 and human[i][d]==1)
print(f'\n四模型合计: 改前 偏松139/偏严57  →  改后 偏松{tot_l}/偏严{tot_s}  (偏松:偏严 从 2.4:1 变为 {tot_l/max(tot_s,1):.1f}:1)')

print('\n'+'='*94);print('U. 残余偏松最集中的样本（若要再提升，下一批该看这些）')
from collections import Counter
c=Counter()
for s in MODELS:
    for i in range(N):
        for d in range(5):
            v=0 if (i,d) in tgt else md[s][i][d]
            if v==1 and human[i][d]==0: c[(i,d)]+=1
for (i,d),n in c.most_common(10):
    print(f'  {n}/4 模型仍偏松 | {DIMS[d]:<8} | [{i+1}] {q[i][:38]}')
