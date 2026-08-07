import openpyxl, json, os
P=os.environ.get('XLSX')
wb=openpyxl.load_workbook(P, read_only=True, data_only=True)
HUM=['是否信息前置','是否重点加粗','是否标题充分明确','是否合理分点','是否合理插入表格']
DIMS=['核心信息前置','重点加粗','分点标题','结构分点','表格插入']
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
raw=load('GPT5.6sol')
queries=[str(r['query']) for r in raw]
human=[[num(r[c]) for c in HUM] for r in raw]
tot=[num(r['加总']) for r in raw]

def find(kw):
    hits=[i for i,q in enumerate(queries) if all(k in q for k in kw.split('+'))]
    return hits[0] if len(hits)==1 else (hits if hits else None)

# (提及该样本的 prompt, 维度index, prompt 宣称的分数, query 关键词)
RULES=[
 ('GPT','A',0,1,'赘婿'),('GPT','A',0,0,'桂林北'),('GPT','A',0,0,'推免'),('GPT','A',0,0,'淋巴'),('GPT','A',0,1,'亚隆'),
 ('GPT','B',1,0,'司帕沙星'),('GPT','B',1,0,'传世'),('GPT','B',1,1,'桂林北'),('GPT','B',1,1,'崔氏'),
 ('GPT','C',2,1,'国补'),('GPT','C',2,0,'调血脂'),('GPT','C',2,0,'深圳中考'),
 ('GPT','D',3,1,'香港'),('GPT','D',3,0,'国补'),('GPT','D',3,0,'崔氏'),('GPT','D',3,0,'五号特工组'),
 ('GPT','E',4,1,'香港'),('GPT','E',4,1,'桂林北'),('GPT','E',4,1,'失速'),('GPT','E',4,0,'芦溪'),('GPT','E',4,0,'世界杯'),
 ('DS','A',0,1,'世界杯'),('DS','A',0,1,'销售秘密'),('DS','A',0,1,'芦溪'),('DS','A',0,1,'专科'),
 ('DS','A',0,1,'深圳中考'),('DS','A',0,1,'寄语'),('DS','A',0,1,'司帕沙星'),('DS','A',0,0,'温州'),
 ('DS','A',0,0,'听雨卡'),('DS','A',0,0,'调血脂'),
 ('DS','B',1,0,'元素'),('DS','B',1,0,'赘婿'),('DS','B',1,0,'香港'),('DS','B',1,0,'调血脂'),
 ('DS','B',1,1,'世界杯'),('DS','B',1,1,'温州'),('DS','B',1,1,'推免'),('DS','B',1,1,'崔氏'),
 ('DS','C',2,0,'听雨卡'),('DS','C',2,0,'司帕沙星'),('DS','C',2,0,'淋巴'),('DS','C',2,0,'调血脂'),
 ('DS','C',2,1,'身冠'),('DS','C',2,1,'国补'),('DS','C',2,1,'传世'),('DS','C',2,1,'推免'),
 ('DS','C',2,1,'亚隆'),('DS','C',2,1,'五号特工组'),
 ('DS','D',3,0,'元素'),('DS','D',3,0,'僵尸校园'),('DS','D',3,0,'五号特工组'),('DS','D',3,0,'IPO'),
 ('DS','D',3,0,'专科'),('DS','D',3,0,'失速'),('DS','D',3,1,'传世'),('DS','D',3,1,'调血脂'),('DS','D',3,1,'深圳中考'),
 ('DS','E',4,0,'世界杯'),('DS','E',4,0,'芦溪'),('DS','E',4,1,'桂林北'),('DS','E',4,1,'香港'),('DS','E',4,1,'失速'),
]
print('='*104)
print('M. Prompt 内「人工校准规则/校准示例」 vs 本批 50 条人工真值')
print('='*104)
print(f"{'来源':<5}{'维度':<4}{'Query':<26}{'prompt断言':>10}{'人工实际':>9}   判定")
bad=[];good=0;miss=0
for src,dim,di,claim,kw in RULES:
    i=find(kw)
    if i is None or isinstance(i,list):
        miss+=1; print(f"{src:<5}{dim:<4}{kw:<26}{claim:>10}{'未匹配':>9}   -"); continue
    act=human[i][di]
    ok = (act==claim)
    if ok: good+=1
    else: bad.append((src,dim,DIMS[di],queries[i],claim,act))
    print(f"{src:<5}{dim:<4}{queries[i][:24]:<26}{claim:>10}{act:>9}   {'一致' if ok else '★冲突'}")
print(f"\n可核对 {good+len(bad)} 条: 一致 {good}, 冲突 {len(bad)}, 未匹配 {miss}")
print(f"=> Prompt 内置校准规则与本批人工标准的冲突率: {len(bad)/max(good+len(bad),1)*100:.0f}%\n")
print('冲突明细:')
for src,dim,dn,q,c,a in bad:
    print(f'  [{src}] {dim}.{dn:<8} 「{q[:30]}」 prompt写{c} / 人工判{a}')
