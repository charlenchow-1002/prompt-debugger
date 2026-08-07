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
N=len(raw['GPT5.6sol'])
queries=[str(r['query']) for r in raw['GPT5.6sol']]
human=[[num(r[c]) for c in HUM] for r in raw['GPT5.6sol']]
htot=[num(r['加总']) for r in raw['GPT5.6sol']]
md={};mtot={}
for s in MODELS:
    if s=='ds-V4pro':
        o=[json.loads(r['output_json']) for r in raw[s]]
        md[s]=[[num(x[c]) for c in MDL] for x in o]; mtot[s]=[num(x['总分']) for x in o]
    else:
        md[s]=[[num(r[c]) for c in MDL] for r in raw[s]]; mtot[s]=[num(r['总分']) for r in raw[s]]

# 两个 prompt 校准示例中点名的 query 关键词（并集）
NAMED=['赘婿','桂林北','推免','淋巴','亚隆','司帕沙星','传世','崔氏','国补','调血脂','深圳中考','香港',
       '五号特工组','失速','芦溪','世界杯','销售秘密','专科','寄语','温州','听雨卡','元素','僵尸校园',
       'IPO','身冠','朋友圈','文案']
named=set()
for i,q in enumerate(queries):
    if any(k in q for k in NAMED): named.add(i)
unnamed=[i for i in range(N) if i not in named]
print('='*100)
print(f'N. 「被 prompt 点名校准」样本 {len(named)} 条  vs  「未点名(留出)」样本 {len(unnamed)} 条')
print('='*100)
print(f"{'模型':<12}{'点名·①完全拟合':>16}{'未点名·①':>12}{'落差':>8}   {'点名·维度准':>12}{'未点名·维度准':>14}{'落差':>8}")
for s in MODELS:
    en=sum(mtot[s][i]==htot[i] for i in named)/len(named)
    eu=sum(mtot[s][i]==htot[i] for i in unnamed)/len(unnamed)
    dn=sum(md[s][i][d]==human[i][d] for i in named for d in range(5))/(len(named)*5)
    du=sum(md[s][i][d]==human[i][d] for i in unnamed for d in range(5))/(len(unnamed)*5)
    print(f"{s:<12}{en*100:>15.0f}%{eu*100:>11.0f}%{(eu-en)*100:>+7.0f}pt   {dn*100:>11.0f}%{du*100:>13.0f}%{(du-dn)*100:>+7.0f}pt")

print('\n分维度落差（四模型平均，维度级准确率）:')
print(f"{'维度':<10}{'点名样本':>10}{'未点名样本':>12}{'落差':>9}")
for d in range(5):
    an=sum(md[s][i][d]==human[i][d] for s in MODELS for i in named)/(len(named)*4)
    au=sum(md[s][i][d]==human[i][d] for s in MODELS for i in unnamed)/(len(unnamed)*4)
    print(f"{DIMS[d]:<10}{an*100:>9.0f}%{au*100:>11.0f}%{(au-an)*100:>+8.0f}pt")

print('\n偏松次数（四模型合计）:')
print(f"{'维度':<10}{'点名样本':>10}{'未点名样本':>12}")
for d in range(5):
    ln=sum(md[s][i][d]==1 and human[i][d]==0 for s in MODELS for i in named)
    lu=sum(md[s][i][d]==1 and human[i][d]==0 for s in MODELS for i in unnamed)
    print(f"{DIMS[d]:<10}{ln:>9} {'':>2}{lu:>10}")

print('\n未点名样本清单（留出集，模型真实泛化表现）:')
for i in unnamed:
    err=sum(md[s][i][d]!=human[i][d] for s in MODELS for d in range(5))
    print(f'  [{i+1:>2}] {queries[i][:40]:<42} 人工{htot[i]}分  四模型维度错误 {err}/20')
