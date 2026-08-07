import openpyxl, json, os, re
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

# 门槛触发样本（1-based 索引），依据人工判读 Answer 形态得出
GATES={
 'D-G1 显式筛选条件': (3,[33]),
 'D-G2 择优型平铺':        (3,[42]),
 'D-G3 单值型拆分':        (3,[43,46,47,48,50,14,30]),
 'D-G4 不适用封闭':        (3,[40,47,49]),
 'C-G1 遮盖测试':          (2,[31,33,34,37]),
 'C-G2 板块内无分点':      (2,[49,40,47]),
 'B-G1 只加粗Query原词':   (1,[39,46,50]),
}
print('='*96);print('Q. 门槛触发样本 vs 人工真值 —— 检查误伤')
fp=0;tp=0
for g,(d,idxs) in GATES.items():
    hits=[(i,human[i-1][d]) for i in idxs]
    bad=[i for i,h in hits if h==1]
    ok=[i for i,h in hits if h==0]
    tp+=len(ok); fp+=len(bad)
    print(f'{g:<24} 触发{len(idxs):>2}条 | 人工也判0(正确) {len(ok):>2} | 人工判1(误伤) {len(bad):>2} {bad if bad else ""}')
print(f'\n合计: 正确收紧 {tp} 个(样本,维度)对, 误伤 {fp} 个  => 精确率 {tp/(tp+fp)*100:.0f}%')

# 应用门槛后重算
print('\n'+'='*96);print('R. 应用新门槛后的预期效果（假设模型能正确执行门槛）')
tgt={}
for g,(d,idxs) in GATES.items():
    for i in idxs: tgt.setdefault((i-1,d),True)
print(f"{'模型':<12}{'①原':>7}{'①新':>7}{'Δ':>6}   {'②原':>7}{'②新':>7}{'Δ':>6}   {'偏差原':>8}{'偏差新':>8}")
for s in MODELS:
    new=[]
    for i in range(N):
        dims=list(md[s][i])
        for d in range(5):
            if (i,d) in tgt: dims[d]=0
        new.append(sum(dims))
    e0=sum(mtot[s][i]==htot[i] for i in range(N)); e1=sum(new[i]==htot[i] for i in range(N))
    a0=sum((mtot[s][i]>=4)==(htot[i]>=4) for i in range(N)); a1=sum((new[i]>=4)==(htot[i]>=4) for i in range(N))
    b0=sum(mtot[s][i]-htot[i] for i in range(N))/N; b1=sum(new[i]-htot[i] for i in range(N))/N
    print(f"{s:<12}{e0/N*100:>6.0f}%{e1/N*100:>6.0f}%{(e1-e0)*2:>+5}pt   {a0/N*100:>6.0f}%{a1/N*100:>6.0f}%{(a1-a0)*2:>+5}pt   {b0:>+8.2f}{b1:>+8.2f}")

NAMED=['赘婿','桂林北','推免','淋巴','亚隆','司帕沙星','传世','崔氏','国补','调血脂','深圳中考','香港',
       '五号特工组','失速','芦溪','世界杯','销售秘密','专科','寄语','温州','听雨卡','元素','僵尸校园','IPO','身冠','朋友圈','文案']
un=[i for i in range(N) if not any(k in q[i] for k in NAMED)]
print('\n仅看未点名(留出)24条 —— 泛化能力才是目标:')
print(f"{'模型':<12}{'①原':>7}{'①新':>7}{'Δ':>6}   {'②原':>7}{'②新':>7}{'Δ':>6}")
for s in MODELS:
    new=[]
    for i in range(N):
        dims=list(md[s][i])
        for d in range(5):
            if (i,d) in tgt: dims[d]=0
        new.append(sum(dims))
    e0=sum(mtot[s][i]==htot[i] for i in un); e1=sum(new[i]==htot[i] for i in un)
    a0=sum((mtot[s][i]>=4)==(htot[i]>=4) for i in un); a1=sum((new[i]>=4)==(htot[i]>=4) for i in un)
    L=len(un)
    print(f"{s:<12}{e0/L*100:>6.0f}%{e1/L*100:>6.0f}%{(e1-e0)/L*100:>+5.0f}pt   {a0/L*100:>6.0f}%{a1/L*100:>6.0f}%{(a1-a0)/L*100:>+5.0f}pt")
