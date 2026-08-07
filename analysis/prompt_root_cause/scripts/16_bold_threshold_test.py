import openpyxl, os, re
P=os.environ.get('XLSX')
wb=openpyxl.load_workbook(P, read_only=True, data_only=True)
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
g=load('GPT5.6sol'); s=load('sonnet-5 M')
ans=[str(r['answer']).replace('\\n','\n') for r in s]
hb=[num(r['是否重点加粗']) for r in g]
BOLD=r'\*\*([^*\n]+)\*\*'
HEAD=r'^\s*(?:#{1,4}\s+|\d+[\.、]\s|[-*]\s)'
print(f"{'板块数':<8}{'正文加粗数':<12}{'样本':>5}{'人工判1率':>10}")
rows=[]
for i in range(50):
    a=ans[i]
    nsec=len(re.findall(HEAD,a,re.M))
    bolds=re.findall(BOLD,a)
    # 正文加粗 = 不是整行独占的标签式加粗
    body=[b for b in bolds if not re.search(r'^\s*(?:#{1,4}\s+|\d+[\.、]\s|[-*]\s)?\*\*'+re.escape(b)+r'\*\*\s*[:：]?\s*$', a, re.M)]
    rows.append((nsec,len(bolds),len(body),hb[i],i))
import collections
buck=collections.defaultdict(list)
for nsec,nb,nbody,h,i in rows:
    sec = '长答案(≥3板块)' if nsec>=3 else '短答案(<3板块)'
    bb  = '正文加粗0-2处' if nbody<=2 else '正文加粗≥3处'
    buck[(sec,bb)].append(h)
for k in sorted(buck):
    v=buck[k]; print(f'{k[0]:<16}{k[1]:<16}{len(v):>4}{sum(v)/len(v)*100:>9.0f}%')
print('\n关键分层: 长答案(≥3板块) 且 正文加粗≤2处 的样本:')
for nsec,nb,nbody,h,i in rows:
    if nsec>=3 and nbody<=2:
        print(f'  [{i+1:>2}] 人工{h} 板块{nsec:>2} 总加粗{nb:>2} 正文加粗{nbody} | {str(g[i]["query"])[:34]}')
