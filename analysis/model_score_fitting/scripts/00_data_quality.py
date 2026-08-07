import openpyxl, json
import os
P=os.environ.get('XLSX', '__1_v4___merge.xlsx')
wb=openpyxl.load_workbook(P, read_only=True, data_only=True)
def load(name,maxr=51):
    ws=wb[name]; hdr=None; out=[]
    for i,row in enumerate(ws.iter_rows(min_row=1,max_row=maxr,values_only=True),start=1):
        if i==1: hdr=list(row); continue
        if all(v is None or str(v).strip()=='' for v in row): continue
        out.append(dict(zip(hdr,row)))
    return hdr,out
h1,a=load('GPT5.6sol'); h2,b=load('GPT5.4mini')
print('same header:', h1==h2)
diff_cols={}
for i,(ra,rb) in enumerate(zip(a,b)):
    for c in h1:
        if ra[c]!=rb[c]:
            diff_cols.setdefault(c,[]).append(i+2)
print('columns that differ between GPT5.6sol and GPT5.4mini:')
if not diff_cols: print('  >>> NONE — the two sheets are byte-identical across all 27 columns x 50 rows')
for c,v in diff_cols.items(): print(' ',c,'rows',v[:10],'count',len(v))

# check answer column identical across all sheets (same answers scored)
def answers(name):
    hdr,rows=load(name); 
    key='answer'
    return [str(r[key]) for r in rows]
base=answers('GPT5.6sol')
for s in ['GPT5.4mini','sonnet-5 M','opus-5 H','ds-V4pro']:
    aa=answers(s)
    same=sum(x==y for x,y in zip(base,aa))
    print(f'{s}: answer identical to GPT5.6sol on {same}/50 rows')
