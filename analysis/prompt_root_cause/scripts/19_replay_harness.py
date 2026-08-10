"""
v7 Prompt 验证工具 —— 用一批新样本复核 v7 是否真的带来增益。

用法:
    export XLSX=/path/to/new_batch.xlsx     # 与原表同 schema
    python3 19_replay_harness.py

    # 与旧版对照（两张表分别是 v7 / 原版跑出来的结果）
    export XLSX=/path/to/v7_batch.xlsx
    export XLSX_BASE=/path/to/v6_batch.xlsx
    python3 19_replay_harness.py

表结构要求（每个模型一个 sheet）:
    人工列: 是否信息前置 / 是否重点加粗 / 是否标题充分明确 / 是否合理分点 / 是否合理插入表格 / 加总
    模型列: 核心信息前置-得分 ... 表格插入-得分, 对应 -适用 / -理由, 总分
            ds 系列可改为单列 output_json

除拟合率外，本脚本还检查 v7 的两条纪律条款是否真的生效:
    - 理由中点名门槛编号(B-G1/C-G1/D-G3...)的比例  -> 门槛是否被执行
    - 理由模板复用率                                -> 通用套话是否被抑制
这两项若没有改善, 说明 prompt 写进去了但模型没照做, 拟合率的变化就不能归因于 v7。
"""
import openpyxl, json, os, re, sys
from collections import Counter

HUM = ['是否信息前置','是否重点加粗','是否标题充分明确','是否合理分点','是否合理插入表格']
MDL = ['核心信息前置-得分','重点加粗-得分','分点标题-得分','结构分点-得分','表格插入-得分']
APP = ['核心信息前置-适用','重点加粗-适用','分点标题-适用','结构分点-适用','表格插入-适用']
RSN = ['核心信息前置-理由','重点加粗-理由','分点标题-理由','结构分点-理由','表格插入-理由']
DIMS = ['核心信息前置','重点加粗','分点标题','结构分点','表格插入']
GATE_RE = re.compile(r'\b[BCD]-G[1-4]\b|R-[A-E]')
BOILER = ['同层要点拆解', '边界清楚且数量适中', '标题与正文对应', '层次分明',
          '结构清晰', '结构有阅读提效']


def num(v):
    try: return int(float(v))
    except Exception: return None


def boo(v):
    s = str(v).strip().lower()
    return True if s in ('true','1','是','yes') else (False if s in ('false','0','否','no') else None)


def load_sheet(wb, name, maxr=2000):
    ws = wb[name]; hdr = None; out = []
    for i, row in enumerate(ws.iter_rows(min_row=1, max_row=maxr, values_only=True), start=1):
        if i == 1:
            hdr = list(row); continue
        if all(v is None or str(v).strip() == '' for v in row):
            continue
        out.append(dict(zip(hdr, row)))
    return out


def parse(rows):
    """returns (human_dims, human_tot, model_dims, model_tot, applic, reasons)"""
    hd = [[num(r.get(c)) for c in HUM] for r in rows]
    ht = [num(r.get('加总')) for r in rows]
    if 'output_json' in rows[0] and rows[0].get('output_json'):
        objs = [json.loads(r['output_json']) for r in rows]
        md = [[num(o.get(c)) for c in MDL] for o in objs]
        mt = [num(o.get('总分')) for o in objs]
        ap = [[boo(o.get(c)) for c in APP] for o in objs]
        rs = [[str(o.get(c, '')) for c in RSN] for o in objs]
    else:
        md = [[num(r.get(c)) for c in MDL] for r in rows]
        mt = [num(r.get('总分')) for r in rows]
        ap = [[boo(r.get(c)) for c in APP] for r in rows]
        rs = [[str(r.get(c, '')) for c in RSN] for r in rows]
    return hd, ht, md, mt, ap, rs


def report(path, label):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheets = wb.sheetnames
    print('#' * 96)
    print(f'# {label}: {os.path.basename(path)}   sheets={sheets}')
    print('#' * 96)

    summary = {}
    for sh in sheets:
        rows = load_sheet(wb, sh)
        if not rows or not any(c in rows[0] for c in MDL + ['output_json']):
            print(f'  (跳过 {sh}: 无模型打分列)')
            continue
        hd, ht, md, mt, ap, rs = parse(rows)
        n = len(rows)
        if any(v is None for v in ht) or any(v is None for v in mt):
            print(f'  (跳过 {sh}: 存在空分值)')
            continue

        exact = sum(a == b for a, b in zip(mt, ht)) / n
        acc4 = sum((a >= 4) == (b >= 4) for a, b in zip(mt, ht)) / n
        mae = sum(abs(a - b) for a, b in zip(mt, ht)) / n
        bias = sum(a - b for a, b in zip(mt, ht)) / n

        loose = {d: 0 for d in range(5)}; strict = {d: 0 for d in range(5)}
        for i in range(n):
            for d in range(5):
                if md[i][d] == 1 and hd[i][d] == 0: loose[d] += 1
                if md[i][d] == 0 and hd[i][d] == 1: strict[d] += 1
        tl, ts = sum(loose.values()), sum(strict.values())

        flat = [r for row in rs for r in row if r]
        gate_cited = sum(1 for r in flat if GATE_RE.search(r)) / max(len(flat), 1)
        boiler = sum(1 for r in flat if any(b in r for b in BOILER)) / max(len(flat), 1)
        norm = [re.sub(r'\d+', 'N', r) for r in flat]
        reuse = 1 - len(set(norm)) / max(len(norm), 1)
        na = sum(1 for i in range(n) for d in range(5) if ap[i][d] is False)
        na_bad = sum(1 for i in range(n) for d in range(5)
                     if ap[i][d] is False and hd[i][d] == 0)

        summary[sh] = dict(n=n, exact=exact, acc4=acc4, mae=mae, bias=bias,
                           loose=tl, strict=ts, gate=gate_cited, boiler=boiler,
                           reuse=reuse, na=na, na_bad=na_bad)

        print(f'\n--- {sh}  (n={n}) ---')
        print(f'  ①完全拟合 {exact*100:5.1f}%   ②≥4结论 {acc4*100:5.1f}%   MAE {mae:.2f}   偏差 {bias:+.2f}')
        print(f'  偏松 {tl:>3} : 偏严 {ts:>3}  ({tl/max(ts,1):.1f}:1)   ' +
              '  '.join(f'{DIMS[d][:4]} 松{loose[d]}/严{strict[d]}' for d in range(5)))
        print(f'  不适用 {na} 次, 其中人工判0 {na_bad} 次 ({na_bad/max(na,1)*100:.0f}%)')
        print(f'  [纪律] 理由点名门槛 {gate_cited*100:5.1f}%   套话命中 {boiler*100:5.1f}%   模板复用 {reuse*100:5.1f}%')
    return summary


def main():
    path = os.environ.get('XLSX')
    if not path:
        sys.exit('请设置 XLSX=/path/to/batch.xlsx')
    cur = report(path, 'v7 结果')

    base_path = os.environ.get('XLSX_BASE')
    if base_path:
        base = report(base_path, '对照(原版)')
        print('\n' + '=' * 96)
        print('对照汇总: 原版 -> v7')
        print('=' * 96)
        hdr = f"{'模型':<14}{'①':>16}{'②':>16}{'偏差':>16}{'偏松:偏严':>16}{'点名门槛':>12}"
        print(hdr)
        for sh in cur:
            if sh not in base: continue
            a, b = base[sh], cur[sh]
            print(f"{sh:<14}"
                  f"{a['exact']*100:6.1f}→{b['exact']*100:5.1f}%"
                  f"{a['acc4']*100:9.1f}→{b['acc4']*100:5.1f}%"
                  f"{a['bias']:+9.2f}→{b['bias']:+5.2f}"
                  f"{a['loose']/max(a['strict'],1):8.1f}→{b['loose']/max(b['strict'],1):4.1f}:1"
                  f"{b['gate']*100:11.0f}%")
        print('\n判读提示:')
        print('  - 「点名门槛」显著高于 0 且「套话/模板复用」下降, 说明 v7 的纪律条款生效;')
        print('    若两者都没变, 拟合率的差异不能归因于 v7, 需先排查 prompt 是否真的换上。')
        print('  - 目标是「偏松:偏严」向 1:1 收敛, 而非偏松无限降低——')
        print('    过了 1:1 就是收得太紧, 会把原本正确的 1 判成 0。')


if __name__ == '__main__':
    main()
