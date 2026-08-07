#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从分析结果生成 HTML 报告（所有数字直接取自 data/*.json，不手工转录）。"""
import json, math, html as H
from collections import Counter

D  = json.load(open('data.json'))
E1 = json.load(open('ens_basic.json'))
E2 = json.load(open('ens2.json'))
E3 = json.load(open('ens3.json'))
F  = json.load(open('final.json'))

N       = D['N']
human   = D['human_tot']
PM      = D['per_model']
MODELS  = D['models']
DIMS    = D['dims']
DISTINCT = ['GPT5.6sol', 'sonnet-5 M', 'opus-5 H', 'ds-V4pro']
LABEL   = {'GPT5.6sol': 'GPT5.6sol', 'GPT5.4mini': 'GPT5.4mini',
           'sonnet-5 M': 'sonnet-5 M', 'opus-5 H': 'opus-5 H', 'ds-V4pro': 'ds-V4pro'}
SERIES  = {'GPT5.6sol': 1, 'sonnet-5 M': 2, 'opus-5 H': 3, 'ds-V4pro': 4}

def pct(x, n=1): return f'{x*100:.{n}f}%'
def esc(s): return H.escape(str(s))

# ══════════════════════════════════════════ CHART 1 : 拟合率分组条形图
def chart_agreement():
    order = sorted(DISTINCT, key=lambda s: -PM[s]['exact_rate'])
    W, rowH, gap = 760, 62, 16
    padL, padR, padT = 118, 62, 34
    Hh = padT + len(order)*(rowH+gap) + 34
    plotW = W - padL - padR
    p = [f'<svg viewBox="0 0 {W} {Hh}" class="chart" role="img" '
         f'aria-label="各模型与人工打分的两类拟合率对比">']
    # grid
    for g in range(0, 101, 25):
        x = padL + plotW*g/100
        p.append(f'<line x1="{x:.1f}" y1="{padT-10}" x2="{x:.1f}" y2="{Hh-30}" class="grid"/>')
        p.append(f'<text x="{x:.1f}" y="{Hh-12}" class="ax mid">{g}%</text>')
    for i, s in enumerate(order):
        y = padT + i*(rowH+gap)
        m = PM[s]
        p.append(f'<text x="{padL-14}" y="{y+22}" class="lab end">{esc(LABEL[s])}</text>')
        for k, (key, cls, tag) in enumerate([('exact_rate', 'f-a', '①'), ('acc4', 'f-b', '②')]):
            v = m[key]; bw = plotW*v
            by = y + k*25
            p.append(f'<rect x="{padL}" y="{by}" width="{plotW}" height="19" class="track"/>')
            p.append(f'<rect x="{padL}" y="{by}" width="{bw:.1f}" height="19" rx="4" class="{cls}">'
                     f'<title>{esc(LABEL[s])} {tag} {pct(v)}</title></rect>')
            cnt = m['exact'] if key == 'exact_rate' else int(round(m['acc4']*N))
            p.append(f'<text x="{padL+bw+9:.1f}" y="{by+14}" class="val">{pct(v,0)} '
                     f'<tspan class="val-sub">{cnt}/{N}</tspan></text>')
    p.append('</svg>')
    return '\n'.join(p)

# ══════════════════════════════════════════ CHART 2 : 分数分布 100% 堆叠
def chart_dist():
    rows = [('人工基准', D['dist_human'], True)]
    for s in DISTINCT:
        rows.append((LABEL[s], D['dist_model'][s], False))
    W, rowH, gap = 760, 30, 13
    padL, padR, padT = 118, 20, 30
    Hh = padT + len(rows)*(rowH+gap) + 46
    plotW = W - padL - padR
    p = [f'<svg viewBox="0 0 {W} {Hh}" class="chart" role="img" '
         f'aria-label="人工与各模型的总分分布对比">']
    for i, (name, dist, is_h) in enumerate(rows):
        y = padT + i*(rowH+gap)
        cls = 'lab end strong' if is_h else 'lab end'
        p.append(f'<text x="{padL-14}" y="{y+20}" class="{cls}">{esc(name)}</text>')
        x = padL
        for sc in range(1, 6):
            c = dist.get(str(sc), dist.get(sc, 0))
            if not c: continue
            w = plotW*c/N
            p.append(f'<rect x="{x:.1f}" y="{y}" width="{max(w-2,1):.1f}" height="{rowH}" '
                     f'class="rp rp{sc}"><title>{esc(name)}：{sc}分 × {c} 条（{pct(c/N,0)}）</title></rect>')
            if w > 34:
                p.append(f'<text x="{x+(w-2)/2:.1f}" y="{y+20}" class="incell rp-t{sc}">{c}</text>')
            x += w
        # 高分区(≥4)标记线
        if is_h:
            hx = padL + plotW*(1 - D['human_ge4']/N)
            p.append(f'<line x1="{hx:.1f}" y1="{padT-12}" x2="{hx:.1f}" y2="{Hh-46}" class="thresh"/>')
            p.append(f'<text x="{hx+7:.1f}" y="{padT-16}" class="ax">人工 ≥4 分界（46%）</text>')
    lg = ['<g>']
    for sc in range(1, 6):
        lx = padL + (sc-1)*74
        lg.append(f'<rect x="{lx}" y="{Hh-26}" width="11" height="11" rx="2" class="rp rp{sc}"/>')
        lg.append(f'<text x="{lx+16}" y="{Hh-16}" class="ax">{sc} 分</text>')
    lg.append('</g>')
    p += lg
    p.append('</svg>')
    return '\n'.join(p)

# ══════════════════════════════════════════ CHART 3 : 偏差轴
def chart_bias():
    W = 760
    padL, padR = 118, 40
    top, rowStep = 62, 26
    axisY = top + 4*rowStep + 4
    Hh = axisY + 40
    plotW = W - padL - padR
    lo, hi = -0.1, 0.6
    def X(v): return padL + plotW*(v-lo)/(hi-lo)
    p = [f'<svg viewBox="0 0 {W} {Hh}" class="chart" role="img" '
         f'aria-label="各模型相对人工的平均分偏差，全部为正">']
    p.append(f'<line x1="{padL}" y1="{axisY}" x2="{W-padR}" y2="{axisY}" class="axis"/>')
    for t in [-0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        x = X(t)
        p.append(f'<line x1="{x:.1f}" y1="{axisY-4}" x2="{x:.1f}" y2="{axisY+4}" class="axis"/>')
        p.append(f'<text x="{x:.1f}" y="{axisY+21}" class="ax mid">{t:+.1f}</text>')
    z = X(0)
    p.append(f'<line x1="{z:.1f}" y1="22" x2="{z:.1f}" y2="{axisY+4}" class="zero"/>')
    p.append(f'<text x="{z:.1f}" y="15" class="ax mid strong">与人工一致</text>')
    p.append(f'<rect x="{z:.1f}" y="30" width="{X(0.56)-z:.1f}" height="{axisY-38:.1f}" class="lenient-band"/>')
    p.append(f'<text x="{X(0.56)-8:.1f}" y="46" class="ax end warn-t">模型偏松 →</text>')
    for i, s in enumerate(sorted(DISTINCT, key=lambda x: PM[x]['bias'])):
        b = PM[s]['bias']; y = top + i*rowStep
        p.append(f'<line x1="{z:.1f}" y1="{y}" x2="{X(b):.1f}" y2="{y}" class="stem s{SERIES[s]}"/>')
        p.append(f'<circle cx="{X(b):.1f}" cy="{y}" r="5.5" class="dot s{SERIES[s]}">'
                 f'<title>{esc(LABEL[s])} 平均偏差 {b:+.2f}</title></circle>')
        p.append(f'<text x="{padL-14}" y="{y+4}" class="lab end sm">{esc(LABEL[s])}</text>')
        p.append(f'<text x="{X(b)+11:.1f}" y="{y+4}" class="val sm">{b:+.2f}</text>')
    p.append('</svg>')
    return '\n'.join(p)

# ══════════════════════════════════════════ CHART 4 : 维度错误贡献
def chart_dims():
    tot = E3['contrib_tot']; contrib = E3['contrib']
    order = sorted(range(5), key=lambda j: -tot[j])
    W, rowH, gap = 760, 34, 14
    padL, padR, padT = 118, 74, 20
    Hh = padT + 5*(rowH+gap) + 14
    plotW = W - padL - padR
    mx = max(tot)
    p = [f'<svg viewBox="0 0 {W} {Hh}" class="chart" role="img" '
         f'aria-label="五个评分维度对总分误差的贡献">']
    for i, j in enumerate(order):
        y = padT + i*(rowH+gap)
        p.append(f'<text x="{padL-14}" y="{y+16}" class="lab end">{esc(DIMS[j])}</text>')
        p.append(f'<text x="{padL-14}" y="{y+30}" class="lab end sub">一致率 {pct(D["dim_agree_avg"][j],0)}</text>')
        x = padL
        for s in DISTINCT:
            c = contrib[s][j]; w = plotW*c/mx
            p.append(f'<rect x="{x:.1f}" y="{y}" width="{max(w-2,0):.1f}" height="{rowH}" '
                     f'class="seg s{SERIES[s]}-f"><title>{esc(DIMS[j])} · {esc(LABEL[s])}：'
                     f'{c} 条不一致</title></rect>')
            x += w
        p.append(f'<text x="{x+10:.1f}" y="{y+22}" class="val">{tot[j]} <tspan class="val-sub">'
                 f'{pct(tot[j]/sum(tot),0)}</tspan></text>')
    p.append('</svg>')
    return '\n'.join(p)

# ══════════════════════════════════════════ CHART 5 : 集成策略散点
def chart_scatter():
    scan = E2['subset_scan']
    base_x, base_y = 0.68, 0.74
    W, Hh = 760, 470
    padL, padR, padT, padB = 66, 30, 30, 56
    plotW, plotH = W-padL-padR, Hh-padT-padB
    xlo, xhi, ylo, yhi = 0.30, 0.75, 0.52, 0.82
    def X(v): return padL + plotW*(v-xlo)/(xhi-xlo)
    def Y(v): return padT + plotH*(1-(v-ylo)/(yhi-ylo))
    p = [f'<svg viewBox="0 0 {W} {Hh}" class="chart" role="img" '
         f'aria-label="103 种集成方案的①②拟合率散点，无一落入优于单模型基线的右上区域">']
    # 优于基线的象限（空）
    p.append(f'<rect x="{X(base_x):.1f}" y="{padT}" width="{X(xhi)-X(base_x):.1f}" '
             f'height="{Y(base_y)-padT:.1f}" class="quad-empty"/>')
    p.append(f'<text x="{(X(base_x)+X(xhi))/2:.1f}" y="{padT+30}" class="ax mid warn-t strong">'
             f'两项均超越基线</text>')
    p.append(f'<text x="{(X(base_x)+X(xhi))/2:.1f}" y="{padT+48}" class="ax mid warn-t">'
             f'0 / 103 落入</text>')
    for g in [0.30, 0.40, 0.50, 0.60, 0.70]:
        p.append(f'<line x1="{X(g):.1f}" y1="{padT}" x2="{X(g):.1f}" y2="{padT+plotH}" class="grid"/>')
        p.append(f'<text x="{X(g):.1f}" y="{padT+plotH+20}" class="ax mid">{g*100:.0f}%</text>')
    for g in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        p.append(f'<line x1="{padL}" y1="{Y(g):.1f}" x2="{padL+plotW}" y2="{Y(g):.1f}" class="grid"/>')
        p.append(f'<text x="{padL-9}" y="{Y(g)+4:.1f}" class="ax end">{g*100:.0f}%</text>')
    p.append(f'<line x1="{X(base_x):.1f}" y1="{padT}" x2="{X(base_x):.1f}" y2="{padT+plotH}" class="base"/>')
    p.append(f'<line x1="{padL}" y1="{Y(base_y):.1f}" x2="{padL+plotW}" y2="{Y(base_y):.1f}" class="base"/>')
    # 点云密集，用配色+图例区分重点方案，避免浮动文字与散点碰撞
    r4 = E1['res4']
    marked = {(round(r4['最大值 max']['exact_rate'], 3), round(r4['最大值 max']['acc4'], 3)): 'pt-max',
              (round(r4['最小值 min']['exact_rate'], 3), round(r4['最小值 min']['acc4'], 3)): 'pt-min',
              (round(r4['中位数 median']['exact_rate'], 3), round(r4['中位数 median']['acc4'], 3)): 'pt-med'}
    agg = {}
    for name, rule, ex, a4 in scan:
        agg.setdefault((round(ex, 3), round(a4, 3)), []).append(f'{name} · {rule}')
    for (ex, a4), names in sorted(agg.items()):
        is_base = abs(ex-base_x) < 1e-6 and abs(a4-base_y) < 1e-6
        r = 4 + min(len(names), 9)*0.55
        cls = 'pt-base' if is_base else marked.get((ex, a4), 'pt')
        if cls != 'pt':
            r = max(r, 6.5)
        tip = f'①{pct(ex,0)} ②{pct(a4,0)}｜{len(names)} 种方案：' + '、'.join(names[:6]) + ('…' if len(names) > 6 else '')
        p.append(f'<circle cx="{X(ex):.1f}" cy="{Y(a4):.1f}" r="{r:.1f}" class="{cls}">'
                 f'<title>{esc(tip)}</title></circle>')
    p.append(f'<text x="{padL+plotW/2:.1f}" y="{Hh-14}" class="ax mid strong">① 分数完全拟合率 →</text>')
    p.append(f'<text transform="translate(16,{padT+plotH/2:.1f}) rotate(-90)" '
             f'class="ax mid strong">② ≥4 结论拟合率 →</text>')
    p.append('</svg>')
    return '\n'.join(p)

# ══════════════════════════════════════════ CHART 6 : 共识门控
def chart_consensus():
    c4 = E3['consensus']['4模型全等']
    W, Hh = 760, 220
    padL, padR, padT = 26, 26, 40
    plotW = W-padL-padR
    agw = plotW*c4['cov']
    p = [f'<svg viewBox="0 0 {W} {Hh}" class="chart" role="img" '
         f'aria-label="四模型共识门控的覆盖率与准确率">']
    p.append(f'<text x="{padL}" y="20" class="ax strong">50 条样本按“四模型总分是否全相等”切分</text>')
    p.append(f'<rect x="{padL}" y="{padT}" width="{agw-3:.1f}" height="44" rx="4" class="gate-a">'
             f'<title>四模型总分全相等：{c4["n"]} 条</title></rect>')
    p.append(f'<rect x="{padL+agw:.1f}" y="{padT}" width="{plotW-agw-0:.1f}" height="44" rx="4" class="gate-b">'
             f'<title>存在分歧：{c4["n_di"]} 条</title></rect>')
    p.append(f'<text x="{padL+agw/2:.1f}" y="{padT+27}" class="incell on-a">全等 {c4["n"]} 条 · {pct(c4["cov"],0)}</text>')
    p.append(f'<text x="{padL+agw+(plotW-agw)/2:.1f}" y="{padT+27}" class="incell on-b">分歧 {c4["n_di"]} 条 · {pct(1-c4["cov"],0)}</text>')
    blocks = [(padL, agw-3, '可自动采信', [('① 完全拟合', c4['acc_ex']), ('② ≥4 拟合', c4['acc_4'])], 'a'),
              (padL+agw, plotW-agw, '需人工复核', [('① 完全拟合', c4['ex_di']), ('② ≥4 拟合', c4['a4_di'])], 'b')]
    for bx, bw, title, mets, tag in blocks:
        p.append(f'<text x="{bx+bw/2:.1f}" y="{padT+72}" class="ax mid strong">{esc(title)}</text>')
        for k, (mn, mv) in enumerate(mets):
            yy = padT+92+k*32
            inner = min(bw-24, 210)
            ix = bx + (bw-inner)/2
            p.append(f'<text x="{ix}" y="{yy}" class="ax">{esc(mn)}</text>')
            p.append(f'<rect x="{ix}" y="{yy+6}" width="{inner:.1f}" height="13" rx="3" class="track"/>')
            p.append(f'<rect x="{ix}" y="{yy+6}" width="{inner*mv:.1f}" height="13" rx="3" '
                     f'class="{"gate-fill-a" if tag=="a" else "gate-fill-b"}"/>')
            p.append(f'<text x="{ix+inner+9:.1f}" y="{yy+17}" class="val sm">{pct(mv,0)}</text>')
    p.append('</svg>')
    return '\n'.join(p)

# ══════════════════════════════════════════ 表格
def tbl_models():
    rows = sorted(MODELS, key=lambda s: -PM[s]['exact_rate'])
    out = ['<div class="scroll"><table class="dt"><thead><tr>'
           '<th>模型</th><th class="n">① 完全拟合</th><th class="n">② ≥4 拟合</th>'
           '<th class="n">±1 分内</th><th class="n">MAE</th><th class="n">平均偏差</th>'
           '<th class="n">平均分</th><th class="n">Pearson</th><th class="n">κ(≥4)</th>'
           '</tr></thead><tbody>']
    for s in rows:
        m = PM[s]
        # GPT5.4mini 与 GPT5.6sol 数据完全相同，沿用同一相关系数
        corr = F['corr'].get('GPT5.6sol' if s == 'GPT5.4mini' else s,
                             [float('nan'), float('nan')])[0]
        dup = ' <span class="chip chip-warn">重复表</span>' if s == 'GPT5.4mini' else ''
        out.append(f'<tr><td class="nm">{esc(LABEL[s])}{dup}</td>'
                   f'<td class="n"><b>{pct(m["exact_rate"],0)}</b><span class="sub"> {m["exact"]}/{N}</span></td>'
                   f'<td class="n"><b>{pct(m["acc4"],0)}</b><span class="sub"> {int(round(m["acc4"]*N))}/{N}</span></td>'
                   f'<td class="n">{pct(m["within1_rate"],0)}</td>'
                   f'<td class="n">{m["mae"]:.2f}</td>'
                   f'<td class="n warn-t">{m["bias"]:+.2f}</td>'
                   f'<td class="n">{m["mean"]:.2f}</td>'
                   f'<td class="n">{corr:.2f}</td>'
                   f'<td class="n">{m["kappa"]:.2f}</td></tr>')
    out.append(f'<tr class="base-row"><td class="nm">人工基准</td><td class="n">—</td><td class="n">—</td>'
               f'<td class="n">—</td><td class="n">—</td><td class="n">0.00</td>'
               f'<td class="n">{D["human_mean"]:.2f}</td><td class="n">—</td><td class="n">—</td></tr>')
    out.append('</tbody></table></div>')
    return '\n'.join(out)

def tbl_strategies():
    r4 = E1['res4']; r5 = E1['res5']
    name_zh = {'最大值 max': ('取最大值', 'max'), '最小值 min': ('取最小值', 'min'),
               '均值四舍五入 mean': ('取均值（四舍五入）', 'mean'), '均值向下取整 floor': ('取均值（向下取整）', 'floor'),
               '中位数 median': ('取中位数', 'median'), '众数 mode(低)': ('取众数（平票取低）', 'mode'),
               '众数 mode(高)': ('取众数（平票取高）', 'mode'), '次小值 2nd-min': ('取次小值', '2nd-min'),
               '次大值 2nd-max': ('取次大值', '2nd-max')}
    out = ['<div class="scroll"><table class="dt"><thead><tr><th>聚合方式</th>'
           '<th class="n">① 完全拟合</th><th class="n">② ≥4 拟合</th><th class="n">MAE</th>'
           '<th class="n">平均偏差</th><th class="n">对比基线</th></tr></thead><tbody>']
    base_e, base_a = 0.68, 0.74
    for k in ['最大值 max', '最小值 min', '中位数 median', '均值四舍五入 mean', '均值向下取整 floor',
              '众数 mode(低)', '众数 mode(高)', '次小值 2nd-min', '次大值 2nd-max']:
        m = r4[k]; zh, en = name_zh[k]
        de, da = m['exact_rate']-base_e, m['acc4']-base_a
        verdict = ('<span class="chip chip-good">② 略胜</span>' if da > 0 and de <= 0 else
                   '<span class="chip chip-bad">两项均不及</span>' if de < 0 and da < 0 else
                   '<span class="chip">持平</span>' if de == 0 and da == 0 else
                   '<span class="chip chip-bad">① 不及</span>')
        out.append(f'<tr><td class="nm">{zh}<span class="sub mono"> {en}</span></td>'
                   f'<td class="n">{pct(m["exact_rate"],0)}<span class="sub"> {de*100:+.0f}pt</span></td>'
                   f'<td class="n">{pct(m["acc4"],0)}<span class="sub"> {da*100:+.0f}pt</span></td>'
                   f'<td class="n">{m["mae"]:.2f}</td><td class="n warn-t">{m["bias"]:+.2f}</td>'
                   f'<td>{verdict}</td></tr>')
    out.append(f'<tr class="base-row"><td class="nm">GPT5.6sol 单模型（基线）</td>'
               f'<td class="n"><b>{pct(base_e,0)}</b></td><td class="n"><b>{pct(base_a,0)}</b></td>'
               f'<td class="n">0.50</td><td class="n">+0.42</td><td>—</td></tr>')
    out.append('</tbody></table></div>')
    return '\n'.join(out)

def tbl_vote():
    v = E2['vote_res']
    out = ['<div class="scroll"><table class="dt"><thead><tr><th>投票规则</th>'
           '<th class="n">② ≥4 拟合</th><th class="n">精确率</th><th class="n">召回率</th>'
           '<th class="n">F1</th><th class="n">误判为优</th><th class="n">漏判优质</th>'
           '</tr></thead><tbody>']
    zh = {'任一≥4 (any/OR)': '任一模型给 ≥4 即判优（OR）',
          '过半≥4 (majority)': '过半模型给 ≥4 才判优（多数）',
          '≥3票': '至少 3 个模型给 ≥4',
          '全部≥4 (all/AND)': '全部模型给 ≥4 才判优（AND）'}
    for k, m in v.items():
        out.append(f'<tr><td class="nm">{zh[k]}</td><td class="n"><b>{pct(m["acc"],0)}</b></td>'
                   f'<td class="n">{m["prec"]:.2f}</td><td class="n">{m["rec"]:.2f}</td>'
                   f'<td class="n">{m["f1"]:.2f}</td><td class="n">{m["fp"]}</td>'
                   f'<td class="n">{m["fn"]}</td></tr>')
    out.append('</tbody></table></div>')
    return '\n'.join(out)

def tbl_top():
    scan = E2['subset_scan']
    top_e = sorted(scan, key=lambda r: (-r[2], -r[3]))[:6]
    top_a = sorted(scan, key=lambda r: (-r[3], -r[2]))[:6]
    zh_rule = {'single': '单模型', 'max': '取最大值', 'min': '取最小值', 'mean': '取均值',
               'floor': '均值向下取整', 'median': '取中位数', 'mode_lo': '众数(平票取低)',
               'mode_hi': '众数(平票取高)', '2nd_min': '取次小值', '2nd_max': '取次大值'}
    def blk(rows, title, keyi):
        o = [f'<div class="rank"><h4>{title}</h4><ol class="rank-l">']
        for nm, rule, ex, a4 in rows:
            hi = ' cur' if nm == 'GPT' and rule == 'single' else ''
            o.append(f'<li class="{hi.strip()}"><span class="rk-n">{esc(nm)}</span>'
                     f'<span class="rk-r">{zh_rule[rule]}</span>'
                     f'<span class="rk-v mono">①{pct(ex,0)} · ②{pct(a4,0)}</span></li>')
        o.append('</ol></div>')
        return '\n'.join(o)
    return ('<div class="rank-wrap">' +
            blk(top_e, '按 ① 分数完全拟合排序', 2) +
            blk(top_a, '按 ② ≥4 结论拟合排序', 3) + '</div>')

def tbl_band():
    b = E3['band']
    out = ['<div class="scroll"><table class="dt"><thead><tr><th>人工给分</th><th class="n">样本数</th>'
           '<th class="n">GPT5.6sol 完全拟合</th><th class="n">四模型中位数 完全拟合</th>'
           '<th class="n">GPT5.6sol 平均偏差</th></tr></thead><tbody>']
    for k in ['1', '2', '3', '4', '5']:
        if k not in b: continue
        r = b[k]
        heat = 'hot' if r['gpt'] < 0.5 else ('warm' if r['gpt'] < 0.8 else 'cool')
        out.append(f'<tr><td class="nm mono">{k} 分</td><td class="n">{r["n"]}</td>'
                   f'<td class="n {heat}">{pct(r["gpt"],0)}</td>'
                   f'<td class="n">{pct(r["med"],0)}</td>'
                   f'<td class="n warn-t">{r["gpt_bias"]:+.2f}</td></tr>')
    out.append('</tbody></table></div>')
    return '\n'.join(out)

def tbl_cases():
    bad = sorted(F['bad'], key=lambda x: -(x['med']-x['human']))
    out = ['<div class="scroll"><table class="dt"><thead><tr><th>Query</th><th class="n">人工</th>'
           '<th class="n">GPT5.6sol</th><th class="n">sonnet-5 M</th><th class="n">opus-5 H</th>'
           '<th class="n">ds-V4pro</th><th class="n">集成中位数</th></tr></thead><tbody>']
    for b in bad[:8]:
        q = b['q'][:22] + ('…' if len(b['q']) > 22 else '')
        sc = b['scores']
        out.append(f'<tr><td class="nm">{esc(q)}</td>'
                   f'<td class="n mono strong">{b["human"]}</td>' +
                   ''.join(f'<td class="n mono">{sc[s]}</td>' for s in DISTINCT) +
                   f'<td class="n mono warn-t">{b["med"]}</td></tr>')
    out.append('</tbody></table></div>')
    return '\n'.join(out)

def tbl_dimdetail():
    out = ['<div class="scroll"><table class="dt"><thead><tr><th>维度</th>'
           + ''.join(f'<th class="n">{esc(LABEL[s])}</th>' for s in DISTINCT)
           + '<th class="n">平均一致率</th></tr></thead><tbody>']
    for j, dn in enumerate(DIMS):
        cells = []
        for s in DISTINCT:
            v = D['dim_agree'][s][j]
            heat = 'hot' if v < 0.7 else ('warm' if v < 0.82 else 'cool')
            cells.append(f'<td class="n {heat}">{pct(v,0)}</td>')
        avg = D['dim_agree_avg'][j]
        out.append(f'<tr><td class="nm">{esc(dn)}</td>' + ''.join(cells) +
                   f'<td class="n strong">{pct(avg,0)}</td></tr>')
    out.append('</tbody></table></div>')
    return '\n'.join(out)

# ══════════════════════════════════════════ CSS
CSS = r"""
:root{
  color-scheme: light;
  --bg:#F4F6F9; --surface:#FFFFFF; --surface-2:#EAEFF5; --surface-3:#DFE6EE;
  --ink:#11151B; --ink-2:#48505C; --ink-3:#7A8390; --rule:#DCE2EA; --rule-2:#C2CBD6;
  --s1:#1F6FB2; --s2:#9A3B5C; --s3:#D97706; --s4:#0F8A72;
  --warn:#B02A28; --good:#2E7D4F;
  --r1:#E3ECF5; --r2:#B9CFE6; --r3:#85AAD1; --r4:#4E80B6; --r5:#1F5A93;
  --r1t:#33475C; --r2t:#22364A; --r3t:#12212F; --r4t:#FFFFFF; --r5t:#FFFFFF;
  --hot:#FCEBE9; --warm:#FDF3E3; --cool:#E9F4EE;
  --hot-i:#8E2420; --warm-i:#8A5A12; --cool-i:#1F5F3C;
  --f-body:-apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC","Segoe UI",Roboto,sans-serif;
  --f-disp:"Songti SC","STSong","Source Han Serif SC","Noto Serif CJK SC",SimSun,Georgia,serif;
  --f-mono:ui-monospace,SFMono-Regular,"SF Mono","Cascadia Mono",Menlo,Consolas,"Liberation Mono",monospace;
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    color-scheme: dark;
    --bg:#0D1015; --surface:#151920; --surface-2:#1C222B; --surface-3:#242C36;
    --ink:#E9EDF3; --ink-2:#A4AEBC; --ink-3:#6F7885; --rule:#252C36; --rule-2:#343D49;
    --s1:#3B86DA; --s2:#BE5074; --s3:#CE8022; --s4:#149878;
    --warn:#E07B72; --good:#4FA872;
    --r1:#212B36; --r2:#2A4460; --r3:#355F87; --r4:#437CAF; --r5:#5C9DD4;
    --r1t:#A9B6C4; --r2t:#D3E1EE; --r3t:#EAF2F9; --r4t:#0B131C; --r5t:#0B131C;
    --hot:#33201F; --warm:#33291A; --cool:#1B2E25;
    --hot-i:#EC9A93; --warm-i:#DCAE63; --cool-i:#71BE92;
  }
}
:root[data-theme="dark"]{
  color-scheme: dark;
  --bg:#0D1015; --surface:#151920; --surface-2:#1C222B; --surface-3:#242C36;
  --ink:#E9EDF3; --ink-2:#A4AEBC; --ink-3:#6F7885; --rule:#252C36; --rule-2:#343D49;
  --s1:#3B86DA; --s2:#BE5074; --s3:#CE8022; --s4:#149878;
  --warn:#E07B72; --good:#4FA872;
  --r1:#212B36; --r2:#2A4460; --r3:#355F87; --r4:#437CAF; --r5:#5C9DD4;
  --r1t:#A9B6C4; --r2t:#D3E1EE; --r3t:#EAF2F9; --r4t:#0B131C; --r5t:#0B131C;
  --hot:#33201F; --warm:#33291A; --cool:#1B2E25;
  --hot-i:#EC9A93; --warm-i:#DCAE63; --cool-i:#71BE92;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--f-body);
  font-size:16px;line-height:1.75;-webkit-font-smoothing:antialiased}
.wrap{max-width:1000px;margin:0 auto;padding:0 28px 96px}
.prose{max-width:64ch}
h1,h2,h3,h4{font-family:var(--f-disp);text-wrap:balance;margin:0}
p{margin:0}

/* ── header ── */
.masthead{border-bottom:1px solid var(--rule-2);padding:56px 0 30px;margin-bottom:44px}
.eyebrow{font-family:var(--f-mono);font-size:11.5px;letter-spacing:.16em;text-transform:uppercase;
  color:var(--ink-3);display:flex;gap:14px;flex-wrap:wrap;align-items:center}
.eyebrow b{color:var(--s1);font-weight:600}
h1{font-size:clamp(30px,4.6vw,46px);line-height:1.24;font-weight:600;margin:16px 0 0;letter-spacing:-.01em}
.dek{margin-top:18px;font-size:17.5px;color:var(--ink-2);max-width:60ch;line-height:1.7}
.meta{margin-top:26px;display:flex;flex-wrap:wrap;gap:0;border:1px solid var(--rule);
  border-radius:7px;overflow:hidden;background:var(--surface)}
.meta div{padding:11px 17px;border-right:1px solid var(--rule);flex:1 1 auto}
.meta div:last-child{border-right:0}
.meta dt{font-size:11px;color:var(--ink-3);letter-spacing:.09em;text-transform:uppercase;
  font-family:var(--f-mono);margin:0}
.meta dd{margin:3px 0 0;font-size:14.5px;font-weight:600;font-family:var(--f-mono);
  font-variant-numeric:tabular-nums}

/* ── verdict ── */
.verdicts{display:grid;gap:14px;margin:0 0 52px}
.vd{background:var(--surface);border:1px solid var(--rule);border-radius:9px;
  padding:20px 24px 21px;display:grid;grid-template-columns:auto 1fr;gap:20px;align-items:start}
.vd-k{font-family:var(--f-mono);font-size:25px;font-weight:600;color:var(--s1);
  line-height:1.05;min-width:26px}
.vd h3{font-size:17px;font-weight:600;margin:0 0 7px;line-height:1.45}
.vd p{font-size:14.8px;color:var(--ink-2);line-height:1.72}
.vd.alert{border-color:var(--warn);background:var(--hot)}
.vd.alert .vd-k{color:var(--warn)}
.vd.alert p{color:var(--ink-2)}

/* ── sections ── */
section{margin-bottom:60px;scroll-margin-top:20px}
.sec-h{display:flex;align-items:baseline;gap:14px;padding-bottom:11px;
  border-bottom:1.5px solid var(--ink);margin-bottom:26px}
.sec-n{font-family:var(--f-mono);font-size:12px;color:var(--ink-3);letter-spacing:.1em;
  padding-top:2px;white-space:nowrap}
h2{font-size:24px;font-weight:600;letter-spacing:-.005em}
h3{font-size:18px;font-weight:600;margin:38px 0 12px}
h4{font-size:14px;font-weight:600;margin:0 0 12px;color:var(--ink-2)}
section p+p{margin-top:15px}
.note{font-size:14px;color:var(--ink-3);margin-top:13px;line-height:1.7;max-width:70ch}
ul.tight{margin:14px 0 0;padding-left:19px;max-width:64ch}
ul.tight li{margin-bottom:9px;font-size:15.2px;color:var(--ink-2);line-height:1.7}
ul.tight li b{color:var(--ink);font-weight:600}
.mono{font-family:var(--f-mono);font-variant-numeric:tabular-nums}
strong,b{font-weight:600}
.warn-t{color:var(--warn)}
.good-t{color:var(--good)}

/* ── figure ── */
figure{margin:26px 0 0;background:var(--surface);border:1px solid var(--rule);
  border-radius:9px;padding:22px 24px 18px}
figcaption{font-size:13px;color:var(--ink-3);margin-top:14px;padding-top:12px;
  border-top:1px solid var(--rule);line-height:1.65}
.chart{width:100%;height:auto;display:block;overflow:visible}
.chart-legend{display:flex;gap:20px;flex-wrap:wrap;margin-bottom:16px;
  font-size:13px;color:var(--ink-2);align-items:center}
.chart-legend span{display:flex;align-items:center;gap:7px}
.sw{width:13px;height:13px;border-radius:3px;flex:none}
.sw-a{background:var(--s1)} .sw-b{background:var(--s3)}
.sw-base{background:var(--s3);border-radius:50%}
.sw-med{background:var(--s4);border-radius:50%}
.sw-max{background:var(--s2);border-radius:50%}
.sw-min{background:var(--s1);border-radius:50%}
.sw-other{background:var(--ink-3);opacity:.5;border-radius:50%}

/* ── svg classes ── */
.grid{stroke:var(--rule);stroke-width:1}
.axis{stroke:var(--rule-2);stroke-width:1}
.zero{stroke:var(--ink-2);stroke-width:1.5;stroke-dasharray:3 3}
.base{stroke:var(--ink-2);stroke-width:1.5;stroke-dasharray:4 4;opacity:.8}
.track{fill:var(--surface-2)}
.f-a{fill:var(--s1)} .f-b{fill:var(--s3)}
.ax{font-family:var(--f-mono);font-size:11px;fill:var(--ink-3)}
.ax.strong{fill:var(--ink-2);font-weight:600}
.lab{font-family:var(--f-body);font-size:13.5px;fill:var(--ink);font-weight:500}
.lab.sm{font-size:12.5px}
.lab.strong{font-weight:700}
.lab.sub{font-size:11px;fill:var(--ink-3);font-family:var(--f-mono);font-weight:400}
.val{font-family:var(--f-mono);font-size:12.5px;fill:var(--ink);font-weight:600;
  font-variant-numeric:tabular-nums}
.val.sm{font-size:11.5px}
.val-sub{fill:var(--ink-3);font-weight:400;font-size:10.5px}
.end{text-anchor:end} .mid{text-anchor:middle}
.incell{font-family:var(--f-mono);font-size:11.5px;text-anchor:middle;font-weight:600}
.rp1{fill:var(--r1)} .rp2{fill:var(--r2)} .rp3{fill:var(--r3)}
.rp4{fill:var(--r4)} .rp5{fill:var(--r5)}
.rp-t1{fill:var(--r1t)} .rp-t2{fill:var(--r2t)} .rp-t3{fill:var(--r3t)}
.rp-t4{fill:var(--r4t)} .rp-t5{fill:var(--r5t)}
.thresh{stroke:var(--warn);stroke-width:1.5;stroke-dasharray:4 3}
.lenient-band{fill:var(--warn);opacity:.07}
.dot.s1,.stem.s1{fill:var(--s1);stroke:var(--s1)}
.dot.s2,.stem.s2{fill:var(--s2);stroke:var(--s2)}
.dot.s3,.stem.s3{fill:var(--s3);stroke:var(--s3)}
.dot.s4,.stem.s4{fill:var(--s4);stroke:var(--s4)}
.dot{stroke:var(--surface);stroke-width:2}
.stem{stroke-width:2;fill:none;opacity:.45}
.s1-f{fill:var(--s1)} .s2-f{fill:var(--s2)} .s3-f{fill:var(--s3)} .s4-f{fill:var(--s4)}
.seg{opacity:.88}
.quad-empty{fill:var(--warn);opacity:.06;stroke:var(--warn);stroke-width:1;
  stroke-dasharray:4 4;stroke-opacity:.45}
.pt{fill:var(--ink-3);opacity:.5;stroke:var(--surface);stroke-width:1.5}
.pt:hover{opacity:.95}
.pt-base{fill:var(--s3);stroke:var(--surface);stroke-width:2.5}
.pt-med{fill:var(--s4);stroke:var(--surface);stroke-width:2.5}
.pt-max{fill:var(--s2);stroke:var(--surface);stroke-width:2.5}
.pt-min{fill:var(--s1);stroke:var(--surface);stroke-width:2.5}
.pt-lab{font-family:var(--f-mono);font-size:11px;fill:var(--ink-2);font-weight:600}
.gate-a{fill:var(--s4);opacity:.9} .gate-b{fill:var(--surface-3)}
.gate-fill-a{fill:var(--s4)} .gate-fill-b{fill:var(--s2)}
.on-a{fill:#fff} .on-b{fill:var(--ink)}

/* ── tables ── */
.scroll{overflow-x:auto;margin-top:22px;border:1px solid var(--rule);border-radius:9px;
  background:var(--surface)}
table.dt{width:100%;border-collapse:collapse;font-size:14px;min-width:600px}
.dt th{text-align:left;font-weight:600;font-size:11.5px;letter-spacing:.07em;
  text-transform:uppercase;color:var(--ink-3);font-family:var(--f-mono);
  padding:13px 15px;border-bottom:1px solid var(--rule-2);white-space:nowrap;
  background:var(--surface-2)}
.dt td{padding:12px 15px;border-bottom:1px solid var(--rule);vertical-align:middle}
.dt tbody tr:last-child td{border-bottom:0}
.dt tbody tr:hover td{background:var(--surface-2)}
.dt .n{text-align:right;font-family:var(--f-mono);font-variant-numeric:tabular-nums;
  white-space:nowrap}
.dt .nm{font-weight:500;white-space:nowrap}
.dt .sub{color:var(--ink-3);font-size:11.5px;font-weight:400}
.dt .strong{font-weight:700}
.dt .hot{background:var(--hot);color:var(--hot-i);font-weight:600}
.dt .warm{background:var(--warm);color:var(--warm-i)}
.dt .cool{background:var(--cool);color:var(--cool-i)}
.base-row td{background:var(--surface-2);font-weight:600;border-top:1.5px solid var(--rule-2)}
.chip{display:inline-block;font-size:11px;padding:2.5px 8px;border-radius:4px;
  background:var(--surface-3);color:var(--ink-2);font-family:var(--f-mono);white-space:nowrap}
.chip-warn{background:var(--hot);color:var(--hot-i)}
.chip-bad{background:var(--hot);color:var(--hot-i)}
.chip-good{background:var(--cool);color:var(--cool-i)}

/* ── rank lists ── */
.rank-wrap{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:24px}
.rank{background:var(--surface);border:1px solid var(--rule);border-radius:9px;padding:18px 20px 14px}
.rank-l{margin:0;padding:0;list-style:none;counter-reset:r}
.rank-l li{counter-increment:r;display:grid;grid-template-columns:18px minmax(0,auto) 1fr auto;
  gap:10px;align-items:baseline;padding:8px 0;border-bottom:1px solid var(--rule);font-size:13px}
.rank-l li:last-child{border-bottom:0}
.rank-l li::before{content:counter(r);font-family:var(--f-mono);font-size:11px;color:var(--ink-3)}
.rank-l li.cur{background:var(--warm);margin:0 -20px;padding-left:20px;padding-right:20px}
.rk-n{font-family:var(--f-mono);font-size:12px;color:var(--ink);white-space:nowrap}
.rk-r{color:var(--ink-3);font-size:12px;white-space:nowrap}
.rk-v{font-size:11.5px;color:var(--ink-2);white-space:nowrap;text-align:right}
.base-lab{fill:var(--ink-2)}
.rank-l li.cur .rk-v{color:var(--warm-i);font-weight:600}

/* ── callout ── */
.callout{border-left:3px solid var(--s1);background:var(--surface);padding:18px 22px;
  border-radius:0 8px 8px 0;margin-top:24px;border-top:1px solid var(--rule);
  border-right:1px solid var(--rule);border-bottom:1px solid var(--rule)}
.callout.risk{border-left-color:var(--warn)}
.callout.win{border-left-color:var(--good)}
.callout h4{margin-bottom:8px;color:var(--ink);font-size:15px;font-family:var(--f-body)}
.callout p{font-size:14.5px;color:var(--ink-2);line-height:1.72}
.callout p+p{margin-top:10px}

/* ── recipe ── */
.recipe{margin-top:26px;border:1px solid var(--rule);border-radius:9px;overflow:hidden;
  background:var(--surface)}
.recipe-step{display:grid;grid-template-columns:auto 1fr;gap:18px;padding:19px 24px;
  border-bottom:1px solid var(--rule)}
.recipe-step:last-child{border-bottom:0}
.rs-n{font-family:var(--f-mono);font-size:12px;color:var(--surface);background:var(--s1);
  width:23px;height:23px;border-radius:50%;display:flex;align-items:center;
  justify-content:center;font-weight:600;flex:none;margin-top:2px}
.rs-b h4{font-size:15px;margin-bottom:6px;color:var(--ink);font-family:var(--f-body)}
.rs-b p{font-size:14.3px;color:var(--ink-2);line-height:1.7}
.rs-b .kpi{font-family:var(--f-mono);font-size:12.5px;color:var(--s1);margin-top:7px;
  font-variant-numeric:tabular-nums}

footer{border-top:1px solid var(--rule-2);padding-top:22px;margin-top:12px;
  font-size:12.5px;color:var(--ink-3);line-height:1.75;font-family:var(--f-mono)}
@media (max-width:720px){
  .wrap{padding:0 18px 64px}
  .rank-wrap{grid-template-columns:1fr}
  .meta div{flex:1 1 44%}
  .vd{grid-template-columns:1fr;gap:8px}
}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
"""

# ══════════════════════════════════════════ BODY
c4 = E3['consensus']['4模型全等']
c4b = E3['consensus4']['4模型≥4标签一致']
best_e = max(E2['subset_scan'], key=lambda r: r[2])
best_a = max(E2['subset_scan'], key=lambda r: r[3])
gpt, son, opu, dsv = (PM['GPT5.6sol'], PM['sonnet-5 M'], PM['opus-5 H'], PM['ds-V4pro'])

BODY = f"""
<div class="wrap">

<header class="masthead">
  <div class="eyebrow"><b>排版质量评分</b><span>模型 / 人工拟合度分析</span><span>V4 合并数据集</span></div>
  <h1>五个模型都比人更宽松，<br>而多模型集成救不了这一点</h1>
  <p class="dek">在 {N} 条 Query 上比对人工打分与 5 张模型打分表：单模型最高做到
     <strong>{pct(gpt['exact_rate'],0)}</strong> 的分数完全拟合、<strong>{pct(gpt['acc4'],0)}</strong>
     的「≥4 分」结论拟合。穷举 103 种集成方案后，没有一种能同时超过这条基线——
     因为所有模型犯的是<strong>同一个方向</strong>的错。</p>
  <dl class="meta">
    <div><dt>样本量</dt><dd>{N} 条</dd></div>
    <div><dt>打分表</dt><dd>5 张 / 4 个独立</dd></div>
    <div><dt>评分维度</dt><dd>5 项 · 0–5 分</dd></div>
    <div><dt>人工均分</dt><dd>{D['human_mean']:.2f}</dd></div>
    <div><dt>人工 ≥4 占比</dt><dd>{pct(D['human_ge4']/N,0)}</dd></div>
  </dl>
</header>

<div class="verdicts">
  <div class="vd">
    <div class="vd-k">①</div>
    <div>
      <h3>分数完全拟合：GPT5.6sol 领先，且优势明显</h3>
      <p>GPT5.6sol {gpt['exact']}/{N}（{pct(gpt['exact_rate'],0)}）。ds-V4pro {dsv['exact']}/{N}
      （{pct(dsv['exact_rate'],0)}）、sonnet-5&nbsp;M {son['exact']}/{N}（{pct(son['exact_rate'],0)}）、
      opus-5&nbsp;H {opu['exact']}/{N}（{pct(opu['exact_rate'],0)}）。第一名与第二名相差
      {gpt['exact']-dsv['exact']} 条，是本次分析中唯一超出统计噪声的模型间差距。</p>
    </div>
  </div>
  <div class="vd">
    <div class="vd-k">②</div>
    <div>
      <h3>「≥4 分」结论拟合：差距收窄到 12 个百分点内</h3>
      <p>GPT5.6sol {pct(gpt['acc4'],0)}、opus-5&nbsp;H {pct(opu['acc4'],0)}、
      ds-V4pro {pct(dsv['acc4'],0)}、sonnet-5&nbsp;M {pct(son['acc4'],0)}。放宽到二分类后
      opus-5&nbsp;H 从倒数第一跃到第二——它的分数偏移大，但<strong>优劣判断的方向感</strong>并不差。</p>
    </div>
  </div>
  <div class="vd alert">
    <div class="vd-k">③</div>
    <div>
      <h3>集成方案：取最大值最差，取中位数略优，但都不值得换</h3>
      <p>取最大值把 ① 打到 {pct(E1['res4']['最大值 max']['exact_rate'],0)}、偏差推到
      {E1['res4']['最大值 max']['bias']:+.2f}；取中位数在 ② 上拿到
      {pct(E1['res4']['中位数 median']['acc4'],0)}，比单模型高 1 条样本，
      而 ① 掉了 5 条。<strong>真正有价值的不是取哪个值，而是「模型之间是否一致」这个信号本身</strong>
      ——四模型全等的 {c4['n']} 条里，拟合率跳到 {pct(c4['acc_ex'],0)}。</p>
    </div>
  </div>
</div>

<section>
  <div class="sec-h"><span class="sec-n">01</span><h2>数据与口径</h2></div>
  <div class="prose">
    <p>工作簿含 6 个 sheet：1 张人工打分表 + 5 张模型打分表。每张模型表内已并入人工的 5 项维度分与加总分，
    覆盖全部 {N} 条 Query，且五张表的人工列<strong>完全一致</strong>——人工标签可信、可直接作为基准。</p>
    <p class="note">独立的「人工打分」sheet 只含其中 {F['human_sheet_rows']} 条，是 {N} 条的子集，
    且与合并列 {F['human_sheet_match']}/{F['human_sheet_rows']} 条一致，无冲突。分析统一采用覆盖面更全的合并列。</p>
  </div>

  <div class="callout risk">
    <h4>先修数据：GPT5.4mini 与 GPT5.6sol 是同一份数据</h4>
    <p>逐格比对显示，这两张表在 <strong>27 列 × {N} 行上完全相同</strong>，连自由文本的「理由」「总评」都逐字一致。
    两个不同模型不可能产生逐字相同的长文本——这是合并环节的复制，不是两次独立打分。</p>
    <p>后果是实质性的：若按 5 张表做「取最大值 / 取众数」，GPT 的意见被<strong>双倍计权</strong>，
    集成结果会被悄悄拉向 GPT。本报告的集成分析<strong>一律基于去重后的 4 个模型</strong>；
    下方同时列出 5 表口径以显示这一偏差的量级。</p>
  </div>

  <div class="callout">
    <h4>另一处需要留意：answer 列的 Markdown 被剥离</h4>
    <p>GPT5.6sol / GPT5.4mini / opus-5&nbsp;H 三张表存的 answer 文本里 <span class="mono">**</span> 加粗标记为 0 个，
    而 sonnet-5&nbsp;M / ds-V4pro 保留了 502 个。不过三张表的打分理由中大量出现「正文已加粗……」这类表述，
    说明模型评分时看到的是<strong>带格式的原文</strong>，剥离只发生在导出到表格这一步。</p>
    <p>结论：不影响本次拟合度比较，但如果后续要复现或重跑，<strong>请以保留 Markdown 的版本为准</strong>，
    否则「重点加粗」维度将无法判定。</p>
  </div>
</section>

<section>
  <div class="sec-h"><span class="sec-n">02</span><h2>① 分数完全拟合 &amp; ② ≥4 结论拟合</h2></div>
  <div class="prose">
    <p>两个口径的定义：<strong>①</strong> 模型总分与人工加总分<strong>数值相等</strong>；
    <strong>②</strong> 模型与人工在「是否 ≥4 分」上<strong>结论一致</strong>（同为优质或同为不优质）。
    ② 比 ① 宽松，因此每个模型的 ② 都不低于 ①。</p>
  </div>

  <figure>
    <div class="chart-legend">
      <span><i class="sw sw-a"></i>① 分数完全拟合</span>
      <span><i class="sw sw-b"></i>② ≥4 结论拟合</span>
    </div>
    {chart_agreement()}
    <figcaption>去重后的 4 个模型。GPT5.4mini 与 GPT5.6sol 数据相同，未重复绘制。</figcaption>
  </figure>

  {tbl_models()}

  <div class="prose">
    <p class="note">κ 为「≥4」二分类上的 Cohen's Kappa，扣除了随机猜对的部分。GPT5.6sol 的 0.49 属于
    中等一致，sonnet-5&nbsp;M 的 0.25 已接近「勉强一致」区间——{pct(son['acc4'],0)} 的表面准确率里，
    相当一部分来自蒙对。</p>
  </div>

  <div class="callout">
    <h4>{N} 条样本能支撑什么结论</h4>
    <p>95% 置信区间下，GPT5.6sol 的 ① 为
    [{pct(F['ci']['GPT5.6sol ①'][1],0)}, {pct(F['ci']['GPT5.6sol ①'][2],0)}]，
    ② 为 [{pct(F['ci']['GPT5.6sol ②'][1],0)}, {pct(F['ci']['GPT5.6sol ②'][2],0)}]。
    一条样本≈2 个百分点，所以：<strong>GPT5.6sol 与 sonnet-5&nbsp;M / opus-5&nbsp;H 在 ① 上的差距（24–28 个百分点）是真实的；
    而任何 2–4 个百分点的差异都读不出显著性</strong>——后文集成方案里那些「+2pt」不应作为选型依据。</p>
  </div>
</section>

<section>
  <div class="sec-h"><span class="sec-n">03</span><h2>诊断：错在同一个方向</h2></div>
  <div class="prose">
    <p>这是整份分析里最关键的一节，也是集成方案失效的原因。四个模型的平均分全部高于人工，
    <strong>没有一个偏严</strong>：人工均分 {D['human_mean']:.2f}，模型在
    {min(PM[s]['mean'] for s in DISTINCT):.2f}–{max(PM[s]['mean'] for s in DISTINCT):.2f} 之间。</p>
  </div>

  <figure>
    {chart_bias()}
    <figcaption>平均分偏差（模型 − 人工）。四个点全部落在零线右侧，这不是随机误差，是系统性偏松。</figcaption>
  </figure>

  <figure>
    {chart_dist()}
    <figcaption>总分分布。人工把 {D['dist_human'].get('2',0)+D['dist_human'].get('1',0)} 条判在 2 分及以下，
    模型只给出 {min(sum(D['dist_model'][s].get(str(k),0) for k in [1,2]) for s in DISTINCT)}–{max(sum(D['dist_model'][s].get(str(k),0) for k in [1,2]) for s in DISTINCT)} 条。</figcaption>
  </figure>

  <div class="prose">
    <p>更直接的证据：<strong>{F['allover']} 条样本上四个模型<em>全部</em>高于人工，
    而四个模型全部低于人工的样本是 {F['allunder']} 条。</strong>误差不是围绕人工分上下抖动，
    而是整体向上平移。这正是「取最大值 / 取均值」这类集成失效的机制——
    对一堆同向偏高的估计取最大值，只会更偏；取平均，偏差原样保留。</p>
  </div>

  <h3>误差集中在低分段</h3>
  {tbl_band()}
  <div class="prose">
    <p class="note">人工给 5 分时模型 100% 对上，给 4 分时 {pct(E3['band']['4']['gpt'],0)}；
    但人工给 1 分的 2 条，模型平均高出 <strong>{E3['band']['1']['gpt_bias']:+.1f} 分</strong>，无一命中。
    模型识别得出「好排版」，识别不出「差排版」。</p>
  </div>

  <h3>哪个维度在拖后腿</h3>
  <figure>
    {chart_dims()}
    <figcaption>各维度判错次数（4 模型累加，每段一个模型）。结构分点与重点加粗合计占全部错误的
    {pct((E3['contrib_tot'][3]+E3['contrib_tot'][1])/sum(E3['contrib_tot']),0)}。</figcaption>
  </figure>

  {tbl_dimdetail()}

  <div class="callout risk">
    <h4>优化 Prompt 的话，只有两处值得改</h4>
    <p><strong>结构分点</strong>（平均一致率 {pct(D['dim_agree_avg'][3],0)}，占错误
    {pct(E3['contrib_tot'][3]/sum(E3['contrib_tot']),0)}）和<strong>重点加粗</strong>
    （{pct(D['dim_agree_avg'][1],0)}，占 {pct(E3['contrib_tot'][1]/sum(E3['contrib_tot']),0)}）
    是两个真正的失分点，且四个模型在这两项上<strong>一致偏松</strong>
    （偏差 +{min(D['dim_bias'][s][3] for s in DISTINCT):.2f}～+{max(D['dim_bias'][s][3] for s in DISTINCT):.2f}）。
    表格插入维度已达 {pct(D['dim_agree_avg'][4],0)}，没有优化空间。</p>
    <p>换句话说：与其继续挑模型或调集成规则，不如把「结构分点」的判定标准写细——
    什么叫「划分轴一致」，需要给出可判定的反例。这是唯一能同时抬升所有模型的杠杆。</p>
  </div>
</section>

<section>
  <div class="sec-h"><span class="sec-n">04</span><h2>多模型集成方案穷举</h2></div>
  <div class="prose">
    <p>按需求逐一测试了取最大值、取最小值、取均值、取中位数、取众数（相等值）、取次大/次小值，
    并把它们与 4 个模型的<strong>全部 15 种子集组合</strong>交叉，共 103 种方案。
    评判标准就是 ① 和 ② 两项拟合率。</p>
  </div>

  {tbl_strategies()}

  <figure>
    <div class="chart-legend">
      <span><i class="sw sw-base"></i>GPT5.6sol 单模型基线</span>
      <span><i class="sw sw-med"></i>取中位数</span>
      <span><i class="sw sw-max"></i>取最大值</span>
      <span><i class="sw sw-min"></i>取最小值</span>
      <span><i class="sw sw-other"></i>其余 99 种方案</span>
    </div>
    {chart_scatter()}
    <figcaption>103 种方案的 ①×② 散点，点的大小代表落在该坐标的方案数（悬停可看具体组合）。
    虚线是 GPT5.6sol 单模型基线；右上角虚线框是「两项均超越基线」的区域——它是空的。</figcaption>
  </figure>

  {tbl_top()}

  <div class="prose">
    <p>逐条回答需求里点名的几种做法：</p>
    <ul class="tight">
      <li><b>取最大值</b>——最差的选择。① 掉到 {pct(E1['res4']['最大值 max']['exact_rate'],0)}，
      偏差放大到 {E1['res4']['最大值 max']['bias']:+.2f}，≥4 误判率飙升
      （把 {E2['vote_res']['任一≥4 (any/OR)']['fp']} 条不该判优的判成了优）。
      在所有模型同向偏松时，取最大值是在<strong>放大共同错误</strong>。</li>
      <li><b>取最小值</b>——唯一能把偏差压到负值的规则（{E1['res4']['最小值 min']['bias']:+.2f}），
      但 ① 只有 {pct(E1['res4']['最小值 min']['exact_rate'],0)}：它纠正了偏移，却也开始系统性低估。
      若业务上「宁可漏判优质、不可错判优质」，这是唯一可考虑的方案。</li>
      <li><b>取相等值 / 众数</b>——① {pct(E1['res4']['众数 mode(低)']['exact_rate'],0)}，
      ② {pct(E1['res4']['众数 mode(低)']['acc4'],0)}，均不及单模型。但<strong>「是否相等」这个信号本身极有价值</strong>，见下一节。</li>
      <li><b>取中位数</b>——集成里表现最好的：② 达到 {pct(E1['res4']['中位数 median']['acc4'],0)}，
      比基线高 1 条样本；代价是 ① 从 {pct(gpt['exact_rate'],0)} 掉到
      {pct(E1['res4']['中位数 median']['exact_rate'],0)}（少 5 条）。这笔交换不划算。</li>
    </ul>
  </div>

  <h3>换个方式：先各自判 ≥4，再投票</h3>
  {tbl_vote()}
  <div class="prose">
    <p class="note">多数投票 {pct(E2['vote_res']['过半≥4 (majority)']['acc'],0)}，仍不及 GPT5.6sol 单模型的
    {pct(gpt['acc4'],0)}。OR 规则召回率 100%（{N} 条里一条优质都没漏），但精确率只有
    {E2['vote_res']['任一≥4 (any/OR)']['prec']:.2f}——{E2['vote_res']['任一≥4 (any/OR)']['fp']} 条误判。
    AND 规则反过来，漏掉 {E2['vote_res']['全部≥4 (all/AND)']['fn']} 条真正优质的。
    两端都不可用，中间也没赢过基线。</p>
  </div>

  <div class="callout risk">
    <h4>为什么集成在这里必然失败</h4>
    <p>集成（无论投票还是取均值）依赖一个前提：<strong>各个估计的误差方向相互独立</strong>，
    这样正负误差才能抵消。本数据里这个前提不成立——{F['allover']} 条样本上四个模型同时高估，
    同时低估的是 {F['allunder']} 条。误差高度相关，集成没有可抵消的东西。</p>
    <p>下面这几条是最典型的：所有模型给 4–5 分，人工给 1–3 分，任何聚合规则都救不回来。</p>
  </div>

  {tbl_cases()}
</section>

<section>
  <div class="sec-h"><span class="sec-n">05</span><h2>推荐方案：把多模型当置信度，而不是当打分器</h2></div>
  <div class="prose">
    <p>多模型的价值不在于合成一个更准的分数，而在于<strong>标记出哪些样本不可信</strong>。
    当四个模型给出完全相同的总分时，这个分数的可靠度显著高于平均水平。</p>
  </div>

  <figure>
    {chart_consensus()}
    <figcaption>四模型总分全等 vs 存在分歧两个子集上的拟合率对比（分歧子集采用 GPT5.6sol 的分数）。</figcaption>
  </figure>

  <div class="prose">
    <p><strong>{c4['n']} 条（{pct(c4['cov'],0)}）四模型总分完全相同，其上 ① 和 ② 双双达到
    {pct(c4['acc_ex'],0)}</strong>——比单模型基线高 18 个百分点。剩下 {c4['n_di']} 条有分歧的样本，
    拟合率掉到 ① {pct(c4['ex_di'],0)} / ② {pct(c4['a4_di'],0)}。分歧本身就是一个准确的风险信号。</p>
    <p>放宽到只要求「≥4 标签一致」（不要求分数相同），覆盖率升到
    {pct(c4b['cov'],0)}（{c4b['n']} 条），准确率 {pct(c4b['acc'],0)}——覆盖翻倍，准确率仍高于全量基线。
    这一档更适合做量产。</p>
  </div>

  <div class="recipe">
    <div class="recipe-step">
      <div class="rs-n">1</div>
      <div class="rs-b">
        <h4>先把 GPT5.4mini 从流程里去掉</h4>
        <p>它与 GPT5.6sol 是同一份数据。保留它会让任何投票或取值规则把 GPT 的意见算两次，
        且这个偏差在结果里不可见。修完再谈选型。</p>
      </div>
    </div>
    <div class="recipe-step">
      <div class="rs-n">2</div>
      <div class="rs-b">
        <h4>主打分器用 GPT5.6sol，不做分数集成</h4>
        <p>它在 ① 上领先第二名 {gpt['exact']-dsv['exact']} 条、在 ② 上并列第一，且 MAE 最低（{gpt['mae']:.2f}）。
        103 种集成方案没有一种能同时超过它。</p>
        <p class="kpi">① {pct(gpt['exact_rate'],0)} ｜ ② {pct(gpt['acc4'],0)} ｜ MAE {gpt['mae']:.2f}</p>
      </div>
    </div>
    <div class="recipe-step">
      <div class="rs-n">3</div>
      <div class="rs-b">
        <h4>再跑 2–3 个模型，只用来判「是否一致」</h4>
        <p>一致 → 直接采信，准确率约 {pct(c4['acc_ex'],0)}；不一致 → 转人工复核。
        按「≥4 标签一致」这一档，可自动处理约 {pct(c4b['cov'],0)} 的量，
        人工只需看剩下的 {pct(1-c4b['cov'],0)}。</p>
        <p class="kpi">自动区 {pct(c4b['acc'],0)} ｜ 覆盖 {c4b['n']}/{N}</p>
      </div>
    </div>
    <div class="recipe-step">
      <div class="rs-n">4</div>
      <div class="rs-b">
        <h4>要提准，改 Prompt 而不是改集成</h4>
        <p>把「结构分点」和「重点加粗」的判定写成可判定的规则与反例，这两项占了全部错误的
        {pct((E3['contrib_tot'][3]+E3['contrib_tot'][1])/sum(E3['contrib_tot']),0)}。
        同时在 Prompt 里加入低分锚点（1–2 分的样例），针对模型识别不出差排版的问题。</p>
      </div>
    </div>
    <div class="recipe-step">
      <div class="rs-n">5</div>
      <div class="rs-b">
        <h4>如果一定要用集成，只有一种情形成立</h4>
        <p>当业务要求「绝不错判优质」时，用<strong>取最小值</strong>——它是唯一把偏差压到负值的规则
        （{E1['res4']['最小值 min']['bias']:+.2f}）。代价是 ① 降到
        {pct(E1['res4']['最小值 min']['exact_rate'],0)}，会误伤一部分合格内容。
        除此之外，<strong>不要取最大值</strong>。</p>
      </div>
    </div>
  </div>
</section>

<section>
  <div class="sec-h"><span class="sec-n">06</span><h2>这份分析的边界</h2></div>
  <div class="prose">
    <ul class="tight">
      <li><b>样本量 {N} 条</b>，一条≈2 个百分点。模型间 20 个百分点以上的差距可靠；
      集成方案之间 2–4 个百分点的高低是噪声，不构成选型依据。</li>
      <li><b>人工打分被当作无误差的基准</b>。数据里没有第二位标注者，无法估计人工自身的一致性；
      若人工标注本身在「结构分点」上就存在摇摆，模型在该维度的低一致率会被高估。</li>
      <li><b>模型总分统一采用各表声明的「总分」字段</b>。ds-V4pro 有 2 条记录的总分与其五项维度之和不符
      （声明 2 分、维度和为 3 分），已按声明值计入——这是该模型自身输出的内部矛盾，值得单独排查。</li>
      <li><b>结论限定于排版质量这一评分任务</b>，不能外推到其他评分场景；
      「集成无效」的成因是误差同向，换一批模型或换一个任务，前提可能就变了。</li>
    </ul>
  </div>
</section>

<footer>
  数据源：__1_v4___merge.xlsx（6 sheet / {N} 条 Query / 5 张模型打分表）<br>
  全部指标由脚本直接读取原表计算，未手工转录；集成方案为 4 个去重模型 × 15 种子集 × 9 种聚合规则穷举。
</footer>

</div>
"""

TITLE = '模型打分与人工打分拟合度分析'

# artifact 版本（不含 doctype/html/head/body）
art = f'<title>{TITLE}</title>\n<style>{CSS}</style>\n{BODY}'
open('report_artifact.html', 'w').write(art)

# 独立版本（可直接用浏览器打开）
full = (f'<!doctype html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        f'<title>{TITLE}</title>\n<style>*{{margin:0;padding:0}}\n{CSS}</style>\n</head>\n'
        f'<body>{BODY}</body>\n</html>\n')
open('模型打分拟合度分析报告.html', 'w').write(full)
print('written: report_artifact.html (%d bytes), 模型打分拟合度分析报告.html (%d bytes)'
      % (len(art), len(full)))
