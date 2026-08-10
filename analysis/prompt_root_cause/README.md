# Prompt 根因诊断脚本

定位「模型打分为何偏离人工」的根本原因，产出见 [`prompts/README.md`](../../prompts/README.md)。

依赖：`openpyxl`。原始数据 `__1_v4___merge.xlsx` 未纳入版本库，需自行提供路径。

```bash
export XLSX=/path/to/__1_v4___merge.xlsx
for s in scripts/*.py; do python3 "$s"; done
```

| 脚本 | 作用 | 关键结论 |
|---|---|---|
| `10_error_direction.py` | 分维度偏松/偏严计数；「不适用」使用率与白送分率 | 偏松 139 : 偏严 57；不适用不是主因（错用率仅 10–13%） |
| `11_leniency_cases.py` | 四模型一致偏松的具体样本 + 模型理由 | 结构分点 9 条全模型偏松，集中在留出样本 |
| `12_boilerplate_and_baserate.py` | 理由模板复用率；人工 vs 模型判 1 基准率 | GPT 结构分点理由模板复用率 46% |
| `13_calibration_vs_human.py` | Prompt 内校准示例逐条对照人工真值 | 63 条断言中 60 条一致（95%），示例本身没写错 |
| `14_named_vs_heldout.py` | 点名样本 vs 未点名样本的表现落差 | **主因**：GPT 92% → 42%，落差 51pt |
| `15_title_bold_patterns.py` | 分点标题/重点加粗的留出集失败形态 | 流程功能标签、Query 原词加粗 |
| `16_bold_threshold_test.py` | 检验「加粗覆盖度」阈值是否成立 | **否定结果**：40% vs 50%，属噪声，未采纳该规则 |
| `17_gate_validation.py` | 8 条新门槛的触发精确率与预期增益 | 触发 22 对，误伤 0；留出集 ① +12～33pt |
| `18_consistency_audit.py` | 门槛 vs 保留示例的矛盾检查；残余误差构成 | 0 处矛盾；偏松 139→70，偏松:偏严 2.4:1→1.2:1 |
| `18b_residual_review.py` | 残余误差中「四模型一致但与人工相反」的部分 | 仅 6 处（占 5%）——残余主要是模型间分歧，非规则缺口 |
| `19_replay_harness.py` | **新样本验证工具**，含纪律指标（门槛点名率/套话率/模板复用率） | 基线：点名门槛 0%，GPT 套话 14.4%、模板复用 39.2% |

注：`17_gate_validation.py` 中的门槛触发样本清单由人工判读 Answer 形态得出，
其效果估计是**同批数据上的上界**，需用新样本复核。
