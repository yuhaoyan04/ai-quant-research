"""Keep one concise final project report and an explicit frozen strategy capsule."""
import json,os,subprocess
import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from final_replay_v78 import B,save


def main():
    require(not (B/'delivery_release.json').exists(),'Final publication sealed')
    a=json.loads((B/'analysis_acceptance.json').read_text());require(a['status']=='PASS' and len(a['rows'])==4,'Final results incomplete')
    parent=ROOT/'data/processed/a_share_remaining_audit_v77/publication';original=(parent/'PROJECT.md').read_text();text=original
    text=text.replace('# A股截面选股：当前确定方案','# A股截面选股：审计后封板方案')
    text=text.replace('只维护当前采用的完整策略；新实验通过升级门槛后才替换对应设置。数据、模型和历史保留期成绩保持封板，本轮没有新增2025–2026评估。','策略、数据与四个模型先冻结，再按用户授权重放历史保留期；不重新选型或调参。本版为完整研究交付，后续修改需新协议。')
    anchor='后续研究默认不新增评估该区间。';text=text.replace(anchor,'2026-12-08经重新授权，以审计后的同一策略重放该区间。重放不是新增独立样本，不用重复测试提高显著性。')
    start=text.index('**表 6　');end=text.index('\n\n![图 3',start);byid={r['id']:r for r in a['rows']}
    table='**表 6　审计后按冻结方案重新执行的历史保留期结果；四组均完整披露，未据此改选策略。**\n\n| 方案 | Sharpe | CAGR | Calmar | 最大回撤 | 平均多/空仓位 |\n| --- | --- | --- | --- | --- | --- |\n'
    titles=[('long_close5d','只多·尾盘（冻结主方案）'),('long_open5d','只多·开盘（固定对照）'),('long_short_close5d','条件多空·尾盘'),('long_short_open5d','条件多空·开盘')]
    for key,title in titles:
        r=byid[key];table+=f"| {title} | {r['sharpe']:.3f} | {r['cagr']:.2%} | {r['calmar']:.3f} | {r['max_drawdown']:.2%} | {r['mean_long']:.2%} / {r['mean_short']:.2%} |\n"
    text=text[:start]+table.rstrip()+text[end:]
    text=text.replace('本轮未重跑。','本轮在新目录重新执行，旧结果不覆盖。')
    lead_start=text.index('尾盘为主方案，开盘为固定对照。');lead_end=text.index('\n\n',lead_start);primary=byid['long_close5d']
    text=text[:lead_start]+f"尾盘为主方案，开盘为固定对照。审计后历史保留期重放的只多Sharpe **{primary['sharpe']:.3f}**、净年化**{primary['cagr']:.2%}**、最大回撤**{primary['max_drawdown']:.2%}**。这是有交易约束的条件模拟，尚不足以证明稳定正alpha，不是实盘批准。只多偏好在原历史结果已查看后确定，不能描述为事前选中测试期最佳方向。"+text[lead_end:]
    text=text.replace('docs/figures/final_holdout_v66/nav_drawdown.png','docs/figures/final_replay_v78/nav_drawdown.png')
    text=text.replace('![图 3 已封板历史保留期净值与回撤：整个1亿元账户，四组预先固定方案完整展示。]','![图 3 审计后冻结方案的历史保留期重放：整个1亿元账户，四组方案完整展示。]')
    text=text.replace('*图 3　整个1亿元账户的已封板结果；灰线为不含股息的沪深300价格指数，不能等同总收益基准。*','*图 3　从空账户开始的连续净值与回撤；灰线为不含股息的沪深300价格指数。多空属于券源与保证金条件模拟，不能等同实盘可执行策略。*')
    marker='历史保留期仅用2025之前成熟样本拟合一次，全期不重训、不调参。';require(marker in text,'Final test description changed')
    text=text.replace(marker,marker+' 本轮复用同一组四个模型，完整重放预测和四账户；先验证旧规则可复现，再按实际生效日修正2026-07-06起主板ST涨跌幅为10%。最终统一采用法规正确口径，未按收益择优。')
    rule_anchor='保留涨跌停、停牌、T+1、整数手、可用资金、部分成交约束；'
    text=text.replace(rule_anchor,'主板ST涨跌幅在2026-07-06前为5%、此后为10%；仍禁止新增ST仓位，变更用于已有仓位退出或回补。'+rule_anchor)
    s=byid['long_short_close5d'];text=text.replace('尾盘多空有2个保证金缺口日，最大31.59万元，未模拟强平，不能称为全程可执行。',f"尾盘多空有{s['margin_deficit_days']}个保证金缺口日，最大{s['max_margin_deficit_cny']/10000:.2f}万元；尚未证明券源和全程可执行性。")
    all_zero=all(r['sharpe_block95_low']<=0<=r['sharpe_block95_high'] for r in a['rows']);all_weak=all(abs(r['price_index_alpha_hac20_t'])<1.96 for r in a['rows'])
    if not (all_zero and all_weak):text=text.replace('四组Sharpe区块区间均包含0，价格指数回归alpha未达到常用显著性门槛。','区块区间及价格指数回归仅为重复使用历史数据的描述性分析，不能解释为独立alpha检验。')
    tail='活动设置以`config/current_research.yaml`的`selected_strategy`为准，数据/标签为Data60，历史验证协议为`config/final_holdout_v66.yaml`。实验、失败尝试与审核证据保存为本地不可变快照，正文不追加逐轮日志；新增方案达标后只替换对应设置和证据，旧封板成绩不覆盖。'
    require(tail in text,'Project map anchor changed');text=text.replace(tail,'最终策略见`config/final_strategy_v78.yaml`，测试协议为`config/final_replay_v78.yaml`；活动入口`scripts/run_current_research.py`在封板后只核验，不再次回测。Data60、审计、训练及回放证据留存本地不可变快照，代码仓库不分发数据或模型。原价权益账本与复权预测链分开，正IC、正收益和可部署alpha分开判断；本项目不作实盘批准。')
    require(len(text.splitlines())<=240 and len(text)<=15000,'Concise report budget exceeded');(ROOT/'PROJECT.md').write_text(text)
    current=yaml.safe_load((parent/'config/current_research.yaml').read_text());plan=json.loads((B/'preregistration.json').read_text());require(current['selected_strategy']==plan['strategy'],'Final selection changed')
    current.update(version='audited_final_strategy_delivery_v78',status='FINAL_HISTORICAL_REPLAY_SEALED_WITH_ASSUMPTIONS',active_research_entry='scripts/run_final_replay_v78.py',active_execution_entry='scripts/run_final_replay_v78.py',active_evaluation_entry='scripts/run_final_replay_v78.py',active_research_protocol='config/final_replay_v78.yaml',active_evaluation_protocol='config/final_replay_v78.yaml',active_research_evidence=str(B.relative_to(ROOT)),delivery_release=str((B/'delivery_release.json').relative_to(ROOT)),report_publisher='scripts/publish_final_replay_v78.py',report_renderer='scripts/render_final_replay_v78.js',report_evidence=str(B.relative_to(ROOT)),final_strategy='config/final_strategy_v78.yaml')
    current['current_research_experiment']=dict(protocol='config/final_replay_v78.yaml',kind='authorized_fixed_historical_replay',new_fits=0,final_accounts=4,initial_rule_reproduction_accounts=4,dated_rule_correction='config/execution_rules_v78.yaml',model_selection_enabled=False,hyperparameter_search=False,independent_validation=False)
    current['holdout']['evaluation_completed']=True;current['holdout']['outcome_evaluation_enabled']=False;current['holdout']['new_evaluation_requires_new_protocol']=True
    current['final_delivery']=dict(primary='long_close5d',fixed_control='long_open5d',conditional_short_controls=2,repeat_is_not_independent=True,prior_results_preserved=True,production_approved=False)
    (ROOT/'config/current_research.yaml').write_text(yaml.safe_dump(current,allow_unicode=True,sort_keys=False))
    readme='''# A股截面选股：审计后封板项目

用每日收盘后因子预测下一交易日起五日收益，构建1亿元只多五袖组合，并以原价持股和真实权益现金流核算收益。完整说明、公式、对照及结果只维护一份：[PROJECT.md](PROJECT.md)，阅读版为[docs/PROJECT.html](docs/PROJECT.html)。

当前方案固定为61因子、RankX、RF/ExtraTrees、质量/低风险混合评分、五袖缓冲持仓及有交易约束的实际权益账本。财报PIT为供应商假设，竞价容量、冲击校准、股息税与券源边界均披露。模型增量alpha尚未确立，结果不构成实盘批准。

| 用途 | 唯一当前入口或配置 |
| --- | --- |
| 最终策略与参数 | `config/final_strategy_v78.yaml` |
| 测试范围与授权 | `config/final_replay_v78.yaml` |
| 封板核验 | `scripts/run_current_research.py --phase audit` |
| 61个输入字段 | `config/final_factor_columns_v32.yaml` |
| 免费源采集、历史实现、实验追溯 | `src/quant_research/`、`scripts/`；历史入口不代表当前设置 |
| 当前本地交付证据 | `data/processed/a_share_final_replay_v78/` |

## 环境与核验

```bash
cd A-Share
python3.12 -m venv .venv
source .venv/bin/activate
SETUPTOOLS_USE_DISTUTILS=local python -m pip install -c requirements-dev.lock -e '.[dev,market-data,close1d,full-study]'
export PYTHONPATH=src:scripts
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
python scripts/run_current_research.py --phase audit
```

已封板入口只检验源文件、数据、模型与账本哈希，不重复训练或测试。首次恢复完整数值复现需要本地冻结数据；仓库不包含行情、公告PDF、因子/标签表、预测、模型权重或明细账本。

无本地行情也可运行合成闭环及回归测试：

```bash
PYTHONPATH=src:scripts python scripts/demo_data_contract_v75.py --output /tmp/a-share-demo
PYTHONPATH=src:scripts python scripts/demo_data_contract_v75.py --output /tmp/a-share-demo-bad --corrupt-label
```

第二条命令应以非零状态退出。新测试覆盖非法优化参数、部分成交、T+1、现金/库存/五袖归因与授权边界。

## 数据与封板证据

研究期为2010–2024，2006–2009仅作预热。历史保留期固定为2025-01-02至2026-11-25；此前结果已查看，本轮按同一冻结方案重新执行，不能称为独立未见测试。

本地Data60位于`a_share_audited_research_v60/`，训练链位于`a_share_end_to_end_v60/`，旧历史验证为`a_share_final_holdout_v66/`；独立数据、模型、剩余闭环审核分别为V75、V76、V77。本版V78单独存放新账本与对照，不覆盖旧版本。完整文件清单、失败记录和外部假设留存在对应不可变快照。

历史源码按原哈希保存在`scripts/legacy/`，由`config/source_migrations_v75.yaml`至`config/source_migrations_v78.yaml`显式定位；不允许重定向市场数据、模型或账本。历史文件不随新研究改写。

## 报告与公开交付

主报告上限240行、15000字符，图表连续编号、公式预渲染，不追加实验日志。仅导出代码、配置、测试、当前报告及展示图：

```bash
python scripts/export_public_project.py --destination /tmp/a-share-public
```

更改因子、模型、持仓或执行规则需另立协议和新输出目录，不使用本轮结果调参后再次宣称独立验证。
'''
    (ROOT/'README.md').write_text(readme)
    subprocess.run(['node',str(ROOT/'scripts/render_final_replay_v78.js'),os.environ.get('QUANT_REPORT_NODE_MODULES','/tmp/quant-report-math/node_modules')],cwd=ROOT,check=True)
    save(B/'publication_evidence.json',dict(report_sha256=sha256(ROOT/'PROJECT.md'),html_sha256=sha256(ROOT/'docs/PROJECT.html'),lines=len(text.splitlines()),selected_strategy_unchanged=True,independent_validation_claimed=False,old_results_overwritten=False))


if __name__=='__main__':main()
