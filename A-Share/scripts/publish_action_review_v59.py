"""Keep the single report explicit about date repairs and data promotion."""

import json

from quant_research.ingest import ROOT
from publish_physical_progress_v56 import main as publish_snapshot

P = ROOT / "data/processed/a_share_actions_v59"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Report structure changed; review the action-date section")
    return text.replace(old, new, 1)


def main():
    audit = json.loads((P / "precision_audit.json").read_text())
    dates = json.loads((P / "registry_status.json").read_text())
    patch = json.loads((P / "daily_patch/acceptance.json").read_text())
    independent = json.loads((P / "daily_patch/independent_audit.json").read_text())
    assert not audit["holdout_outcomes_accessed"] and not independent["holdout_outcomes_accessed"]
    publish_snapshot(replay_root=ROOT / "data/processed/a_share_physical_replays_v58_working", terminal_correction=True)
    path = ROOT / "PROJECT.md"
    text = path.read_text()
    text = replace_once(text, "> 更新：2026-12-05。以原价实际权益账户为准；完成范围与条件结果见正文。最终策略尚未封板，2025–2026不新增查看收益。",
        "> 更新：2026-12-06。公司行动日期继续补证；发现并修复一只股票的历史下载截断。新增数据仍为待全市场重建的候选，既有实验只对应原快照。2025–2026未新增查看收益。")
    text = replace_once(text, "**表 1　当前研究数据。2006–2009用于预热，不计入策略评估；更晚原始归档保持隔离。**",
        "**表 1　既有实验使用的Data54快照。2006–2009用于预热，不计入策略评估；更晚原始归档保持隔离。本轮增补尚未并入这些数量。**")
    text = replace_once(text, "当前确认41,919个非单位连接", "Data54确认41,919个非单位连接")
    text = replace_once(text, "| 2020–2024已确认参考价连接 |", "| Data54的2020–2024已确认参考价连接 |")
    text = replace_once(text, "### 2.1 复权用于X与Y，实际权益用于回测",
        f"**新发现的覆盖缺口：** 海越股份600387的旧下载恰好停在第2,000行，遗漏2014-04-03至2024年底共{patch['added_rows']:,}条日线。此前覆盖验收漏掉了这种截断，现已加入检测；按年重新请求免费BaoStock，补到{patch['history_rows']:,}条。该股的日线、五分钟、61因子和六标签已单独重建，原有因子重叠区间一致。增补会改变当日候选与RankX，不能只补股息后继续沿用旧模型结果；全市场预处理、训练和回测需重新生成。\n\n### 2.1 复权用于X与Y，实际权益用于回测")
    text = replace_once(text, "设前次真实收盘为C，现金条款为D，送转为b，配股为r、认购价为K，先核对参考价：",
        f"本轮重新核对全部已接受连接，并复算{audit['linked_adjusted_returns_recomputed']:,}个连接日收益，价格尺度与参考价收益的最大差为{audit['max_return_scale_error']:.2g}。{audit['suspended_connections']:,}次连接发生在停牌后复牌：档案保留实际除权日，价格只在恢复报价时连接一次。缺少可比前收/参考价的{audit['missing_comparable_reference']:,}条记录，与真正发生参考价变化但未确认的{audit['real_unconfirmed_reference_changes']}条分开统计；不能都称为未处理分红。\n\n设前次真实收盘为C，现金条款为D，送转为b，配股为r、认购价为K，先核对参考价：")
    text = replace_once(text, "### 2.2 主回测：按实际权益记账一次",
        r"**实际计算例子：** 海越2014-07-10收盘15.55元，实施公告规定次日每股派0.06元；7月11日参考价为$15.55-0.06=15.49$元。因此本次历史缩放倍率为$15.49/15.55=0.99614148$，同日分钟四价用同一尺度。当天实际开盘15.64元，开盘相对参考价的上涨仍保留，不能把它抹成分红。参考价按报价精度核验，复权价仍是价格建模尺度；真实现金另按实际股东条款入账，不能将其称为精确股东总财富。" + "\n\n图2统一到期末尺度用于展示。实际X只使用截至信号日已发生的公司行动滚动计算，并检查截断未来数据后过去因子值不变；不能把期末复权绝对价冒充历史当日可得特征。\n\n### 2.2 主回测：按实际权益记账一次")
    text = replace_once(text, "| 回测终验 | 完成范围见第6节；账本核对不替代特殊事件与可成交条件验收 |",
        f"| 本轮实施公告补证 | {dates['reviewed_events']}笔；新增{dates['added_economic_distributions']}笔可记账权益，{dates['duplicate_aliases_not_double_paid']}笔新旧代码重复不再发放 |\n| 候选权益档案 | 共{dates['accepted']:,}笔；仍有{dates['pending']:,}笔历史日期、身份或特殊分配待补证，不等于同数量的错复权 |\n| 回测终验 | 完成范围见第6节；账本核对不替代特殊事件与可成交条件验收 |")
    text = replace_once(text, "## 3. 因子、X处理与Y时间线",
        "本轮把旧代码中航电测300114的实施公告与供应商新代码记录逐笔核对，避免重复分红；营口港2014年登记日为6月13日、除权/派息日为16日、红股上市日为17日，三个字段分别保存。尚缺日期的旧记录继续补证，不能把股份到账日直接当作可卖日。\n\n"
        f"**收盘价差异不直接当作坏值：** 海越有{independent['daily_minute_close_disagreements_over_one_cent']}天的官方日收盘与最后分钟成交价相差超过一分钱，全部早于2018-08-20沪市收盘集合竞价启用。当时官方收盘采用末笔交易前一分钟的量加权价；其中{independent['old_closing_definition_compatible_within_one_cent']}天与末分钟VWAP相差不超过一分钱。其余{independent['residual_closing_source_review']}天保留来源差异待核，不修改股息、送转条款来强行调平。\n\n## 3. 因子、X处理与Y时间线")
    text = replace_once(text, "## 6. 验收状态与下一步",
        "## 6. 验收状态与下一步\n\n"
        f"**本轮新增检查：** 核验原快照{audit['frozen_parent_files_verified']}个文件哈希；海越补档单独复算{independent['calendar_label_values_checked']:,}个标签值，61因子通过截断未来数据后的前缀一致性检查。重建没有覆盖旧快照，也没有访问留出期。新补档仍须完成全市场版本合并和实验重跑；旧快照中的算术通过，不能替代外部覆盖完整性。\n\n"
        "五分钟数据能确认已有成交与柱内价格，不能恢复竞价排队、逐笔买卖盘和真实借券合同；这些执行边界不会因公司行动日期补齐而消失。公司行动可继续用公告核实，执行假设则需要更细数据或实盘成交记录验证。")
    text = replace_once(text, "以下结果来自2020–2024反复研究区间，使用原价权益账本、交易费与模型执行偏差，尚未作为最终策略封板。",
        "以下结果来自Data54原快照的2020–2024反复研究区间，尚未加入本轮海越补档，不能作为补档后的绩效。使用原价权益账本、交易费与模型执行偏差，尚未作为最终策略封板。")
    path.write_text(text)
    print("Single report updated with reviewed action dates and unpromoted data repair", flush=True)


if __name__ == "__main__":
    main()
