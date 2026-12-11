"use strict";

const node = (id) => document.getElementById(id);
const pct = (x) => (100 * x).toFixed(3) + "%";
const ir = (x) => x.toFixed(2);
const esc = (text) => String(text).replace(/[&<>"']/g, (m) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
}[m]));
const block = (title, value, foot, blocked = false) =>
  '<div class="stat' + (blocked ? " blocked" : "") + '"><span>' + esc(title) +
  "</span><strong>" + esc(value) + "</strong><small>" + esc(foot) + "</small></div>";
const table = (columns, rows) => '<div class="table-scroll"><table><thead><tr>' +
  columns.map((value) => '<th scope="col">' + esc(value) + "</th>").join("") +
  "</tr></thead><tbody>" + rows.join("") + "</tbody></table></div>";
const row = (name, values) => '<tr><th scope="row">' + esc(name) + "</th>" +
  values.map((value) => '<td class="mono">' + value + "</td>").join("") + "</tr>";

const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
function selectTab(index, focus) {
  tabs.forEach((tab, i) => {
    tab.setAttribute("aria-selected", i === index ? "true" : "false");
    tab.tabIndex = i === index ? 0 : -1;
    node(tab.getAttribute("aria-controls")).hidden = i !== index;
  });
  if (focus) tabs[index].focus();
}
tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectTab(index, false));
  tab.addEventListener("keydown", (event) => {
    const offsets = {ArrowLeft: -1, ArrowRight: 1};
    if (!Object.hasOwn(offsets, event.key) && event.key !== "Home" && event.key !== "End") return;
    event.preventDefault();
    const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 :
      (index + offsets[event.key] + tabs.length) % tabs.length;
    selectTab(next, true);
  });
});

function render(data) {
  const archive = data.readiness.indices;
  const current = data.targeted;
  const baseline = current.replication.find((r) => r.variant === "rule_inferred_early");
  const stable = data.stability;
  const dev=data.development;
  const native=data.native,clean=data.clean_data;
  const nativeBest=native.metrics.find((r)=>r.window==="diagnostic_2022_2024" && r.strategy===native.summary.exploratory_best_main);
  const chosen=dev.metrics.filter((r)=>r.window==="diagnostic_2022_2024")
    .sort((a,b)=>b.active_sharpe-a.active_sharpe || a.strategy.localeCompare(b.strategy))[0];
  const passed=dev.acceptance.filter((r)=>r.historical_checks_passed==="True").length;
  const subset=data.full_history.subset_research;
  const refinement=data.full_history.oldsignal_refinement;
  const supervised=data.full_history.supervised;
  const shapes=data.full_history.alpha_shapes;
  const shapeNames={raw_old_guarded:"旧基线",ridge_cardinal:"Ridge保幅度",hgb_cardinal:"提升树保幅度",old_cubic:"旧分数立方",hgb_blend_cubic:"提升树融合立方"};
  const riskStudy=data.full_history.shape_risk;
  const riskNames={raw_old_guarded:"旧基线",ridge_cardinal_risk_scaled:"Ridge幅度＋校准",hgb_cardinal_risk_scaled:"提升树幅度＋校准",old_cubic_risk_scaled:"旧立方＋校准",hgb_blend_cubic_risk_scaled:"融合立方＋校准"};
  const riskSources={ridge_cardinal:"Ridge幅度",hgb_cardinal:"提升树幅度",old_cubic:"旧立方",hgb_blend_cubic:"融合立方"};
  const fast=data.full_history.fast_risk;
  const fastNames={raw_old_guarded:"旧三因子基线",hgb_cardinal_fast20:"提升树幅度 · 20日",hgb_cardinal_fast60:"提升树幅度 · 60日",hgb_blend_cubic_fast20:"融合立方 · 20日",hgb_blend_cubic_fast60:"融合立方 · 60日"};
  const bestFast=Math.max(...fast.metrics.filter(r=>r.window==="development"&&Object.hasOwn(fastNames,r.strategy)).map(r=>Number(r.active_sharpe)));
  const consensus=data.full_history.consensus;
  const consensusNew=["hgb_mean_fast20","hgb_mean_fast60","hgb_box_fast20","hgb_box_fast60"];
  const consensusNames={hgb_mean_fast20:"固定等权 mean · 20日",hgb_mean_fast60:"固定等权 mean · 60日",hgb_box_fast20:"逐股 box · 20日",hgb_box_fast60:"逐股 box · 60日",hgb_cardinal_fast20:"保幅度源 · 20日",hgb_cardinal_fast60:"保幅度源 · 60日",hgb_blend_cubic_fast20:"融合立方源 · 20日",hgb_blend_cubic_fast60:"融合立方源 · 60日",raw_old_guarded:"旧三因子基线"};
  const consNumber=v=>v!==""&&v!==null&&v!==undefined?Number(v):NaN;
  const consFixed=(v,d=3)=>Number.isFinite(consNumber(v))?consNumber(v).toFixed(d):"—";
  const consPct=v=>Number.isFinite(consNumber(v))?pct(consNumber(v)):"—";
  const coherent=data.full_history.coherent;
  const coherentNew=["hgb_cardinal_common20","hgb_cardinal_common60","hgb_blend_common20","hgb_blend_common60","hgb_coherent_fast20","hgb_coherent_fast60"];
  const coherentNames={hgb_cardinal_common20:"共同风险保幅度 · 20日",hgb_cardinal_common60:"共同风险保幅度 · 60日",hgb_blend_common20:"共同风险融合立方 · 20日",hgb_blend_common60:"共同风险融合立方 · 60日",hgb_coherent_fast20:"整向量 coherent · 20日",hgb_coherent_fast60:"整向量 coherent · 60日",hgb_mean_fast20:"原等权 mean · 20日",hgb_mean_fast60:"原等权 mean · 60日",hgb_box_fast20:"原逐股 box · 20日",hgb_box_fast60:"原逐股 box · 60日",raw_old_guarded:"旧三因子基线"};
  const coherentReferences={...consensusNames,...coherentNames};
  function showCoherent(){
    if(!coherent)return;
    const selected=node("coherent-window").value,effect=node("coherent-effect").value,blockSize=Number(node("coherent-block").value);
    const metrics=coherent.metrics.filter(r=>r.window===selected);
    node("coherent-results").innerHTML=table(["六新 / 冻结控制","净年化超额","主动IR","实际TE","年化费用","总Sharpe(rf=0)","年总波动","总回撤"],Object.entries(coherentNames).map(([id,label])=>{
      const r=metrics.find(x=>x.strategy===id);return r?row(label,[consPct(r.geometric_net_excess),consFixed(r.active_sharpe),consPct(r.tracking_error),consPct(r.annual_cost_fraction),consFixed(r.sharpe_rf0),consPct(r.annual_volatility),consPct(r.max_drawdown)]):"";
    }));
    const pairs=coherent.paired.filter(r=>r.window===selected&&Number(r.block_sessions)===blockSize&&(effect==="all"||r.effect===effect));
    node("coherent-increments").innerHTML=pairs.length?table(["候选 → 对照","IR差","IR差95%区间","IR Holm36 p","配对几何净增量","净增量95%区间","净 Holm36 p"],pairs.map(r=>row(coherentReferences[r.strategy]+" → "+coherentReferences[r.reference],[consFixed(r.active_ir_difference),consFixed(r.active_ir_difference_ci_low)+" ～ "+consFixed(r.active_ir_difference_ci_high),consFixed(r.holm36_ir,6),consPct(r.geometric_net_increment),consPct(r.net_ci_low)+" ～ "+consPct(r.net_ci_high),consFixed(r.holm36_net,6)]))):"<p class='note'>年度仅作描述；36项配对检验只覆盖完整开发期和2021–2024共同窗口，不制造年度CI。</p>";
    const cumulative=coherent.cumulative.filter(r=>r.window===selected&&coherentNew.includes(r.strategy));
    node("coherent-cumulative").innerHTML=cumulative.length?table(["六个新账户对同执行被动","净超额95%区间","累计 Holm82 p"],cumulative.map(r=>row(coherentNames[r.strategy],[consPct(r.net_excess_ci_low)+" ～ "+consPct(r.net_excess_ci_high),consFixed(r.holm_p_82_active_windows,6)]))):"<p class='note'>累计82项只按两个预设窗口计算；相对被动不是相对旧候选的增量检验。</p>";
  }
  function showCoherentRolling(){
    if(!coherent)return;
    node("coherent-rolling").innerHTML=table(["账户","最高实际TE","超0.8%窗口数","完整窗口数"],coherent.rolling.filter(r=>String(r.window)===node("coherent-trailing").value&&Object.hasOwn(coherentNames,r.strategy)).map(r=>row(coherentNames[r.strategy],[consPct(r.maximum),r.above_008,r.nonmissing])));
  }
  ["coherent-window","coherent-effect","coherent-block"].forEach(id=>node(id).addEventListener("change",showCoherent));
  node("coherent-trailing").addEventListener("change",showCoherentRolling);
  if(coherent){
    node("coherent-status").textContent="本轮六新均未超过上轮mean20的完整开发IR2.167；共同风险保幅度20为2.043，coherent20/60为1.989/1.898。两块长全部配对Holm36未通过；保留旧候选。此为历史开发轮，当时测试封存；当前见最终验证。";
    node("coherent-figures").hidden=false;showCoherent();showCoherentRolling();
  }
  function showConsensus(){
    if(!consensus)return;
    const selected=node("consensus-window").value,effect=node("consensus-effect").value,blockSize=Number(node("consensus-block").value);
    const metrics=consensus.metrics.filter(r=>r.window===selected);
    node("consensus-results").innerHTML=table(["等权 / box / 两源 / 旧对照","净年化超额","主动IR","实际TE","年化费用"],Object.entries(consensusNames).map(([id,label])=>{
      const r=metrics.find(x=>x.strategy===id);return r?row(label,[consPct(r.geometric_net_excess),consFixed(r.active_sharpe),consPct(r.tracking_error),consPct(r.annual_cost_fraction)]):"";
    }));
    const pairs=consensus.paired.filter(r=>r.window===selected&&Number(r.block_sessions)===blockSize&&(effect==="all"||r.effect===effect));
    node("consensus-increments").innerHTML=pairs.length?table(["候选 → 对照","IR增量","IR差95%区间","IR Holm28 p","几何年化净增量","净增量95%区间","净 Holm28 p"],pairs.map(r=>row(consensusNames[r.strategy]+" → "+consensusNames[r.reference],[consFixed(r.active_ir_difference),consFixed(r.active_ir_difference_ci_low)+" ～ "+consFixed(r.active_ir_difference_ci_high),consFixed(r.holm28_ir,6),consPct(r.geometric_net_increment),consPct(r.net_ci_low)+" ～ "+consPct(r.net_ci_high),consFixed(r.holm28_net,6)]))):"<p class='note'>年度仅作描述；配对检验只覆盖完整开发期与2021–2024共同窗口。</p>";
    const cumulative=consensus.cumulative.filter(r=>r.window===selected&&consensusNew.includes(r.strategy));
    node("consensus-cumulative").innerHTML=cumulative.length?table(["本轮候选对同执行被动","净超额95%区间","累计 Holm70 p"],cumulative.map(r=>row(consensusNames[r.strategy],[consPct(r.net_excess_ci_low)+" ～ "+consPct(r.net_excess_ci_high),consFixed(r.holm_p_70_active_windows,6)]))):"<p class='note'>累计70项只按两个预设窗口计算，不能把年度描述替代全期检验。</p>";
  }
  function showConsensusRolling(){
    if(!consensus)return;
    node("consensus-rolling").innerHTML=table(["账户","最高实际TE","超0.8%窗口数","完整窗口数"],consensus.rolling.filter(r=>String(r.window)===node("consensus-trailing").value&&Object.hasOwn(consensusNames,r.strategy)).map(r=>row(consensusNames[r.strategy],[consPct(r.maximum),r.above_008,r.nonmissing])));
  }
  ["consensus-window","consensus-effect","consensus-block"].forEach(id=>node(id).addEventListener("change",showConsensus));
  node("consensus-trailing").addEventListener("change",showConsensusRolling);
  if(consensus){
    node("consensus-status").textContent="完整开发期mean20主动IR2.167，但对两个源父账户增量未稳定通过。box净退步和一次成交后预测超线均保留；u非置信区间；此为历史开发轮，当时2025–2026封存，当前见最终验证。";
    node("consensus-figures").hidden=false;
    showConsensus();showConsensusRolling();
  }
  node("headline").innerHTML = block("中证1000 · 长期年化跟踪误差", pct(baseline.annual_tracking_error), "含两处日期规则推断 · 2014-10-31 至 2026-11-25") +
    (consensus?(()=>{const best=Math.max(...consensus.metrics.filter(r=>r.window==="development"&&consensusNew.includes(r.strategy)).map(r=>Number(r.active_sharpe)));return block("保留纪录 · 原mean20最高开发 IR",best.toFixed(3)+(best>=2?" ≥ 2":" < 2"),"完整2020–2024 · 历史开发点估计，不是最终验证结果");})():block("快速风险反馈最高开发 IR", bestFast.toFixed(3)+" < 2", "2020–2024 · 四个新方案均未达到目标")) +
    block("冻结候选单次验证", "已封板 · 目标未达", "2025–2026YTD · 完整结果与独立审计见最终页",true);

  const finalView=data.final_validation||{stage:null,results:null,gross_reference:null};
  const finalStage=finalView.stage,finalResults=finalView.results;
  const finalNumber=(v,d=6)=>consFixed(v,d);
  const finalPercent=(v,d=6)=>Number.isFinite(consNumber(v))?(100*consNumber(v)).toFixed(d)+"%":"—";
  const finalMoney=v=>Number.isFinite(consNumber(v))?(consNumber(v)/10000).toFixed(3)+"万元":"—";
  const finalWindows={full:"完整2025–2026YTD","2025":"2025","2026_YTD":"2026YTD（截至11-25）"};
  node("final-scope").innerHTML=table(["冻结范围","定义"],[
    row("唯一候选",["hgb_mean_fast20 · 固定HGB两形状50/50均值，不重新排名或SD配准"]),
    row("预登记测试",["2025-01-02至2026-11-25 · 459会话、98调仓；Jan2承接旧仓/现金，Jan6首次新调仓"]),
    row("资金连续",["2020年10亿元模拟账户接续2024年末回放持仓/现金/NAV；归一化只为展示，不重置资金"]),
    row("开发档案",["2020–2024 · mean20主动IR2.166590只是开发纪录，非最终验证结果"])]);
  if(finalStage&&finalStage.selected_candidate_test_access_authorized&&!finalResults){
    node("final-status").textContent=finalStage.research_conclusion_sealed?"唯一冻结验证已完成，研究结论已封板；完整结果尚未载入，请核对公开数据文件，不展示部分收益。":"已授权唯一冻结验证；等待完整回放、独立审计与最终封板，不展示部分收益。其他候选与通用A-Share测试未授权。";
  }
  function showFinal(){
    if(!finalResults)return;
    const window=node("final-window").value,blockSize=node("final-block").value;
    const r=finalResults.metrics.find(x=>x.window===window);
    node("final-metrics").innerHTML=table(["固定窗口","净年化主动","主动IR","实际年化TE","总收益年化","总Sharpe(rf=0)","年总波动","总最大回撤","相对最大回撤"],[row(finalWindows[window],[finalPercent(r.geometric_net_active),finalNumber(r.active_ir),finalPercent(r.realized_annual_te),finalPercent(r.annual_total_return),finalNumber(r.total_sharpe_zero_rf),finalPercent(r.annual_total_vol),finalPercent(r.absolute_max_drawdown),finalPercent(r.relative_max_drawdown)])]);
    const pairs=finalResults.inference.filter(x=>x.window===window&&(blockSize==="all"||String(x.block)===blockSize));
    node("final-inference").innerHTML=table(["循环块长","净年化主动95%区间","主动IR95%区间","净正值单侧p","净 Holm3 p"],pairs.map(x=>{
      const net=JSON.parse(x.geometric_net_active_ci95),active=JSON.parse(x.active_ir_ci95);
      return row(x.block+"交易日",[finalPercent(net[0])+" ～ "+finalPercent(net[1]),finalNumber(active[0])+" ～ "+finalNumber(active[1]),finalNumber(x.net_positive_centered_one_sided_p),finalNumber(x.holm3_net_positive_p)]);
    }));
    node("final-costs").innerHTML=table(["固定窗口","候选扣费","被动扣费","候选年化费率","被动年化费率","候选年化单边换手","top5相对log置零后年化主动"],[row(finalWindows[window],[finalMoney(r.strategy_fees_cny),finalMoney(r.passive_fees_cny),finalPercent(r.annual_strategy_cost_fraction),finalPercent(r.annual_passive_cost_fraction),finalPercent(r.annual_oneway_turnover),finalPercent(r.top5_log_relative_neutralized_geometric_net_active)])]);
  }
  function showFinalRolling(){
    if(!finalResults)return;
    const r=finalResults.rolling.find(x=>String(x.window)===node("final-trailing").value);
    node("final-risks").innerHTML=table(["完整测试期滚动窗","最大实际TE","超0.8%窗口","完整窗口数","协议含义"],[row(r.window+"交易日",[finalPercent(r.maximum),r.above_008,r.nonmissing,r.window===252?"252日峰值是预登记稳定性门槛":"短20日只作描述，不新增门槛"])]);
  }
  if(finalResults){
    node("panel-final").dataset.finalReady="true";
    const seal=finalResults.seal,full=finalResults.metrics.find(r=>r.window==="full");
    node("final-status").textContent="研究结论已封板：唯一冻结验证完成，目标未达。完整期主动IR0.779755低于2；净年化主动+0.624485%、实际TE0.665104%。仅IR门槛失败；输入/账务独立审计通过。两种块长净区间均跨0，不按本期再调参或重试，不宣称实盘验证。";
    node("headline").innerHTML=block("最终验证 · 主动IR",Number(full.active_ir).toFixed(3)+" < 2","459会话 · 2025–2026YTD · 预登记目标未达",true)+
      block("完整期净年化主动",finalPercent(full.geometric_net_active,3),"实际TE "+finalPercent(full.realized_annual_te,3)+" · 总Sharpe "+Number(full.total_sharpe_zero_rf).toFixed(3))+
      block("研究结论",seal.strategy_target_validated?"达到数值门槛":"已封板 · 目标未达","唯一经济回放；不依据测试调参，非实盘准入",true);
    node("final-controls").innerHTML='<label>固定报告窗口 <select id="final-window"><option value="full">完整2025–2026YTD</option><option value="2025">2025</option><option value="2026_YTD">2026YTD（截至11-25）</option></select></label> <label>推断块长 <select id="final-block"><option value="all">20日主要与60日敏感性</option><option value="20">20交易日（主要）</option><option value="60">60交易日（敏感性）</option></select></label>';
    const gates={full_geometric_net_active_positive:"全期净年化主动 > 0",full_active_ir_at_least_2:"全期主动IR ≥ 2",full_realized_annual_te_at_most_0_8pct:"全期实际TE ≤ 0.8%",year2025_net_active_positive:"2025净主动 > 0",year2026_ytd_net_active_positive:"2026YTD净主动 > 0",maximum_complete252_te_at_most_0_8pct:"完整252日TE峰值 ≤ 0.8%",no_new_postfill_existing_outer_breach:"新增成交后既有outer违约 = 0"};
    node("final-gates").innerHTML=table(["预登记门槛","最终结果"],Object.entries(seal.performance_gates).map(([k,v])=>row(gates[k]||k,[v?"通过":"未通过"])) .concat([row("全部输入/账务独立审计",[seal.accounting_and_input_audits_passed?"通过":"未通过"])]));
    node("final-quality").innerHTML=table(["固定完整期 / 账户","缺来源收益峰值 / 天数","ST未知峰值 / 天数","篮外峰值 / 天数","已识别ST峰值 / 天数"],["hgb_mean_fast20","passive_weekly"].map(id=>{
      const value=measure=>{const q=finalResults.quality.find(x=>x.strategy===id&&x.measure===measure);return finalPercent(q.maximum)+" / "+q.positive_days+"天";};
      return row(id==="hgb_mean_fast20"?"冻结mean20":"同执行被动",[value("missing_held_return_weight"),value("unknown_st_held_weight"),value("outside_weight"),value("st_held_weight")]);
    }));
    const a=finalResults.account_audit;
    node("final-audit").innerHTML=table(["独立审计与封板","范围 / 结论"],[row("逐股与日账",[a.stock_rows.toLocaleString()+"股次 · "+a.account_days+"账户日 · "+a.decision_groups+"决策组（含两固定校准参考账户）"]),row("求解/既有outer flags",[a.retained_decisions+" retain · "+a.outer_breach_flags+" flags；不等于无缺来源或真实成交证明"]),row("独立统计复算",[finalResults.statistics_audit_passed?"通过：3窗、20/60块、费用/风险/覆盖全部保留":"未通过"]),row("封板状态",["研究结论已封板；目标未达；非pristine holdout、非live策略准入"])]);
    node("final-figures").innerHTML='<figure class="research-figure"><a href="final_absolute_nav.png" target="_blank" rel="noopener"><img src="final_absolute_nav.png" alt="冻结候选与同执行被动完整测试期绝对净值" loading="lazy"></a><figcaption>图F1｜固定2025-01-02至2026-11-25，两账户各以前收2024-12-31净值=100展示，首个Jan2当日收益保留。实际2020资金/旧仓/现金连续，只归一化图轴；不是账户重置。蓝为候选、灰为同执行被动，均扣费用模型成本。</figcaption></figure>'+ 
      '<figure class="research-figure"><a href="final_relative_nav.png" target="_blank" rel="noopener"><img src="final_relative_nav.png" alt="冻结候选相对同执行被动的完整期净值比" loading="lazy"></a><figcaption>图F2｜同一固定完整期间，归一化候选净值/被动净值减1，单位%。从Dec31共同0点开始，末值+1.140371%；这是累计净值比，不是年化超额或主动IR。图不随表格年度窗口截短。</figcaption></figure>'+ 
      '<figure class="research-figure"><a href="final_realized_te.png" target="_blank" rel="noopener"><img src="final_realized_te.png" alt="完整测试期间20和252交易日实际主动TE" loading="lazy"></a><figcaption>图F3｜上20日、下252日实际扣费主动收益TE，只画完整测试滚动窗，分别440/208个；初期未满窗保持缺值。0.8%红线是研究参考，252日峰值0.726475%通过原稳定性门槛，短20日另作描述。缺来源旧仓仍按原估值carry，并非原行情没有零收益代理。</figcaption></figure>'+ 
      '<figure class="research-figure"><a href="final_costs.png" target="_blank" rel="noopener"><img src="final_costs.png" alt="冻结候选与被动模型扣费及缺来源ST未知和篮外持仓暴露" loading="lazy"></a><figcaption>图F4｜上为完整期累计模型扣费（万元），候选331.935、被动251.265；下为候选缺来源收益、ST未知、篮外持仓占NAV。两账户459天均有少量缺来源旧仓沿估值，不是实际退出兑付或无数据缺口证明；图不随表格窗口裁剪。</figcaption></figure>';
    node("final-figures").hidden=false;
    ["final-window","final-block"].forEach(id=>node(id).addEventListener("change",showFinal));
    node("final-trailing").addEventListener("change",showFinalRolling);
    showFinal();showFinalRolling();
  }
  if(finalView.gross_reference){
    const gross=finalView.gross_reference;
    node("final-gross").innerHTML=table(["固定窗口 / 官方参考","年化TE","最大日差","累计NAV差(pp)"],gross.metrics.map(r=>row(({full_test:"完整2025–2026YTD","2025":"2025","2026_YTD":"2026YTD"}[r.window]||r.window)+" / "+(r.basis==="total"?"官方grossTR":"官方价格指数"),[finalPercent(r.annual_tracking_error),finalNumber(r.max_abs_daily_bp)+"bp",finalNumber(r.cumulative_nav_gap_pp)])));
    node("final-gross-figure").hidden=false;
  }

  function showFastStudy(){
    const selected=node("fast-window").value,parent=node("fast-reference").value==="parent",longBlock=node("fast-block").value==="60";
    const metrics=fast.metrics.filter(r=>r.window===selected&&Object.hasOwn(fastNames,r.strategy));
    node("fast-results").innerHTML=table(["账户 · 反馈半衰期","年化净超额","主动IR","实际TE","年化费用"],
      metrics.map(r=>row(fastNames[r.strategy],[pct(Number(r.geometric_net_excess)),Number(r.active_sharpe).toFixed(3),pct(Number(r.tracking_error)),pct(Number(r.annual_cost_fraction))])));
    const pairs=(longBlock?fast.paired60:fast.paired).filter(r=>r.window===selected&&(r.is_parent_contrast==="True")===parent);
    node("fast-increments").innerHTML=pairs.length?table(["快速反馈账户","IR差","IR差95%区间","IR Holm16 p","几何年化净增量","净增量95%区间","净增量 Holm16 p"],pairs.map(r=>{
      const ci=Number(r.active_ir_difference_ci_low).toFixed(3)+" ～ "+Number(r.active_ir_difference_ci_high).toFixed(3);
      return row(fastNames[r.strategy],[Number(r.active_ir_difference).toFixed(3),ci,Number(longBlock?r.holm16_ir:r.holm_p_16_ir_contrasts).toFixed(6),
        pct(Number(longBlock?r.geometric_net_increment:r.geometric_net_excess)),pct(Number(longBlock?r.net_ci_low:r.net_excess_ci_low))+" ～ "+pct(Number(longBlock?r.net_ci_high:r.net_excess_ci_high)),Number(longBlock?r.holm16_net:r.holm_p_16_net_contrasts).toFixed(6)]);
    })):"<p class='note'>配对检验只覆盖完整开发期和2021–2024共同窗口。年度结果仅作描述。</p>";
    const period=selected==="development"?"2020-2024":selected==="common_2021_2024"?"2021-2024":selected;
    const methods={raw:"原尺度",slow:"慢反馈",fast20:"快速20日",fast60:"快速60日"};
    node("fast-forward").innerHTML=table(["固定参考簿","方差估计","可用前向窗","预测／实现方差总和","平均QLIKE"],fast.forward.filter(r=>r.period===period).map(r=>
      row(riskSources[r.source_arm],[methods[r.model],r.paired_available_windows,Number(r.sumratio).toFixed(3),Number(r.mean_normalized_qlike).toFixed(3)])));
  }
  function showFastRolling(){
    const names={...fastNames,hgb_cardinal_risk_scaled:"提升树幅度 · 慢反馈",hgb_blend_cubic_risk_scaled:"融合立方 · 慢反馈"};
    node("fast-rolling").innerHTML=table(["账户","最高实际TE","超0.8%窗口数","完整窗口数"],fast.rolling.filter(r=>String(r.window)===node("fast-trailing").value&&Object.hasOwn(names,r.strategy)).map(r=>row(names[r.strategy],[pct(Number(r.maximum)),r.above_008,r.nonmissing])));
  }
  ["fast-window","fast-reference","fast-block"].forEach(id=>node(id).addEventListener("change",showFastStudy));
  node("fast-trailing").addEventListener("change",showFastRolling);
  showFastStudy();showFastRolling();

  function showRiskStudy() {
    const selected=node("risk-window").value,reference=node("risk-reference").value;
    const metrics=riskStudy.metrics.filter(r=>r.window===selected);
    node("risk-results").innerHTML=table(["固定信号＋风险校准","年化净超额","主动Sharpe","实际TE","年化费用"],
      Object.entries(riskNames).map(([id,label])=>{const r=metrics.find(x=>x.strategy===id);return row(label,[pct(Number(r.geometric_net_excess)),Number(r.active_sharpe).toFixed(3),pct(Number(r.tracking_error)),pct(Number(r.annual_cost_fraction))]);}));
    const pairs=riskStudy.paired.filter(r=>r.window===selected&&(reference==="parent"?r.is_parent_contrast==="True":r.is_old_baseline_contrast==="True"));
    node("risk-increments").innerHTML=pairs.length?table([reference==="parent"?"相对同信号未校准账户":"相对旧三因子基线","Sharpe差","95%未调整区间","Holm16 p"],
      pairs.map(r=>row(riskNames[r.strategy],[Number(r.active_ir_difference).toFixed(3),Number(r.active_ir_difference_ci_low).toFixed(3)+" ～ "+Number(r.active_ir_difference_ci_high).toFixed(3),Number(r.holm_p_16_ir_contrasts).toFixed(3)]))):"<p class='note'>年度只作稳定性诊断；配对检验按两个预定窗口计算。</p>";
    const period=selected==="development"?"2020-2024":selected==="common_2021_2024"?"2021-2024":selected;
    node("risk-forward").innerHTML=table(["固定参考信号","可用窗口","方差总和比：原→校准","QLIKE：原→校准"],Object.entries(riskSources).map(([id,label])=>{
      const a=riskStudy.forward.find(r=>r.source_arm===id&&r.period===period&&r.model==="raw");
      const b=riskStudy.forward.find(r=>r.source_arm===id&&r.period===period&&r.model==="scaled");
      return row(label,[b.paired_available_windows,Number(a.sumratio).toFixed(3)+" → "+Number(b.sumratio).toFixed(3),Number(a.mean_normalized_qlike).toFixed(3)+" → "+Number(b.mean_normalized_qlike).toFixed(3)]);
    }));
  }
  function showRiskRolling() {
    const sessions=Number(node("risk-trailing").value),rows=riskStudy.rolling.filter(r=>Number(r.sessions)===sessions);
    node("risk-rolling").innerHTML=table(["信号","最高实际TE：原→校准","超0.8%窗口：原→校准／总数"],Object.entries(riskSources).map(([id,label])=>{
      const a=rows.find(r=>r.strategy===id),b=rows.find(r=>r.strategy===id+"_risk_scaled");
      return row(label,[pct(Number(a.maximum_realized_te))+" → "+pct(Number(b.maximum_realized_te)),a.above_008+" → "+b.above_008+" / "+b.complete_windows]);
    }));
  }
  node("risk-window").addEventListener("change",showRiskStudy);
  node("risk-reference").addEventListener("change",showRiskStudy);
  node("risk-trailing").addEventListener("change",showRiskRolling);showRiskStudy();showRiskRolling();

  function showAlphaShapes() {
    const selected=node("shape-window").value,reference=node("shape-reference").value;
    node("shape-results").innerHTML=table(["固定方案","年化净超额","主动Sharpe","实际收益TE","年化费用"],
      shapes.metrics.filter(r=>r.window===selected&&Object.hasOwn(shapeNames,r.strategy))
        .map(r=>row(shapeNames[r.strategy],[pct(Number(r.geometric_net_excess)),Number(r.active_sharpe).toFixed(3),pct(Number(r.tracking_error)),pct(Number(r.annual_cost_fraction))])));
    const pairs=shapes.paired.filter(r=>r.window===selected&&(reference==="parent"?r.is_parent_contrast==="True":r.is_old_baseline_contrast==="True"));
    node("shape-increments").innerHTML=pairs.length?table([reference==="parent"?"相对直接父方案":"相对旧基线","Sharpe差","95%未调整区间","Holm14 p"],
      pairs.map(r=>row(shapeNames[r.strategy],[Number(r.active_ir_difference).toFixed(3),Number(r.active_ir_difference_ci_low).toFixed(3)+" ～ "+Number(r.active_ir_difference_ci_high).toFixed(3),Number(r.holm_p_14_ir_contrasts).toFixed(3)]))):"<p class='note'>年度为稳定性诊断；配对检验只对两个事先固定窗口计算。</p>";
  }
  node("shape-window").addEventListener("change",showAlphaShapes);
  node("shape-reference").addEventListener("change",showAlphaShapes);showAlphaShapes();

  function showSupervised() {
    const selected=node("supervised-window").value;
    const names={raw_old_guarded:"旧三因子",ridge_rank:"Ridge排名",hgb_rank:"浅树排名",ridge_old_blend:"Ridge＋旧分数",hgb_old_blend:"浅树＋旧分数"};
    node("supervised-results").innerHTML=table(["固定分数","年化净超额","主动Sharpe","实际收益TE","年化费用"],
      supervised.metrics.filter(r=>r.window===selected&&r.strategy!=="passive_weekly")
        .map(r=>row(names[r.strategy],[pct(Number(r.geometric_net_excess)),Number(r.active_sharpe).toFixed(3),pct(Number(r.tracking_error)),pct(Number(r.annual_cost_fraction))])));
    const pairs=supervised.paired.filter(r=>r.window===selected);
    node("supervised-increments").innerHTML=pairs.length?table(["相对旧基线","Sharpe差","95%配对区间","Holm p（四组IR差）"],
      pairs.map(r=>row(names[r.strategy],[Number(r.active_ir_difference).toFixed(3),Number(r.active_ir_difference_ci_low).toFixed(3)+" ～ "+Number(r.active_ir_difference_ci_high).toFixed(3),Number(r.holm_p_four_ir_differences).toFixed(3)]))):"<p class='note'>年度为稳定性诊断；配对区间按事前计划只对完整五年及2021–2024窗口计算。</p>";
  }
  node("supervised-window").addEventListener("change",showSupervised);showSupervised();

  function showOldsignalRefinement() {
    const selected=node("oldsignal-window").value;
    const metricWindow=selected==="common_2021_2024"?"post_warmup_2021_2024":"development";
    const names={raw_old_guarded:"旧信号基线",smooth_only:"仅平滑分数",risk_only:"仅校准风险",smooth_risk:"平滑＋风险校准"};
    node("oldsignal-results").innerHTML=table(["固定组合","年化净超额","主动Sharpe","实际收益TE","年化费用"],
      refinement.metrics.filter(r=>r.window===metricWindow&&r.strategy!=="passive_weekly")
        .map(r=>row(names[r.strategy],[pct(Number(r.geometric_net_excess)),Number(r.active_sharpe).toFixed(3),pct(Number(r.tracking_error)),pct(Number(r.annual_cost_fraction))])));
    node("oldsignal-increments").innerHTML=table(["相对旧基线","Sharpe差","95%配对区间","Holm p（三组IR差）"],
      refinement.paired.filter(r=>r.window===selected).map(r=>row(names[r.strategy],
        [Number(r.active_ir_difference).toFixed(3),Number(r.active_ir_difference_ci_low).toFixed(3)+" ～ "+Number(r.active_ir_difference_ci_high).toFixed(3),Number(r.holm_p_three_ir_differences).toFixed(3)])));
  }
  node("oldsignal-window").addEventListener("change",showOldsignalRefinement);showOldsignalRefinement();

  function showSubsets() {
    const window=node("subset-window").value;
    const labels={momentum:"动量",trend:"趋势稳定性",causal:"截面组合"};
    const names=(id)=>labels[id.split("_")[0]]+(id.endsWith("subset")?"／行业优选子集":"／全体配权");
    node("subset-results").innerHTML=table(["选股与配权","年化净超额","主动Sharpe","实际收益TE","年化费用"],
      subset.metrics.filter(r=>r.window===window&&r.strategy!=="passive_weekly")
        .map(r=>row(names(r.strategy),[pct(Number(r.geometric_net_excess)),Number(r.active_sharpe).toFixed(3),pct(Number(r.tracking_error)),pct(Number(r.annual_cost_fraction))])));
    node("subset-effects").innerHTML=table(["子集相对同信号全体配权","年化几何增量","95%配对区间","Holm p（三组）"],
      subset.effects.filter(r=>r.window===window).map(r=>row(labels[r.signal],
        [pct(Number(r.geometric_net_excess)),pct(Number(r.net_excess_ci_low))+" ～ "+pct(Number(r.net_excess_ci_high)),Number(r.holm_p_three_subset_effects).toFixed(3)])));
  }
  node("subset-window").addEventListener("change",showSubsets);showSubsets();

  function showNative() {
    const window=node("native-window").value;
    const stress=node("native-cost").value==="stress";
    const rows=(stress?native.stress:native.metrics).filter((r)=>r.window===window);
    node("native-results").innerHTML=table(["方案","年化净超额","主动 Sharpe","年化 TE","年化费用"],
      rows.map((r)=>row(native.labels[r.strategy]+(r.strategy===native.summary.selected_on_development?" · 事前规则所选":""),
        [pct(r.geometric_net_excess),r.active_sharpe.toFixed(3),pct(r.tracking_error),pct(r.annual_cost_fraction)])));
  }
  node("native-window").addEventListener("change",showNative);
  node("native-cost").addEventListener("change",showNative);showNative();
  const nativeSelector=node("native-candidate");
  Object.entries(native.labels).forEach(([id,label])=>nativeSelector.add(new Option(label,id)));
  nativeSelector.value=native.summary.selected_on_development;
  function showNativeGate() {
    const r=native.acceptance.find((x)=>x.strategy===nativeSelector.value);
    const checks={pooled_ir:"三年主动 Sharpe ≥2",positive_years:"2022／2023／2024净超额均为正",
      positive_pooled_ci:"三年净超额区间下界为正",cost_stress:"固定目标成本压力",latest_top5:"最近一年极值敏感性",
      incremental_old:"对原成本策略正增量且 Holm p≤0.05",incremental_previous:"对平滑校准策略正增量且 Holm p≤0.05"};
    node("native-gate").innerHTML=table(["同版开发门槛",native.labels[r.strategy]],
      Object.entries(checks).map(([key,label])=>row(label,[r[key]==="True"?"通过":"未通过"])));
  }
  nativeSelector.addEventListener("change",showNativeGate);showNativeGate();
  node("clean-data").innerHTML=table(["数据层级","核验结果"],[
    row("统一数据源",["v60 原生X/Y、F/D、Beta、流动性与基准行情"]),
    row("X / 配对标签 / 风险记录",[[clean.feature_rows,clean.paired_labels,clean.risk_stock_rows].map((x)=>x.toLocaleString()).join(" / ")]),
    row("冻结配置、拟合与估值",["8种主动＋被动；20次拟合；每种1212日；未核验持仓报价数0"]),
    row("条件研究数据封板",["已通过 · 2020–2024；原始待核验连接保留，不伪造Y或成交"]),
    row("同版策略 / 最终测试",["0/8通过；44个累计探索比较；当轮2025–2026测试封存（历史状态）"]),
    row("正式实盘证据",["单独验收；事后篮子、权益再投资代理与ADV容量近似继续披露"])]);
  const alphaNames={old_exact:"原信号／旧模型",newalpha_oldcost:"新收益预测／旧模型",oldalpha_freshcost:"原信号／新风险",newalpha_freshcost:"新收益预测／新风险",oldalpha_guarded:"原信号／资金与冲击约束",newalpha_guarded:"新收益预测／资金与冲击约束",newrank_guarded:"组合排名固定尺度／资金与冲击约束"};
  const alphaCells=data.full_history.alpha_research.followup.filter(r=>r.window==="development"&&r.strategy!=="passive_weekly");
  node("alpha-allocation-research").innerHTML=table(["收益预测与配权组合","年化净超额","主动Sharpe","实际收益TE"],
    alphaCells.map(r=>row(alphaNames[r.strategy]||r.strategy,[(Number(r.geometric_net_excess)*100).toFixed(3)+"%",Number(r.active_sharpe).toFixed(3),(Number(r.tracking_error)*100).toFixed(3)+"%"])));
  const adjustedResults=data.full_history.fixed_research;
  node("adjusted-research").innerHTML=table(["固定复权后的比较","净年化超额／TE","主动Sharpe"],[
    ...adjustedResults.baseline.filter(r=>r.basis==="total").map(r=>row(r.variant,["TE "+(Number(r.annual_tracking_error)*100).toFixed(4)+"%","—"])),
    ...adjustedResults.weekly.filter(r=>r.window==="development"&&r.strategy!=="passive_weekly").map(r=>row(r.strategy,[
      (Number(r.geometric_net_excess)*100).toFixed(3)+"% / "+(Number(r.tracking_error)*100).toFixed(3)+"%",Number(r.active_sharpe).toFixed(3)]))]);
  const full=data.full_history.summary;
  node("full-history-data").innerHTML=table(["全历史数据层级","本轮核验"],[
    row("范围",[full.first+" 至 "+full.last+"；"+full.original_native_rows.toLocaleString()+"行原记录全部保留；计算面归档"+full.provider_alias_original_rows_archived+"行重复身份，新增"+full.calendar_only_rows+"行停牌日历"]),
    row("派生数据",[full.daily_factor_label_rows.toLocaleString()+"行；61因子、六标签重建并独立核对"]),
    row("参考价连接",[full.initial_unknown_connections.toLocaleString()+" → "+full.remaining_unknown_connections+"待核验；已证明"+full.validated_repairs.toLocaleString()+"条，另归档"+full.unknown_links_archived_as_proved_duplicate_identities+"条重复身份连接"]),
    ...(full.additional_historical_reference_certificates===undefined?[]:[row("新增历史证明",[full.additional_historical_reference_certificates+"条公告、交易所逐日行情或交易所供稿的报纸等证据；原始报价未改写，实股权益另验"])]),
    ...(full.independent_raw_OHLC_control_fields===undefined?[]:[row("独立原价复查",[full.independent_raw_OHLC_control_connections+"个事件的前序与目标日，共"+full.independent_raw_OHLC_control_fields+"个OHLC字段一致；参考价单独查证"])]),
    ...(full.explicit_reference_event_windows_independently_rechecked===undefined?[]:[row("公告价格日期窗口",[full.explicit_reference_event_windows_independently_rechecked+"个价格点已重新核对；明确除权日与后来的复牌日分别记录"])]),
    ...(full.unresolved_prior_bar_source_conflicts===undefined?[]:[row("前序交易日行情冲突",[full.unresolved_prior_bar_source_conflicts+"条单列待核，保留交易所和行情商原始记录"])]),
    ...(full.historical_holder_stock_field_counts?[row("原股东获股核验",[
      full.historical_holder_stock_field_counts.UNAMBIGUOUS_FLOATING_SHARE_RATIO+"个有明确股比，"+
      full.historical_holder_stock_field_counts.EXPLICIT_NO_ORIGINAL_HOLDER_STOCK_ALLOCATION+"个明确当期无新股，"+
      full.historical_holder_stock_field_counts.CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS+"个未确定统一股比"
    ])]:[]),
    row("首日分类",[full.first_observation_flags_corrected.toLocaleString()+"条改为历史起点；首日收益留缺"]),
    row("停牌日历",[full.verified_halt_sessions+"日获原始公告支持；无报价、不可成交；未解释"+full.internal_missing_sessions+"日"]),
    row("历史ST状态",[full.reconstructed_status_rows.toLocaleString()+"行事后重建；独立公告普查仍有"+full.independent_ST_date_or_state_cases_open+"个日期或状态疑点"]),
    row("独立ST文本",[full.independent_ST_unparsed_documents+"份待判读；后续公告确认的历史事实单独保留，不当作当时可用信号"]),
    ...(full.ST_cases_adjudicated_by_explicit_exchange_implementation_column===undefined?[]:[row("ST日期证据复查",[(full.ST_cases_adjudicated_by_explicit_exchange_effective_date??full.ST_cases_adjudicated_by_explicit_exchange_implementation_column)+"件交易所明确日期、"+(full.ST_cases_adjudicated_by_historical_rule_and_explicit_issuer_schedule||0)+"件历史规则与停复牌安排、"+(full.ST_cases_adjudicated_by_later_issuer_and_original_schedule||0)+"件后续发行人原件核实；旧解析保留，均非当时委托凭证"])]),
    row("保留期行情质检",["已授权隔离QA："+full.reserved_missing_days_proved+"个停牌日获证据，"+full.reserved_ST_original_nulls_reconstructed.toLocaleString()+"个ST空值重建；公司行动继续核验"]),
    row("公司行动参考价",[full.reserved_connections_explained_by_actual_terms===undefined?"继续核验":full.reserved_connections_explained_by_actual_terms.toLocaleString()+"条实际条款＋"+full.reserved_connections_explained_by_distinct_primary_pricing_terms+"条分派公式＋"+(full.reserved_connections_explained_by_nonordinary_primary_pricing||0)+"条重整／配股参考价可解释；"+full.reserved_reference_connections_still_requiring_review+"条待核，完整账户权益另验"]),
    row("实际分配字段",[full.reviewed_primary_actual_distribution_cases===undefined?"继续核验":full.reviewed_primary_actual_distribution_cases+"件原文核对；余"+full.reserved_actual_field_cases_after_primary_review+"件字段及"+full.reserved_no_action_record_not_zero_proof+"件无常规日历记录待专项核验；完整实股账户未通过"]),
    row("成交量单位",[full.reserved_volume_formats_independently_resolved===undefined?"继续核验":full.reserved_volume_formats_independently_resolved+"组整手舍入格式已核对；保留本地股数，不以舍入量覆盖"]),
    row("研究行情定稿",[data.full_history.research_release.total_rows.toLocaleString()+" 条，已封板；保留期仅作行情质检"]),
    row("逐户实股验收",[full.complete_global_history_sealed?"已通过":"未通过；参考价待核"+full.remaining_unknown_connections+"条，ST待核"+full.independent_ST_date_or_state_cases_open+"项，公司行动账户权益另验"]),
    row("该轮最终测试（历史状态）",["该轮当时封存；本轮模型拟合0、策略回测0；新候选未替换旧输入"])]);

  function showDevelopment() {
    const family=node("development-family").value,window=node("development-window").value;
    const names=family==="all"?Object.keys(dev.labels):dev.families[family];
    const rows=dev.metrics.filter((r)=>r.window===window && names.includes(r.strategy));
    node("development-results").innerHTML=table(["方案","年化净超额","主动 Sharpe","年化 TE","年化费用"],
      rows.map((r)=>row(dev.labels[r.strategy],[pct(r.geometric_net_excess),r.active_sharpe.toFixed(3),
        pct(r.tracking_error),pct(r.annual_cost_fraction)])));
  }
  const gateSelector=node("development-candidate");
  Object.entries(dev.labels).forEach(([id,label])=>gateSelector.add(new Option(label,id)));
  gateSelector.value=chosen.strategy;
  function showDevelopmentGate() {
    const r=dev.acceptance.find((x)=>x.strategy===gateSelector.value);
    const checks={pooled_ir:"三年主动 Sharpe ≥2",positive_years:"2022／2023／2024净超额均为正",
      positive_pooled_ci:"三年净超额区间下界为正",cost_stress:"固定目标成本压力",latest_top5:"最近一年极值敏感性",
      incremental_old:"对原成本策略正增量且 Holm p≤0.05",incremental_previous:"对平滑校准策略正增量且 Holm p≤0.05"};
    node("development-gate").innerHTML=table(["开发门槛",dev.labels[r.strategy]],
      Object.entries(checks).map(([key,label])=>row(label,[r[key]==="True"?"通过":"未通过"])))+
      '<p class="note">累计36个候选校正后的 p 值：'+
      (r.old_holm_p!=="" && Number.isFinite(Number(r.old_holm_p))?Number(r.old_holm_p).toFixed(3):"不适用")+' / '+
      (r.previous_holm_p!=="" && Number.isFinite(Number(r.previous_holm_p))?Number(r.previous_holm_p).toFixed(3):"不适用")+
      '。这是旧数据36候选档案，不具备新版最终测试准入资格；该开发轮累计44个比较见上方同版验收。</p>';
  }
  node("development-family").addEventListener("change",showDevelopment);
  node("development-window").addEventListener("change",showDevelopment);
  gateSelector.addEventListener("change",showDevelopmentGate);
  showDevelopment();showDevelopmentGate();

  function showStability() {
    const window=node("stability-window").value;
    const names={cost_reference:"原成本策略",smooth_calibrated_cost:"上一轮平滑＋校准",
      momentum_neutral_cost:"只约束动量",soft_risk_cost:"软风险惩罚",equal_four_cost:"四组分数等权（探索）",
      online_four_cost:"四组分数在线 NNLS",equal_three_cost:"原三模型加平滑",defensive_cost:"仅 XGB 防御分数"};
    const rows=stable.metrics.filter((r)=>r.window===window);
    node("stability-results").innerHTML=table(["方案","年化净超额","主动 Sharpe","年化 TE","年化费用"],
      rows.map((r)=>row(names[r.strategy],[pct(r.geometric_net_excess),r.active_sharpe.toFixed(3),pct(r.tracking_error),pct(r.annual_cost_fraction)])));
    const candidate=rows.find((r)=>r.strategy===stable.exploratory_candidate);
    const official=stable.official.find((r)=>r.window===window && r.strategy===stable.exploratory_candidate);
    node("stability-uncertainty").innerHTML=table(["当前区间 · 探索候选","结果"],[
      row("净超额 95% 分块区间",[pct(candidate.net_excess_ci_low)+" 至 "+pct(candidate.net_excess_ci_high)]),
      row("置零最强五日对数超额",[pct(candidate.top_five_zeroed_excess)]),
      row("封板状态",["未通过增量多重检验；未完成获授权的保留期验证"])])+
      (official?'<p class="note">对官方全收益：主动 Sharpe '+official.active_sharpe.toFixed(3)+
        '，年化净超额 '+pct(official.geometric_net_excess)+'。</p>':'');
  }
  const yes=(v)=>v==="True"?"通过":"未通过";
  node("stability-acceptance").innerHTML=table(["主窗口验收","四组分数等权"],
    Object.entries({pooled_ir:"主动 Sharpe ≥2",positive_years:"分年净超额为正",cost_stress:"成本压力",
      latest_top5:"最近一年极值敏感性",incremental_old:"相对原成本策略的增量检验",
      incremental_previous:"相对上一轮候选的增量检验",independent_frozen_evaluation:"冻结后验证",research_sealed:"研究封板"})
      .map(([key,label])=>row(label,[yes(stable.acceptance.find((r)=>r.strategy===stable.exploratory_candidate)[key])])));
  node("stability-window").addEventListener("change",showStability);
  showStability();

  function showCurrentReplication() {
    const horizon = Number(node("window").value);
    const names = {previous_verified_events:"旧事件回放",corrected_official_events:"上轮官方更正",
      exact_provider_early:"新增日期一致证据",rule_inferred_early:"另含两处规则推断"};
    node("retrospective-replication").innerHTML = table(
      ["设置","全期年化 TE",horizon + " 日峰值","超 0.5% 窗口","末日净值偏离"],
      current.replication.filter((r) => r.rolling_sessions === horizon).map((r) => row(names[r.variant],
        [pct(r.annual_tracking_error),pct(r.maximum_rolling_te),String(r.windows_above_0_5pct),pct(r.ending_relative_gap)])));
  }

  function showCurrentEnhancement() {
    const window = node("research-window").value;
    const names = {cost_reference:"原成本配权",smooth_cost:"只加信号平滑",blend_cost:"只加模型融合",
      style_neutral_cost:"三风格中性（开发期胜出）",regime_cost:"更快因子波动",
      calibrated_risk_cost:"只加因果风险校准",smooth_calibrated_cost:"平滑 + 校准（探索）"};
    const rows = current.enhancement.filter((r) => r.window === window);
    const official = current.official_comparison.find((r) => r.window === window && r.strategy === current.exploratory_candidate);
    const stress = current.stress.find((r) => r.window === window && r.strategy === current.exploratory_candidate);
    const combo = rows.find((r) => r.strategy === current.exploratory_candidate);
    node("current-enhancement").innerHTML = table(["候选", "年化净超额", "主动 Sharpe", "实现年化 TE", "年化单边换手", "年化费用"],
      rows.map((r) => row(names[r.strategy], [pct(r.geometric_net_excess), ir(r.active_sharpe), pct(r.tracking_error),
        r.annual_one_way_turnover.toFixed(2) + " 倍",pct(r.annual_cost_fraction)]))) +
      '<p class="note">平滑加校准相对官方全收益：净超额 ' + pct(official.geometric_net_excess) + "，主动 Sharpe " + ir(official.active_sharpe) +
      "。固定目标并将价差与冲击翻倍后，相对同日被动净超额 " + pct(stress.geometric_net_excess) + "，主动 Sharpe " + ir(stress.active_sharpe) + "。</p>";
    node("current-uncertainty").innerHTML = table(["探索候选的限制","当前区间结果"],[
      row("净超额 95% 分块区间",[pct(combo.net_excess_ci_low)+" 至 "+pct(combo.net_excess_ci_high)]),
      row("最强五日对数超额置零",[pct(combo.top_five_zeroed_excess)]),
      row("选型状态",["开发期选择为风格中性；平滑加校准未自动晋升冻结策略"])]);
  }

  node("current-risk").innerHTML = table(["年份","原 120 日 QLIKE","快速波动 QLIKE","因果校准 QLIKE"],
    ["2020","2021","2022","2023","2024"].map((year) => row(year,
      ["slow","regime","calibrated_expanding"].map((model) =>
        current.risk.find((r) => r.year === year && r.model === model).mean_qlike.toFixed(3)))));

  function showReplication() {
    const horizon = node("window").value;
    node("replication").innerHTML = table(["指数", "核验区间", "年化误差", "滚动最高", "以 0.5% 为验收线"],
      data.replication.map((r) => row(r.name, [
        esc(r.start) + " — " + esc(r.end), pct(r.te), pct(r.rolling[horizon]),
        '<div class="track" aria-label="' + pct(r.rolling[horizon]) + '"><span style="width:' +
          Math.min(100, 100 * r.rolling[horizon] / .005) + '%"></span></div>'
      ])));
  }

  function showEnhancement() {
    const fee = Number(node("fee").value);
    const [start, end] = node("period").value.split("-");
    const items = data.enhancement.filter((r) => r.cost_bp === fee &&
      r.start.startsWith(start) && r.end.startsWith(end));
    const lo = Math.min(-1, ...items.map((r) => r.ir_ci_lower));
    const hi = Math.max(2, ...items.map((r) => r.ir_ci_upper));
    const position = (x) => 100 * (x - lo) / (hi - lo);
    const chart = '<div class="chart" aria-hidden="true">' + items.map((r) =>
      '<div class="point-row"><span>' + esc(r.name) + '</span><div class="interval">' +
      '<i class="zero" style="left:' + position(0) + '%"></i>' +
      '<i class="whisker" style="left:' + position(r.ir_ci_lower) + '%;width:' +
      (position(r.ir_ci_upper) - position(r.ir_ci_lower)) + '%"></i>' +
      '<i class="point' + (r.ir < 0 ? " negative" : "") + '" style="left:' + position(r.ir) + '%"></i>' +
      '</div><span class="mono">' + ir(r.ir) + '</span></div>').join("") + "</div>";
    node("enhancement").innerHTML = chart + table(["策略", "主动 Sharpe", "95% 区间", "年化净超额", "跟踪误差"],
      items.map((r) => row(r.name, [ir(r.ir), ir(r.ir_ci_lower) + " 至 " + ir(r.ir_ci_upper),
        pct(r.geometric_excess_annual), pct(r.te_annual)])));
  }

  const selector = node("audit-index");
  archive.forEach((r) => selector.add(new Option(r.name, r.code)));
  selector.value = "000852";
  const evidence = [
    ["权重快照完整", "weights_complete"], ["下单前权重可用", "published_pre_order"],
    ["生效名单核实", "membership_verified"], ["估值核实", "valuation_verified"]
  ];
  function showReadiness() {
    const r = archive.find((i) => i.code === selector.value);
    const verdict = r.status === "ready" ? "证据齐全" : "待补证据";
    node("readiness").innerHTML = '<div class="audit-grid">' +
      evidence.map(([label, key]) => block(label, r[key] + " / " + r.scheduled,
        r[key] === r.scheduled ? "证据齐全" : verdict, r[key] < r.scheduled)).join("") +
      '</div><p class="note">' + esc(r.first_execution) + " 至 " + esc(r.last_execution) +
      "，共 " + r.eligible + " 个调仓窗口满足全部归档条件。该统计基于权重、名单与行情验收台账。</p>";
  }
  function showUncertainty() {
    const window = node("evidence-window").value;
    const fee = Number(node("evidence-fee").value);
    const rows = data.uncertainty.filter((r) => r.window === window && r.fee_bp === fee);
    const first = rows[0];
    node("uncertainty").innerHTML = block("置零最强 5 日 · 年化净超额",
      pct(first.annual_excess_neutralize_top5), "原值 " + pct(first.annual_geometric_excess) +
      " · " + first.sessions + " 个交易日", first.annual_excess_neutralize_top5 < 0) +
      table(["抽样块长度", "主动 Sharpe", "95% 区间"],
        rows.map((r) => row(r.block_sessions + " 日", [ir(r.active_sharpe), ir(r.ir_low) + " 至 " + ir(r.ir_high)])));
  }
  node("timing").innerHTML = data.timing.map((r) => block("使用前 " + r.lag_sessions + " 个交易日的分数",
    r.weeks_with_all_rows_prior + " / " + r.weeks, "全部归档行的可用日期早于下单日",
    r.weeks_with_all_rows_prior < r.weeks)).join("");
  node("window").addEventListener("change", () => {showReplication();showCurrentReplication();});
  node("fee").addEventListener("change", showEnhancement);
  node("period").addEventListener("change", showEnhancement);
  selector.addEventListener("change", showReadiness);
  node("evidence-window").addEventListener("change", showUncertainty);
  node("evidence-fee").addEventListener("change", showUncertainty);
  node("research-window").addEventListener("change", showCurrentEnhancement);
  showReplication();
  showEnhancement();
  showReadiness();
  showUncertainty();
  showCurrentEnhancement();
  showCurrentReplication();
}

fetch("evidence.json")
  .then((response) => {
    if (!response.ok) throw new Error(response.status);
    return response.json();
  })
  .then(render)
  .catch(() => {
    node("error").textContent = "无法加载证据。请通过项目说明中的本地 HTTP 服务打开看板。";
    node("error").hidden = false;
  });
