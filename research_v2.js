"use strict";
// Independent methods shell: never fetch a partial strategy output directory.
(() => {
  const get = id => document.getElementById(id);
  const safe = text => String(text).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const number = value => value === null || value === undefined || value === "" ? NaN : Number(value);
  const fixed = (value,d=4) => Number.isFinite(number(value)) ? number(value).toFixed(d) : "—";
  const percent = value => Number.isFinite(number(value)) ? (100*number(value)).toFixed(4)+"%" : "—";
  const verdict = value => value === true || value === "True" || value === "true" ? "通过" : value === false || value === "False" || value === "false" ? "未通过" : "—";
  const table = (head,rows) => '<div class="table-scroll"><table><thead><tr>'+head.map(x=>'<th>'+safe(x)+'</th>').join("")+'</tr></thead><tbody>'+rows.map(values=>'<tr>'+values.map((x,i)=>'<'+(i?'td class="mono"':'th scope="row"')+'>'+safe(x)+'</'+(i?'td':'th')+'>').join("")+'</tr>').join("")+'</tbody></table></div>';
  const figure = (name,caption) => '<figure class="research-figure"><a href="'+safe(name)+'" target="_blank" rel="noopener"><img src="'+safe(name)+'" alt="'+safe(caption)+'" loading="lazy"></a><figcaption>'+safe(caption)+'</figcaption></figure>';
  function complete(packet) {
    if (!packet.all_accounts_complete || packet.accounts.length !== 16 || packet.independent_holdout_available !== false) throw new Error("Incomplete v2 financial packet");
    const labels=Object.fromEntries(packet.accounts.map(account=>[account.id,account.label||account.id]));
    const active=packet.accounts.filter(x=>x.id!=="passive_weekly").map(x=>x.id);
    const names={all:active,horizon:["hgb_mean_fast20","old_mean_horizon5"],alpha:["N1","N0","N2","N3"],features:["N2","N4"],learner:["N4","N5"],ensemble:["N4","N5","N6","N7","N8"],prior:["N9","N10","N11"],risk:["N1","N1_ownrisk20"]};
    const families=Array.from(new Set(packet.paired.flatMap(row=>Object.keys(row).filter(key=>key.includes("holm")&&key.endsWith("_net")).map(key=>key.slice(0,-4))))).sort((a,b)=>Number((b.match(/\d+/)||[0])[0])-Number((a.match(/\d+/)||[0])[0]));
    if(!families.length)throw new Error("Missing complete multiplicity families");
    const refs=Array.from(new Set(packet.paired.map(row=>row.reference)));
    get("v2-results").innerHTML='<h3>完整开发结果 · 全部账户与门槛</h3><div class="filters">'+
      '<label>描述窗口<select id="v2-window"><option value="full">完整2020–2024</option>'+[2020,2021,2022,2023,2024].map(y=>'<option>'+y+'</option>').join("")+'</select></label>'+
      '<label>机制组<select id="v2-family"><option value="all">全部主动账户</option><option value="horizon">持有期</option><option value="alpha">标签与资格</option><option value="features">18/73特征</option><option value="learner">HGB / Ridge</option><option value="ensemble">OOF / 零锚</option><option value="prior">固定先验</option><option value="risk">N1风险反馈</option></select></label></div><div id="v2-metrics"></div>'+
      '<p class="note">表V2-1｜主动IR相对同执行被动，与账户总Sharpe分开。年度仅描述，无年度CI。原全期数值门槛含IR≥2、实际TE≤0.8%、完整252日峰值≤0.8%及成交后预算。complete数值合取另外包含逐年正值：这是首批结果后、ownrisk回放前冻结的扩展描述性门槛，不是原registry新增hard acceptance。审计通过不等于策略目标通过，更不等于独立留出验证。</p><div id="v2-gates"></div><p class="note">门槛表始终是完整开发期，年度筛选不重定义验收。扩展合取和源统计定义的增量门槛另列，不把点估计通过解释为独立验证。</p>'+
      '<div class="filters"><label>配对参考<select id="v2-reference">'+refs.map(x=>'<option value="'+safe(x)+'">'+safe(labels[x]||x)+'</option>').join("")+'</select></label>'+
      '<label>块长<select id="v2-block"><option value="20">20日主要</option><option value="60">60日敏感性</option></select></label>'+
      '<label>封板Holm家族<select id="v2-holm">'+families.map(x=>'<option>'+safe(x)+'</option>').join("")+'</select></label></div><div id="v2-paired"></div>'+
      '<p class="note">表V2-2｜筛选只改变展示，不重算或缩小检验家族。原16/20、先验26、扩展28按源字段全部保留；两块长都需检查。净增量=expm1(252×mean(log(1+r新)−log(1+r参考)))，不是两个年化超额直接相减。ownrisk对N1是看到首轮开发结果后的单独机制检验，不伪装成初始全事前假设。</p>'+
      '<label>固定全期实际滚动风险<select id="v2-trailing"><option value="252">252交易日</option><option value="20">20交易日</option></select></label><div id="v2-risk-table"></div>'+
      '<p class="note">表V2-3｜始终为完整1212日开发期的滚动窗，不随年度选择截短；252日961窗、20日1193窗。0.8%参考与计划预测0.64%口径不同，初期不足窗不填0。</p>'+
      '<h3>目标、成交与实际账务</h3><div id="v2-bridge-table"></div><p class="note">表V2-4｜目标/成交分数贡献是逐决策数值对齐，非真实实现利润；旧mean/C1仍是旧启发式单位。毛−费用=净为252倍日均算术主动收益桥，不能代替几何年化超额或估计约束导致的因果利润。费用预测/实付配对只取预测有限的同一决策样本，样本数与retain公开保留。</p>'+
      '<h3>风险预算与数据边界</h3><div id="v2-budget-table"></div><div id="v2-quality-table"></div><p class="note">表V2-5｜预测与实际、计划与成交后分别核对；flag数可在同一决策重叠。缺源沿估值、ST未知和篮外旧仓不是已修复的真实经济收益。表中缺源/篮外来自完整日账；各独立审计另存完整ST和缺源分解。</p>'+
      '<h3>独立审计与来源</h3><div id="v2-audit-table"></div><p class="note">完整公开算术及私有逐股审计各有边界，公开receipt不伪称公开重建私有行情。两次早期技术验收失败及sum顺序末位诊断保留；金融规则、源数据和数值容差未因此修改。</p><div id="v2-financial-figures"></div>';
    function selected(){return names[get("v2-family").value];}
    function showMetrics(){
      const window=get("v2-window").value;
      get("v2-metrics").innerHTML=table(["账户","净年化主动","主动IR","实际TE","年化扣费","总Sharpe(rf=0)","年总波动","总回撤"],selected().map(id=>{
        const row=packet.metrics.find(x=>x.candidate===id&&String(x.window)===window);if(!row)throw new Error("Missing account/year metric");
        return [labels[id],percent(row.geometric_net_active),fixed(row.active_ir),percent(row.realized_annual_te),percent(row.annual_strategy_cost_fraction),fixed(row.total_sharpe_zero_rf),percent(row.annual_total_vol),percent(row.absolute_max_drawdown)];
      }));showPairs();showRisk();showBridge();
      const gates=packet.gates.filter(x=>selected().includes(x.candidate));
      get("v2-gates").innerHTML=gates.length?table(["完整期候选","IR≥2","实际TE≤0.8%","252峰≤0.8%","无成交后outer","扩展描述合取(含逐年正)","源定义净增量门槛"],gates.map(x=>[labels[x.candidate],verdict(x.ir_at_least2),verdict(x.actual_te_within008??x.actual_te_at_most008),verdict(x.max252_within008??x.max252_te_at_most008),verdict(x.no_outer_flags??x.no_postfill_outer_flags),verdict(x.numeric_target_met),verdict(x.robust_net_increment_to_old_mean)])):"";
    }
    function showPairs(){
      if(get("v2-window").value!=="full"){get("v2-paired").innerHTML='<p class="note">年度仅作描述，不生成年度置信区间或Holm检验。请选完整2020–2024查看配对统计。</p>';return;}
      const family=get("v2-holm").value;
      const rows=packet.paired.filter(x=>selected().includes(x.candidate)&&x.reference===get("v2-reference").value&&String(x.block_sessions)===get("v2-block").value);
      get("v2-paired").innerHTML=rows.length?table(["新 → 参考","IR差","IR差95%区间","IR Holm p","配对几何净增量","净95%区间","净 Holm p"],rows.map(x=>[labels[x.candidate]+" → "+(labels[x.reference]||x.reference),fixed(x.delta_active_ir),fixed(x.delta_ir_ci_low)+" ～ "+fixed(x.delta_ir_ci_high),fixed(x[family+"_delta_ir"],6),percent(x.geometric_net_increment),percent(x.net_increment_ci_low)+" ～ "+percent(x.net_increment_ci_high),fixed(x[family+"_net"],6)])):'<p class="note">该机制组对该参考没有预声明的配对行；不制造对照或p值。</p>';
    }
    function showRisk(){
      get("v2-risk-table").innerHTML=table(["账户","全期最高实际TE","超0.8%窗数","完整窗数"],packet.rolling.filter(x=>selected().includes(x.candidate)&&String(x.window)===get("v2-trailing").value).map(x=>[labels[x.candidate],percent(x.maximum),x.above_008,x.nonmissing]));
    }
    function showBridge(){
      const rows=packet.execution.filter(x=>selected().includes(x.candidate));
      get("v2-bridge-table").innerHTML=table(["账户","目标分数贡献(bp)","成交后分数贡献(bp)","费用配对决策数","预期/实付(bp)","年算术毛","年增量费用","年算术净","retain"],rows.map(x=>[labels[x.candidate],fixed(number(x.target_objective_score)*1e4),fixed(number(x.postfill_objective_score)*1e4),x.expected_cost_decisions,fixed(number(x.expected_cost_per_decision)*1e4)+" / "+fixed(number(x.actual_cost_per_decision)*1e4),percent(x.annual_arithmetic_gross),percent(x.annual_arithmetic_incremental_cost),percent(x.annual_arithmetic_net),x.retain]));
      get("v2-budget-table").innerHTML=table(["账户","计划预测TE峰","成交后预测TE峰","used/base/share/name/industry/beta flags"],rows.map(x=>[labels[x.candidate],percent(x.planned_used_te_max),percent(x.postfill_used_te_max),[x.used_risk_breach,x.base_risk_breach,x.whole_share_breach,x.whole_name_breach,x.whole_industry_breach,x.whole_beta_breach].join(" / ")]));
      get("v2-quality-table").innerHTML=table(["账户","缺源沿估值峰 / 天数","篮外峰"],packet.quality.filter(x=>selected().includes(x.candidate)).map(x=>[labels[x.candidate],percent(x.missing_source_weight_max)+" / "+x.missing_source_positive_days,percent(x.outside_weight_max)]));
    }
    get("v2-audit-table").innerHTML=table(["独立复核","覆盖","结论 / 边界","manifest"],packet.audits.map(x=>{
      const r=x.receipt;
      return [x.kind,r.account_days===undefined?"全部封板统计":r.account_days+"账户日 / "+r.decision_groups+"决策组 / "+r.stock_rows+"股次",r.account_days===undefined?"独立统计已通过":r.retained_decisions+"retain / "+r.outer_flags+"flags；不是全预算通过",x.manifest_sha256.slice(0,16)+"…"];
    }));
    get("v2-financial-figures").innerHTML=Object.entries(packet.figures).map(([name,caption])=>figure(name,caption)).join("");
    get("v2-results").hidden=false;
    ["v2-window","v2-family"].forEach(id=>get(id).addEventListener("change",showMetrics));
    ["v2-reference","v2-block","v2-holm"].forEach(id=>get(id).addEventListener("change",showPairs));
    get("v2-trailing").addEventListener("change",showRisk);
    showMetrics();
    get("v2-status").textContent="全部开发账户和独立审计已载入；此为2016–2024输入、2020–2024评价的序贯开发研究。v1既有2025–2026最终IR0.7798、未达2的结论完整保留。保留全部负结果、retain和风险超线；已曝光期间不构成v2新独立验证，不因开发高IR自动晋升。";
    get("v2-accounts-caption").textContent="表M1｜完整合并首批、先验补充和风险补充的十六账户（十四新开发账户、原mean和同执行被动）。不同追加时序均留档，不删除失败或不利账户。原生预测为标签单位，旧mean/C1仍保留启发式单位。";
  }
  fetch("research_v2.json").then(response => {
    if (!response.ok) throw new Error(response.status);
    return response.json();
  }).then(packet => {
    if (!packet.development_only || ![12,16].includes(packet.accounts.length)) throw new Error("Unexpected v2 scope");
    get("panel-v2").dataset.status = packet.status;
    get("v2-accounts").innerHTML = '<div class="table-scroll"><table><thead><tr><th>预声明账户</th><th>角色</th><th>机制</th></tr></thead><tbody>' + packet.accounts.map(account =>
      '<tr><th scope="row">'+safe(account.id)+'</th><td>'+safe(account.role === "new" ? "新开发账户" : "归档控制")+'</td><td>'+safe(account.mechanism||account.label||account.id)+'</td></tr>'
    ).join("") + '</tbody></table></div>';
    if(packet.status === "COMPLETE_DEVELOPMENT_RESULTS"){
      complete(packet);get("panel-v2").dataset.methodsReady="true";get("panel-v2").dataset.resultsReady="true";return;
    }
    if (packet.status !== "WAITING_COMPLETE_RESULTS" || packet.metrics !== null || packet.partial_candidate_outcomes_loaded) {
      throw new Error("Complete result rendering requires its audited interface");
    }
    get("v2-status").textContent = "方法与纯X质检已就绪；十二账户完整结果及独立审计未载入，不展示部分收益。仅2016–2024开发研究；2025–2026已曝光，不能称独立验证。";
    get("panel-v2").dataset.methodsReady = "true";
  }).catch(() => {
    get("v2-status").textContent = "v2开发展示数据尚未完整加载；不显示部分结果。请核对公开展示包，v1历史验证仍可在独立页签查阅。";
    get("panel-v2").dataset.methodsReady = "false";
  });
})();
