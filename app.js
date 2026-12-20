'use strict';
const COLORS={strategy:'#087f8c',passive:'#293b49',official:'#3b70ce'};
let DATA;
function chart(id,rows,series,percent=false,tooltip=false){
 const host=document.getElementById(id),w=Math.max(host.clientWidth,300),h=host.clientHeight,left=54,right=18,top=15,bottom=37;
 const all=rows.flatMap(r=>series.map(s=>r[s.key])).filter(Number.isFinite);let lo=Math.min(...all),hi=Math.max(...all);const margin=(hi-lo||1)*.12;lo-=margin;hi+=margin;
 const X=i=>left+i/(rows.length-1)*(w-left-right),Y=y=>top+(hi-y)/(hi-lo)*(h-top-bottom);
 let svg=`<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg"><g font-family="sans-serif" font-size="10" fill="#7b8a95">`;
 for(let i=0;i<=4;i++){const y=top+i*(h-top-bottom)/4,v=hi-i*(hi-lo)/4;svg+=`<line x1="${left}" y1="${y}" x2="${w-right}" y2="${y}" stroke="#edf1f4"/><text x="${left-10}" y="${y+3}" text-anchor="end">${v.toFixed(percent?1:0)}${percent?'%':''}</text>`;}
 for(let i=0;i<=3;i++){const index=Math.round(i*(rows.length-1)/3);svg+=`<text x="${X(index)}" y="${h-10}" text-anchor="${i===0?'start':i===3?'end':'middle'}">${rows[index].trade_date.slice(0,7)}</text>`;}
 svg+='</g>';
 if(lo<0&&hi>0)svg+=`<line x1="${left}" y1="${Y(0)}" x2="${w-right}" y2="${Y(0)}" stroke="#b9c8d2" stroke-dasharray="4 4"/>`;
 for(const s of series){const d=rows.map((r,i)=>(i?'L':'M')+X(i).toFixed(2)+','+Y(r[s.key]).toFixed(2)).join(' ');svg+=`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width||2}" ${s.dash?'stroke-dasharray="6 4"':''}/>`;}
 svg+='</svg>';host.innerHTML=svg;
 if(tooltip){const tip=document.getElementById('nav-tooltip');host.onpointermove=event=>{const rect=host.getBoundingClientRect(),index=Math.max(0,Math.min(rows.length-1,Math.round((event.clientX-rect.left-left)/(w-left-right)*(rows.length-1)))),row=rows[index];tip.hidden=false;tip.textContent=`${row.trade_date}　模型微调 ${row.strategy.toFixed(2)}　指数权重 ${row.passive.toFixed(2)}`;};host.onpointerleave=()=>{tip.hidden=true;};}
}
function render(){
 const mode=document.getElementById('window').value;let rows=DATA.portfolio;
 if(mode==='early')rows=rows.filter(r=>r.trade_date<='2022-12-31');
 if(mode==='later')rows=rows.filter(r=>r.trade_date>='2022-12-30');
 const base=rows[0];const normalized=rows.map(r=>({trade_date:r.trade_date,strategy:r.hgb_mean_fee_only/base.hgb_mean_fee_only*100,passive:r.passive_fee_only/base.passive_fee_only*100,control:r.frozen_targets_fee_only/base.frozen_targets_fee_only*100,relative:((r.hgb_mean_fee_only/r.passive_fee_only)/(base.hgb_mean_fee_only/base.passive_fee_only)-1)*100}));
 chart('nav-chart',normalized,[{key:'passive',color:COLORS.passive,width:2.5},{key:'strategy',color:COLORS.strategy},{key:'control',color:'#cf8946',dash:true}],false,true);
 chart('relative-chart',normalized,[{key:'relative',color:COLORS.strategy}],true);
 document.getElementById('window-summary').textContent=mode==='early'?'2020—2022开发前段：净超额 +2.0523%/年，主动IR 2.6114，实际TE 0.7605%。':mode==='later'?'2023—2024开发后段：净超额 +1.5795%/年，主动IR 1.8610，实际TE 0.7926%。':'全开发期：净超额 +1.8633%/年，主动IR 2.3043，实际TE 0.7733%。这是费用简化模拟，非独立样本外表现；不含滑点、冲击或可成交性限制。';
 chart('index-chart',DATA.replication,[{key:'official_price_nav',color:COLORS.passive,width:2.8},{key:'official_total_nav',color:COLORS.official,dash:true},{key:'proxy_nav',color:COLORS.strategy}]);
}
fetch('data.json').then(r=>{if(!r.ok)throw Error(r.status);return r.json();}).then(data=>{DATA=data;render();document.getElementById('window').addEventListener('change',render);window.addEventListener('resize',render);document.documentElement.dataset.ready='true';}).catch(()=>{document.getElementById('load-error').hidden=false;});
