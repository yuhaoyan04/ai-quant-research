/* Pre-render display LaTeX and bundle figures/fonts into the report reading copy.
 * npm install --prefix /tmp/quant-report-math markdown-it markdown-it-texmath katex
 * node scripts/render_report_html.js /tmp/quant-report-math/node_modules
 */
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const modules = process.argv[2] || process.env.QUANT_REPORT_NODE_MODULES;
if (!modules) throw Error('Pass the node_modules directory containing markdown-it, markdown-it-texmath and katex');
const MarkdownIt = require(path.join(modules, 'markdown-it'));
const texmath = require(path.join(modules, 'markdown-it-texmath'));
const katex = require(path.join(modules, 'katex'));
const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'PROJECT.md'), 'utf8');
const math = [...source.matchAll(/^\$\$\s*\n([\s\S]*?)\n\$\$/gm)];
for (const match of math) katex.renderToString(match[1], {displayMode:true,throwOnError:true,strict:'error'});
if ((source.match(/^\$\$$/gm) || []).length !== math.length * 2) throw Error('Unbalanced display-math fences');
const tables = [...source.matchAll(/^\*\*表 (\d+)　.*\*\*$/gm)].map(x=>Number(x[1]));
const figures = [...source.matchAll(/^\*图 (\d+)　.*\*$/gm)].map(x=>Number(x[1]));
for (const a of [tables,figures]) if (a.some((x,i)=>x!==i+1)) throw Error('Nonconsecutive captions');
const md = new MarkdownIt({html:true,linkify:false}).use(texmath,{engine:katex,delimiters:'dollars',katexOptions:{throwOnError:true,strict:'error'}});
const tokens = md.parse(source,{});
if (tokens.filter(x=>x.type==='table_open').length!==tables.length) throw Error('Every table requires a caption');
let rendered=md.render(source);
if (rendered.includes('katex-error')) throw Error('Formula render error');
rendered=rendered.replace(/<img src="([^"]+)"/g,(all,file)=>{
  const resolved=path.resolve(root,file);
  if (!resolved.startsWith(root+path.sep) || !fs.existsSync(resolved)) throw Error('Invalid figure '+file);
  return '<img src="data:image/png;base64,'+fs.readFileSync(resolved).toString('base64')+'"';
});
// Relative links must remain valid from docs/PROJECT.html.
rendered=rendered.replace(/href="(?!https?:|#|mailto:)([^"]+)"/g,(_,file)=>'href="../'+file+'"');
let css=fs.readFileSync(path.join(modules,'katex/dist/katex.min.css'),'utf8');
css=css.replace(/url\(([^)]+)\)/g,(_,file)=>{
 const f=path.join(modules,'katex/dist',file.replace(/["']/g,''));
 const ext=path.extname(f).slice(1);
 return 'url(data:font/'+ext+';base64,'+fs.readFileSync(f).toString('base64')+')';
});
const license=fs.readFileSync(path.join(modules,'katex/LICENSE'),'utf8').replace(/-->/g,'-- >');
const html='<!doctype html><!-- Bundled KaTeX CSS/fonts license:\n'+license+'\n--><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'+
'<title>A股截面选股研究</title><style>'+css+
'body{max-width:1120px;margin:36px auto;padding:0 24px;color:#253341;font:16px/1.75 system-ui,"Noto Sans CJK SC",sans-serif}h1,h2,h3{color:#174c6e;line-height:1.4}h2{margin-top:42px;border-bottom:1px solid #dce5eb;padding-bottom:8px}img{max-width:100%;height:auto}table{border-collapse:collapse;display:block;overflow-x:auto;font-size:14px;margin:16px 0 24px}th,td{border:1px solid #d6e0e8;padding:8px 12px;vertical-align:top}th{background:#edf4f9}a{color:#176b9a}blockquote{margin:16px 0;padding:8px 18px;border-left:4px solid #8bb1c9;background:#f5f8fb}p:has(>em:only-child){font-size:14px;color:#526775}eqn,eq{display:block;overflow-x:auto;padding:12px 0}.katex-display{overflow-x:auto;overflow-y:hidden}code{font-size:.9em;background:#f2f5f7}@media print{body{font-size:11px;margin:0}h2{break-after:avoid}img,table{break-inside:avoid}table{font-size:10px}}</style><main>'+rendered+'</main></html>';
fs.writeFileSync(path.join(root,'docs/PROJECT.html'),html);
const out=path.join(root, source.includes('<!-- end-to-end-study: v60 -->') ? 'data/processed/a_share_full_rebuild_v60' : source.includes('<!-- end-to-end-study: v56 -->') ? 'data/processed/a_share_entitlements_v56' : source.includes('<!-- data-repair-in-progress: v52 -->') ? 'data/processed/a_share_report_working' : source.includes('<!-- end-to-end-study: v55 -->') ? 'data/processed/a_share_end_to_end_v55' : source.includes('<!-- end-to-end-study: v53 -->') ? 'data/processed/a_share_end_to_end_v53' : source.includes('<!-- end-to-end-study: v51 -->') ? 'data/processed/a_share_end_to_end_v51' : source.includes('<!-- audited-data: v49 -->') ? 'data/processed/a_share_audited_research_v49' : 'data/processed/a_share_report_review_v46');
fs.mkdirSync(out,{recursive:true});
fs.writeFileSync(path.join(out,'render_validation.json'),JSON.stringify({formulas:math.length,tables:tables.length,figures:figures.length,katex_errors:0,all_figures_embedded:true,source_sha256:crypto.createHash('sha256').update(source).digest('hex'),html_sha256:crypto.createHash('sha256').update(html).digest('hex')},null,2));
process.stdout.write(JSON.stringify({formulas:math.length,tables:tables.length,figures:figures.length,katex_errors:0,html_bytes:Buffer.byteLength(html)})+'\n');
