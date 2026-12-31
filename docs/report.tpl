<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>K12 数学解题 · 实验记录</title>
<style>
:root{--ink:#142d39;--sea:#08766b;--fade:#55707a;--border:#d7e2e2;--paper:#f4f7f6}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.75 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft Yahei",sans-serif}main{max-width:1070px;margin:auto;padding:38px 30px 66px}header{display:flex;justify-content:space-between;align-items:center;padding-bottom:12px;border-bottom:2px solid var(--ink);color:var(--sea);font-size:13px;font-weight:650;letter-spacing:1px}header b{letter-spacing:2.1px}h1{font-size:clamp(27px,4vw,46px);line-height:1.3;letter-spacing:-1.2px;margin:34px 0 10px}p{margin:9px 0;color:var(--fade)}h2{font-size:23px;line-height:1.45;margin:37px 0 15px}h2 small{display:inline-block;color:var(--sea);font:600 14px ui-monospace,monospace;margin-right:14px}section,.hero{background:white;border:1px solid var(--border);border-radius:12px;padding:24px}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:24px 0 0}.stats>article{background:white;border:1px solid var(--border);padding:21px;border-radius:10px}.stats strong{font-weight:630;font-size:32px;display:block;font-variant-numeric:tabular-nums;letter-spacing:-.6px;line-height:1.65}.stats>article:first-child,.stats>article:first-child p{background:var(--ink);color:white}.stats p{margin:0;font-size:13px}.intro{max-width:840px;font-size:16px}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:11px;border-bottom:1px solid var(--border)}td:first-child,th:first-child{text-align:left;font-weight:600}th{color:var(--fade);font-size:13px;font-weight:500}tbody tr:nth-child(2){background:#e5f4ef;color:var(--sea);font-weight:650}.scroll{overflow:auto}section p:last-child{margin-bottom:0}.tools{display:flex;gap:8px;align-items:center;flex-wrap:wrap}button{border:1px solid var(--border);background:#fff;color:var(--ink);border-radius:6px;font:inherit;font-size:14px;padding:6px 13px;cursor:pointer}button:hover{border-color:var(--sea)}button[aria-pressed=true]{background:var(--sea);color:#fff;border-color:var(--sea)}.right{margin-left:auto;display:flex;gap:10px;align-items:center}.grid{display:grid;grid-template-columns:1fr 1.25fr;margin-top:22px;gap:28px;align-items:center}.imagebox{display:flex;align-items:center;justify-content:center;gap:10px;min-width:0}figure{margin:0;text-align:center;color:var(--fade);font-size:13px;min-width:0}img{width:100%;max-width:210px;height:auto;border:1px solid var(--border);border-radius:6px;display:block;margin:0 auto 6px}h3{font-size:19px;margin:0 0 10px}dl{margin:0;display:grid;grid-template-columns:130px 1fr;font-size:14px;line-height:2}dt{color:var(--fade)}dd{margin:0;font-weight:560}#key{font:12px ui-monospace,monospace;color:var(--fade)}.note{border-top:1px solid var(--border);margin-top:18px;padding-top:14px;font-size:14px}.note b{color:var(--sea)}.bar{width:100%;height:8px;background:#eef2f2;border-radius:4px;overflow:hidden;margin:5px 0 11px}.bar i{display:block;height:100%;background:var(--sea)}.bars{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;margin:12px 0}.bars b{display:block;font-size:23px;font-weight:600}.bars span{color:var(--fade);font-size:14px}footer{margin-top:28px;border-top:1px solid var(--border);padding-top:14px;font-size:13px;color:var(--fade)}@media(max-width:730px){main{padding:18px 14px}section{padding:15px}.stats,.grid,.bars{grid-template-columns:1fr}.stats>article{padding:13px 17px}.stats strong{font-size:26px}.right{margin-left:0}td,th{padding:9px}header{font-size:11px}.grid{gap:14px}.bars{gap:5px}}@media print{body{background:white}main{padding:0}.tools{display:none}section,.stats{break-inside:avoid}}
</style></head><body><main>
<header><b>K12 / VISION + LANGUAGE</b><span>本地实验记录　·　Apple M1 Pro</span></header>
<h1>模型看懂了图，也算对了吗？</h1>
<p class="intro">把读图、列式、计算拆开看。小模型常能正确读出两列数量，却在求和或求差时输出错误结果。真实几何题上的表现仍然很弱。</p>
<div class="stats">
<article>真实几何题 · 看图答对<strong>@@geo@@</strong><p>Geometry3K 数值子集，准确率 @@gpct@@</p></article>
<article>合成图表题 · 直接回答<strong>@@clear@@</strong><p>混合 SFT 后贪心生成，不限制答案候选</p></article>
<article>合成图表题 · 算式重算<strong>@@executed@@</strong><p>仅用模型生成的操作数，限四种模板</p></article>
</div>
<h2><small>01</small>同一题，模型在哪一步出错</h2>
<section>
<div class="tools"><button data-mode="fixed" aria-pressed="true">重算可纠正</button><button data-mode="step" aria-pressed="false">读数或列式有误</button><button data-mode="ok" aria-pressed="false">原解答正确</button><div class="right"><button id="prev" aria-label="上一题">←</button><span id="index" aria-live="polite"></span><button id="next" aria-label="下一题">→</button></div></div>
<div class="grid"><div class="imagebox"><figure><img id="orig" alt="原题图"><figcaption>原图</figcaption></figure><figure><img id="foil" alt="同题型不同答案的错图"><figcaption>替换图</figcaption></figure></div>
<div><span id="key"></span><h3 id="q"></h3><dl><dt>原图标准答案</dt><dd id="gold"></dd><dt>直接生成</dt><dd id="direct"></dd><dt>带步骤生成</dt><dd id="step"></dd><dt>执行模型算式</dt><dd id="calc"></dd><dt>换图后直接生成</dt><dd id="wrong"></dd></dl></div></div>
<p class="note" id="explain"></p>
</section>
<h2><small>02</small>带步骤回答和重新计算的区别</h2>
<section><div class="bars">
<div><span>直接预测</span><b>@@clear@@</b><div class="bar"><i style="width:@@directPct@@"></i></div></div>
<div><span>生成步骤后取最终答案</span><b>@@reason@@</b><div class="bar"><i style="width:@@reasonPct@@"></i></div></div>
<div><span>提取生成的算式再执行</span><b>@@executed@@</b><div class="bar"><i style="width:@@fixed@@"></i></div></div>
</div>
<p>重算只读取题干与模型写出的首行，不读取图片文件名、标注数量或正确答案。若模型把两个操作数读错，执行器仍然可能出错。该诊断在发现算术错误后追加，尚需用新的独立题组验证。</p></section>
<h2><small>03</small>同一留出集上的视觉对照</h2>
<section><div class="scroll"><table><thead><tr><th>阶段</th><th>原图</th><th>模糊图</th><th>去图</th><th>错图</th><th>纯文本</th><th>带步骤</th></tr></thead><tbody>@@table@@</tbody></table></div>
<p>去图保留原问题，纯文本另给左右两列数量。错图保持问法、绘图方式和样式不变，但答案不同，仍按原图答案计分。</p>
<p>SFT 原图与错图的准确率差为 <b>@@gap@@ 个百分点</b>。按无序数量对做配对自助抽样，95% 区间为 @@lo@@ 至 @@hi@@ 个百分点。192 道题只有 6 个独立数量组合，区间仅供描述。</p>
<p class="note">固定同一份 SFT 权重，改变 5 组采样种子。GRPO 原图均值为 @@grpo@@，标准差 @@gsd@@ 个百分点。GSPO 均值为 @@gspo@@，标准差 @@ssd@@ 个百分点。未观察到有说服力的强化学习增益。</p></section>
<h2><small>04</small>真实题和训练规模</h2><section>
<p><b>Geometry3K</b>　对每张题图保留 196 个视觉向量，单独训练投影层和解码器。按像素去重后使用 1,294 条训练题、201 条验证题和 541 条测试题。测试时看图答对 @@geoHits@@ 题，去图答对 @@missing@@ 题，始终猜训练集最高频答案答对 @@prior@@ 题。</p>
<p><b>MathVista</b>　合成题 SFT 模型在 testmini 前 64 题中，对可用当前数值判分器处理的 34 题命中 @@ext@@。其余包含单位或文字等答案。仅作外部诊断。</p>
<p><b>Qwen2.5-VL-3B</b>　Mac 上完成 8 步 LoRA 小试。首批几何题没有形成有效奖励差异。额外从训练集抽样找到有对有错的一组，分别验证 GRPO 与 GSPO 各 2 次参数更新。RTX 5090 正式训练待运行。</p></section>
<footer>数据来自自制双列图表、Geometry3K 和 MathVista。本页汇总个人复现实验，所有图表均可由仓库中的脚本生成。</footer>
</main><script>
const imgs=@@images@@,samples=@@examples@@,get=id=>document.getElementById(id);
let mode='fixed',pos=0;
function draw(){const records=samples.filter(x=>x.state===mode);pos=(pos+records.length)%records.length;const r=records[pos];
get("orig").src=imgs[r.image];get("foil").src=imgs[r.wrong];
const fields={index:(pos+1)+' / '+records.length,key:r.key,q:r.q,gold:r.answer,direct:r.direct,step:r.step.replace(/\n/g,'　'),calc:r.executed??'无法解析',wrong:r.prediction+'　·　替换图应答 '+r.foil,explain:{fixed:'模型写出了可以得到正确答案的算式，但生成的结果不对。直接执行这行算式能纠正错误。',step:'即便重新计算，答案仍不正确。检查模型是否读错了数量或写错了运算。',ok:'这道题的带步骤回答和重新计算结果都与原图答案一致。'}[mode]};
for(const [k,v] of Object.entries(fields))get(k).textContent=v;
document.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===mode)))}
get("prev").onclick=()=>{pos--;draw()};get("next").onclick=()=>{pos++;draw()};
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;pos=0;draw()});draw()
</script></body></html>
