# -*- coding: utf-8 -*-
import base64, io, os, shutil
from PIL import Image

OUT = r"D:/tmp/result/声光智能重建说明.html"

def img_b64(path, max_w=1800, q=90):
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, int(round(im.height * max_w / im.width))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

fig_dir = r"D:/tmp/result/声光说明_配图"
os.makedirs(fig_dir, exist_ok=True)
pairs = [
    (r"D:/tmp/result/7/Z22_report_example.png", "01_10帧与800帧对照.png"),
    (r"D:/tmp/result/7/Z24_report_curve.png", "02_伪标签帧数曲线.png"),
    (r"D:/tmp/result/7/Z23_report_mouse4_ls.png", "03_小鼠4与光片对照.png"),
    (r"D:/tmp/result/7/Z12_mouse1_3d.png", "04_小鼠1_三维.png"),
    (r"D:/tmp/result/7/Z20_mouse4_raw_vs_clean_3d.png", "05_小鼠4_三维.png"),
]
for src, dst in pairs:
    shutil.copyfile(src, os.path.join(fig_dir, dst))

fig_example = img_b64(pairs[0][0], 1800, 92)
fig_curve = img_b64(pairs[1][0], 1800, 92)
fig_m4ls = img_b64(pairs[2][0], 1800, 92)
fig_m1_3d = img_b64(pairs[3][0], 1400, 90)
fig_m4_3d = img_b64(pairs[4][0], 1600, 90)
fig_arch = img_b64(r"D:/tmp/result/声光说明_配图/00_网络结构.png", 1800, 95)

html = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>用 10 帧标准答案训练模型，把整卷声光变清晰 · 给做光同事的说明</title>
<style>
  :root{
    --bg:#f4f1ea; --card:#ffffff; --ink:#1c2430; --muted:#5d6876; --line:#e3ded3;
    --accent:#d4552b; --accent-soft:#fbe9df; --blue:#1f5c8b; --blue-soft:#e6f0f8;
    --green:#2c7a5b; --green-soft:#e4f2eb; --sand:#f7f3ea;
  }
  *{box-sizing:border-box}
  html{scroll-behavior:smooth}
  body{margin:0;background:var(--bg);color:var(--ink);font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",system-ui,-apple-system,"Segoe UI",sans-serif;font-size:15.5px;line-height:1.78}
  .page{max-width:1080px;margin:0 auto;padding:26px 20px 60px}
  .hero{background:radial-gradient(1200px 500px at 85% -10%, #3a2419 0%, #141920 55%, #0e1217 100%);color:#f3f0e9;border-radius:22px;padding:42px 46px 36px;position:relative;overflow:hidden;box-shadow:0 14px 40px rgba(26,22,16,.16)}
  .hero::after{content:"";position:absolute;right:-120px;top:-120px;width:420px;height:420px;border-radius:50%;background:radial-gradient(circle,rgba(255,138,76,.34),rgba(255,138,76,0) 65%)}
  .kicker{display:inline-flex;align-items:center;gap:8px;font-size:12.5px;letter-spacing:.14em;color:#ffc9a3;border:1px solid rgba(255,201,163,.35);padding:4px 12px;border-radius:999px;margin-bottom:16px}
  .hero h1{font-size:32px;line-height:1.32;margin:0 0 12px;font-weight:800;letter-spacing:.01em}
  .hero h1 em{font-style:normal;color:#ffb27d}
  .hero .sub{font-size:16px;color:#c9d0d8;max-width:760px;margin:0 0 22px}
  .chips{display:flex;flex-wrap:wrap;gap:8px}
  .chip{font-size:12.5px;color:#e6e9ee;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.14);border-radius:999px;padding:5px 12px}
  .chip b{color:#ffd0ad;font-weight:700}
  .stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0 8px}
  .stat{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:16px 18px 14px;box-shadow:0 3px 10px rgba(33,28,20,.04)}
  .stat .num{font-size:27px;font-weight:800;color:var(--accent);line-height:1.15;letter-spacing:-.01em}
  .stat .num small{font-size:14px;font-weight:700;color:var(--ink);margin-left:2px}
  .stat .lab{font-size:12.5px;color:var(--muted);margin-top:4px}
  .toc{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0 6px}
  .toc a{font-size:13px;color:var(--ink);text-decoration:none;background:#fff;border:1px solid var(--line);border-radius:999px;padding:6px 13px}
  .toc a:hover{border-color:var(--accent);color:var(--accent)}
  section{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:30px 36px 28px;margin-top:22px;box-shadow:0 4px 16px rgba(33,28,20,.04)}
  .sec-head{display:flex;align-items:baseline;gap:12px;margin:0 0 14px}
  .sec-no{font-size:13px;font-weight:800;color:var(--accent);background:var(--accent-soft);border-radius:8px;padding:3px 9px;letter-spacing:.05em;white-space:nowrap}
  h2{font-size:22.5px;margin:0;line-height:1.35;font-weight:800}
  h3{font-size:16.5px;margin:22px 0 8px;font-weight:800;color:#17202b}
  p{margin:9px 0}
  .lead{font-size:16px;color:#2c3644}
  .muted{color:var(--muted)}
  .small{font-size:13px;line-height:1.7;color:var(--muted)}
  ul{margin:8px 0 10px;padding-left:22px}
  li{margin:5px 0}
  .grid2{display:grid;grid-template-columns:1.05fr .95fr;gap:22px;align-items:start}
  .grid2.wideleft{grid-template-columns:1.15fr .85fr}
  .box{background:var(--sand);border:1px solid var(--line);border-radius:14px;padding:15px 18px}
  .box.blue{background:var(--blue-soft);border-color:#cfe2f1}
  .box.green{background:var(--green-soft);border-color:#cfe6da}
  .box.warn{background:#fff6e9;border-color:#f2ddb8}
  .box h4{margin:0 0 6px;font-size:14.5px;font-weight:800}
  .box p,.box li{font-size:14px;margin:4px 0}
  .diagram{background:#fbfaf7;border:1px solid var(--line);border-radius:14px;padding:10px 8px 4px;margin:12px 0 8px;overflow-x:auto}
  .diagram svg{display:block;width:100%;min-width:900px;height:auto}
  figure{margin:18px 0 6px}
  figure img{width:100%;display:block;border-radius:12px;border:1px solid #e7e2d8;background:#0b0b0b}
  figure.light img{background:#fff}
  figcaption{font-size:12.8px;color:var(--muted);margin-top:8px;line-height:1.65;padding:0 4px}
  figcaption b{color:#2a3440}
  .fig-narrow{max-width:840px;margin-left:auto;margin-right:auto}
  .tablewrap{overflow-x:auto;margin:12px 0 6px}
  table{border-collapse:collapse;width:100%;font-size:13.5px}
  th,td{padding:8px 10px;border-bottom:1px solid #ebe6dc;text-align:right;white-space:nowrap}
  th{background:#f8f5ee;font-weight:700;color:#37414f;border-bottom:1px solid #dcd5c8}
  th:first-child,td:first-child{text-align:left}
  td.note,th.note{text-align:left;white-space:normal}
  tr.hi td{background:#fff3ec;font-weight:700;color:#8f3514}
  tr.bad td{color:#8a5a4a;background:#fbf8f4}
  .tag{display:inline-block;font-size:11.5px;padding:1px 8px;border-radius:999px;background:var(--accent-soft);color:#9b3d19;font-weight:700;margin-left:6px}
  .tag.gray{background:#ecebe7;color:#5c6570}
  .iocards{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:10px 0}
  .iocard{border:1px solid var(--line);border-radius:12px;padding:11px 13px;background:#fcfbf8}
  .iocard .tt{display:flex;align-items:center;gap:7px;font-weight:800;font-size:13.5px;margin-bottom:3px}
  .dot{width:10px;height:10px;border-radius:3px;display:inline-block;flex:none}
  .iocard p{font-size:12.5px;color:var(--muted);margin:2px 0;line-height:1.6}
  .outcard{border:1px solid #e4d4c6;background:#fdf7f1;border-radius:12px;padding:11px 14px;margin-top:8px}
  .mcards{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;margin:10px 0 4px}
  .mcard{border:1px solid var(--line);border-radius:12px;padding:11px 14px;background:#fcfbf8}
  .mcard .tt{font-weight:800;font-size:13.8px;margin-bottom:4px;color:#9b3d19}
  .mcard p{font-size:13px;color:#3a4450;margin:3px 0;line-height:1.7}
  .mcard .f{font-family:Consolas,monospace;font-size:12px;background:#f1eee7;border-radius:5px;padding:1px 6px;color:#3b4450}
  .archbox{background:#fbfaf7;border:1px solid var(--line);border-radius:14px;padding:12px 12px 6px;margin:12px 0 6px;overflow-x:auto}
  .archbox svg{display:block;width:100%;min-width:720px;height:auto}
  @media print{.archbox svg{min-width:0}}
  .takeaway{margin:16px 0 4px;border-left:4px solid var(--accent);background:#fdf4ee;padding:12px 16px;border-radius:0 12px 12px 0;font-size:14.5px}
  .takeaway b{color:#9b3d19}
  .kbd{font-family:Consolas,monospace;font-size:12.5px;background:#f1eee7;border:1px solid #e0dbd0;border-radius:5px;padding:1px 6px;color:#3b4450}
  footer{margin-top:22px;color:var(--muted);font-size:12.5px;line-height:1.8;padding:0 6px}
  @media (max-width:820px){
    .hero{padding:28px 22px}.hero h1{font-size:24px}
    .stats,.iocards{grid-template-columns:repeat(2,1fr)}
    .grid2,.grid2.wideleft{grid-template-columns:1fr}
    section{padding:22px 18px}
  }
  @media print{
    body{background:#fff;font-size:11px}
    .page{max-width:none;padding:0}
    .hero{border-radius:0}
    section{break-inside:auto;box-shadow:none;padding:14px 16px;margin-top:10px}
    #s3{break-before:page}
    .toc{display:none}
    .sec-head,h2,h3,h4{break-after:avoid}
    figure,.tablewrap,.box,.takeaway,.iocards,.mcards{break-inside:avoid}
    .tablewrap{overflow:visible}
    .diagram{overflow:visible;padding:6px 6px 2px}
    .diagram svg{min-width:0}
    table{font-size:10.4px}
    th,td{padding:5px 6px}
  }
</style>
</head>
<body>
<div class="page">

  <header class="hero">
    <h1>用 <em>10 帧“标准答案”</em>，训练一个模型把整卷声光变清晰</h1>
    <div class="chips">
      <span class="chip"><b>只用原声光</b> 作为模型输入</span>
      <span class="chip"><b>不用光片</b> 做标签或输入</span>
      <span class="chip"><b>小鼠1</b> 10 帧训练 · 全 1000 帧输出</span>
      <span class="chip"><b>小鼠4</b> 零样本验证 · 998 帧输出</span>
    </div>
  </header>

  <div class="stats">
    <div class="stat"><div class="num">10<small>帧</small></div><div class="lab">伪标签数量，仅占整卷 1%（每 ~0.89 mm 一帧）</div></div>
    <div class="stat"><div class="num">7.5<small>分钟</small></div><div class="lab">网络训练时间（单张 RTX 4060 8 GB，3000 步）</div></div>
    <div class="stat"><div class="num">0.07<small>秒/帧</small></div><div class="lab">训练后推理，整卷 1000 帧约 1 分钟</div></div>
    <div class="stat"><div class="num">0.660</div><div class="lab">与规则处理结果的一致性 IoU（尾段 40 帧，未参与训练）</div></div>
  </div>

  <nav class="toc">
    <a href="#s0">30 秒看懂</a>
    <a href="#s1">① 全流程一张图</a>
    <a href="#s2">② 伪标签怎么来</a>
    <a href="#s3">③ 网络与训练结果</a>
    <a href="#s4">④ 全卷输出：txt / 3D</a>
    <a href="#s5">⑤ 小鼠4 与光片对照</a>
    <a href="#s6">⑥ 边界与论文表述</a>
  </nav>

  <section id="s0">
    <div class="sec-head"><span class="sec-no">30 秒</span><h2>如果只看三句话</h2></div>
    <ul class="lead">
      <li><b>问题：</b>原始声光每一帧都有明显的轴向拖尾，深层和浅层血管糊在一起；我们之前做了一套<b>规则分层处理方法</b>，能把它们压成清晰的分层血管，但单帧约 3 秒，而且步骤多。</li>
      <li><b>做法：</b>只从整卷里挑 <b>10 帧（1%）</b>，用规则分层方法先生成“标准答案”，称为<b>伪标签</b>；再教一个只看原声光的轻量神经网络。就像只给 10 份标准答案，让它学会处理整本练习册。</li>
      <li><b>结果：</b>训练好的网络处理整卷只要 <b>0.07 秒/帧</b>，与规则方法结果的一致性、形状和总能量都追平用 800 帧全量标签训练的版本；<b>只用小鼠1 训练的模型，直接处理小鼠4 也基本可用</b>。</li>
    </ul>
    <div class="box warn" style="margin-top:10px">
      <h4>先说清楚一个容易误解的点</h4>
      <p>这里的“标准答案”是<b>规则分层方法算出来的结果</b>，<b>不是光片真值</b>。光片在方案设计阶段参与了：帮我们定“分层要达到多清晰、多薄”，提供表面弧/层位形态、血管直径与间距的参照，并用于结果校验。但<b>伪标签的每个像素值都不是从光片来的</b>，光片<b>不进入伪标签计算、不参与训练、也不输入网络</b>。所以全文说“与规则方法结果一致”，不说“恢复真值”。</p>
    </div>
  </section>

  <section id="s1">
    <div class="sec-head"><span class="sec-no">01</span><h2>全流程一张图</h2></div>
    <p class="lead">左边是原始数据，中间是“用标准答案训练网络”，右边是产物。真正消耗伪标签的只有 10 帧，其余帧全程没有标签。</p>

    <div class="diagram">
    <svg viewBox="0 0 1120 350" xmlns="http://www.w3.org/2000/svg" font-family="Microsoft YaHei, PingFang SC, sans-serif">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9.2" refY="5" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="#4f5a67"/>
        </marker>
        <marker id="arrO" viewBox="0 0 10 10" refX="9.2" refY="5" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="#d4552b"/>
        </marker>
        <marker id="arrB" viewBox="0 0 10 10" refX="9.2" refY="5" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="#1f5c8b"/>
        </marker>
        <style>
          .bx{rx:12;stroke-width:1.6}
          .ttl{font-size:15px;font-weight:800;fill:#1c2430}
          .sub{font-size:11.6px;fill:#5d6876}
          .lab{font-size:11.4px;fill:#6b7480}
          .hl{font-size:11.4px;fill:#b8451f;font-weight:700}
        </style>
      </defs>

      <rect x="18" y="104" width="168" height="78" class="bx" fill="#fff3e9" stroke="#e6b391"/>
      <text x="32" y="127" class="ttl">原始声光</text>
      <text x="32" y="148" class="sub">单帧 1000 A-line × 457 深度</text>
      <text x="32" y="167" class="sub">整卷 1000 帧（Y=0–10 mm）</text>

      <path d="M186,128 C212,128 208,74 232,68" fill="none" stroke="#d4552b" stroke-width="1.8" marker-end="url(#arrO)"/>
      <path d="M186,158 C212,158 208,214 232,220" fill="none" stroke="#4f5a67" stroke-width="1.9" stroke-dasharray="6 4" marker-end="url(#arr)"/>

      <rect x="236" y="34" width="176" height="68" class="bx" fill="#fff8f3" stroke="#e6b391"/>
      <text x="250" y="57" class="ttl">分层抽 10 帧</text>
      <text x="250" y="76" class="sub">帧号 0, 89, 178 … 799</text>
      <text x="250" y="93" class="sub">Y 每 ~0.89 mm 一帧</text>

      <rect x="444" y="34" width="156" height="68" class="bx" fill="#eef5fb" stroke="#b9d3e8"/>
      <text x="458" y="57" class="ttl">规则分层方法</text>
      <text x="458" y="76" class="sub">单帧约 3 秒（CPU）</text>
      <text x="458" y="93" class="sub">10 帧共约 30 秒</text>

      <rect x="634" y="34" width="170" height="68" class="bx" fill="#e9f5ee" stroke="#b3d8c2"/>
      <text x="648" y="57" class="ttl">10 帧伪标签</text>
      <text x="648" y="76" class="sub">“标准答案”：层位置 + 亮度</text>
      <text x="648" y="93" class="sub">不是二值图，也不是光片</text>

      <path d="M412,68 L438,68" fill="none" stroke="#6b7480" stroke-width="1.8" marker-end="url(#arr)"/>
      <path d="M600,68 L628,68" fill="none" stroke="#6b7480" stroke-width="1.8" marker-end="url(#arr)"/>
      <path d="M719,102 L719,128" fill="none" stroke="#d4552b" stroke-width="1.8" marker-end="url(#arrO)"/>
      <text x="728" y="120" class="hl">监督</text>

      <rect x="618" y="132" width="202" height="84" class="bx" fill="#fdeee6" stroke="#d4552b" stroke-width="2"/>
      <text x="633" y="156" class="ttl" fill="#9b3d19">重建网络</text>
      <text x="633" y="175" class="sub">只看当前帧原声光（3 个派生量）</text>
      <text x="633" y="193" class="sub">轻量卷积网络 · 约 830 万参数</text>
      <text x="633" y="210" class="sub">训练约 7.5 分钟（3000 步）</text>

      <rect x="868" y="132" width="176" height="84" class="bx" fill="#eef5fb" stroke="#b9d3e8"/>
      <text x="882" y="156" class="ttl">全卷推理 0.07 s/帧</text>
      <text x="882" y="175" class="sub">1000 帧约 1 分钟</text>
      <text x="882" y="193" class="sub">每帧仅前向一次，无需规则方法</text>
      <text x="882" y="210" class="sub">也不需要光片或相邻帧</text>
      <path d="M820,174 L862,174" fill="none" stroke="#d4552b" stroke-width="1.8" marker-end="url(#arrO)"/>

      <rect x="868" y="28" width="228" height="68" class="bx" fill="#fbfaf7" stroke="#d8d2c5"/>
      <text x="882" y="51" class="ttl">txt（与原始 data/1、4 同格式）</text>
      <text x="882" y="70" class="sub">1000 行 × 500 列，tab，3 位小数</text>
      <text x="882" y="87" class="sub">物理包络幅度，可直接用原来软件看</text>
      <path d="M956,132 L956,102" fill="none" stroke="#1f5c8b" stroke-width="1.6" marker-end="url(#arrB)"/>

      <rect x="868" y="242" width="228" height="62" class="bx" fill="#fbfaf7" stroke="#d8d2c5"/>
      <text x="882" y="265" class="ttl">3D 体数据（检查血管连贯）</text>
      <text x="882" y="284" class="sub">逐帧堆叠 + 体渲染，可先看后处理</text>
      <path d="M956,220 L956,238" fill="none" stroke="#1f5c8b" stroke-width="1.6" marker-end="url(#arrB)"/>

      <path d="M102,182 L102,324 L719,324 L719,218" fill="none" stroke="#4f5a67" stroke-width="2" stroke-dasharray="7 5" marker-end="url(#arr)"/>
      <text x="118" y="342" class="lab">同一帧原声光也直接作为推理输入（推理时不看标签）</text>

      <rect x="236" y="196" width="176" height="60" class="bx" fill="#f6f5f1" stroke="#d8d2c5" stroke-dasharray="5 4"/>
      <text x="250" y="220" class="ttl" fill="#56606c">其余 990 帧：无标签</text>
      <text x="250" y="241" class="sub">其中 800–999 用于尾段测试</text>

      <rect x="236" y="264" width="340" height="64" class="bx" fill="#f4f7f3" stroke="#b9cfb9" stroke-dasharray="5 4"/>
      <text x="250" y="282" class="ttl" fill="#3f6b52">光片（yf 数据）：目标与位置形态参照</text>
      <text x="250" y="299" class="sub">定清晰度目标；给表面弧/层位、血管尺寸/间距参照</text>
      <text x="250" y="315" class="sub">只作参照，不进入标签计算、训练和网络输入</text>
    </svg>
    </div>
    <p class="small">可以把这个网络想成“看了 10 份标准答案后学会做题的人”：它不知道规则分层方法的具体步骤，只从 10 对“原声光帧 → 清晰层强度图”里学会映射关系，然后自己处理剩下 990 帧。它也不需要光片、相邻帧或标签。</p>
  </section>

  <section id="s2">
    <div class="sec-head"><span class="sec-no">02</span><h2>伪标签是什么？怎么做的？</h2></div>
    <div class="grid2">
      <div>
        <h3>“标准答案”来自一套已经验证过的规则分层方法</h3>
        <p>这套方法只看<b>单帧原声光</b>，按固定步骤处理：先去卷积压窄轴向拖尾，再拟合脑表面弧，按“浅层优先、抑制深部拖尾和振荡”的规则把层连起来，并清理毛刺。输出是逐像素的<b>连续层强度</b>，不是 0/1 二值图；单帧 CPU 约 3 秒，整卷 1000 帧约 10 分钟（24 核并行）。</p>
        <p>为了训练快速网络，我们只挑 <b>10 帧</b> 让规则方法先生成答案（共约 30 秒），这 10 帧的结果就是<b>伪标签</b>。</p>
        <h3>为什么是 10 帧，而且必须“沿 Y 均匀铺开”</h3>
        <p>这 10 帧是从 0–799 帧里等间隔取的：</p>
        <div class="box" style="padding:11px 14px">
          <p style="margin:0"><b>帧号：</b>0, 89, 178, 266, 355, 444, 533, 621, 710, 799<br>
          <b>Y 位置：</b>0, 0.89, 1.78, 2.66, 3.55, 4.44, 5.33, 6.21, 7.10, 7.99 mm（相邻约 0.89 mm）</p>
        </div>
        <p>整卷扫描时，脑表面深度、血管密度和信号强弱会沿 Y 变化：小鼠1 的表面中位位置在 130~250 层之间移动。沿 Y 均匀抽 10 帧，就能把这些状态都“看”到；<b>800–999 帧（8–10 mm）一帧都没用</b>，专门留着测试尾段。</p>
        <p>反例：如果只取最前面的 50 帧（标签数多 5 倍），网络只见过前段状态，后段和尾段就明显变差（IoU 0.608、能量 121.2%）。所以关键不是“标签越多越好”，而是<b>沿扫描方向覆盖变化</b>。</p>
      </div>
      <div>
        <div class="box blue">
          <h4>标签长什么样：不是 0/1，而是“位置 + 亮度”</h4>
          <p>规则分层方法对每帧给出两件事：<b>哪些像素是血管层</b>，以及<b>这一层有多亮</b>。写成一句话：</p>
          <p style="text-align:center;font-size:14.5px"><b>伪标签 = 层位置 × 相对层强度</b></p>
          <p class="small" style="margin-top:4px">具体做法：把规则方法输出的层强度按该帧 99.5% 分位亮度归一化到 0~4；层外置 0，层内保留相对亮度（普通层约 1，越亮或越厚数值越大）。每帧单独归一化，避免整卷逐帧明暗差异影响训练。这样网络一次就学会“哪里是层、有多亮”，而不是只学一个二值轮廓。</p>
        </div>
        <div class="box green" style="margin-top:12px">
          <h4>为什么不会“瞎编”血管</h4>
          <ul style="margin:4px 0 2px;padding-left:18px">
            <li>伪标签来自同一帧原声光，是规则方法的确定性输出；</li>
            <li>网络推理时只能看到由同一帧派生出的 3 个量，看不到光片、标签或相邻帧；</li>
            <li>因此它只能学“从这一帧声光能推断出的结构”，无法凭空加入声光里没有的信息。</li>
          </ul>
          <p class="small" style="margin-bottom:0">但要注意：<b>规则方法本身的系统误差也会被网络继承</b>（例如尾段个别帧偏亮）。所以这是“与规则方法结果一致”，不是“达到真实解剖”。</p>
        </div>
        <div class="box" style="margin-top:12px">
          <h4>光片做了什么：定目标、给位置形态参照，但不进标签</h4>
          <p class="small"><b>① 设计伪标签方案时就用了：</b>用光片定“分层要达到的清晰度/厚度目标”（压成较薄的一层、深层只占很小比例），并参照光片的表面弧与层位形态、血管直径和间距，用来选规则方法的参数、判断层压得够不够干净。所以做伪标签阶段光片确实承担了<i>清晰度目标</i>和<i>位置/形态参照</i>两类参考。</p>
          <p class="small"><b>② 结果校验：</b>规则方法/网络输出再与光片表面血管形态对照（如图 5 小鼠4 与 yf/4）。</p>
          <p class="small" style="margin-bottom:0"><b>但它不进入伪标签本身：</b>伪标签的像素值全部由同一帧原声光经规则方法算出，光片没有参与标签数值或掩膜，也不进训练损失、网络输入和推理。原因是光片只有表层约 100–200 μm 的壳层有有效信号，深层没有真值；它与声光对比机制不同，只能近似配准、不能逐像素对应。</p>
        </div>
      </div>
    </div>
  </section>

  <section id="s3">
    <div class="sec-head"><span class="sec-no">03</span><h2>重建网络与训练结果</h2></div>
    <p class="lead">网络结构本身很标准：一种编码器–解码器结构的卷积网络（常称 UNet）。真正特别的是<b>输入怎么构造</b>和<b>只给很少标签怎么训</b>。它只吃同一帧原声光算出的 3 个量。</p>

    <figure class="light">
      <img src="__FIG_ARCH__" alt="重建网络结构">
      <figcaption><b>图 1　重建网络结构（一次只看一帧）。</b>网络输入只有同一帧原声光算出的 3 个量，光片、相邻帧、标签都不进入网络；输出是与原图等尺寸的非负层强度图。训练时用它和 10 帧规则分层方法结果（伪标签）逐像素比对，推理时不再需要规则方法和标签。</figcaption>
    </figure>

    <div class="iocards">
      <div class="iocard">
        <div class="tt"><span class="dot" style="background:#d4552b"></span>输入 1：平滑声光 P</div>
        <p>原帧做轻度高斯平滑并按 99.5 分位归一化，保留整体明暗与血管形态。</p>
      </div>
      <div class="iocard">
        <div class="tt"><span class="dot" style="background:#1f5c8b"></span>输入 2：局部高通 ΔP</div>
        <p>P 减去强平滑版 P（σ=3）。突出薄层边界和层间暗缝，抑制大尺度拖尾与背景雾。</p>
      </div>
      <div class="iocard">
        <div class="tt"><span class="dot" style="background:#2c7a5b"></span>输入 3：相对表面深度 d</div>
        <p>每个像素距表面弧多少行，按 1/40 缩放并限制范围。表面弧由同一帧原声光拟合，告诉网络“这里在表面下多深”。</p>
      </div>
    </div>
    <div class="outcard">
      <b>输出：</b>同尺寸单通道层强度图（457 深度 × 1000 A-line），非负、无上限；背景≈0，大于 0.04 通常算血管层。几何与输入完全对齐，按帧堆叠就是 3D 体数据。
    </div>
    <p class="small" style="margin-top:8px">技术细节（需要时查阅）：轻量卷积网络（4 级、约 830 万参数）；输入 256×256 图像块、batch 8、训练 3000 步约 7.5 分钟（RTX 4060 8 GB）；损失为血管像素加权 5 倍的绝对误差 + 0.5 倍输出梯度约束（保护层边缘）；采用常用自适应优化器，初始学习率 4×10⁻⁴ 并按余弦退火。</p>

    <figure class="light">
      <img src="__FIG_EXAMPLE__" alt="10帧伪标签模型与800帧全量模型对照">
      <figcaption><b>图 2　同一帧、同一区域放大对照。</b>第 1 列是原始声光，能看到明显的竖向拖尾；第 2 列是规则分层方法的结果（参考标准）；第 3 列是仅用 <b>10 帧</b>伪标签训练出的网络；第 4 列是用 <b>800 帧</b>伪标签训练出的网络。10 帧版本与 800 帧版本肉眼几乎无差别。图中蓝线是表面位置；IoU 表示二值血管层重叠程度（1 为完全重合），能量比表示输出总强度是参考结果的百分比（100% 为总量相符）。</figcaption>
    </figure>

    <h3>不同标签数的定量对照（小鼠1，全部指标都在未参与训练的帧上统计）</h3>
    <div class="tablewrap">
      <table>
        <thead><tr>
          <th>伪标签帧数</th><th>抽样方式</th><th>尾段 40 帧 IoU<br><span class="small">800–999 中抽 40 帧</span></th><th>尾段 40 帧<br>召回 / 精确</th><th>尾段 3 帧 IoU<br><span class="small">950 / 980 / 995</span></th><th>12 抽样帧 IoU</th><th>尾段 40 帧<br>能量比</th><th>深 &gt;40 行能量</th>
        </tr></thead>
        <tbody>
          <tr><td>5 帧</td><td>沿 Y 分层</td><td>0.641</td><td>0.836 / 0.733</td><td>0.585</td><td>0.669</td><td>108.4%</td><td>0.30%</td></tr>
          <tr class="hi"><td>10 帧 <span class="tag">推荐</span></td><td>沿 Y 分层</td><td>0.660</td><td>0.863 / 0.737</td><td>0.617</td><td>0.692</td><td>109.6%</td><td>0.38%</td></tr>
          <tr><td>20 帧</td><td>沿 Y 分层</td><td>0.665</td><td>0.882 / 0.730</td><td>0.600</td><td>0.690</td><td>111.1%</td><td>0.71%</td></tr>
          <tr><td>50 帧</td><td>沿 Y 分层</td><td>0.653</td><td>0.910 / 0.698</td><td>0.593</td><td>0.684</td><td>113.8%</td><td>0.48%</td></tr>
          <tr><td>200 帧</td><td>沿 Y 分层</td><td>0.653</td><td>0.914 / 0.695</td><td>0.602</td><td>0.683</td><td>115.3%</td><td>0.90%</td></tr>
          <tr><td>800 帧（全量）</td><td>0–799 全部</td><td>0.654</td><td>0.917 / 0.696</td><td>0.599</td><td>0.681</td><td>115.5%</td><td>0.81%</td></tr>
          <tr class="bad"><td>50 帧 <span class="tag gray">反例</span></td><td>只取前 50 帧</td><td>0.608</td><td>0.929 / 0.638</td><td>0.574</td><td>0.628</td><td>121.2%</td><td>1.09%</td></tr>
        </tbody>
      </table>
    </div>

    <h3>表里的指标怎么读</h3>
    <div class="mcards">
      <div class="mcard">
        <div class="tt">IoU（交并比，越高越好，最高 1）</div>
        <p>先把网络输出和参考结果各自划成“血管层区域”：输出 &gt; 0.04 算血管，参考结果 &gt; 0.02 算血管。再看两块区域重叠得有多好：</p>
        <p><span class="f">IoU = 交集面积 ÷ 并集面积</span></p>
        <p>1 表示两块区域完全重合，0 表示完全不重合。表里的参考结果来自规则分层方法，不是光片。经验上 0.6 以上说明主干和大部分分支都对上了，0.65 左右与“用 800 帧全量标签训练”持平。</p>
      </div>
      <div class="mcard">
        <div class="tt">能量比 E（越接近 100% 越好）</div>
        <p>网络输出所有像素的强度总和 ÷ 参考结果的总强度 ×100%。</p>
        <p><span class="f">E = Σ网络输出 ÷ Σ参考结果 × 100%</span></p>
        <p>100% 表示总亮度刚好一致；大于 100% 表示偏亮、拖尾压得不够（过保留），小于 100% 表示偏暗、弱层被压没。它只看总量，不看位置，所以要和 IoU 一起读。表中的能量比与图 3 曲线同为尾段 40 帧（800–999 内抽 40 帧）的汇总口径。</p>
      </div>
      <div class="mcard">
        <div class="tt">召回率 / 精确率（要配对看）</div>
        <p><b>召回率</b>：参考结果里判为血管的像素，网络也判为血管的比例，越高漏得越少。<br><b>精确率</b>：网络判为血管的像素里，参考结果也是血管的比例，越高点亮得越准。</p>
        <p><span class="f">召回 = 命中像素 ÷ 参考血管像素</span><br><span class="f">精确 = 命中像素 ÷ 网络判为血管像素</span></p>
        <p>表里“召回 / 精确”一列就是这两个数（尾段 40 帧）：5 帧 0.836 / 0.733，10 帧 0.863 / 0.737，800 帧 0.917 / 0.696。标签多了召回略升，但精确率下降、能量比升高（背景被多点亮），所以只看召回会被误导。小鼠4 16 帧零样本为召回 0.874、精确 0.763，能量 102.9%，三项都在小鼠1 10 帧模型的同一水平（约 0.86–0.88、0.74–0.76、100–110%），说明跨小鼠可用。</p>
      </div>
      <div class="mcard">
        <div class="tt">深 &gt;40 行残留能量（越低越好）</div>
        <p>从表面弧往下数超过 40 行（每行约 2.1 μm，约 84 μm）的深层区域，网络输出能量占整帧总能量的百分比。</p>
        <p><span class="f">深残留 = 深层能量 ÷ 整帧能量 × 100%</span></p>
        <p>理想应接近 0。偏大说明深层还残留拖尾或鬼影没压掉；规则分层方法本身也会留下很小一部分，约 0.3–0.9%。小鼠4 零样本为 0.27%，与小鼠1 同一水平（略低）。</p>
      </div>
    </div>

    <figure class="light">
      <img src="__FIG_CURVE__" alt="伪标签帧数与指标关系曲线">
      <figcaption><b>图 3　标签数量与质量曲线。</b>横轴是伪标签帧数（对数刻度），800 为全量。10 帧就已进入平台：尾段 40 帧 IoU 0.660、能量比 109.6%，与 800 帧（0.654、115.5%）持平甚至能量更稳。5 帧仍可用（0.641、108.4%），作为鲁棒性下界；灰色 × 是“只取前 50 帧”的反例，标签更多却全线更差。尾段 950/980/995 帧的过保留在所有设置（包括 800 帧）中都在，属于规则方法尾段/表面拟合的问题，再加标签不能解决。</figcaption>
    </figure>
    <div class="takeaway"><b>一句话结论：</b>伪标签不是越多越好——<b>10 帧沿 Y 均匀铺开</b>（覆盖表面深度和信号变化）就已与 800 帧全量训练持平，标签用量只有 1%。</div>
  </section>

  <section id="s4">
    <div class="sec-head"><span class="sec-no">04</span><h2>整卷输出：txt 与 3D</h2></div>
    <div class="grid2 wideleft">
      <div>
        <h3>txt：按 data/1、data/4 的原始格式给回</h3>
        <p>网络直接输出的是相对层强度（无量纲）。为了能像看原始声光一样打开，我们把它换算回物理包络幅度，并写成与原始 txt 相同的格式：</p>
        <ul>
          <li><b>尺寸：</b>每帧 <b>1000 行 × 500 列</b>，tab 分隔，3 位小数（与原始 data 的 txt 相同）；</li>
          <li><b>帧号与方向：</b>小鼠1 为 0–999.txt，小鼠4 为 0–997.txt（共 998 帧，原始缺 998/999 帧）；奇数帧已翻回原始反扫方向，和同编号原始帧左右一致，可直接叠看；</li>
          <li><b>有效范围：</b>第 20–339 列是深度窗（对应原声光 RF 20:340，约 0.96 mm），其余列置 0；</li>
          <li><b>数值：</b>去背景后的物理包络幅度（非负，约 0~0.15），已换算回与原始声光相同的量级；原始 txt 是带正负号的射频（RF）信号，这里是包络，所以不会出现负值。</li>
        </ul>
        <div class="box warn">
          <h4>打开时注意</h4>
          <p>用平时看原始声光 txt 的软件直接打开即可。它是“处理后的包络”，不是原始 RF：显示会比原始 RF 干净（没有竖向拖尾），量级与原始包络一致（最大约 0.1–0.15）。与同帧号原声光叠看，位置一致。</p>
        </div>
      </div>
      <div>
        <div class="box">
          <h4>处理时间账本（小鼠1 全卷）</h4>
          <ul style="margin:4px 0 0;padding-left:18px">
            <li>10 帧规则处理：约 30 秒（CPU）</li>
            <li>训练网络：约 7.5 分钟（RTX 4060）</li>
            <li>全卷 1000 帧推理：约 70 秒</li>
            <li>txt 导出：约 1 分钟</li>
            <li><b>合计约 10 分钟</b>，得到整卷 1000 帧结果</li>
          </ul>
        </div>
      </div>
    </div>

    <h3>3D 展示与血管连贯性</h3>
    <p>把 1000 帧（小鼠4 为 998 帧）逐帧堆叠成体数据，沿 Y 做 2× 显示降采样后做体渲染；颜色表示强度/深度，橙金亮处是靠近观察者或信号强的层。下面是小鼠1 全卷 3D（仅做显示降采样）：</p>
    <figure class="fig-narrow">
      <img src="__FIG_M1_3D__" alt="小鼠1全卷3D重建">
      <figcaption><b>图 4　小鼠1 全卷 3D（10 帧伪标签训练的网络，1000 帧）。</b>四个视角：右前上方斜视、左前上方斜视、X–Y 俯视（看血管网连通）、中央皮层局部放大。深度方向按 ×3.5 显示以便看清层结构；2 mm 标尺为横向真实尺度。主干与分支连续，表面弧清晰。</figcaption>
    </figure>

    <div class="tablewrap">
      <table>
        <thead><tr><th>连续性指标（3D 掩膜，阈值 0.04）</th><th>小鼠1 原始输出</th><th>小鼠1 轻接续后</th><th>小鼠4 原始输出</th><th>小鼠4 轻接续后</th></tr></thead>
        <tbody>
          <tr><td>相邻 Y 帧重叠 Dice</td><td>0.858（最低 0.604）</td><td>0.955（最低 0.902）</td><td>0.825（最低 0.403）</td><td>0.946（最低 0.796）</td></tr>
          <tr><td>3D 连通块数</td><td>1454</td><td>54</td><td>3098</td><td>84</td></tr>
          <tr><td>最大连通块占比</td><td>98.4%</td><td>99.3%</td><td>92.2%</td><td>96.3%</td></tr>
          <tr><td>≥200 体素块覆盖</td><td>48 个 / 99.3%</td><td>48 个 / 99.3%</td><td>150 个 / 99.0%</td><td>84 个 / 100%</td></tr>
        </tbody>
      </table>
    </div>
    <p class="small">Dice 是相邻两帧血管区域的重合度，1 表示完全重合。“轻接续”= 沿 Y 高斯平滑 σ=1.3 帧（26 μm）+ 沿 Y 闭运算 5 帧（约 100 μm）接上小断口 + 去掉 &lt;200 体素的孤立碎片；<b>不是必需步骤</b>，只是让 3D 画面更干净、帧间更稳。原始输出的主干本来就连通（小鼠1 最大块 98.4%，小鼠4 最大块 92.2%），接续只减少毛刺和零散小碎片。</p>
  </section>

  <section id="s5">
    <div class="sec-head"><span class="sec-no">05</span><h2>跨小鼠零样本：小鼠1 训练 → 小鼠4</h2></div>
    <p class="lead">小鼠4 与小鼠1 由同一台机器、同一套流程采集。我们<b>没有用小鼠4 任何标签训练</b>，直接把小鼠1 10 帧训练出的网络用到小鼠4 全部 998 帧上。为了给零样本结果打分，只在小鼠4 上抽了 <b>16 帧</b>（帧号 50, 150, 250, 350, 450, 550, 650, 750, 850, 900, 930, 950, 970, 980, 990, 995，覆盖全卷），用规则分层方法各算一份结果当“参考答案”，再把这 16 帧的网络输出与参考答案逐像素比较。这 16 帧结果<b>只用于评估，不参与训练</b>。</p>
    <div class="stats" style="grid-template-columns:repeat(4,1fr);margin:12px 0 4px">
      <div class="stat"><div class="num">0.688</div><div class="lab">16 帧参考结果 IoU</div></div>
      <div class="stat"><div class="num">102.9%</div><div class="lab">能量比（接近 100% 为刚好）</div></div>
      <div class="stat"><div class="num">0.874</div><div class="lab">召回率（参考结果有的层，网络找到 87.4%）</div></div>
      <div class="stat"><div class="num">0.27%</div><div class="lab">深 &gt;40 行残留能量（越小越好）</div></div>
    </div>
    <p class="small">作为对照：只用单通道原声光（不加局部高通和相对深度）的版本在 16 帧上 IoU 0.648、能量 117.6%、深部残留 3.85%，尾段 990/995 帧能量升至 156–161%。三通道输入对跨小鼠稳定很关键。</p>

    <figure class="light">
      <img src="__FIG_M4LS__" alt="小鼠4零样本结果与光片对照">
      <figcaption><b>图 5　小鼠4 零样本处理结果与小鼠4 光片 yf/4 对照（两帧，全视野）。</b>第 1 列原声光；第 2 列规则分层方法结果（小鼠4，仅作评估参考，未参与训练）；第 3 列仅用小鼠1 数据训练的网络直接输出；第 4 列小鼠4 光片 yf/4（按表面弧配准到同一网格，只显示表层血管壳层）。可以看到网络输出的表面弧、层位与光片血管弧走向一致；原声光里的竖向拖尾被压成了薄层。光片只用于外观/形态参照，不是标签。</figcaption>
    </figure>

    <figure>
      <img src="__FIG_M4_3D__" alt="小鼠4 3D 原始与轻接续对比">
      <figcaption><b>图 6　小鼠4 全卷 3D（998 帧零样本）。</b>上排为不额外处理的原始输出，下排为轻度接续后；左列斜视图，右列俯视图。整体血管网络连贯，主干与分支清晰。小鼠4 原始输出的连通性略低于小鼠1（最大连通块 92.2% vs 98.4%，相邻帧 Dice 0.825 vs 0.858），主要差异出现在前段 <b>第 72–132 帧（Y 0.72–1.32 mm）</b>：该段预测面积升到中位数的 2–3 倍，检查发现是表面弧拟合在这些帧出现负值/跳变，导致深度输入被污染，并非血管本身断裂。轻接续后 Dice 0.946、最大块 96.3%。尾段 980/990 帧也已知弱于其他段（表面拟合异常），可用小鼠4 自己 20–50 帧伪标签微调修正。</figcaption>
    </figure>

    <div class="grid2" style="margin-top:14px">
      <div class="box green">
        <h4>同机器、同流程的其它样本，能直接用吗？</h4>
        <p>从机制上大概率可以：网络学到的是这台机器的点扩散函数、深度衰减、散斑形态和分层规则，而同一台机器同一套流程的采集参数稳定。小鼠1→小鼠4 零样本 IoU 0.69 已经说明这一点。</p>
        <p><b>但建议先做抽检：</b>新数据沿 Y 分层抽 10–20 帧，用规则方法跑一遍（约 30 秒）作参考，算一下 IoU 和能量比；达标就直接跑全量，不达标就用新样本自己的 20–50 帧伪标签微调网络（约 8 分钟），这样最稳。</p>
      </div>
      <div class="box warn">
        <h4>前提条件（任何一条不满足都可能出问题）</h4>
        <ul style="margin:4px 0 0;padding-left:18px">
          <li>预处理一致：偶数/奇数帧方向、深度窗 20:340、整卷统一亮度标定、不削顶；</li>
          <li>表面要落在深度窗内且留有余量（小鼠1 约 98–418 行，小鼠4 约 59–422 行）；</li>
          <li>表面弧拟合要稳健：若出现异常负值或大跳变（如小鼠4 第 980 帧），要先修表面拟合再推理；</li>
          <li>不同样本的 SNR、耦合、颅窗质量差异属于残余差别，用 10–20 帧抽检验证。</li>
        </ul>
      </div>
    </div>
  </section>

  <section id="s6">
    <div class="sec-head"><span class="sec-no">06</span><h2>边界与论文表述</h2></div>
    <h3>“伪标签越真实，输出越真实”对吗？</h3>
    <p>方向对，但要加两个限定：</p>
    <ul>
      <li><b>可推断性：</b>伪标签的信息必须能从输入声光推断。我们只用同一帧的规则方法结果做标签，网络也只能看到这一帧，因此学到的是可复现的映射，不会凭空造血管。</li>
      <li><b>规则方法的误差会继承：</b>网络是规则方法的上界，不是真值的上界。尾段 950/995 帧能量比 132–146% 的问题，<b>用 800 帧全量标签训练也一样存在</b>；小鼠4 表面拟合异常也会被网络忠实学进去。想超过规则方法，必须改参考标准或加独立约束，不是多训几轮。</li>
    </ul>
    <h3>论文里应该怎么说</h3>
    <p>统一写“<b>与规则分层方法结果一致</b>”（IoU、能量比均为相对参考结果），不写“达到光片真值”。光片只作为目标清晰度/厚度设定、表面弧与层位形态参照、血管尺寸/间距统计先验、标定与分布层面校验。若要写“更真实”，需要独立验证（与光片血管分布对比、人工盲评或下游任务）；目前数据支撑的是“忠实复现规则方法的结果”。</p>
  </section>

  <footer>
    说明：本文件内所有图片与数字均来自小鼠1、小鼠4 实际实验；IoU、能量比等均为“与规则分层方法结果的一致性”，不是光片真值。txt 结果与配图另行发送。报告日期 2026-12-23。
  </footer>

</div>
</body>
</html>
"""
html = html.replace("__FIG_EXAMPLE__", fig_example).replace("__FIG_CURVE__", fig_curve)
html = html.replace("__FIG_ARCH__", fig_arch).replace("__FIG_M4LS__", fig_m4ls).replace("__FIG_M1_3D__", fig_m1_3d).replace("__FIG_M4_3D__", fig_m4_3d)
open(OUT, "w", encoding="utf-8").write(html)
print("saved", OUT, "%.2f MB" % (os.path.getsize(OUT) / 1e6))
