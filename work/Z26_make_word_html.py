# -*- coding: utf-8 -*-
"""把最终 HTML 报告压平成语义化、Word 转换友好的 HTML（内容单一来源仍是 Z25 产物）"""
import re, base64
from bs4 import BeautifulSoup
from copy import copy

SRC = r"D:/tmp/result/声光智能重建说明.html"
FLOW_PNG = r"D:/tmp/result/声光说明_配图/06_全流程.png"
OUT = r"D:/tmp/result/声光智能重建说明_word.html"

soup = BeautifulSoup(open(SRC, encoding="utf-8").read(), "lxml")
body = soup.body

SKIP_CLS = {"toc", "chips", "sec-no", "tag", "kbd", "f", "dot", "small-note"}


def inline(el):
    """只保留 b/strong/br，其余标签拆平为文字"""
    parts = []
    for node in el.children:
        if getattr(node, "name", None) is None:
            parts.append(str(node))
        elif node.name in ("b", "strong"):
            parts.append("<b>%s</b>" % inline(node))
        elif node.name == "br":
            parts.append("<br>")
        else:
            parts.append(inline(node))
    return "".join(parts)


def txt(el):
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True))


def clean_table(tb):
    rows = []
    for tr in tb.find_all("tr"):
        cells = []
        for c in tr.find_all(["th", "td"]):
            tag = c.name
            content = inline(c).strip()
            cells.append("<%s>%s</%s>" % (tag, content, tag))
        rows.append("<tr>%s</tr>" % "".join(cells))
    return "<table>" + "".join(rows) + "</table>"


def handle(el):
    name = getattr(el, "name", None)
    if name is None:
        return []
    cls = set(el.get("class", []) or [])
    if name in ("style", "script", "nav"):
        return []
    if cls & {"toc", "chips", "sec-no"}:
        return []

    if name == "div" and "sec-head" in cls:
        no = el.find(class_="sec-no")
        h2 = el.find("h2")
        if not h2:
            return []
        if txt(no).strip() == "03":
            return ['<h2 style="page-break-before:always">%s　%s</h2>' % (txt(no), inline(h2))]
        return ["<h2>%s　%s</h2>" % (txt(no), inline(h2))]
    if name in ("h1", "h2"):
        return ["<%s>%s</%s>" % (name, inline(el), name)]
    if name in ("h3", "h4"):
        if txt(el).startswith("不同标签数的定量对照"):
            return ['<p style="page-break-before:always"><b>%s</b></p>' % inline(el)]
        return ["<h3>%s</h3>" % inline(el)]
    if name == "p":
        return ["<p>%s</p>" % inline(el)]
    if name in ("ul", "ol"):
        lis = ["<li>%s</li>" % inline(li) for li in el.find_all("li", recursive=False)]
        return ["<ul>%s</ul>" % "".join(lis)] if lis else []
    if name == "table":
        return [clean_table(el)]
    if name == "img":
        src = el.get("src", "")
        if src.startswith("data:image"):
            return ['<p style="text-align:center"><img src="%s" alt="%s"></p>' % (src, el.get("alt", ""))]
        return []
    if name == "div" and "diagram" in cls:
        b64 = base64.b64encode(open(FLOW_PNG, "rb").read()).decode("ascii")
        return ['<p style="text-align:center"><img src="data:image/png;base64,%s" alt="全流程一张图"></p>' % b64]
    if name == "figcaption":
        return ['<p class="cap">%s</p>' % inline(el)]
    if name == "footer":
        return ['<p class="cap">%s</p>' % inline(el)]

    # 特殊 div 叶子
    if name == "div" and "stat" in cls:
        num = txt(el.find(class_="num"))
        lab = txt(el.find(class_="lab"))
        return ["<p><b>%s</b>　%s</p>" % (num, lab)]
    if name == "div" and "tt" in cls:
        return ["<p><b>%s</b></p>" % txt(el)]
    if name == "div" and "takeaway" in cls:
        return ["<p><b>%s</b></p>" % inline(el)]

    # 容器递归
    out = []
    for ch in el.children:
        out.extend(handle(ch))
    return out


blocks = handle(body)
html = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>用 10 帧“标准答案”训练模型，把整卷声光变清晰</title>
<style>
body{font-family:"Microsoft YaHei","PingFang SC",sans-serif;font-size:10.5pt;line-height:1.65;color:#1c2430}
h1{font-size:19pt;line-height:1.3;margin:0 0 8pt;color:#1c2430}
h2{font-size:14.5pt;margin:16pt 0 6pt;color:#9b3d19}
h3{font-size:11.5pt;margin:10pt 0 4pt;color:#17202b}
p{margin:4pt 0}
.cap{font-size:8.8pt;color:#5d6876;line-height:1.55}
ul{margin:3pt 0 6pt 16pt}
li{margin:2pt 0}
table{border-collapse:collapse;width:100%;font-size:8.4pt;margin:6pt 0}
th,td{border:1px solid #c9c3b7;padding:3pt 4pt;text-align:center;vertical-align:middle}
th{background:#f5f1e8;font-weight:bold}
tr.hi td{background:#fff3ec;font-weight:bold}
tr.bad td{color:#8a5a4a}
img{max-width:600px}
</style></head><body>
""" + "\n".join(blocks) + "\n</body></html>"

open(OUT, "w", encoding="utf-8").write(html)
print("blocks", len(blocks), "saved", OUT, "%.2f MB" % (len(html) / 1e6))
