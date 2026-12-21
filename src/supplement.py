"""Ek materyal: eda_sonuclari.md ve model_sonuclari.md dosyalarını tek bir LaTeX belgesine çeviriyoruz.

Neden? 6 sayfalık raporda bütün tablolara yer yok. Hoca ya da okuyucu bir sayının nereden geldiğini merak
ederse ek materyalde bulabilsin istiyoruz. Tabloları elle kopyalamıyoruz; bu modül md dosyalarını doğrudan
okuyup çeviriyor. Böylece ek materyaldeki her sayı, kodun ürettiği md dosyasındakiyle birebir aynı kalıyor.

Burada tam bir Markdown çevirici yazmıyoruz; yalnızca bizim md dosyalarımızda geçen yapıları tanıyoruz:
başlıklar (#, ##, ###), tablolar (| ... |), madde işaretleri (- ...), **kalın** ve `kod`.
"""
import re

# pdflatex bu karakterleri metin içinde tanımıyor; matematik karşılıklarıyla değiştiriyoruz.
# χ² önce gelmeli, yoksa ² tek başına değiştirilir.
UNICODE_MATH = [("χ²", r"$\chi^2$"), ("±", r"$\pm$"), ("→", r"$\to$"), ("−", r"$-$"), ("×", r"$\times$"),
                ("χ", r"$\chi$"), ("²", r"$^2$"), ("∈", r"$\in$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"),
                ("ρ", r"$\rho$"), ("∩", r"$\cap$"), ("∪", r"$\cup$"), ("≈", r"$\approx$"), ("≫", r"$\gg$")]

LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                 "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def escape(text):
    """Düz metni LaTeX'e güvenli hale getiriyoruz: önce özel karakterler, sonra Unicode semboller."""
    out = "".join(LATEX_SPECIAL.get(ch, ch) for ch in text)
    for u, tex in UNICODE_MATH:
        out = out.replace(u, tex)
    return out


def inline(text):
    """Satır içi biçimler: `kod` ve **kalın**. Kod parçalarını ayrı kaçışla işliyoruz ki içlerindeki
    yıldızlar kalın sanılmasın. Uzun dosya adları satır sonunda bölünebilsin diye / ve _ sonrasına
    bölünme izni ekliyoruz."""
    parts = re.split(r"(`[^`]*`)", text)
    out = []
    for p in parts:
        if p.startswith("`") and p.endswith("`") and len(p) > 1:
            code = escape(p[1:-1]).replace(r"\_", r"\_\allowbreak{}").replace("/", r"/\allowbreak{}")
            out.append(r"\texttt{" + code + "}")
        else:
            out.append(re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", escape(p)))
    return "".join(out)


def _table(rows):
    """Markdown tablosunu xltabular'a çeviriyoruz. Bütün sütunlar X sütunu, yani gerekirse hücre içinde
    satır kırılıyor; uzun alt sınıf adları da geniş metrik hücreleri de sayfaya sığıyor.
    Çok sütunlu tablolarda yazıyı küçültüyoruz."""
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    header, body = cells[0], [c for c in cells[2:]]  # 2. satır |---| ayırıcısı
    n = len(header)
    # 12+ sütunlu tablolar (hata analizi) en küçük yazıyla bile ancak sığıyor
    size = r"\tiny" if n >= 12 else r"\scriptsize" if n >= 9 else r"\footnotesize"
    spec = ">{\\raggedright\\arraybackslash}X" * n
    env = "xltabular"  # uzun tablolar sayfadan sayfaya bölünebilsin
    lines = [r"{" + size, rf"\begin{{{env}}}{{\linewidth}}{{{spec}}}", r"\toprule",
             " & ".join(r"\textbf{" + inline(h) + "}" for h in header) + r" \\", r"\midrule", r"\endhead"]
    for r in body:
        r = (r + [""] * n)[:n]
        lines.append(" & ".join(inline(c) for c in r) + r" \\")
    lines += [r"\bottomrule", rf"\end{{{env}}}", "}", ""]
    return lines


def md_to_latex(md, top_title):
    """Bir md dosyasını LaTeX gövdesine çeviriyoruz. En üst başlık (#) yerine top_title kullanılıyor."""
    out, i, lines = [], 0, md.splitlines()
    in_list = False
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("- ") and not in_list:
            out.append(r"\begin{itemize}"); in_list = True
        if in_list and not line.startswith("- "):
            out.append(r"\end{itemize}"); in_list = False
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i]); i += 1
            out += _table(block)
            continue
        if line.startswith("### "):
            t = inline(line[4:])
            out += [rf"\subsection*{{{t}}}", rf"\addcontentsline{{toc}}{{subsection}}{{{t}}}"]
        elif line.startswith("## "):
            t = inline(line[3:])
            out += [rf"\section*{{{t}}}", rf"\addcontentsline{{toc}}{{section}}{{{t}}}"]
        elif line.startswith("# "):
            out += [rf"\part*{{{top_title}}}", rf"\addcontentsline{{toc}}{{part}}{{{top_title}}}"]
        elif line.startswith("- "):
            out.append(r"\item " + inline(line[2:]))
        else:
            out.append(inline(line))
        i += 1
    if in_list:
        out.append(r"\end{itemize}")
    return "\n".join(out)


PREAMBLE = r"""% Bu dosya scripts/make_supplement.py ile otomatik üretilir; elle değiştirmeyin.
\documentclass[10pt,a4paper,landscape]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[turkish]{babel}
\usepackage[margin=1.6cm]{geometry}
\usepackage{booktabs,xltabular,array}
\usepackage{amsmath,amssymb}
\usepackage[hidelinks]{hyperref}
\setlength{\tabcolsep}{3pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{3pt}
\sloppy
\title{Ek Materyal: EDA ve Model Deneylerinin Tüm Sonuçları\\[4pt]
\large ALL/AML Lösemi Alt Tip Sınıflandırması}
\author{Mehmet Ali Erel (503020260086)}
\date{}
\begin{document}
\maketitle
Bu belge \texttt{reports/eda\_sonuclari.md} ve \texttt{reports/model\_sonuclari.md} dosyalarından
\texttt{python scripts/make\_supplement.py} ile otomatik üretilmiştir. Tablolardaki her sayı depodaki kodun
çıktısıdır; hangi betik ya da şekilden geldiği tabloların kaynak sütunlarında yazılıdır. Bölüm numaraları
sonuç dosyalarındaki numaralardır; final raporunda bu bölümlere ``Ek Materyal §n'' olarak atıf yapılır.
\tableofcontents
\clearpage
"""


def build(eda_md, model_md):
    """Tam LaTeX belgesini döndürüyoruz."""
    return (PREAMBLE + md_to_latex(eda_md, "Bölüm I: Keşifsel veri analizi (EDA)")
            + "\n\\clearpage\n" + md_to_latex(model_md, "Bölüm II: Model deneyleri") + "\n\\end{document}\n")
