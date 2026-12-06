r"""
Konverter Dokumen Utama Markdown -> PDF Standar Jurnal Akademik (Offline, Tanpa CDN)
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Mengekspor 3 dokumen tertulis utama ke format PDF A4 siap cetak:
  1. `docs/Artikel_Ilmiah_TAS_DropoutML.pdf` (dengan Gambar 1 Diagram Metodologi + Gambar 2–6)
  2. `docs/Laporan_Pertanggungjawaban_Ilmiah_Soal8.pdf` (dengan Gambar 1 Bias-Variance & blok kode)
  3. `docs/Refleksi_Individual.pdf`
"""

from __future__ import annotations

import base64
import io
import re
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mistune


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "docs"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

# Figur ilmiah yang disematkan pada Artikel Ilmiah (Gambar 1: Metodologi + Gambar 2–6: Hasil)
ARTICLE_FIGURES: List[Tuple[str, str, str, str]] = [
    (
        "### 3.1 Dataset",
        "fig01_diagram_metodologi.png",
        "Gambar 1.",
        "Diagram alur metodologi penelitian end-to-end bebas kebocoran data dari akuisisi dataset UCI ID 697 hingga pengujian otomatis MLOps.",
    ),
    (
        "### 4.4 Segmentasi",
        "fig07_1_komparasi_9_model_supervised.png",
        "Gambar 2.",
        "Perbandingan kinerja 9 model supervised learning pada evaluasi 5-Fold CV, Validation, dan Test Set.",
    ),
    (
        "Pengujian empiris integrasi *PCA*",
        "fig08_3_profil_klaster_dan_pca.png",
        "Gambar 3.",
        "Profil empat persona mahasiswa hasil klasterisasi K-Means (K = 4, Silhouette = 0,3357) dan proyeksi PCA 2D.",
    ),
    (
        "### 4.6 Explainable AI",
        "fig09_3_ablation_temporal_dan_komponen.png",
        "Gambar 4.",
        "Hasil studi ablasi temporal bertahap (T0 Pra-Kuliah, T1 Akhir Semester 1, T2 Lengkap) dan ablasi komponen fitur.",
    ),
    (
        "Kalibrasi probabilitas mencapai",
        "fig10_2_shap_beeswarm_dan_interaksi.png",
        "Gambar 5.",
        "Ringkasan global TreeSHAP beeswarm dan interaksi non-linear rasio kelulusan Semester 2 terhadap ketepatan pembayaran SPP.",
    ),
    (
        "Seluruh artefak diintegrasikan ke dalam aplikasi",
        "fig10_4_kalibrasi_dan_zona_kepercayaan.png",
        "Gambar 6.",
        "Diagram reliabilitas kalibrasi probabilitas (Test ECE = 0,0267) dan validasi empiris tiga zona kepercayaan risiko pada Test Set.",
    ),
]

SOAL8_FIGURES: List[Tuple[str, str, str, str]] = [
    (
        "**Interpretasi Ilmiah:**",
        "fig13_1_hyperparam_bias_variance.png",
        "Gambar 1.",
        "Kurva empiris pengaruh modifikasi max_depth dan learning_rate pada Gradient Boosting (transisi underfitting, optimal, hingga overfitting).",
    ),
]


def render_latex_to_svg(latex_expr: str, fontsize: float = 11.2) -> str:
    """Merender persamaan LaTeX menjadi inline SVG vektor tajam menggunakan STIX mathtext."""
    expr = latex_expr.strip()
    expr = expr.replace(r"\Big[", r"\left[").replace(r"\Big]", r"\right]")
    expr = expr.replace(r"\big(", r"\left(").replace(r"\big)", r"\right)")
    expr = expr.replace(r"\qquad", r"\quad\quad ")
    expr = expr.replace(r"\mathbf{", r"\boldsymbol{")
    expr = expr.replace(r"\text{", r"\mathrm{")
    expr = expr.replace(r"\!", "")

    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["svg.fonttype"] = "path"

    fig = plt.figure(figsize=(0.01, 0.01))
    fig.patch.set_alpha(0.0)
    fig.text(0.5, 0.5, f"${expr}$", fontsize=fontsize, ha="center", va="center", color="#0F172A")

    buf = io.BytesIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)

    svg = buf.getvalue().decode("utf-8")
    svg = re.sub(r"<\?xml.*?\?>", "", svg, flags=re.S)
    svg = re.sub(r"<!DOCTYPE.*?>", "", svg, flags=re.S)
    return svg.strip()


def convert_inline_latex_to_html(expr: str) -> str:
    """Mengonversi notasi matematika inline ($...$) menjadi HTML semantik atau inline SVG STIX."""
    s = expr.strip()

    # Gunakan STIX inline SVG untuk ekspresi kompleks (pecahan, sigma, nabla, norma, turunan parsial)
    complex_triggers = (r"\frac", r"\sum", r"\nabla", r"\partial", r"\mathcal", r"\top", r"\|", r"\approx")
    if any(tok in s for tok in complex_triggers):
        svg = render_latex_to_svg(s, fontsize=9.0)
        return f"<span class='math-svg-inline'>{svg}</span>"

    s = s.replace("{,}", ",")
    s = s.replace(r"\bar{x}", "<i>x</i>&#772;")
    s = s.replace(r"\hat{p}", "<i>p</i>&#770;")
    s = re.sub(r"\\text\{([^{}]+)\}", r"<span class='math-rm'>\1</span>", s)

    replacements = [
        (r"\Delta", "Δ"),
        (r"\lambda", "λ"),
        (r"\sigma", "σ"),
        (r"\epsilon", "ε"),
        (r"\beta", "β"),
        (r"\eta", "η"),
        (r"\phi", "φ"),
        (r"\pm", "±"),
        (r"\times", "×"),
        (r"\to", "→"),
        (r"\ge", "≥"),
        (r"\le", "≤"),
        (r"\ll", "≪"),
        (r"\gg", "≫"),
        (r"\in", "∈"),
        (r"\dots", "…"),
        (r"\ln", "<span class='math-rm'>ln</span>"),
        (r"\max", "<span class='math-rm'>max</span>"),
        (r"\%", "%"),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\;", " "),
        (r"\,", " "),
    ]
    for old, new in replacements:
        s = s.replace(old, new)

    for _ in range(2):
        s = re.sub(r"\^\{([^{}]+)\}", lambda m: f"<sup>{m.group(1).replace('-', '−')}</sup>", s)
        s = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s)
        s = re.sub(r"\\mathbf\{([^{}]+)\}", r"<b>\1</b>", s)

    s = re.sub(r"\^([0-9a-zA-Z])", r"<sup>\1</sup>", s)
    s = re.sub(r"_([0-9a-zA-Z])", r"<sub>\1</sub>", s)

    tokens = re.split(r"(<[^>]+>)", s)
    out_tokens = []
    in_rm_span = False
    for tok in tokens:
        if tok.startswith("<"):
            if "class='math-rm'" in tok:
                in_rm_span = True
            elif tok == "</span>":
                in_rm_span = False
            out_tokens.append(tok)
        elif not in_rm_span:
            tok = re.sub(r"\b([NCKrtbnLREfkzwpxy])\b", r"<i>\1</i>", tok)
            out_tokens.append(tok)
        else:
            out_tokens.append(tok)

    return f"<span class='math-inline'>{''.join(out_tokens)}</span>"


def make_figure_html(fig_filename: str, fig_num: str, caption: str) -> str:
    fpath = FIGURES_DIR / fig_filename
    if not fpath.exists():
        raise FileNotFoundError(f"Figur tidak ditemukan: {fpath}")
    b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
    return (
        f"\n<figure class='academic-figure'>\n"
        f"  <img src='data:image/png;base64,{b64}' alt='{caption}' />\n"
        f"  <figcaption><strong>{fig_num}</strong> {caption}</figcaption>\n"
        f"</figure>\n"
    )


def build_academic_html(
    md_text: str,
    doc_title: str,
    running_header: str,
    figures: Optional[List[Tuple[str, str, str, str]]] = None,
) -> str:
    working_md = md_text

    # 1. Lindungi blok kode berpagar (```...```) sebelum pemrosesan LaTeX
    code_placeholders = {}
    code_idx = 0

    def _protect_code(match: re.Match) -> str:
        nonlocal code_idx
        code_idx += 1
        ph = f"@@FENCED_CODE_{code_idx}@@"
        code_placeholders[ph] = match.group(0)
        return ph

    working_md = re.sub(r"```.*?```", _protect_code, working_md, flags=re.S)

    # 2. Sisipkan placeholder figur ilmiah
    fig_placeholders = {}
    for idx, (anchor, fname, fnum, fcap) in enumerate(figures or [], start=1):
        ph = f"@@FIGURE_BLOCK_{idx}@@"
        fig_placeholders[ph] = make_figure_html(fname, fnum, fcap)
        if anchor not in working_md:
            raise ValueError(f"Anchor figur tidak ditemukan di {doc_title}: {anchor}")
        working_md = working_md.replace(anchor, f"{ph}\n\n{anchor}", 1)

    # 3. Render persamaan display ($$...$$) menjadi SVG vektor bernomor
    eq_placeholders = {}
    eq_counter = 0

    def _replace_display(match: re.Match) -> str:
        nonlocal eq_counter
        eq_counter += 1
        ph = f"@@DISPLAY_EQ_{eq_counter}@@"
        svg = render_latex_to_svg(match.group(1), fontsize=11.2)
        eq_placeholders[ph] = (
            f"<div class='equation-row'>"
            f"<div class='equation-svg'>{svg}</div>"
            f"<div class='equation-num'>({eq_counter})</div>"
            f"</div>"
        )
        return f"\n\n{ph}\n\n"

    working_md = re.sub(r"\$\$(.+?)\$\$", _replace_display, working_md, flags=re.S)

    # 4. Konversi persamaan inline ($...$)
    inline_placeholders = {}
    in_counter = 0

    def _replace_inline(match: re.Match) -> str:
        nonlocal in_counter
        in_counter += 1
        ph = f"@@INLINE_EQ_{in_counter}@@"
        inline_placeholders[ph] = convert_inline_latex_to_html(match.group(1))
        return ph

    working_md = re.sub(r"\$([^$\n]+?)\$", _replace_inline, working_md)

    # Kembalikan blok kode berpagar agar mistune merendernya jadi <pre><code>
    for ph, raw_code in code_placeholders.items():
        working_md = working_md.replace(ph, raw_code)

    # 5. Parse Markdown + Tabel GFM
    md_parser = mistune.create_markdown(plugins=["table"])
    body_html = md_parser(working_md)

    # 6. Kembalikan seluruh placeholder persamaan & figur
    for ph, html_frag in inline_placeholders.items():
        body_html = body_html.replace(ph, html_frag)
    for ph, html_frag in eq_placeholders.items():
        body_html = body_html.replace(f"<p>{ph}</p>", html_frag).replace(ph, html_frag)
    for ph, html_frag in fig_placeholders.items():
        body_html = body_html.replace(f"<p>{ph}</p>", html_frag).replace(ph, html_frag)

    # 7. Daftar Pustaka APA 7 & tag tabel lebar + anti-orphan judul tabel
    ref_marker = "<h2>Daftar Pustaka</h2>"
    if ref_marker in body_html:
        pre_ref, post_ref = body_html.split(ref_marker, 1)
        body_html = f"{pre_ref}<section class='references-section'>{ref_marker}{post_ref}</section>"

    def _tag_wide_tables(match: re.Match) -> str:
        tbl = match.group(0)
        th_count = len(re.findall(r"<th\b", tbl))
        cls = "wide-table" if th_count >= 9 else "std-table"
        return tbl.replace("<table>", f"<table class='{cls}'>", 1)

    body_html = re.sub(r"<table>.*?</table>", _tag_wide_tables, body_html, flags=re.S)
    body_html = re.sub(
        r"<p>(<strong>Tabel \d+\.</strong>.*?)</p>",
        r"<p class='table-caption'>\1</p>",
        body_html,
    )

    # 8. Audit ketat: 0 sisa '$' atau '\' mentah di luar SVG, data URI, <pre>, dan <code>
    audit_text = re.sub(r"<svg.*?</svg>", "", body_html, flags=re.S)
    audit_text = re.sub(r"<pre>.*?</pre>", "", audit_text, flags=re.S)
    audit_text = re.sub(r"<code>.*?</code>", "", audit_text, flags=re.S)
    audit_text = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", audit_text)
    audit_plain = re.sub(r"<[^>]+>", "", audit_text)
    assert "$" not in audit_plain, f"Masih ada '$' mentah pada {doc_title}!"
    assert "\\" not in audit_plain, (
        f"Masih ada backslash mentah pada {doc_title}: "
        f"{[m.group(0) for m in re.finditer(r'.{0,15}\\\\.{0,15}', audit_plain)]}"
    )

    css = f"""
    @page {{
      size: A4 portrait;
      margin: 20mm 17mm 20mm 17mm;
      @top-left {{
        content: "{running_header}";
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: 7.5pt;
        color: #64748B;
      }}
      @bottom-center {{
        content: "Halaman " counter(page) " dari " counter(pages);
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: 8pt;
        color: #475569;
      }}
    }}
    @page :first {{
      @top-left {{ content: none; }}
    }}

    * {{ box-sizing: border-box; }}
    body {{
      font-family: Georgia, "Times New Roman", serif;
      font-size: 9.8pt;
      line-height: 1.5;
      color: #0F172A;
      margin: 0;
      padding: 0;
    }}

    .top-banner {{
      border-top: 4px solid #1E3A8A;
      padding-top: 8px;
      margin-bottom: 10px;
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8pt;
      letter-spacing: 0.4px;
      text-transform: uppercase;
      color: #1E3A8A;
      font-weight: 700;
    }}

    h1 {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 14.8pt;
      line-height: 1.28;
      color: #0F172A;
      margin: 0 0 8px 0;
      text-align: left;
      break-after: avoid;
    }}

    h2 {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 11.4pt;
      color: #1E3A8A;
      border-bottom: 1.2px solid #CBD5E1;
      padding-bottom: 3px;
      margin: 15px 0 8px 0;
      break-after: avoid;
    }}

    h3 {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 10.1pt;
      color: #1E293B;
      margin: 11px 0 5px 0;
      break-after: avoid;
    }}

    p {{
      margin: 0 0 7.5px 0;
      text-align: justify;
      hyphens: auto;
    }}

    hr {{
      border: none;
      border-top: 1px solid #E2E8F0;
      margin: 10px 0;
    }}

    ul, ol {{
      margin: 4px 0 8px 0;
      padding-left: 20px;
    }}
    li {{
      margin-bottom: 3.5px;
      text-align: justify;
    }}

    code {{
      font-family: Consolas, "Courier New", monospace;
      font-size: 8.3pt;
      background-color: #F1F5F9;
      padding: 0.5px 3.5px;
      border-radius: 3px;
      color: #0F172A;
    }}
    pre {{
      background-color: #F8FAFC;
      border: 1px solid #CBD5E1;
      border-left: 3px solid #1E3A8A;
      border-radius: 4px;
      padding: 8px 10px;
      margin: 6px 0 10px 0;
      overflow-x: hidden;
      white-space: pre-wrap;
      word-break: break-word;
      break-inside: avoid;
    }}
    pre code {{
      background: transparent;
      padding: 0;
      font-size: 8pt;
      line-height: 1.38;
    }}

    .math-inline {{
      font-family: "Cambria Math", Georgia, serif;
      white-space: nowrap;
    }}
    .math-rm {{
      font-style: normal;
      font-family: Georgia, "Times New Roman", serif;
    }}
    .math-svg-inline svg {{
      vertical-align: middle;
      height: auto;
      max-height: 28px;
      max-width: 100%;
    }}

    .equation-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin: 10px 0;
      padding: 6px 10px;
      background: #F8FAFC;
      border-left: 3px solid #1E3A8A;
      border-radius: 3px;
      break-inside: avoid;
    }}
    .equation-svg {{
      flex: 1;
      text-align: center;
      overflow: hidden;
    }}
    .equation-svg svg {{
      max-width: 100%;
      height: auto;
      max-height: 46px;
    }}
    .equation-num {{
      font-family: Georgia, serif;
      font-size: 9.5pt;
      color: #334155;
      margin-left: 10px;
      font-weight: 600;
    }}

    .table-caption {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8.6pt;
      color: #1E293B;
      margin: 10px 0 4px 0;
      text-align: left;
      break-after: avoid;
      page-break-after: avoid;
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 6px 0 12px 0;
      font-family: "Segoe UI", Arial, sans-serif;
      border-top: 1.6px solid #1E3A8A;
      border-bottom: 1.6px solid #1E3A8A;
      break-inside: avoid;
    }}
    table.std-table {{ font-size: 8pt; }}
    table.wide-table {{ font-size: 6.9pt; }}
    th {{
      background-color: #EFF6FF;
      color: #1E3A8A;
      font-weight: 700;
      padding: 4.5px 4px;
      border-bottom: 1px solid #94A3B8;
      text-align: center;
      line-height: 1.2;
    }}
    td {{
      padding: 3.8px 4px;
      border-bottom: 0.5px solid #E2E8F0;
      vertical-align: middle;
      line-height: 1.28;
    }}
    tbody tr:nth-child(even) {{ background-color: #F8FAFC; }}
    td:first-child, th:first-child {{ text-align: left; }}

    figure.academic-figure {{
      margin: 9px 0 11px 0;
      padding: 7px;
      border: 1px solid #E2E8F0;
      border-radius: 4px;
      background: #FFFFFF;
      text-align: center;
      break-inside: avoid;
    }}
    figure.academic-figure img {{
      max-width: 98%;
      max-height: 86mm;
      width: auto;
      height: auto;
      display: block;
      margin: 0 auto 6px auto;
    }}
    figure.academic-figure figcaption {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8.2pt;
      color: #334155;
      text-align: left;
      line-height: 1.35;
    }}

    .references-section ol {{
      list-style-type: none;
      padding-left: 0;
      margin-left: 0;
    }}
    .references-section li {{
      padding-left: 20px;
      text-indent: -20px;
      margin-bottom: 5px;
      font-size: 8.8pt;
      line-height: 1.4;
      word-break: break-word;
    }}
    a {{ color: #1D4ED8; text-decoration: none; }}
    """

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="utf-8" />
  <title>{doc_title}</title>
  <style>{css}</style>
</head>
<body>
  <div class="top-banner">
    Universitas Kristen Satya Wacana · Fakultas Sains dan Matematika · Magister Sains Data · TAS BD003 Machine Learning (2026/2027)
  </div>
  {body_html}
</body>
</html>
"""


def find_browser() -> Path:
    for p in BROWSER_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("Tidak ditemukan Google Chrome atau Microsoft Edge untuk pencetakan PDF.")


def export_single_pdf(
    input_md: Path,
    output_pdf: Path,
    doc_title: str,
    running_header: str,
    figures: Optional[List[Tuple[str, str, str, str]]] = None,
) -> Path:
    md_text = input_md.read_text(encoding="utf-8")
    html_doc = build_academic_html(md_text, doc_title, running_header, figures=figures)
    browser = find_browser()

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / f"{output_pdf.stem}.html"
        html_path.write_text(html_doc, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={output_pdf.resolve()}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0 or not output_pdf.exists():
            raise RuntimeError(f"Konversi PDF gagal ({output_pdf.name}): {res.stderr}")

    print(f"OK -> {output_pdf.name} ({output_pdf.stat().st_size:,} byte)")
    return output_pdf


def export_all_primary_pdfs() -> None:
    jobs = [
        (
            DOCS_DIR / "Artikel_Ilmiah_TAS_DropoutML.md",
            DOCS_DIR / "Artikel_Ilmiah_TAS_DropoutML.pdf",
            "Artikel Ilmiah TAS DropoutML — UKSW",
            "Artikel Ilmiah TAS — BD003 Machine Learning (S2 Sains Data, FSM UKSW)",
            ARTICLE_FIGURES,
        ),
        (
            DOCS_DIR / "Laporan_Pertanggungjawaban_Ilmiah_Soal8.md",
            DOCS_DIR / "Laporan_Pertanggungjawaban_Ilmiah_Soal8.pdf",
            "Laporan Pertanggungjawaban Ilmiah Individual (Soal 8) — UKSW",
            "Pertanggungjawaban Ilmiah Soal 8 — BD003 Machine Learning (S2 Sains Data, FSM UKSW)",
            SOAL8_FIGURES,
        ),
        (
            DOCS_DIR / "Refleksi_Individual.md",
            DOCS_DIR / "Refleksi_Individual.pdf",
            "Refleksi Individual Pembelajaran Mandiri — UKSW",
            "Refleksi Individual — BD003 Machine Learning (S2 Sains Data, FSM UKSW)",
            None,
        ),
    ]
    for md_p, pdf_p, title, header, figs in jobs:
        export_single_pdf(md_p, pdf_p, title, header, figs)


if __name__ == "__main__":
    export_all_primary_pdfs()
