#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""jd-demo — واجهة عربية (RTL) لمستخرج حقول إعلانات الوظائف.

المستخرج (extractor.py) والقاموس (skills-dict.json) مجمّدين: الواجهة مش بتعدّل
قاعدة واحدة من قواعدهم ومفيش أي إعادة تدريب أو tuning. كل اللي بتعمله إنها
بتعرض الحقول الخمسة + الـspan الحرفي اللي جت منه كل قيمة، وبتكتب "غير مذكور"
لأي حقل المستخرج رجّع فيه None. مفيش تخمين ومفيش قيمة من غير دليل.

الخصوصية: النص اللي المستخدم بيلزقه بيتعالج في الذاكرة بس. مفيش حفظ على
ديسك، مفيش لوج، مفيش قاعدة بيانات، مفيش analytics.
"""

from __future__ import annotations

import html
import os
import re
import sys
from pathlib import Path

# لازم قبل استيراد gradio: بيبعت إحصائيات استخدام افتراضيًا.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gradio as gr  # noqa: E402
import extractor as X  # noqa: E402  (المستخرج المجمّد، من غير أي تعديل)

# ---------------------------------------------------------------------------
# 1. تحميل القاموس المجمّد (مرة واحدة عند الإقلاع)
# ---------------------------------------------------------------------------

DICT_PATH = HERE / "skills-dict.json"
_ENTRIES = X.load_dictionary(str(DICT_PATH))
X.rebuild_skill_index(_ENTRIES, build_regex=len(_ENTRIES) <= 2000)
X.SKILLS_SCOPE = "all"  # نفس وضع القياس في heldout4: القاموس بيطابق في النص كله

MAX_CHARS = 20000  # حماية للـCPU على مساحة مجانية

# ---------------------------------------------------------------------------
# 2. الحقول والعرض
# ---------------------------------------------------------------------------

FIELDS = [
    ("job_title", "المسمى الوظيفي", "المسمى"),
    ("years_experience", "سنوات الخبرة", "الخبرة"),
    ("education_level", "مستوى المؤهل", "المؤهل"),
    ("education_field", "تخصص المؤهل", "التخصص"),
    ("work_mode", "نمط العمل", "النمط"),
]

WORK_MODE_AR = {"remote": "عن بعد", "on-site": "من المكتب", "hybrid": "هجين"}

# أسماء إنجليزية شائعة للمسميات، عشان نعرف نعتبر أول سطر عنوان إعلان في
# الإعلانات الإنجليزية (المستخرج بيقارن عنوان الإعلان بنصه حرفيًا).
_EN_ROLE_WORDS = {
    "engineer", "developer", "analyst", "designer", "manager", "specialist",
    "accountant", "sales", "marketing", "data", "senior", "junior", "lead",
    "head", "officer", "coordinator", "consultant", "administrator",
    "technician", "supervisor", "intern", "internship", "representative",
    "recruiter", "scientist", "architect", "writer", "editor", "teacher",
    "nurse", "doctor", "driver", "chef", "assistant", "director", "executive",
    "agent", "clerk", "pharmacist", "lawyer", "programmer", "tester", "qa",
    "devops", "researcher", "translator", "designer",
}
_AR_HIRING_LEAD = {"مطلوب", "نبحث", "نحتاج", "تعلن"}


def _spec_ar(canon: str) -> str:
    """اسم التخصص بالعربي لو موجود في قاموس التخصصات، وإلا زي ما هو."""
    for name, aliases in X.EDU_SPECIALTIES:
        if name == canon:
            for alias in aliases:
                if re.search(r"[\u0600-\u06FF]", alias):
                    return alias
    return canon


def _headline(text: str) -> str:
    """أول سطر في الإعلان، لو شكله عنوان وظيفة فعلًا.

    المستخرج بيستخدم عنوان الإعلان (record["title"]) في قواعده للمسمى، وواجهتنا
    بتاخد نص ملزوق بس، فبنمرّر أول سطر كعنوان. الشرط إنه يبقى قصير وفيه اسم
    وظيفة، عشان سطر زي "About the role" ميتحولش لمسمى وظيفي.
    """
    for raw in text.split("\n"):
        s = raw.strip().lstrip("#").strip()
        if not s:
            continue
        if len(s) > 90 or len(s.split()) > 12 or s[-1] in ".؟!؛:":
            return ""
        norm = X.N(s)
        if norm.split() and norm.split()[0] in _AR_HIRING_LEAD:
            return ""  # المستخرج عنده قاعدة خاصة لجملة التوظيف
        words = {w.strip(":،,()[]/-–—").lower() for w in s.split()}
        if words & _EN_ROLE_WORDS or X._ROLE_RX.search(norm):
            return s
        return ""
    return ""


def _run(text: str):
    """تشغيل المستخرج المجمّد على نص واحد. مفيش أي تعديل على النتيجة."""
    doc, _flags, out = X.extract_ad({"description": text, "title": _headline(text)})

    fields = []
    for key, label, short in FIELDS:
        cand = out[key]["cand"]
        value, span = None, None
        if cand is not None:
            if key == "education_level":
                level = cand.extra.get("level")
                value = X.EDU_LEVEL_DISPLAY.get(level, level)
                if value == "any":
                    value = "أي مؤهل"
            elif key == "education_field":
                specs = cand.extra.get("specs") or []
                value = "، ".join(_spec_ar(s) for s in specs) if specs else None
            elif key == "work_mode":
                value = WORK_MODE_AR.get(cand.canon, cand.canon)
            else:
                value = cand.display
            if value and cand.start is not None and cand.end is not None:
                span = (cand.start, cand.end)
        fields.append({"key": key, "label": label, "short": short,
                       "value": value, "span": span})

    skills = []
    for cand in out["skills"]["cands"]:
        if cand.start is None or cand.end is None:
            continue
        literal = text[cand.start:cand.end]
        skills.append({
            "text": cand.display,
            "literal": literal,
            "span": (cand.start, cand.end),
            "raw": str(cand.canon).startswith("raw:"),
        })
    return fields, skills


# ---------------------------------------------------------------------------
# 3. التظليل: تقسيم النص لمقاطع وتلوين اللي عليه span
# ---------------------------------------------------------------------------

def _render_line(line: str, line_start: int, spans) -> str:
    line_end = line_start + len(line)
    local = []
    for sp in spans:
        a = max(sp["start"], line_start)
        b = min(sp["end"], line_end)
        if a < b:
            local.append({"start": a - line_start, "end": b - line_start,
                          "key": sp["key"], "label": sp["label"],
                          "clipped": sp["start"] < line_start,
                          "clipped_end": sp["end"] > line_end})
    if not local:
        return html.escape(line)

    # لو أكتر من span بدأوا من نفس الحرف، الأوسع بيتكتب اسمه في آخره عشان
    # السطر يفضل مقروء بدل ما الأسماء تتكدس فوق بعضها.
    for sp in local:
        sp["tag_at"] = "start"
    for sp in local:
        for other in local:
            if other is not sp and other["start"] == sp["start"] and \
                    (other["end"] - other["start"]) < (sp["end"] - sp["start"]):
                sp["tag_at"] = "end"
                break

    points = sorted({0, len(line)} | {p for sp in local for p in (sp["start"], sp["end"])})
    parts = []
    for i in range(len(points) - 1):
        a, b = points[i], points[i + 1]
        if b <= a:
            continue
        chunk = html.escape(line[a:b])
        covering = [sp for sp in local if sp["start"] <= a and sp["end"] >= b]
        if not covering:
            parts.append(chunk)
            continue
        primary = min(covering, key=lambda sp: sp["end"] - sp["start"])
        tags = [sp["label"] for sp in covering
                if sp["tag_at"] == "start" and sp["start"] == a and not sp["clipped"]]
        tags += [sp["label"] for sp in covering
                 if sp["tag_at"] == "end" and sp["end"] == b and not sp["clipped_end"]]
        tag_html = "".join(f'<span class="tag">{html.escape(t)}</span>'
                            for t in dict.fromkeys(tags))
        parts.append(f'<mark class="hl hl-{primary["key"]}">{chunk}{tag_html}</mark>')
    return "".join(parts)


def _doc_dir(text: str) -> str:
    """اتجاه المستند من لغته الغالبة: عربي -> rtl، إنجليزي -> ltr."""
    ar = len(re.findall(r"[\u0600-\u06FF]", text))
    la = len(re.findall(r"[A-Za-z]", text))
    return "rtl" if ar >= la else "ltr"


def render_text(text: str, spans, only_marked: bool = False) -> str:
    """النص الأصلي بالتظليل. الاتجاه بيتحدد مرة واحدة للمستند كله."""
    direction = _doc_dir(text)
    out, offset = [], 0
    for line in text.split("\n"):
        body = _render_line(line, offset, spans)
        if not (only_marked and body == html.escape(line)):
            out.append(f'<div class="ln">{body or "&nbsp;"}</div>')
        offset += len(line) + 1
    return f'<div class="jdtext" dir="{direction}">' + "".join(out) + "</div>"


def render_cards(fields) -> str:
    cards = []
    for f in fields:
        if f["value"]:
            cards.append(
                '<div class="card ok">'
                f'<div class="c-label">{html.escape(f["label"])}</div>'
                f'<div class="c-value">{html.escape(f["value"])}</div>'
                '<div class="c-note"><span class="dot"></span>موجود في النص</div>'
                "</div>"
            )
        else:
            cards.append(
                '<div class="card missing">'
                f'<div class="c-label">{html.escape(f["label"])}</div>'
                '<div class="c-value miss">غير مذكور</div>'
                '<div class="c-note">مفيش دليل في النص، ومش بنخمّن</div>'
                "</div>"
            )
    return f'<div class="cards">{"".join(cards)}</div>'


def _legend(items) -> str:
    chips = "".join(
        f'<span class="lg"><i class="sw hl-{key}"></i>{html.escape(label)}</span>'
        for key, label in items
    )
    return f'<div class="legend">{chips}</div>'


def _section(title: str, sub: str, body: str) -> str:
    sub_html = f'<div class="sec-sub">{sub}</div>' if sub else ""
    return f'<div class="sec"><div class="sec-title">{title}</div>{sub_html}{body}</div>'


# ---------------------------------------------------------------------------
# 4. الواجهة
# ---------------------------------------------------------------------------

CSS = """
:root{
  --c-job_title:#cfe3ff; --c-years_experience:#ffe6b0; --c-education_level:#e4d8ff;
  --c-education_field:#c6efe0; --c-work_mode:#ffd4e5; --c-skills:#e7ecf3;
  --ink:#101828; --muted:#667085; --line:#e4e7ec;
}
.gradio-container{max-width:1060px !important;margin:0 auto !important;direction:rtl;}
footer{display:none !important;}
.hero,.sec,.cards,.card,.warn,.chips,.legend,.empty-state,.empty,.sec-title,.sec-sub{direction:rtl;text-align:right;}
#jd-input textarea{text-align:start;line-height:1.9;font-size:14.5px;}
#jd-btn{font-size:15px;font-weight:700;}
.gradio-container, .gradio-container *{font-family:"Segoe UI",Tahoma,"Noto Naskh Arabic","Geeza Pro",system-ui,sans-serif;}
.hero h1{font-size:26px;line-height:1.4;margin:0 0 6px;color:var(--ink);font-weight:800;}
.hero .lead{font-size:15px;color:#344054;margin:0 0 8px;line-height:1.9;}
.hero .rule{font-size:14px;color:#344054;margin:0 0 8px;line-height:1.9;background:#f8fafc;border:1px solid var(--line);border-radius:10px;padding:8px 12px;}
.hero .privacy{font-size:13px;color:#475467;margin:0 0 4px;line-height:1.9;}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;}
.card{border:1px solid var(--line);border-radius:14px;padding:12px 14px;background:#fff;}
.card.missing{border-style:dashed;background:#fcfcfd;}
.c-label{font-size:12px;color:var(--muted);margin-bottom:6px;}
.c-value{font-size:17px;font-weight:700;color:var(--ink);line-height:1.6;word-break:break-word;}
.c-value.miss{color:#98a2b3;font-weight:600;}
.c-note{font-size:11px;color:var(--muted);margin-top:8px;display:flex;align-items:center;gap:5px;}
.dot{width:7px;height:7px;border-radius:50%;background:#12b76a;display:inline-block;}
.sec{margin-top:24px;}
.sec-title{font-size:16px;font-weight:800;color:var(--ink);margin-bottom:4px;}
.sec-sub{font-size:12.5px;color:var(--muted);margin-bottom:10px;line-height:1.9;}
.legend{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:10px;font-size:12px;color:#475467;}
.lg{display:inline-flex;align-items:center;gap:6px;}
.sw{width:13px;height:13px;border-radius:3px;border:1px solid rgba(16,24,40,.14);display:inline-block;}
.jdtext{background:#fff;border:1px solid var(--line);border-radius:14px;padding:16px 18px;
  font-size:15px;line-height:2.15;color:#1d2939;}
.jdtext[dir="rtl"]{text-align:right;}
.jdtext[dir="ltr"]{text-align:left;}
.ln{min-height:1.3em;}
.hl{padding:1px 2px;border-radius:4px;color:inherit;-webkit-box-decoration-break:clone;box-decoration-break:clone;}
.tag{font-size:10px;line-height:1;padding:1px 3px;margin-inline-start:3px;border-radius:4px;
  background:rgba(255,255,255,.82);color:#475467;white-space:nowrap;vertical-align:super;
  border:1px solid rgba(16,24,40,.08);font-weight:600;}
.hl-job_title{background:var(--c-job_title);}
.hl-years_experience{background:var(--c-years_experience);}
.hl-education_level{background:var(--c-education_level);}
.hl-education_field{background:var(--c-education_field);}
.hl-work_mode{background:var(--c-work_mode);}
.hl-skills{background:var(--c-skills);border-bottom:2px dashed #98a2b3;}
.warn{border:1px solid #fedf89;background:#fffcf5;color:#7a2e0e;border-radius:12px;
  padding:10px 13px;font-size:13px;line-height:1.95;margin-bottom:12px;}
.warn b{font-weight:800;}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;}
.chip{background:#eef2f6;border:1px solid #d8dee7;border-radius:999px;padding:3px 11px;font-size:13px;color:#1d2939;}
.chip-raw{font-size:10px;color:#b54708;background:#fff4e5;border-radius:6px;padding:1px 5px;margin-inline-start:6px;}
.chip-src{font-size:11px;color:#667085;margin-inline-start:6px;}
.empty{font-size:13px;color:var(--muted);margin-bottom:10px;}
.empty-state{border:1px dashed var(--line);border-radius:14px;padding:26px;text-align:center;
  color:var(--muted);font-size:14px;background:#fcfcfd;}
.trunc{font-size:12px;color:#b54708;background:#fff4e5;border-radius:8px;padding:6px 10px;margin-bottom:10px;}
"""

HERO = """<div class="hero">
  <h1>مستخرج حقول إعلان الوظيفة</h1>
  <p class="lead">الصق نص إعلان الوظيفة واضغط زر واحد. الواجهة بتطلّع خمس حقول، وكل قيمة معاها تظليل حرفي من النص نفسه، مكتوب جنبه اسم الحقل.</p>
  <p class="rule">الحقل اللي مش موجود في النص بيتكتب <b>«غير مذكور»</b> بوضوح — مفيش تخمين ومفيش قيمة من غير دليل.</p>
  <p class="privacy">الخصوصية: النص اللي بتلصقه بيتعالج في الذاكرة بس: مش بيتخزن في ملف ولا لوج ولا قاعدة بيانات، ومفيش أي analytics.</p>
</div>
"""


def analyze(text: str):
    if not text or not text.strip():
        empty = ('<div class="empty-state">الصق نص إعلان الوظيفة الأول، '
                 "وبعدين اضغط «استخرج الحقول».</div>")
        return empty, "", ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    notice = ""
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
        notice = (f'<div class="trunc">النص أطول من {MAX_CHARS} حرف، '
                  "واتقرأ أول جزء منه بس.</div>")

    fields, skills = _run(text)

    field_spans = [
        {"start": f["span"][0], "end": f["span"][1], "key": f["key"], "label": f["short"]}
        for f in fields if f["span"]
    ]
    found = sum(1 for f in fields if f["value"])

    cards = (notice
             + _section("النتيجة",
                        f"{found} من 5 حقول موجودة في النص. "
                        "الحقل اللي مش موجود مكتوب عليه «غير مذكور» ومش متخمّن.",
                        render_cards(fields)))

    text_html = _section(
        "النص الأصلي والتظليل",
        "كل تظليل مقصوص حرفيًا من النص، ومكتوب جنبه الحقل اللي طلعت منه القيمة.",
        _legend([(k, lab) for k, lab, _ in FIELDS]) + render_text(text, field_spans),
    )

    skill_spans = [
        {"start": s["span"][0], "end": s["span"][1], "key": "skills", "label": "مهارة"}
        for s in skills
    ]
    if skills:
        chips = "".join(
            f'<span class="chip">{html.escape(s["text"])}'
            + (f'<span class="chip-src">«{html.escape(s["literal"])}»</span>'
               if X.N(s["literal"]) != X.N(s["text"]) else "")
            + ('<span class="chip-raw">خارج القاموس</span>' if s["raw"] else "")
            + "</span>"
            for s in skills
        )
        chips = f'<div class="chips">{chips}</div>'
        skills_body = chips + render_text(text, skill_spans, only_marked=True)
    else:
        skills_body = ('<div class="empty">مفيش قائمة مهارات اتعرّفت في النص ده، '
                       "فالقسم سايب فاضي زي ما هو.</div>")

    skills_html = _section(
        "المهارات (تجريبي)",
        "",
        '<div class="warn"><b>دي تجريبية: F1 <bdi>0.376</bdi> (precision <bdi>0.305</bdi> وrecall <bdi>0.488</bdi>)، راجعها بنفسك ومتاخدهاش كقرار.</b><br>'
        "السبب مقيس: صياغات كتير من المهارات الفعلية مش موجودة في القاموس (فبتضيع)، "
        "وجمل إعلان بتتقرا غلط كإنها مهارات (فبتزوّد).</div>"
        + skills_body,
    )

    return cards, text_html, skills_html


# الاتجاه في مربع الإدخال بيتحدد من لغة النص نفسه: عربي يمين، إنجليزي شمال.
JS = """
() => {
  const setDir = () => {
    const t = document.querySelector('#jd-input textarea');
    if (t) t.setAttribute('dir', 'auto');
  };
  setDir();
  setTimeout(setDir, 600);
  setTimeout(setDir, 1800);
}
"""


def build():
    try:
        demo = gr.Blocks(title="مستخرج حقول إعلان الوظيفة", css=CSS, js=JS,
                         analytics_enabled=False)
    except TypeError:  # إصدارات gradio اللي شالت analytics_enabled
        demo = gr.Blocks(title="مستخرج حقول إعلان الوظيفة", css=CSS, js=JS)
    with demo:
        gr.HTML(HERO)
        inp = gr.Textbox(
            label="نص الإعلان",
            placeholder="الصق نص إعلان الوظيفة هنا…",
            lines=16,
            elem_id="jd-input",
            container=True,
        )
        btn = gr.Button("استخرج الحقول", variant="primary", elem_id="jd-btn")
        cards = gr.HTML("")
        text_out = gr.HTML("")
        skills_out = gr.HTML("")
        btn.click(analyze, inputs=[inp], outputs=[cards, text_out, skills_out])
    return demo


demo = build()

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        show_error=False,   # مفيش traceback ممكن يطلّع نص المستخدم
        show_api=False,
    )
