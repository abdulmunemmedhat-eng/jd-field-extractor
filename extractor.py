#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
jd-extractor  -  مستخرج حقول إعلان الوظيفة (عربي/إنجليزي) بدون LLM وبدون أي API خارجي.

Deterministic, offline, Python 3 standard library only.

Architecture
------------
1. Normalisation layer (`normalize_with_map`) produces a normalised copy of the
   text plus an alignment map: every normalised character knows the original
   index it came from.  All matching happens on the normalised text; every span
   is translated back through the map, so `description[start:end]` is always a
   literal slice of the original document.
2. Bilingual skill dictionary with whole-word/phrase matching (no substrings).
3. Field patterns: years_experience, education, work_mode, job_title, skills.
4. Evaluator: semantic comparison against gold + precision/recall/F1.

CLI
---
    python3 extractor.py --self-test
    python3 extractor.py --corpus <corpus.json> --cases <cases.json> --out results.json
"""

import argparse
import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field as dc_field

# ---------------------------------------------------------------------------
# 1. NORMALISATION + ALIGNMENT MAP
# ---------------------------------------------------------------------------

# Characters that are deleted outright (they carry no letter identity).
#   U+064B..U+065F  tashkeel (fatha, damma, kasra, shadda, sukun, tanween ...)
#   U+0670          superscript alef
#   U+06D6..U+06ED  Quranic annotation marks
#   U+0640          tatweel (kashida)
#   U+200B..U+200F  zero-width space / joiners / LRM / RLM
#   U+061C          Arabic letter mark
#   U+202A..U+202E, U+2066..U+2069  bidi embedding / isolate controls
#   U+FEFF, U+00AD  BOM / soft hyphen
_TASHKEEL = set(range(0x064B, 0x0660)) | {0x0670} | set(range(0x06D6, 0x06EE))
_INVISIBLE = (
    {0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x061C, 0xFEFF, 0x00AD, 0x0640}
    | set(range(0x202A, 0x202F))
    | set(range(0x2066, 0x206A))
)

# Letter folding: one original character -> one normalised character.
_FOLD = {
    # alef variants -> bare alef
    "\u0623": "\u0627",  # أ
    "\u0625": "\u0627",  # إ
    "\u0622": "\u0627",  # آ
    "\u0671": "\u0627",  # ٱ
    "\u0672": "\u0627",  # ٲ
    "\u0673": "\u0627",  # ٳ
    # ta marbuta / heh variants -> heh
    "\u0629": "\u0647",  # ة
    "\u06C0": "\u0647",  # ۀ
    "\u06BE": "\u0647",  # ھ
    "\u06C1": "\u0647",  # ہ
    # alef maqsura / yeh variants -> yeh
    "\u0649": "\u064A",  # ى
    "\u0626": "\u064A",  # ئ
    "\u06CC": "\u064A",  # ی
    "\u06CD": "\u064A",  # ۍ
    # waw variants -> waw
    "\u0624": "\u0648",  # ؤ
    # kaf variants -> kaf
    "\u06A9": "\u0643",  # ک
    "\u06AF": "\u0643",  # گ
    # standalone hamza is dropped (it never distinguishes a token here)
    "\u0621": "",
    # punctuation folded so both languages tokenise the same way
    "\u060C": ",",  # ،
    "\u061B": ";",  # ؛
    "\u061F": "?",  # ؟
}

_DIGITS = {}
for _i in range(10):
    _DIGITS[chr(0x0660 + _i)] = str(_i)  # ٠..٩ Arabic-Indic
    _DIGITS[chr(0x06F0 + _i)] = str(_i)  # ۰..۹ Extended Arabic-Indic


def normalize_with_map(text):
    """Return (norm_text, start_map, end_map).

    start_map[k] = index in `text` of the first original character that
    produced normalised character k.
    end_map[k]   = index in `text` just past the last original character that
                   produced normalised character k.
    """
    out = []
    smap = []
    emap = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        cp = ord(ch)
        if cp in _INVISIBLE or cp in _TASHKEEL:
            i += 1
            continue
        if ch.isspace():
            j = i
            nl = 0
            while j < n and text[j].isspace():
                if text[j] == "\n":
                    nl += 1
                j += 1
            nl_pos = [k for k in range(i, j) if text[k] == "\n"]
            if len(nl_pos) >= 2:              # paragraph break -> "\n\n"
                out.append("\n"); smap.append(nl_pos[0]); emap.append(nl_pos[0] + 1)
                out.append("\n"); smap.append(nl_pos[-1]); emap.append(nl_pos[-1] + 1)
            elif len(nl_pos) == 1:            # single line break -> "\n"
                out.append("\n"); smap.append(nl_pos[0]); emap.append(nl_pos[0] + 1)
            else:                             # horizontal whitespace -> " "
                out.append(" "); smap.append(i); emap.append(j)
            i = j
            continue
        rep = _FOLD.get(ch)
        if rep is not None:
            if rep == "":
                i += 1
                continue
            out.append(rep)
            smap.append(i)
            emap.append(i + 1)
            i += 1
            continue
        d = _DIGITS.get(ch)
        if d is not None:
            out.append(d)
            smap.append(i)
            emap.append(i + 1)
            i += 1
            continue
        if "A" <= ch <= "Z":
            out.append(ch.lower())
            smap.append(i)
            emap.append(i + 1)
            i += 1
            continue
        out.append(ch)
        smap.append(i)
        emap.append(i + 1)
        i += 1
    return "".join(out), smap, emap


def N(text):
    """Normalise a literal (used to keep the dictionaries in readable Arabic)."""
    return normalize_with_map(text)[0]


def N_RX(pattern):
    """Normalise the Arabic letters of a regex, leaving escapes and case alone."""
    out = []
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\":
            out.append(pattern[i:i + 2])
            i += 2
            continue
        rep_ch = _FOLD.get(ch)
        if rep_ch is None:
            rep_ch = _DIGITS.get(ch, ch)
        out.append(rep_ch)
        i += 1
    return "".join(out)


_TRIM_LEFT = set(" \t\n\r-*\u2022\u00b7|\u2013\u2014/")
_TRIM_RIGHT = set(" \t\n\r:;,\u060C|\u2013\u2014-")


class NormDoc:
    """A document with its normalised twin and the map back to the original."""

    __slots__ = ("orig", "norm", "smap", "emap")

    def __init__(self, text):
        self.orig = text
        self.norm, self.smap, self.emap = normalize_with_map(text)
        assert len(self.norm) == len(self.smap) == len(self.emap), "alignment map size"

    def span(self, ns, ne):
        """Translate normalised [ns, ne) into a trimmed original span."""
        if ns < 0:
            ns = 0
        if ne > len(self.norm):
            ne = len(self.norm)
        if ne <= ns:
            return None
        s = self.smap[ns]
        e = self.emap[ne - 1]
        while s < e and self.orig[s] in _TRIM_LEFT:
            s += 1
        while e > s and self.orig[e - 1] in _TRIM_RIGHT:
            e -= 1
        if e <= s:
            return None
        return (s, e)

    def evidence(self, s, e):
        return self.orig[s:e]

    def finditer(self, rx):
        return rx.finditer(self.norm)


@dataclass
class Cand:
    """One extraction candidate for one field."""

    display: str            # human readable value written to results.json
    canon: object           # canonical form used by the comparator
    start: int              # original offsets
    end: int
    rule: str               # which rule produced it
    score: float = 0.0      # tie-breaker / specificity
    extra: dict = dc_field(default_factory=dict)

    def evidence(self, doc):
        return doc.orig[self.start:self.end]


# ---------------------------------------------------------------------------
# 2. SKILL DICTIONARY  (Arabic + English)
# ---------------------------------------------------------------------------

SKILL_DICT = [
    ("Python", ["python", "بايثون", "بيثون"]),
    ("SQL", ["sql", "sql basics", "قواعد بيانات sql", "اس كيو ال"]),
    ("Excel", ["excel", "microsoft excel", "اكسل", "إكسل", "مايكروسوفت اكسل", "spreadsheets"]),
    ("Power BI", ["power bi", "powerbi", "باور بي آي", "باور بي اي"]),
    ("Tableau", ["tableau", "تابلو"]),
    ("Data Studio", ["data studio", "looker studio"]),
    ("Metabase", ["metabase"]),
    ("Odoo BI", ["odoo bi"]),
    ("Odoo", ["odoo", "أودو"]),
    ("SAP", ["sap"]),
    ("ERP", ["erp", "erp systems", "أنظمة erp", "برامج محاسبية", "البرامج المحاسبية"]),
    ("NLP", ["nlp", "natural language processing", "معالجة اللغة الطبيعية"]),
    ("Machine Learning", ["machine learning", "ml", "تعلم آلي", "تعلم الالة", "التعلم الآلي"]),
    ("Deep Learning", ["deep learning", "تعلم عميق", "التعلم العميق"]),
    ("Artificial Intelligence", ["artificial intelligence", "ai", "ذكاء اصطناعي", "الذكاء الاصطناعي"]),
    ("Generative AI", ["generative ai", "llm", "llms", "large language models"]),
    ("Computer Vision", ["computer vision", "رؤية حاسوبية"]),
    ("Recommendation Systems", ["recommendation systems"]),
    ("TensorFlow", ["tensorflow"]),
    ("PyTorch", ["pytorch"]),
    ("Scikit-learn", ["scikit-learn", "sklearn", "scikit learn"]),
    ("n8n", ["n8n"]),
    ("Zapier", ["zapier"]),
    ("Make", ["make.com", "integromat"]),
    ("Airflow", ["airflow", "apache airflow"]),
    ("Laravel", ["laravel", "لارافيل"]),
    ("PHP", ["php"]),
    ("Eloquent", ["eloquent"]),
    ("Migrations", ["migrations"]),
    ("Middleware", ["middleware"]),
    ("Queues", ["queues", "queue systems"]),
    ("Django", ["django", "جانغو"]),
    ("Django REST Framework", ["django rest framework", "drf"]),
    ("FastAPI", ["fastapi"]),
    ("Flask", ["flask"]),
    ("REST API", ["rest api", "rest apis", "restful api", "restful apis",
                  "rest api design", "apis", "api development", "api integration",
                  "واجهات برمجية"]),
    ("OAuth", ["oauth", "oauth2", "أوث"]),
    ("JWT", ["jwt"]),
    ("JSON", ["json"]),
    ("Webhooks", ["webhooks", "webhook"]),
    ("React", ["react", "react.js", "reactjs", "رياكت"]),
    ("React Native", ["react native"]),
    ("Node.js", ["node.js", "nodejs", "node js", "node"]),
    ("JavaScript", ["javascript", "جافا سكريبت"]),
    ("TypeScript", ["typescript", "تايب سكريبت"]),
    ("Vite", ["vite"]),
    ("Expo", ["expo framework", "expo"]),
    ("HTML", ["html", "html5"]),
    ("CSS", ["css", "css3"]),
    ("Java", ["java", "جافا"]),
    ("Kotlin", ["kotlin"]),
    ("Spring Boot", ["spring boot", "spring"]),
    ("C#", ["c#", "c sharp"]),
    (".NET", [".net", "dotnet", "asp.net"]),
    ("Azure", ["azure", "microsoft azure"]),
    ("AWS", ["aws", "amazon web services", "sagemaker"]),
    ("GCP", ["gcp", "google cloud", "vertex ai"]),
    ("Docker", ["docker", "docker compose"]),
    ("Kubernetes", ["kubernetes", "k8s"]),
    ("Git", ["git", "github", "gitlab", "git flow"]),
    ("CI/CD", ["ci/cd", "cicd", "continuous integration", "continuous delivery",
               "github actions", "azure devops", "jenkins"]),
    ("PostgreSQL", ["postgresql", "postgres"]),
    ("MySQL", ["mysql"]),
    ("SQL Server", ["sql server", "mssql"]),
    ("Redis", ["redis"]),
    ("RabbitMQ", ["rabbitmq"]),
    ("Kafka", ["kafka"]),
    ("Celery", ["celery"]),
    ("Jira", ["jira"]),
    ("Linux", ["linux"]),
    ("Data Visualization", ["data visualization", "data visualisation",
                            "لوحات المعلومات", "dashboards"]),
    ("Statistical Modeling", ["statistical modeling", "statistical modelling",
                              "النمذجة الاحصائية"]),
    ("Data Analysis", ["data analysis", "تحليل بيانات", "تحليل البيانات"]),
    ("Data Modeling", ["data modeling", "data modelling", "نمذجة البيانات"]),
    ("Microsoft Fabric", ["microsoft fabric"]),
    ("Microsoft Purview", ["purview", "microsoft purview"]),
    ("Microsoft Information Protection", ["microsoft information protection",
                                          "information protection",
                                          "حماية المعلومات من مايكروسوفت",
                                          "حماية المعلومات من microsoft"]),
    ("Testing", ["unit testing", "integration testing", "end-to-end testing",
                 "pytest", "jest", "laravel testing"]),
    ("Agile", ["agile", "scrum"]),
    ("Microservices", ["microservices", "microservice"]),
    ("OWASP", ["owasp"]),
    ("MLflow", ["mlflow"]),
    ("MLOps", ["mlops"]),
    ("CargoX", ["cargox"]),
    ("NAFEZA", ["nafeza"]),
    ("ACI", ["aci"]),
    ("Meta Ads", ["meta ads", "meta"]),
    ("Google Ads", ["google ads", "google adwords", "adwords"]),
    ("TikTok Ads", ["tiktok ads", "tiktok"]),
    ("SEO", ["seo"]),
    ("Social Media Marketing", ["social media marketing", "social media",
                                "سوشيال ميديا", "وسائل التواصل الاجتماعي"]),
    ("Photoshop", ["photoshop"]),
    ("Figma", ["figma"]),
    ("AutoCAD", ["autocad"]),
    ("SolidWorks", ["solidworks"]),
]

# Requirement cues: a skill mentioned next to one of these is a *required*
# skill, not a passing mention inside a responsibility sentence.
SKILL_CUES = [
    "خبرة", "إجادة", "اجادة", "معرفة", "معرفه", "استخدام", "مهارات", "متطلبات",
    "مطلوب", "إتقان", "اتقان", "فهم", "قدرة",
    "experience", "knowledge", "proficien", "familiar", "skill", "hands-on",
    "strong", "expertise", "programming", "using", "tools", "stack", "develop",
    "understanding", "basics",
]
SKILL_SECTION_HEADERS = [
    "المهارات", "مهارات", "المتطلبات", "متطلبات", "المؤهلات", "التقنيات",
    "skills", "requirements", "stack", "technologies", "tech stack",
    "required technical", "qualifications", "الوصف الوظيفي", "وصف الوظيفة",
]
# "nice to have" zones: skills listed here are not requirements.
BONUS_MARKERS = [
    "bonus", "preferred", "nice to have", "is a plus", "a plus", "an advantage",
    "يفضل", "يفضّل", "ميزة إضافية", "ميزه اضافيه", "اضافية",
]


_AR_RX = re.compile(r"[\u0600-\u06FF]")


def _ar_variants(alias):
    """Arabic aliases match with or without a leading "ال" (dictionary rule)."""
    out = {alias}
    if alias.startswith(N("ال")):
        out.add(alias[2:])
    else:
        out.add(N("ال") + alias)
    return out


def _strip_al(text):
    """Drop a leading definite article from every Arabic word."""
    out = []
    for w in text.split():
        if _AR_RX.search(w) and w.startswith("\u0627\u0644") and len(w) > 3:
            out.append(w[2:])
        else:
            out.append(w)
    return " ".join(out)


def _ar_alias_pattern(alias):
    """Arabic alias -> regex where every word may carry a leading "ال"."""
    words = alias.split()
    parts = []
    for w in words:
        if w.startswith("\u0627\u0644") and len(w) > 3:
            parts.append("(?:\u0627\u0644)?" + re.escape(w[2:]))
        else:
            parts.append("(?:\u0627\u0644)?" + re.escape(w))
    return r"\s+".join(parts)


class _AliasLookup(dict):
    """Lookup that tolerates the optional Arabic definite article."""

    def __missing__(self, key):
        alt = _strip_al(key)
        if alt in self:
            return dict.__getitem__(self, alt)
        raise KeyError(key)


def _build_phrase_regex(pairs):
    """pairs: list of (normalised_alias, canonical). Longest alias wins.

    Latin aliases use a Latin-only left boundary so an Arabic prefix particle
    glued to them ("وNAFEZA", "بPython") still matches. Arabic aliases allow an
    optional "ال" on every word (the locked vocabulary's matching rule) and keep
    a full word boundary so they never match inside a longer word.
    """
    lat, ar = [], []
    for alias, canon in pairs:
        if _AR_RX.search(alias):
            ar.append((_ar_alias_pattern(alias), canon, len(alias)))
        else:
            lat.append((re.escape(alias), canon, len(alias)))
    lat.sort(key=lambda t: (-t[2], t[0]))
    ar.sort(key=lambda t: (-t[2], t[0]))
    parts = []
    if lat:
        parts.append(r"(?<![A-Za-z0-9_])(?:" + "|".join(p for p, _c, _l in lat) + ")")
    if ar:
        parts.append(r"(?<![\w])(?:" + "|".join(p for p, _c, _l in ar) + ")")
    rx = re.compile(r"(?:" + "|".join(parts) + r")(?![\w])")
    lookup = _AliasLookup()
    for alias, canon in pairs:
        lookup.setdefault(alias, canon)
        if _AR_RX.search(alias):
            lookup.setdefault(_strip_al(alias), canon)
    return rx, lookup


_SKILL_PAIRS = []
for _canon, _aliases in SKILL_DICT:
    for _a in _aliases:
        _an = N(_a).strip()
        if _an:
            _SKILL_PAIRS.append((_an, _canon))
SKILL_RX, SKILL_LOOKUP = _build_phrase_regex(_SKILL_PAIRS)

_SKILL_CUES_N = [N(c) for c in SKILL_CUES]
_SKILL_HEADERS_N = [N(c) for c in SKILL_SECTION_HEADERS]
_BONUS_N = [N(c) for c in BONUS_MARKERS]

_GENERIC_MODS = [
    "algorithms", "algorithm", "basics", "concepts", "tools", "frameworks",
    "framework", "systems", "techniques", "programming", "skills", "experience",
    "knowledge", "proficiency", "languages", "platforms", "development",
    "engineering", "library", "libraries", "solutions", "applications",
]


def canon_skill(term):
    """Map a free-text skill fragment to its canonical id (or None)."""
    t = N(term).strip(" .;:,")
    if not t:
        return None
    if t in CANON_LOOKUP:
        return CANON_LOOKUP[t]
    if t in ALIAS_MAP:
        return ALIAS_MAP[t]
    if t in SKILL_LOOKUP:
        return SKILL_LOOKUP[t]
    m = SKILL_RX.search(t)
    if m and m.start() == 0 and m.end() == len(t):
        return SKILL_LOOKUP[m.group(0)]
    # "ML algorithms", "SQL basics", "Python programming" -> the head skill
    words = [w for w in t.split() if w not in _GENERIC_MODS]
    if words and len(words) < len(t.split()):
        head = " ".join(words)
        if head in SKILL_LOOKUP:
            return SKILL_LOOKUP[head]
        m = SKILL_RX.search(head)
        if m and m.start() == 0 and m.end() == len(head):
            return SKILL_LOOKUP[m.group(0)]
    return None


# ---------------------------------------------------------------------------
# 3. FIELD DICTIONARIES (education / work mode / title)
# ---------------------------------------------------------------------------

# level -> (aliases, specificity rank, level class)
EDU_LEVELS = [
    ("bachelor", ["بكالوريوس", "بكالريوس", "ليسانس", "bachelor", "bachelors",
                  "bachelor's", "licence", "license"], 3),
    ("master", ["ماجستير", "master", "masters", "master's", "msc", "mba"], 4),
    ("phd", ["دكتوراه", "phd", "doctorate"], 5),
    ("diploma", ["دبلوم", "diploma"], 2),
    ("university_any", ["مؤهل عالي", "مؤهل جامعي", "جامعي", "جامعية",
                        "شهادة جامعية", "any graduation", "graduation",
                        "higher education", "university degree",
                        "high qualification", "مؤهل متوسط أو عالي"], 1),
    ("secondary", ["ثانوي", "secondary", "متوسط", "high school"], 0),
    ("any", ["جميع المؤهلات", "أي مؤهل", "أى مؤهل", "كل المؤهلات",
             "أي كلية", "any qualification", "any degree", "all qualifications"], -1),
]

EDU_SPECIALTIES = [
    ("computer science", ["علوم حاسب", "حاسبات ومعلومات", "computer science",
                          "حاسبات", "computer sciences"]),
    ("artificial intelligence", ["ذكاء اصطناعي", "artificial intelligence"]),
    ("data science", ["علوم بيانات", "data science"]),
    ("computer engineering", ["هندسة حاسب", "computer engineering"]),
    ("software engineering", ["هندسة برمجيات", "software engineering"]),
    ("information systems", ["نظم معلومات", "information systems"]),
    ("commerce", ["تجارة", "commerce", "business administration", "إدارة أعمال",
                  "ادارة اعمال"]),
    ("accounting", ["محاسبة", "accounting"]),
    ("finance", ["مالية", "finance"]),
    ("marketing", ["تسويق", "marketing"]),
    ("engineering", ["هندسة", "engineering"]),
]

WORK_MODES = [
    ("remote", ["عن بعد", "عن بُعد", "من المنزل", "العمل من المنزل",
                "عمل من المنزل", "remote", "fully remote", "work from home",
                "wfh", "عن بعد بالكامل", "رموتلى", "رموتلي", "ريموت",
                "رموت", "من البيت", "remotely"]),
    ("on-site", ["من المكتب", "في المكتب", "من مقر الشركة", "مقر الشركة",
                 "on-site", "onsite", "on site", "office based",
                 "office-based", "في الفرع"]),
    ("hybrid", ["هجين", "hybrid", "hybrid remote", "دوام هجين"]),
]

ROLE_NOUNS = ["مهندس", "مطور", "محلل", "أخصائي", "اخصائي", "مسؤول", "مسئول",
              "محاسب", "مندوب", "مدير", "مصمم", "مساعد", "فني", "مشرف",
              "مسوق", "كبير", "رئيس", "سكرتير", "أمين", "امين", "مراجع",
              "مستشار", "منسق", "باحث", "مدرس", "سائق", "طباخ", "محامي",
              "صيدلي", "طبيب", "ممرض", "كاشير", "عامل", "منفذ", "ضابط"]

HIRING_PHRASES = ["مطلوب", "نبحث عن", "نحتاج", "تعلن", "عن حاجتها لـ", "عن حاجتها ل",
                  "looking for", "we are hiring", "hiring"]


SKILLS_SCOPE = "cued"      # "list" = discover from list shape, dictionary canonicalises
ALIAS_MAP = {}
CANON_LOOKUP = {}


def rebuild_skill_index(entries, build_regex=True):
    """Replace the active skill dictionary (used for the locked gold dictionary)."""
    global SKILL_DICT, SKILL_RX, SKILL_LOOKUP, _SKILL_PAIRS, CANON_LOOKUP, ALIAS_MAP
    SKILL_DICT = entries
    _SKILL_PAIRS = []
    CANON_LOOKUP = {}
    ALIAS_MAP = {}
    for canon, aliases in entries:
        CANON_LOOKUP[N(canon).strip()] = canon
        for a in aliases:
            an = N(a).strip()
            if not an:
                continue
            ALIAS_MAP.setdefault(an, canon)
            if _AR_RX.search(an):
                for v in _ar_variants(an):
                    ALIAS_MAP.setdefault(v, canon)
            if build_regex:
                forms = _ar_variants(an) if _AR_RX.search(an) else {an}
                for f in forms:
                    _SKILL_PAIRS.append((f, canon))
    if build_regex:
        SKILL_RX, SKILL_LOOKUP = _build_phrase_regex(_SKILL_PAIRS)
    else:
        SKILL_RX, SKILL_LOOKUP = re.compile(r"(?!x)x"), _AliasLookup()
    return len(ALIAS_MAP)


def _dict_entries_from_item(item):
    """One dictionary record -> (canonical, aliases). Accepts several shapes."""
    if isinstance(item, str):
        return (item, [item])
    aliases = []
    for k in ("aliases", "synonyms", "aliases_en", "aliases_ar", "surfaces_seen"):
        v = item.get(k)
        if isinstance(v, str):
            aliases.append(v)
        elif isinstance(v, (list, tuple)):
            aliases.extend([str(a) for a in v if a])
    return (item.get("canonical") or item.get("name") or item.get("skill"), aliases)


def load_dictionary(path):
    """Load a locked skill dictionary.

    Accepted shapes:
      {"frozen_set": [{"canonical": ..., "aliases_en": [...], "aliases_ar": [...]}, ...]}
      [{"canonical": "Python", "aliases": [...]}, ...]
      {"Python": ["python", "بايثون"], ...}
      CSV:  canonical,alias1,alias2
    """
    if path.lower().endswith(".csv"):
        entries = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    entries.append((parts[0], [p for p in parts[1:] if p]))
        return entries

    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)

    if isinstance(data, dict):
        for key in ("frozen_set", "skills", "entries", "dictionary", "items"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            # plain mapping canonical -> aliases
            data = [{"canonical": k, "aliases": v if isinstance(v, list) else [v]}
                    for k, v in data.items()]

    entries = []
    for item in data:
        canon, aliases = _dict_entries_from_item(item)
        if canon and aliases:
            entries.append((canon, aliases))
    return entries


# ---------------------------------------------------------------------------
# 4. SECTION CLASSIFIER: "body" text vs "page header / metadata block"
# ---------------------------------------------------------------------------
# A job page (Forasna / TanQeeb / Bayt / Wuzzuf) carries a short labelled block
# at the top:  "الخبرة ٣ الى ٧ سنوات", "Experience 7 - 9 Years", "On-site",
# "posted 5 months ago", "التعليم جامعي".  The same page also carries the real
# prose of the ad.  The rule for this project is: the prose wins, the header
# block is only a fallback.  We therefore tag every line and prefer body
# candidates over header candidates for the same field.

_META_LINE_PATTERNS = [
    r"^[-\u2022*\s]*(?:الخبرة|السن المطلوب|التعليم|النوع|الراتب|المؤهل المطلوب|الجنس المطلوب|"
    r"اللغة الانجليزية|اللغة الإنجليزية|مستوي الخبرة|مستوى الخبرة|سنين الخبرة|"
    r"الموقع|نوع الوظيفة|الحاسب الآلي|العمالة المطلوبة|اسم الشركة|مقر العمل|"
    r"تاريخ الإعلان|التصنيف|المجال)(?:\s*[:\-])?\s*$",
    r"^[-\u2022*\s]*(?:Experience|Education|Gender|Location|Salary|Type|Employment Type|"
    r"Job Details|Job Requirements|Category|Industry|Seniority level|"
    r"Company|Start Date|Language Requirements)\b",
    r"^(?:الخبرة|الراتب|التعليم|النوع|التصنيف|المجال|الموقع|المؤهل)\s+\S",
    r"^(?:posted|منذ)\s+\S+",
    r"^(?:on-site|onsite|remote|hybrid|full-time|part-time)$",
]
_META_RX = [re.compile(N_RX(p), re.IGNORECASE) for p in _META_LINE_PATTERNS]


_INLINE_HDR_RX = re.compile(N_RX(
    r"^[-\u2022\s(]*(?:(?:workplace|work ?place type|work mode|job type)\s*[:\-]|"
    r"(?:the )?required experience\s*[:\-]?\s*[0-9(])"))


_LABEL_ONLY_RX = re.compile(N_RX(
    r"^[-\u2022*]?\s*(?:المؤهل المطلوب|سنين الخبرة|مستوي الخبرة|مستوى الخبرة|التعليم|"
    r"الخبرة|النوع|الراتب الأساسي|الراتب|السن المطلوب|الحاسب الآلي|اللغة الانجليزية|"
    r"اللغة الإنجليزية|الجنس المطلوب|مجال الوظيفة|تخصص الوظيفة|العمالة المطلوبة|"
    r"اسم الشركة|مقر العمل|تاريخ الإعلان)\s*:?\s*$"
))


def line_meta_flags(doc):
    """Return a list of (line_start, line_end, is_metadata) in original coords.

    A line is metadata when it *is* a labelled header line, or when it is the
    value line that follows a bare label ("- المؤهل المطلوب" then "مؤهل عالي").
    The prose of the ad is therefore everything else.
    """
    flags = []
    pos = 0
    prev_label = False
    for line in doc.orig.split("\n"):
        end = pos + len(line)
        norm_line = N(line.strip())
        is_meta = bool(_INLINE_HDR_RX.search(re.sub(r"[*_`#>]", "", norm_line).strip()))
        if norm_line:
            for rx in _META_RX:          # anchored at the start of the line
                if rx.search(norm_line):
                    is_meta = True
                    break
            if not is_meta and prev_label and len(norm_line) <= 160:
                is_meta = True
        if norm_line:
            prev_label = bool(_LABEL_ONLY_RX.match(norm_line))
        flags.append((pos, end, is_meta))
        pos = end + 1
    return flags


def section_of(doc, flags, start, end):
    """'metadata' if the candidate sits on a metadata line, else 'body'."""
    mid = (start + end) // 2
    for ls, le, is_meta in flags:
        if ls <= mid <= le:
            return "metadata" if is_meta else "body"
    return "body"


def _weight(cand, flags, doc):
    """Body evidence outranks header/metadata evidence."""
    return 1.0 if section_of(doc, flags, cand.start, cand.end) == "body" else 0.0


# ---------------------------------------------------------------------------
# 5. FIELD EXTRACTORS
# ---------------------------------------------------------------------------

YEARS_UNIT = r"(?:سنه|سنوات|اعوام|عام|years?|yrs?)"
_WORD_NUM = {
    "واحد": 1, "واحده": 1, "اثنين": 2, "اثنتين": 2, "سنتين": 2, "سنتان": 2,
    "ثلاث": 3, "ثلاثه": 3, "اربع": 4, "اربعه": 4, "خمس": 5, "خمسه": 5,
    "ست": 6, "سته": 6, "سبع": 7, "سبعه": 7, "ثماني": 8, "ثمانيه": 8,
    "تسع": 9, "تسعه": 9, "عشر": 10, "عشره": 10,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_NUM_ALT = "|".join(sorted(_WORD_NUM, key=len, reverse=True))
NUM_ATOM = r"(?P<a>[0-9]+|" + _NUM_ALT + r")"
MIN_WORDS = r"(?:علي الاقل|لا تقل عن|لا يقل عن|بحد ادني|at least|minimum of|a minimum of|not less than|minimum)"


def _num(value):
    if value is None:
        return None
    if value.isdigit():
        return int(value)
    return _WORD_NUM.get(value)
_Y_CUE = r"(?:خبره|experience|exp\b)"

RX_YEARS_DUAL_RANGE = re.compile(r"سنت(?:ان|ين)\s*(?:-|–|—)\s*(?P<b>[0-9]+)\s*سنوات")
RX_YEARS_RANGE = re.compile(
    r"(?P<a>[0-9]+|" + _NUM_ALT + r")\s*(?:-|–|—|\bto\b|\bالي\b|\bالى\b|\bحتي\b)\s*"
    r"(?P<b>[0-9]+|" + _NUM_ALT + r")\s*\+?\s*" + YEARS_UNIT
)
RX_YEARS_LABEL_RANGE = re.compile(
    r"(?:الخبره|سنوات الخبره|سنين الخبره|عدد سنوات الخبره|عدد ستوات الخبره|"
    r"years of experience|experience)\s*:?\s*"
    r"(?P<a>[0-9]+|" + _NUM_ALT + r")\s*(?:-|–|—|\bالي\b|\bالى\b)\s*"
    r"(?P<b>[0-9]+|" + _NUM_ALT + r")"
)
RX_YEARS_FROM = re.compile(
    r"من\s*(?:سنه|سنتين|عام|" + NUM_ATOM + r")\s*(?:\bالي\b|\bالى\b|\bto\b)\s*"
    r"(?P<b>[0-9]+|" + _NUM_ALT + r")\s*" + YEARS_UNIT
)
RX_YEARS_PLUS = re.compile(r"(?P<a>[0-9]+|" + _NUM_ALT + r")\s*\+\s*" + YEARS_UNIT)
RX_YEARS_MIN = re.compile(
    r"(?P<a>[0-9]+|" + _NUM_ALT + r")\s*" + YEARS_UNIT
    + r"\s*(?:خبره|of experience|experience)?\s*" + MIN_WORDS
)
RX_YEARS_MIN_PREFIX = re.compile(
    MIN_WORDS + r"\s*(?P<a>[0-9]+|" + _NUM_ALT + r")\s*" + YEARS_UNIT
)
RX_YEARS_DUAL_MIN = re.compile(r"سنت(?:ان|ين)\s*خبره?\s*(?:علي الاقل)?")
RX_AGE_CUE = re.compile(N_RX(r"(?:السن|العمر|\bage\b)"))
RX_YEARS_CUE = re.compile(_Y_CUE)
RX_META_NEAR = re.compile(N_RX(
    r"(?:years of experience|career level|residence country|citizenships|"
    r"date posted|job location|industry|employment type|seniority level|"
    r"سنوات الخبره|سنين الخبره|المستوي الوظيفي|الجنسيات|تاريخ النشر|مكان الوظيفه)"
))


RX_YEARS_NONE = re.compile(N_RX(
    r"(?:no (?:prior |previous )?experience (?:is )?(?:required|needed|necessary)|"
    r"(?:لا يشترط|لا تشترط|لا يشترط وجود|بدون) (?:ال)?خبره(?: سابقه)?)"))
_Y_N = r"(?P<a>[0-9]+|" + _NUM_ALT + r")\s*" + YEARS_UNIT
RX_YEARS_SINGLE = (
    re.compile(_Y_N + r"\)?\s*(?:of\s+)?(?:[a-z-]+\s+){0,3}?(?:experience|خبره)"),
    re.compile(r"(?:experience|خبره)\s*[:\-]?\s*(?:لمده\s*)?\(?\s*" + _Y_N),
)
RX_YEARS_DUAL_SINGLE = re.compile(r"خبره\s*[:\-]?\s*(?:لمده\s*)?(?P<a>سنتين|سنتان)")
RX_EMPLOYER_CUE = re.compile(N_RX(
    r"(?:\bwe\b|\bour\b|company has|for over|شركتنا|لدينا|خبرتنا)"))


def _years_cand(a, b, plus, rule):
    if plus:
        canon = (a, None, True)
        display = f"{a}+ سنوات"
    else:
        canon = (a, b, False)
        display = f"{a}-{b} سنوات"
    return canon, display


def extract_years(doc, flags):
    cands = []
    seen = set()

    def push(ns, ne, a, b, plus, rule):
        if a is None or (not plus and b is None):
            return
        if a > 40 or (b is not None and b > 40):
            return
        canon = (a, None, True) if plus else (a, b, False)
        display = f"{a}+ سنوات" if plus else f"{a}-{b} سنوات"
        if (canon, ns) in seen:
            return
        seen.add((canon, ns))
        sp = doc.span(ns, ne)
        if not sp:
            return
        # "السن المطلوب 24 - 35 سنة" is an age, not experience
        if RX_AGE_CUE.search(doc.norm[max(0, ns - 40):ns]):
            return
        near_meta = bool(RX_META_NEAR.search(doc.norm[max(0, ns - 70):ns]))
        cands.append(Cand(display, canon, sp[0], sp[1], rule,
                          extra={"near_meta": near_meta}))

    for m in RX_YEARS_DUAL_RANGE.finditer(doc.norm):
        push(m.start(), m.end(), 2, _num(m.group("b")), False, "years.dual_range")

    for m in RX_YEARS_RANGE.finditer(doc.norm):
        push(m.start(), m.end(), _num(m.group("a")), _num(m.group("b")), False, "years.range")

    for m in RX_YEARS_LABEL_RANGE.finditer(doc.norm):
        push(m.start(), m.end(), _num(m.group("a")), _num(m.group("b")), False, "years.label_range")

    for m in RX_YEARS_FROM.finditer(doc.norm):
        a = _num(m.group("a")) if m.group("a") else 1
        push(m.start(), m.end(), a, _num(m.group("b")), False, "years.from_to")

    for m in RX_YEARS_PLUS.finditer(doc.norm):
        push(m.start(), m.end(), _num(m.group("a")), None, True, "years.plus")

    for m in RX_YEARS_MIN.finditer(doc.norm):
        push(m.start(), m.end(), _num(m.group("a")), None, True, "years.min")

    for m in RX_YEARS_MIN_PREFIX.finditer(doc.norm):
        push(m.start(), m.end(), _num(m.group("a")), None, True, "years.min_prefix")

    for m in RX_YEARS_DUAL_MIN.finditer(doc.norm):
        ctx = doc.norm[max(0, m.start() - 15):m.end() + 15]
        if not RX_YEARS_CUE.search(ctx):
            continue
        push(m.start(), m.end(), 2, None, True, "years.dual_min")

    for m in RX_YEARS_NONE.finditer(doc.norm):
        sp = doc.span(m.start(), m.end())
        if sp:
            cands.append(Cand("لا تشترط خبرة", (0, None, False), sp[0], sp[1],
                              "years.none", extra={"near_meta": False}))

    # A plain "5 years of experience" / "خبرة 3 سنوات". Only used when no more
    # specific rule already covers the same text.
    for rx in (*RX_YEARS_SINGLE, RX_YEARS_DUAL_SINGLE):
        for m in rx.finditer(doc.norm):
            sp = doc.span(m.start(), m.end())
            a = _num(m.group("a"))
            if not sp or a is None or a > 40:
                continue
            if any(sp[0] < c.end and c.start < sp[1] for c in cands):
                continue
            before = re.split(r"[.\n]", doc.norm[max(0, m.start() - 60):m.start()])[-1]
            if RX_AGE_CUE.search(before) or RX_EMPLOYER_CUE.search(before):
                continue
            cands.append(Cand(f"{a} سنوات", (a, None, False), sp[0], sp[1],
                              "years.single", extra={"near_meta": bool(RX_META_NEAR.search(before))}))

    # "3-5+ years": drop the "5+" fragment that sits inside the full range
    ranges = [c for c in cands if c.canon[1] is not None]
    return [c for c in cands
            if c.canon[1] is not None
            or not any(r.start <= c.start and c.end <= r.end for r in ranges)]


def _pick_years(cands, doc, flags):
    """Body evidence first (a crammed page-header field counts as metadata);
    then the value the body repeats most; then the earliest mention."""
    if not cands:
        return None, []
    scored = []
    for c in cands:
        w = _weight(c, flags, doc)
        if c.extra.get("near_meta"):
            w = 0.0
        scored.append((w, c))
    top_w = max(w for w, _ in scored)
    pool = [c for w, c in scored if w == top_w]
    counts, first = {}, {}
    for c in pool:
        counts[c.canon] = counts.get(c.canon, 0) + 1
        if c.canon not in first or c.start < first[c.canon].start:
            first[c.canon] = c
    best = max(counts, key=lambda k: (counts[k], -first[k].start))
    all_first = {}
    for c in cands:
        if c.canon not in all_first:
            all_first[c.canon] = c
    conflicts = [
        {"value": v.display, "evidence": v.evidence(doc), "start": v.start,
         "end": v.end, "rule": v.rule, "section": section_of(doc, flags, v.start, v.end)}
        for k, v in all_first.items() if k != best
    ]
    return first[best], conflicts


# --- education ------------------------------------------------------------

_EDU_LEVELS_N = []
for _lvl, _aliases, _rank in EDU_LEVELS:
    for _a in _aliases:
        _EDU_LEVELS_N.append((N(_a), _lvl, _rank))
_EDU_LEVELS_N.sort(key=lambda t: -len(t[0]))
EDU_LEVEL_RX, EDU_LEVEL_LOOKUP = _build_phrase_regex(
    [(a, lvl) for a, lvl, _ in _EDU_LEVELS_N]
)
EDU_RANK = {lvl: rank for lvl, _a, rank in EDU_LEVELS}
EDU_RANK.setdefault("secondary_or_higher", 0)

_EDU_SPEC_N = []
for _sid, _aliases in EDU_SPECIALTIES:
    for _a in _aliases:
        _EDU_SPEC_N.append((N(_a), _sid))
_EDU_SPEC_N.sort(key=lambda t: -len(t[0]))
EDU_SPEC_RX, EDU_SPEC_LOOKUP = _build_phrase_regex(_EDU_SPEC_N)


def edu_specialties(text):
    """Canonical specialty ids found in a text (used for gold and extraction)."""
    t = N(text)
    out = set()
    for m in EDU_SPEC_RX.finditer(t):
        out.add(EDU_SPEC_LOOKUP[m.group(0)])
    return out


def edu_level(text):
    """The WIDEST degree level mentioned in a text.

    "جامعي (بكالوريوس / ليسانس)" -> جامعي, because a licence holder must be
    accepted by a "جامعي" requirement. Taking the narrowest reading would reject
    valid candidates.
    """
    t = N(text).strip()
    if t == "any":
        return "any"
    best, best_rank = None, 10 ** 6
    for m in EDU_LEVEL_RX.finditer(t):
        lvl = EDU_LEVEL_LOOKUP[m.group(0)]
        if EDU_RANK[lvl] < best_rank:
            best, best_rank = lvl, EDU_RANK[lvl]
    if best == "secondary" and re.search(
        N("متوسط") + r"\s*(?:او|أو)\s*(?:عالي|عال|اعلي|أعلي|أعلى|higher|above)", t
    ):
        return "secondary_or_higher"
    return best


def _combined_education_cands(doc, flags):
    cands = []
    for m in EDU_LEVEL_RX.finditer(doc.norm):
        ns, ne = m.start(), m.end()
        # extend over a following parenthetical "( كلية التجارة )"
        tail = doc.norm[ne:ne + 4]
        ext_end = ne
        pm = re.match(r"\s*\(", doc.norm[ne:])
        if pm:
            close = doc.norm.find(")", ne)
            if close != -1 and close - ne <= 160:
                ext_end = close + 1
        m2 = re.match(N_RX(r"\s*(?:أو|او|or)\s*(?:أعلى|اعلي|أعلي|عالي|عال|higher|above)"),
                      doc.norm[ne:])
        if m2:
            ext_end = ne + m2.end()
        if ext_end == ne:
            # extend over "in <fields>" / "في <fields>" up to the sentence end
            rest = doc.norm[ne:ne + 170]
            stop = len(rest)
            for ch in (".", "\n", "،", ";", "|"):
                k = rest.find(ch)
                if k != -1 and k < stop:
                    stop = k
            seg = rest[:stop]
            if EDU_SPEC_RX.search(seg) and len(seg) > 3:
                ext_end = ne + stop
        sp = doc.span(ns, ext_end)
        if not sp:
            continue
        value_text = doc.orig[sp[0]:sp[1]]
        lvl = edu_level(value_text) or EDU_LEVEL_LOOKUP[m.group(0)]
        specs = edu_specialties(value_text)
        cands.append(
            Cand(
                display=value_text.strip(),
                canon={"level": lvl, "specs": sorted(specs)},
                start=sp[0],
                end=sp[1],
                rule="education.level",
                score=(1.0 if specs else 0.0) + EDU_RANK.get(lvl, 0) / 10.0,
                extra={"level": lvl, "specs": sorted(specs)},
            )
        )
    return cands


_HIGHER_RX = None

RX_EDU_OPEN = re.compile(N_RX(
    r"(?:no degree (?:is )?(?:required|needed)|degree (?:is )?not required|"
    r"(?:لا يشترط|لا تشترط|بدون) (?:ال)?مؤهل(?! عالي| جامعي| عال)(?: دراسي| معين)?)"))


def extract_education(doc, flags):
    """Return (level_cand, field_cand, combined_cand).

    The level and the field are read independently: an ad often states the
    level in one line ("Education: Bachelor's") and the field in another
    ("degree in Computer Science"), and one candidate cannot carry both.
    """
    global _HIGHER_RX
    if _HIGHER_RX is None:
        _HIGHER_RX = re.compile(
            N_RX(r"\s*(?:أو|او|or)\s*(?:أعلى|اعلي|أعلي|عالي|عال|higher|above)")
        )

    # --- level ---
    level_cands = []
    for m in EDU_LEVEL_RX.finditer(doc.norm):
        ns, ne = m.start(), m.end()
        m2 = _HIGHER_RX.match(doc.norm[ne:])
        if m2:
            ne += m2.end()
        sp = doc.span(ns, ne)
        if not sp:
            continue
        text = doc.orig[sp[0]:sp[1]]
        lvl = edu_level(text) or EDU_LEVEL_LOOKUP[m.group(0)]
        level_cands.append(Cand(EDU_LEVEL_DISPLAY.get(lvl, lvl), {"level": lvl},
                                sp[0], sp[1], "education.level",
                                extra={"level": lvl}))
    best_level = None
    if level_cands:
        body = [c for c in level_cands
                if section_of(doc, flags, c.start, c.end) == "body"]
        pool = body or level_cands
        best_level = min(pool, key=lambda c: (EDU_RANK.get(c.extra["level"], 9), c.start))

    om = RX_EDU_OPEN.search(doc.norm)
    if om:
        sp = doc.span(om.start(), om.end())
        best_level = Cand("any", {"level": "any"}, sp[0], sp[1], "education.open",
                          extra={"level": "any"})

    # --- field: a field belongs to a degree, so only count specialities that
    # sit in the same sentence as a level mention ---
    field_cands = []
    for m in EDU_LEVEL_RX.finditer(doc.norm):
        ns, ne = m.start(), m.end()
        rest = doc.norm[ne:ne + 220]
        stop = len(rest)
        for ch in (".", "\n", ";", "|"):
            k = rest.find(ch)
            if k != -1 and k < stop:
                stop = k
        sp = doc.span(ns, ne + stop)
        if not sp:
            continue
        specs = sorted(edu_specialties(doc.orig[sp[0]:sp[1]]))
        if not specs:
            continue
        field_cands.append(Cand(", ".join(specs), {"specs": specs}, sp[0], sp[1],
                                "education.field", extra={"specs": specs,
                                                          "n": len(specs)}))
    best_field = None
    if field_cands:
        body = [c for c in field_cands
                if section_of(doc, flags, c.start, c.end) == "body"]
        pool = body or field_cands
        best_field = max(pool, key=lambda c: (c.extra["n"], -c.start))
    elif best_level is not None:
        best_field = Cand("any", {"specs": []}, best_level.start, best_level.end,
                          "education.field.none", extra={"specs": []})

    combined = _pick_education(_combined_education_cands(doc, flags), doc, flags)
    return best_level, best_field, combined


def _pick_education(cands, doc, flags):
    if not cands:
        return None, []
    best = max(cands, key=lambda c: (_weight(c, flags, doc), -c.start))
    conflicts = [
        {"value": c.display, "evidence": c.evidence(doc), "start": c.start,
         "end": c.end, "rule": c.rule, "section": section_of(doc, flags, c.start, c.end)}
        for c in cands
        if c.canon != best.canon and c is not best
    ]
    return best, conflicts


# --- work mode ------------------------------------------------------------

_WM_N = []
for _mode, _aliases in WORK_MODES:
    for _a in _aliases:
        _WM_N.append((N(_a), _mode))
_WM_N.sort(key=lambda t: -len(t[0]))
WM_RX, WM_LOOKUP = _build_phrase_regex(_WM_N)


def mode_canon(text):
    t = N(text)
    out = set()
    for m in WM_RX.finditer(t):
        out.add(WM_LOOKUP[m.group(0)])
    return out


_WM_NEG_BEFORE = re.compile(N_RX(
    r"(?:\bnot (?:a |an )?|\bno |\bnon[- ]|لا يوجد (?:عمل |دوام )?|ليس (?:عمل |العمل )?|غير متاح (?:العمل )?)$"))
_WM_NEG_AFTER = re.compile(N_RX(
    r"(?: job| work| position)? ?[:\-]? ?(?:لا|no)(?=$|[\n.,;|)])"))


def extract_work_mode(doc, flags, record):
    cands = []
    for m in WM_RX.finditer(doc.norm):
        sp = doc.span(m.start(), m.end())
        if not sp:
            continue
        mode = WM_LOOKUP[m.group(0)]
        if (_WM_NEG_BEFORE.search(doc.norm[max(0, m.start() - 25):m.start()])
                or _WM_NEG_AFTER.match(doc.norm[m.end():m.end() + 20])):
            continue
        cands.append(
            Cand(mode, mode, sp[0], sp[1], "work_mode.alias", extra={"mode": mode})
        )
    if cands:
        best = max(cands, key=lambda c: (_weight(c, flags, doc), -c.start))
        conflicts = [
            {"value": c.display, "evidence": c.evidence(doc), "start": c.start,
             "end": c.end, "rule": c.rule,
             "section": section_of(doc, flags, c.start, c.end)}
            for c in cands
            if c.canon != best.canon
        ]
        return best, conflicts
    # description silent -> no value. The structured record is not textual
    # evidence, so it is never used as a fallback for this field.
    return None, []


# --- job title ------------------------------------------------------------

TITLE_LABELS = [r"المسمى الوظيفي\s*[:\-]?\s*", r"Job Title\s*[:\-]\s*"]
TITLE_STOP = ["نبذة", "المهام", "الوصف الوظيفي", "الوصف", "عن الشركة", "نبحث عن",
              "المسؤوليات", "المتطلبات", "About", "Responsibilities", "Requirements",
              "Job description", "Job Description", "We are looking"]
_ROLE_RX = re.compile("|".join(re.escape(N(r)) for r in ROLE_NOUNS))
_HIRING_RX = re.compile("|".join(re.escape(N(h)) for h in HIRING_PHRASES))


def _clean_title(text):
    t = text.strip(" \t\n\r-–—|:؛;,")
    t = re.sub(r"\s{2,}", " ", t)
    return t


def _title_tokens(s):
    t = N(s)
    t = re.sub(r"[\(\)\[\]\{\}\|\-–—:;,\.!\?/\+&]+", " ", t)
    toks = [w for w in t.split() if w and w not in ("في", "من", "the", "a", "an", "of", "and")]
    return toks


def title_matches(ad_title, candidate):
    """Tolerant match between the ad title and a line of the description."""
    a = _title_tokens(ad_title)
    b = _title_tokens(candidate)
    if not a or not b:
        return False
    sa, sb = set(a), set(b)
    inter = len(sa & sb)
    if inter == 0:
        return False
    return inter / len(sa) >= 0.8 and inter / len(sb) >= 0.6


def extract_job_title(doc, flags, record):
    ad_title = (record.get("title") or "").strip()

    # 1) an explicit label in the text: "المسمى الوظيفي: مندوب إداري خارجي"
    for pat in TITLE_LABELS:
        rx = re.compile(N_RX(pat))
        for m in rx.finditer(doc.norm):
            start_n = m.end()
            end_n = len(doc.norm)
            for stop in TITLE_STOP:
                k = doc.norm.find(N(stop), start_n)
                if k != -1 and k < end_n:
                    end_n = k
            nl = doc.norm.find("\n", start_n)
            if nl != -1 and nl < end_n:
                end_n = nl
            if end_n - start_n > 140:
                end_n = start_n + 140
            sp = doc.span(start_n, end_n)
            if sp and len(doc.orig[sp[0]:sp[1]]) >= 4:
                return Cand(_clean_title(doc.orig[sp[0]:sp[1]]),
                            _clean_title(doc.orig[sp[0]:sp[1]]),
                            sp[0], sp[1], "title.label"), []

    # 2) a markdown heading that carries the ad title
    if ad_title:
        for m in re.finditer(r"(?m)^#{1,6}\s*(.+)$", doc.norm):
            line = m.group(1)
            if title_matches(ad_title, line):
                sp = doc.span(m.start(1), m.end(1))
                if sp:
                    return Cand(_clean_title(doc.orig[sp[0]:sp[1]]),
                                _clean_title(doc.orig[sp[0]:sp[1]]),
                                sp[0], sp[1], "title.heading"), []

        # 3) the ad title (or its leading part) appears verbatim in the text
        cands = [ad_title]
        if "(" in ad_title:
            cands.append(ad_title.split("(")[0].strip())
        if "|" in ad_title:
            cands.append(ad_title.split("|")[0].strip())
        for c in sorted(cands, key=len, reverse=True):
            cn = N(c).strip()
            if len(cn) < 6:
                continue
            k = doc.norm.find(cn)
            if k != -1:
                sp = doc.span(k, k + len(cn))
                if sp:
                    return Cand(_clean_title(doc.orig[sp[0]:sp[1]]),
                                _clean_title(doc.orig[sp[0]:sp[1]]),
                                sp[0], sp[1], "title.verbatim"), []

    # 4) a hiring phrase: "نبحث عن أخصائي تسويق رقمي ..." / "مطلوب محاسب"
    for m in _HIRING_RX.finditer(doc.norm):
        start_n = m.end()
        end_n = min(len(doc.norm), start_n + 90)
        for stop in TITLE_STOP:
            k = doc.norm.find(N(stop), start_n)
            if k != -1 and k < end_n:
                end_n = k
        nl = doc.norm.find("\n", start_n)
        if nl != -1 and nl < end_n:
            end_n = nl
        seg = doc.norm[start_n:end_n]
        if not _ROLE_RX.search(seg):
            continue
        # cut the role phrase at the first verb / connector
        cut = len(seg)
        for sep in ("يمتلك", "لديه", "للانضمام", "متخصص", "ذو", "خبرة", "لدينا",
                    "للعمل", "بشرط", "يجيد"):
            k = seg.find(N(sep))
            if k > 3 and k < cut:
                cut = k
        seg = seg[:cut].strip(" -–—|:،,")
        if len(seg) < 5:
            continue
        sp = doc.span(start_n, start_n + cut)
        if sp:
            val = _clean_title(doc.orig[sp[0]:sp[1]])
            return Cand(val, val, sp[0], sp[1], "title.hiring_phrase"), []
    return None, []


# --- skills ---------------------------------------------------------------

def bonus_ranges(doc):
    """Normalised ranges that are "nice to have" rather than requirements."""
    ranges = []
    pos = 0
    for para in doc.norm.split("\n\n"):
        pstart = pos
        pend = pos + len(para)
        pos = pend + 2
        if not para.strip():
            continue
        marker_at = None
        for b in _BONUS_N:
            k = para.find(b)
            if k != -1 and (marker_at is None or k < marker_at):
                marker_at = k
        if marker_at is None:
            continue
        head_end = para.find("\n")
        if head_end == -1:
            head_end = len(para)
        head = para[:head_end]
        if len(head) <= 60 and any(b in head for b in _BONUS_N):
            ranges.append((pstart, pend))          # "Preferred Qualifications"
            continue
        bullets = sum(1 for ln in para.split("\n")
                      if ln.lstrip()[:1] in ("-", "\u2022", "*"))
        if bullets >= 3:
            ranges.append((pstart, pend))          # bullet list of "nice to have"
            continue
        sent = max(para.rfind(". ", 0, marker_at),
                   para.rfind("\n", 0, marker_at),
                   para.rfind("\u2022", 0, marker_at))
        ranges.append((pstart + (sent + 1 if sent != -1 else 0), pend))
    return ranges


_SKILL_HDRS = SKILL_SECTION_HEADERS + [
    "المهارات المطلوبة", "المتطلبات الأساسية", "المؤهلات المطلوبة",
    "المهارات والخبرات", "الخبرات المطلوبة", "التقنيات المطلوبة",
    "required skills", "required experience", "technical skills",
    "technical requirements", "must-have", "must have", "what you bring",
    "what you'll need", "what you will need", "you should have",
    "requirements and qualifications", "qualifications",
]
_STOP_HDRS = [
    "المسؤوليات", "المهام والمسؤوليات", "المهام", "عن الشركة", "المزايا",
    "الراتب", "معلومات عن", "طريقة التقديم", "كيفية التقديم",
    "responsibilities", "about us", "about the company", "benefits",
    "what we offer", "perks", "how to apply", "compensation", "company industry",
    "job description", "about the role",
]
SKILL_HDR_RX = re.compile(N_RX("|".join(re.escape(N(h)) for h in sorted(_SKILL_HDRS, key=len, reverse=True))))
STOP_HDR_RX = re.compile(N_RX("|".join(re.escape(N(h)) for h in sorted(_STOP_HDRS, key=len, reverse=True))))

_ITEM_SEP_RX = re.compile(r"[\n\u2022\U0001F539\u2705\u25AA\u25CF\u25CB\u25C6\u25A0\u25A1\u2756"
                          r"\u27A4\u27A2\u2192*]|[,،;؛]|\s[-–—]\s|\s/\s|\s+و\s+")
_ITEM_LEAD = set(N(w) for w in [
    "خبرة", "قوية", "جيدة", "جيد", "ممتازة", "عملية", "سابقة", "مثبتة",
    "عالية", "جدا", "في", "بـ", "ب", "على", "مع", "إجادة", "استخدام",
    "معرفة", "فهم", "الإلمام", "القدرة", "مهارات", "مهارة", "إتقان",
    "العمل", "التعامل", "إلمام", "خبره", "اجاده", "معرفه",
    "experience", "knowledge", "proficiency", "familiarity", "hands-on",
    "strong", "good", "solid", "excellent", "ability", "expertise",
    "understanding", "in", "with", "of", "and", "to", "the", "a", "an",
    "using", "tools", "like", "such", "as", "must", "have", "working",
    "or", "أو", "او", "including", "incl", "e.g", "eg", "i.e",
    "confident", "comfortable", "proficient",
])
_ITEM_TAIL = set(N(w) for w in [
    "أو", "او", "ما", "يعادلها", "يعادله", "ميزة", "إضافية", "يفضل",
    "مطلوب", "مطلوبة", "or", "equivalent", "is", "a", "plus", "preferred",
    "required", "etc", "الخ",
])
# Not skills by definition: soft skills, human languages, and administrative
# fields (experience / degree / salary / location / employment type).
_EXCLUDE_ITEM_RX = re.compile(N_RX(
    r"(?:تواصل|اتصال|جماعي|فريق|قياده|قيادة|مشكلات|مشاكل|تفاصيل|اداره الوقت|"
    r"ادارة الوقت|مرونه|مرونة|عربي|عربيه|انجليزي|انجليزيه|فرنسي|فرنسيه|"
    r"راتب|الراتب|موقع العمل|الموقع|دوام|الدوام|ورديات|شيفت|"
    r"communicat|teamwork|team work|team player|leadership|problem.solving|"
    r"attention to detail|time management|flexib|interpersonal|"
    r"arabic|english|french|salary|location|full.time|part.time|shift|"
    r"years of experience|degree|graduat)"
))
_SENTENCE_RX = re.compile(N_RX(
    r"(?:[?:]|^(?:please|what|why|how|if|are|do|is|minimum|reviewing|apply|join)\b|"
    r"\b(?:you|your|us|we|our)\b)"))
_DEGREE_LINE_RX = re.compile(N_RX(r"(?:degree|بكالوريوس|شهاده|مؤهل|diploma|graduat)"))
_HUMAN_LANGS = {N(w) for w in ["english", "arabic", "french", "german", "spanish",
                               "العربية", "الإنجليزية", "الفرنسية", "الألمانية"]}
_ITEM_BLOCK = set(N(w) for w in [
    "مطلوب", "مطلوبة", "خبرة", "مهارات", "المهارات", "متطلبات", "شروط",
    "skills", "requirements", "required",
])


def _clean_item(doc, ns, ne):
    """Strip requirement prefixes/suffixes from a list item; return (start, end)."""
    raw = doc.norm[ns:ne]
    lead_trim = len(raw) - len(raw.lstrip(" -–—•*\u2022\u25CF\u25AA#:.()[]"))
    ns += lead_trim
    raw = doc.norm[ns:ne].strip()
    if not raw:
        return None
    words = raw.split()
    if not words:
        return None
    # leading requirement words ("خبرة قوية في ..." -> "...")
    lead = 0
    while lead < len(words) - 1 and words[lead] in _ITEM_LEAD:
        lead += 1
    # trailing filler ("... أو ما يعادلها")
    tail = len(words)
    while tail > lead + 1 and words[tail - 1] in _ITEM_TAIL:
        tail -= 1
    if tail <= lead:
        return None
    # locate the trimmed window in the original text
    seg = doc.norm[ns:ne]
    # recompute precisely: walk words
    pos = 0
    starts = []
    for w in words:
        k = seg.find(w, pos)
        if k == -1:
            k = pos
        starts.append(k)
        pos = k + len(w)
    s_off = starts[lead]
    e_off = starts[tail - 1] + len(words[tail - 1])
    sp = doc.span(ns + s_off, ns + e_off)
    return sp


_BULLET_CHARS = "-•*\u2022\U0001F539\u2705\u25AA\u25CF\u25CB\u25C6\u25A0\u25A1\u2756\u27A4\u27A2\u2192"
_EN_VERB_START = set(N(w) for w in [
    "build", "operate", "design", "develop", "manage", "lead", "support",
    "ensure", "provide", "create", "maintain", "collaborate", "participate",
    "help", "own", "write", "implement", "deliver", "monitor", "analyze",
    "analyse", "review", "handle", "prepare", "assist", "work", "we", "you",
    "our", "this", "the", "a", "an", "and", "with", "for", "to",
])
_ITEM_SEP_LINE = re.compile(r"[,،;؛]|\s[-–—]\s|\s/\s|\s+و\s+")


def _skill_list_candidates(doc, flags):
    """Items of a bullet/comma list inside a skills/requirements section are
    candidate skills, whether or not the vocabulary knows the term."""
    cands, seen = [], set()
    lines, pos = [], 0
    for line in doc.orig.split("\n"):
        lines.append((pos, pos + len(line), line))
        pos += len(line) + 1
    norm_start = [len(N(doc.orig[:ls])) for ls, _le, _l in lines]

    for idx, (ls, le, line) in enumerate(lines):
        nl = N(line.strip())
        if not nl or not SKILL_HDR_RX.search(nl):
            continue
        for j in range(idx + 1, min(idx + 40, len(lines))):
            ls2, le2, line2 = lines[j]
            nl2 = N(line2.strip())
            if not nl2:
                continue
            if STOP_HDR_RX.search(nl2):
                break
            is_bullet = line2.strip()[:1] in _BULLET_CHARS
            n_sep = len(_ITEM_SEP_LINE.findall(nl2))
            if not is_bullet and n_sep < 2:
                break
            if flags[j][2] or _DEGREE_LINE_RX.search(nl2[:40]):
                continue
            nls = norm_start[j]
            piece_pos = 0
            cuts = [(mm.start(), mm.end()) for mm in _ITEM_SEP_LINE.finditer(nl2)]
            for cs, ce in cuts + [(len(nl2), len(nl2))]:
                if cs > piece_pos:
                    sp = _clean_item(doc, nls + piece_pos, nls + cs)
                    if sp:
                        text = doc.orig[sp[0]:sp[1]].strip(" .:-–—•*()[]")
                        key = N(text)
                        ok = (text and 2 <= len(text) <= 45 and not _DEGREE_LINE_RX.search(key)
                              and not _SENTENCE_RX.search(key)
                              and key not in _HUMAN_LANGS
                              and not _EXCLUDE_ITEM_RX.search(key)
                              and 1 <= len(text.split()) <= 5
                              and key and key not in seen
                              and key not in _ITEM_BLOCK
                              and not re.match(r"^[0-9\W]+$", text)
                              and text.split()[0] not in _EN_VERB_START)
                        if ok:
                            seen.add(key)
                            canon = canon_skill(text)
                            cands.append(Cand(text, canon or ("raw:" + key),
                                              sp[0], sp[1], "skills.list_item",
                                              extra={"raw": canon is None}))
                piece_pos = ce
    return cands


def _scan_tokens(doc, token_rx):
    """Longest-phrase scan over one tokenisation of the document."""
    out = []
    words = [(m.start(), m.end()) for m in re.finditer(token_rx, doc.norm)]
    i = 0
    while i < len(words):
        hit = None
        for n in (5, 4, 3, 2, 1):
            if i + n > len(words):
                continue
            s0, e0 = words[i][0], words[i + n - 1][1]
            phrase = doc.norm[s0:e0].strip(" .,;:()[]\"'")
            if phrase in ALIAS_MAP:
                hit = (s0, e0, ALIAS_MAP[phrase], n)
                break
        if hit:
            out.append(hit)
            i += hit[3]
        else:
            i += 1
    return out


def _dict_scan(doc):
    """Phrase matching over the whole document through the alias map.

    Used for very large vocabularies, where one giant regex alternation is not
    practical. Longest phrase wins at each position.

    The document is scanned twice: once on whitespace tokens, so a name that
    itself contains a slash ("CI/CD", "TCP/IP") still matches, and once on
    tokens split at "/", so a mention joined to its neighbours by a slash
    ("(MySQL/PostgreSQL)", "ERP/SAP/Odoo", "Agile/Scrum") is not swallowed into
    one unmatched token. The two hit lists are merged; at the same start the
    longer span comes first, and the caller de-duplicates by canonical name.
    """
    out = _scan_tokens(doc, r"\S+")
    out += _scan_tokens(doc, r"[^\s/]+")
    out.sort(key=lambda h: (h[0], -(h[1] - h[0])))
    return out


def extract_skills(doc, flags):
    if SKILLS_SCOPE == "list":
        return _skill_list_candidates(doc, flags)
    if SKILLS_SCOPE == "all":
        out, seen = [], set()
        if len(SKILL_DICT) > 2000:
            hits = [(s0, e0, canon) for s0, e0, canon, _n in _dict_scan(doc)]
        else:
            hits = [(m.start(), m.end(), SKILL_LOOKUP[m.group(0)])
                    for m in SKILL_RX.finditer(doc.norm)]
        for ns, ne, canon in hits:
            if canon in seen or N(canon) in _HUMAN_LANGS:
                continue
            sp = doc.span(ns, ne)
            if not sp:
                continue
            seen.add(canon)
            out.append(Cand(canon, canon, sp[0], sp[1], "skills.alias",
                            extra={"section": section_of(doc, flags, sp[0], sp[1])}))
        for c in _skill_list_candidates(doc, flags):
            if c.canon in seen:
                continue
            seen.add(c.canon)
            out.append(c)
        out.sort(key=lambda c: c.start)
        return out[:120]
    bonus = bonus_ranges(doc)
    found = []
    for m in SKILL_RX.finditer(doc.norm):
        canon = SKILL_LOOKUP[m.group(0)]
        sp = doc.span(m.start(), m.end())
        if not sp:
            continue
        if any(a <= m.start() < b for a, b in bonus):
            continue
        pre = doc.norm[max(0, m.start() - 90):m.start()]
        pre_wide = doc.norm[max(0, m.start() - 500):m.start()]
        post = doc.norm[m.end():m.end() + 30]
        cue_near = any(c in pre[-80:] or c in post for c in _SKILL_CUES_N)
        in_section = any(h in pre_wide for h in _SKILL_HEADERS_N)
        if not (cue_near or in_section):
            continue
        found.append(
            Cand(canon, canon, sp[0], sp[1], "skills.alias",
                 extra={"section": section_of(doc, flags, sp[0], sp[1])})
        )
    out, seen = [], set()
    for c in found:
        if c.canon in seen:
            continue
        seen.add(c.canon)
        out.append(c)
    return out[:24]


def skills_canon_set(text):
    """Canonical set for a skills string or list (works for gold values too)."""
    if isinstance(text, (list, tuple, set)):
        out = set()
        for item in text:
            c = canon_skill(str(item))
            out.add(c if c else "raw:" + N(str(item)).strip())
        return out
    t = re.sub(r"\([^)]*\)", " ", str(text))          # drop parentheticals
    parts = re.split(r"[,/&؛;]| and ", t)
    out = set()
    for p in parts:
        p = p.strip(" .-–—")
        if not p:
            continue
        c = canon_skill(p)
        if c:
            out.add(c)
        else:
            frag = N(p).strip()
            if frag:
                out.add("raw:" + frag)
    return out


# ---------------------------------------------------------------------------
# 6. SEMANTIC COMPARATORS  (extracted vs gold)
# ---------------------------------------------------------------------------

RX_MIN_WORDS = re.compile(MIN_WORDS)


def years_from_text(s):
    """Parse a gold/free-text years value into (lo, hi, plus)."""
    if s is None:
        return None
    t = N(str(s))
    if RX_YEARS_NONE.search(t):
        return (0, None, False)
    plus = bool(re.search(r"\+", t)) or bool(RX_MIN_WORDS.search(t))
    m = re.search(r"([0-9]+|" + _NUM_ALT + r")\s*(?:-|–|—|\bالي\b|\bالى\b|\bto\b)\s*"
                  r"([0-9]+|" + _NUM_ALT + r")", t)
    if m:
        a, b = _num(m.group(1)), _num(m.group(2))
        if a is not None and b is not None:
            return (a, b, False)
    m = re.search(r"([0-9]+|" + _NUM_ALT + r")", t)
    if m:
        a = _num(m.group(1))
        if a is not None:
            return (a, None, plus)
    return None


def compare_years(gold, got_canon):
    g = years_from_text(gold)
    if g is None or got_canon is None:
        return False, f"gold غير قابل للتحليل: {gold!r}"
    if g == got_canon:
        return True, f"نفس المدى {g}"
    return False, f"gold={g} مقابل extracted={got_canon}"


_LEVEL_COMPAT = {
    "secondary_or_higher": {"secondary", "diploma", "university_any", "bachelor", "master"},
    "university_any": {"bachelor", "university_any"},
    "bachelor": {"bachelor"},
    "master": {"master"},
    "phd": {"phd"},
    "diploma": {"diploma"},
    "secondary": {"secondary"},
}


def compare_education(gold, got_canon):
    g_level = edu_level(gold)
    g_specs = edu_specialties(gold)
    e_level = (got_canon or {}).get("level")
    e_specs = set((got_canon or {}).get("specs") or [])
    if g_level is None:
        return False, f"gold بلا مستوى واضح: {gold!r}"
    if e_level is None:
        return False, "لا يوجد مستوى في الاستخراج"
    compatible = (e_level in _LEVEL_COMPAT.get(g_level, {g_level})
                  or g_level in _LEVEL_COMPAT.get(e_level, {e_level}))
    if not compatible:
        return False, f"المستوى مختلف: gold={g_level} extracted={e_level}"
    if g_specs or e_specs:
        if not (g_specs <= e_specs or e_specs <= g_specs):
            return False, (f"التخصص مختلف: gold={sorted(g_specs)} "
                           f"extracted={sorted(e_specs)}")
        rel = "مطابق" if g_specs == e_specs else "أحد الطرفين يحتوي الآخر"
        return True, f"نفس المستوى {g_level} + التخصص {rel}"
    return True, f"نفس المستوى {g_level}"


def compare_edu_level(gold, level):
    """Strict level equality: "جامعي / Any Graduation" is NOT "بكالوريوس"."""
    g = edu_level(gold)
    if g is None:
        return False, f"gold بلا مستوى واضح: {gold!r}"
    if level is None:
        return False, "لا يوجد مستوى في الاستخراج"
    if g == level:
        return True, f"نفس المستوى: {level}"
    return False, f"المستوى مختلف: gold={g} extracted={level}"


def compare_edu_field(gold, specs):
    """Field: exact set, or one set contains the other. 'any' only matches 'any'."""
    g = edu_specialties(gold) or {"any"}
    e = set(specs or []) or {"any"}
    if g == e:
        return True, f"نفس التخصص: {sorted(g)}"
    if "any" in g or "any" in e:
        return False, f"التخصص مختلف: gold={sorted(g)} extracted={sorted(e)}"
    if g <= e or e <= g:
        return True, f"التخصص متوافق (أحد الطرفين يحتوي الآخر): gold={sorted(g)} extracted={sorted(e)}"
    return False, f"التخصص مختلف: gold={sorted(g)} extracted={sorted(e)}"


def compare_work_mode(gold, got_canon):
    g = mode_canon(gold) or {N(str(gold)).strip()}
    if isinstance(got_canon, str):
        e = {got_canon}
    else:
        e = set(got_canon or [])
    if g and e and g & e:
        return True, f"نفس النمط {sorted(g & e)}"
    return False, f"gold={sorted(g)} مقابل extracted={sorted(e)}"


def _title_norm(s):
    t = N(str(s))
    t = re.sub(r"[^\w\s\u0600-\u06FF]+", " ", t)
    return " ".join(t.split())


def compare_job_title(gold, got):
    """Structural rule, no tunable threshold: the two normalised titles are
    equal, or one is a word-boundary prefix of the other ("محاسب عام" vs
    "محاسب عام (يشترط خبرة)")."""
    g = _title_norm(gold)
    e = _title_norm(got)
    if not g or not e:
        return False, "عنوان فارغ"
    if g == e:
        return True, "العنوان مطابق بعد التطبيع"
    if e.startswith(g + " "):
        return True, "عنوان gold بادئة لعنوان الاستخراج (نفس المسمى بزيادة تفاصيل)"
    if g.startswith(e + " "):
        return True, "عنوان الاستخراج بادئة لعنوان gold"
    return False, f"العنوان مختلف: gold={gold!r} extracted={got!r}"


def compare_skills(gold, got_set):
    """Per-ad skill metrics. Diagnostic only: the field score is the
    corpus-level micro average, not a per-ad pass/fail."""
    g = skills_canon_set(gold)
    e = set(got_set or [])
    if not g:
        return 0.0, 0.0, 0.0, "gold مهارات فاضي"
    inter = g & e
    p = len(inter) / len(e) if e else 0.0
    r = len(inter) / len(g)
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    missing = sorted(g - e)
    extra = sorted(e - g)
    reason = f"P={p:.2f} R={r:.2f} F1={f1:.2f}"
    if missing:
        reason += f" | ناقص: {', '.join(missing[:8])}"
    if extra:
        reason += f" | زائد: {', '.join(extra[:8])}"
    return p, r, f1, reason


# ---------------------------------------------------------------------------
# 7. PER-AD EXTRACTION
# ---------------------------------------------------------------------------

FIELDS = ["job_title", "years_experience", "skills",
          "education_level", "education_field", "work_mode"]
LEGACY_FIELDS = ["education"]          # kept for comparison only, not scored
EDU_LEVEL_DISPLAY = {
    "bachelor": "بكالوريوس",
    "master": "ماجستير",
    "phd": "دكتوراه",
    "diploma": "دبلوم",
    "university_any": "جامعي",
    "secondary": "ثانوي",
    "secondary_or_higher": "متوسط أو أعلى",
    "any": "any",
}


def extract_ad(record):
    doc = NormDoc(record.get("description") or "")
    flags = line_meta_flags(doc)
    out = {}

    c, conf = extract_job_title(doc, flags, record)
    out["job_title"] = {"cand": c, "conflicts": conf}

    c, conf = _pick_years(extract_years(doc, flags), doc, flags)
    out["years_experience"] = {"cand": c, "conflicts": conf}

    skills = extract_skills(doc, flags)
    out["skills"] = {"cands": skills, "conflicts": []}

    lvl, fld, comb = extract_education(doc, flags)
    out["education"] = {"cand": comb[0], "conflicts": comb[1]}
    out["education_level"] = {"cand": lvl, "conflicts": []}
    out["education_field"] = {"cand": fld, "conflicts": []}

    c, conf = extract_work_mode(doc, flags, record)
    out["work_mode"] = {"cand": c, "conflicts": conf}
    return doc, flags, out


def cand_payload(c, doc):
    if c is None:
        return {"extracted": None, "span": None, "rule": None, "section": None}
    if c.start is None or c.end is None:
        return {"extracted": c.display, "span": None, "rule": c.rule,
                "section": None}
    return {
        "extracted": c.display,
        "span": {"start": c.start, "end": c.end,
                 "evidence_text": doc.orig[c.start:c.end]},
        "rule": c.rule,
        "section": c.extra.get("section"),
    }


# ---------------------------------------------------------------------------
# 8. EVALUATION
# ---------------------------------------------------------------------------

FIELD_ALIASES = {
    "title": "job_title", "job_title": "job_title", "job title": "job_title",
    "years_experience": "years_experience", "years": "years_experience",
    "experience": "years_experience",
    "education.level": "education_level", "education_level": "education_level",
    "edu_level": "education_level", "education": "education",
    "education.field": "education_field", "education_field": "education_field",
    "edu_field": "education_field",
    "work_mode": "work_mode", "skills": "skills", "skill": "skills",
}
STATUS_ALIASES = {"ok": "found", "found": "found", "not_stated": "not_stated",
                  "none": "not_stated", "missing": "not_stated"}


def normalize_cases(cases):
    """Map a gold file onto the canonical field/status names.

    Handles `title`, `education.level`, `education.field`, status "ok", and a
    per-skill gold (one row per skill) by folding those rows into one skills
    case per ad. Loader only: no extraction rule is involved.
    """
    out, order = {}, []
    for c in cases:
        f = FIELD_ALIASES.get(str(c.get("field", "")).strip().lower())
        if not f:
            continue
        st = STATUS_ALIASES.get(str(c.get("status", "")).strip().lower(),
                                "found" if c.get("value") else "not_stated")
        key = (c.get("ad_id"), f)
        d = dict(c)
        d["field"] = f
        d["status"] = st
        if f == "skills":
            if key not in out:
                tgt = dict(d)
                tgt["value"] = []
                tgt["status"] = "not_stated"
                tgt["skill_rows"] = []
                out[key] = tgt
                order.append(key)
            tgt = out[key]
            if st == "found" and d.get("value"):
                vals = d["value"] if isinstance(d["value"], list) else [d["value"]]
                tgt["value"].extend([v for v in vals if v])
                if tgt["value"]:
                    tgt["status"] = "found"
                    if tgt.get("evidence_text") is None:
                        tgt["evidence_text"] = d.get("evidence_text")
                    if tgt.get("all_positions") is None:
                        tgt["all_positions"] = d.get("all_positions")
            tgt["skill_rows"].append({k: d.get(k) for k in
                                      ("value", "start", "end", "evidence_text",
                                       "all_positions", "status")})
        elif key not in out:
            out[key] = d
            order.append(key)
    return [out[k] for k in order]


def expand_education_cases(cases):
    """If the gold still carries a single `education` field, derive the two
    sub-cases (level / field) from it and mark them `derived_from_education`."""
    ads_with_parts = {c["ad_id"] for c in cases
                      if c["field"] in ("education_level", "education_field")}
    out = []
    for c in cases:
        out.append(c)
        if c["field"] != "education" or c["ad_id"] in ads_with_parts:
            continue
        if "edu_level" in c or "edu_field" in c:
            lvl = dict(c)
            lvl["field"] = "education_level"
            lvl["value"] = c.get("edu_level")
            lvl["edu_part"] = "level"
            out.append(lvl)
            fld = dict(c)
            fld["field"] = "education_field"
            fld["value"] = (c.get("edu_field")
                            or ("any" if c.get("status") == "found" else None))
            fld["edu_part"] = "field"
            out.append(fld)
            continue
        for f in ("education_level", "education_field"):
            d = dict(c)
            d["field"] = f
            d["derived_from_education"] = True
            out.append(d)
    return out


def evaluate(corpus, cases, exclude=(), skills_views=True):
    by_id = {a["id"]: a for a in corpus}
    extracted = {}
    conflicts_report = []

    for ad_id, rec in by_id.items():
        doc, flags, out = extract_ad(rec)
        extracted[ad_id] = (doc, flags, out)

    rows = []
    for case in cases:
        ad_id = case["ad_id"]
        field = case["field"]
        doc, flags, out = extracted[ad_id]
        gold = case["value"]
        gold_status = case["status"]
        positions = []
        if case.get("all_positions"):
            positions = [(p.get("start"), p.get("end")) for p in case["all_positions"]
                         if p.get("start") is not None]
        elif case.get("start") is not None:
            positions = [(case["start"], case["end"])]
        row = {
            "ad_id": ad_id,
            "field": field,
            "gold": gold,
            "gold_status": gold_status,
            "gold_evidence": case.get("evidence_text"),
            "gold_span": ({"start": case["start"], "end": case["end"]}
                          if case.get("start") is not None else None),
            "gold_positions": len(positions),
            "excluded_from_average": ad_id in exclude,
        }
        if field == "skills":
            cands = out["skills"]["cands"]
            got_set = {c.canon for c in cands}
            if cands:
                first = cands[0]
                row.update({
                    "extracted": ", ".join(c.display for c in cands),
                    "span": {"start": cands[0].start, "end": cands[-1].end,
                             "evidence_text": doc.orig[cands[0].start:cands[-1].end]},
                    "evidence_spans": [
                        {"start": c.start, "end": c.end, "text": doc.orig[c.start:c.end],
                         "skill": c.display, "section": c.extra.get("section")}
                        for c in cands
                    ],
                    "rule": "skills.alias",
                })
            else:
                row.update({"extracted": None, "span": None, "evidence_spans": [],
                            "rule": None})
            gold_set = (skills_canon_set(gold)
                        if gold_status != "not_stated" and gold else set())
            p, r, f1, why = compare_skills(gold, got_set)
            stated = gold_status != "not_stated"
            row.update({
                "verdict": "SKILLS-SET",
                "correct": None,
                "skill_precision": round(p, 3) if stated else None,
                "skill_recall": round(r, 3) if stated else None,
                "skill_f1": round(f1, 3) if stated else None,
                "skill_set": sorted(got_set),
                "gold_skill_set": sorted(gold_set),
            })
            gaps = [t for t in sorted(gold_set - got_set)
                    if canon_skill(t.replace("raw:", "")) is None]
            if gaps:
                row["dictionary_gaps"] = gaps
            if gold_status == "not_stated":
                row["silence_correct"] = not got_set
                row["reason"] = ("gold مش منصوص والنظام سكت صح (السكوت مش داخل في F1، "
                                 "أي مهارة كانت هتتحسب FP في الـmicro)"
                                 if not got_set else
                                 "gold مش منصوص لكن النظام استخرج مهارات (كلها FP في الـmicro)")
            else:
                row["reason"] = why
        else:
            key = field if field in ("education", "education_level",
                                     "education_field") else field
            c = out[key]["cand"]
            payload = cand_payload(c, doc)
            row.update(payload)
            row["source"] = "description" if payload.get("span") else "record"
            if c is not None and field == "education_level":
                row["extracted"] = EDU_LEVEL_DISPLAY.get(c.extra.get("level"),
                                                         c.extra.get("level"))
                row["extracted_canon"] = c.extra.get("level")
            elif c is not None and field == "education_field":
                row["extracted"] = ", ".join(c.extra.get("specs") or []) or "any"
                row["extracted_canon"] = sorted(c.extra.get("specs") or [])
            if row.get("gold_status") == "found" and field.startswith("education"):
                row["gold_level"] = edu_level(gold)
                row["gold_field"] = sorted(edu_specialties(gold)) or ["any"]
            if case.get("derived_from_education"):
                row["gold_derived_from_education"] = True
            row["conflicts_in_ad"] = out[key]["conflicts"]
            if gold_status == "not_stated":
                if c is None:
                    row.update({"correct": True, "verdict": "TN",
                                "reason": "gold مش منصوص والنظام سكت صح"})
                else:
                    row.update({"correct": False, "verdict": "FP",
                                "reason": "gold مش منصوص لكن النظام استخرج قيمة"})
            else:
                if c is None:
                    row.update({"correct": False, "verdict": "FN",
                                "reason": "gold منصوص والنظام سكت"})
                else:
                    if field == "years_experience":
                        ok, why = compare_years(gold, c.canon)
                    elif field == "education":
                        ok, why = compare_education(gold, c.canon)
                    elif field == "education_level":
                        ok, why = compare_edu_level(gold, c.extra.get("level"))
                    elif field == "education_field":
                        ok, why = compare_edu_field(gold, c.extra.get("specs"))
                    elif field == "work_mode":
                        ok, why = compare_work_mode(gold, c.canon)
                    else:
                        ok, why = compare_job_title(gold, c.display)
                    row.update({"correct": bool(ok), "verdict": "TP" if ok else "FP",
                                "reason": why})
                    if not ok:
                        row["verdict"] = "FP"   # wrong value = FP and FN
                        row["also_fn"] = True
        # did we land on one of the gold positions, or only on the same value?
        if field != "skills" and row.get("span") and positions:
            row["position_match"] = (row["span"]["start"], row["span"]["end"]) in positions
            if row["correct"] and not row["position_match"]:
                row["position_differs_value_correct"] = True
                row["reason"] += " | قيمة صحيحة من موضع مختلف عن gold (الاقتباس متكرر)"
        # evidence validity check on whatever we emitted
        ev = row.get("span")
        if ev:
            ok_ev = (0 <= ev["start"] < ev["end"] <= len(doc.orig)
                     and doc.orig[ev["start"]:ev["end"]] == ev["evidence_text"])
            row["evidence_valid"] = ok_ev
        else:
            row["evidence_valid"] = None
        rows.append(row)

    metrics = compute_metrics(rows, exclude)
    return rows, metrics, extracted


def dump_extractions(corpus):
    """Extraction-only run (no gold): one row per ad and field."""
    rows = []
    for rec in corpus:
        doc, flags, out = extract_ad(rec)
        for field in FIELDS:
            row = {"ad_id": rec.get("id"), "field": field, "gold": None,
                   "gold_status": None}
            if field == "skills":
                cands = out["skills"]["cands"]
                row["extracted"] = ", ".join(c.display for c in cands) or None
                row["evidence_spans"] = [
                    {"start": c.start, "end": c.end, "text": doc.orig[c.start:c.end],
                     "skill": c.display} for c in cands
                ]
                row["span"] = ({"start": cands[0].start, "end": cands[-1].end,
                                "evidence_text": doc.orig[cands[0].start:cands[-1].end]}
                               if cands else None)
            else:
                c = out[field]["cand"]
                row.update(cand_payload(c, doc))
                row["conflicts_in_ad"] = out[field]["conflicts"]
                if c is not None and field == "education_level":
                    row["extracted"] = EDU_LEVEL_DISPLAY.get(c.extra.get("level"),
                                                             c.extra.get("level"))
                elif c is not None and field == "education_field":
                    row["extracted"] = ", ".join(c.extra.get("specs") or []) or "any"
            ev = row.get("span")
            row["evidence_valid"] = (
                None if not ev else
                (0 <= ev["start"] < ev["end"] <= len(doc.orig)
                 and doc.orig[ev["start"]:ev["end"]] == ev["evidence_text"]))
            rows.append(row)
    return rows


def compute_metrics(rows, exclude):
    metrics = {}
    for field in FIELDS:
        frows = [r for r in rows if r["field"] == field and r["ad_id"] not in exclude]
        if field == "skills":
            g_all, e_all = set(), set()
            for r in frows:
                for sk in (r.get("gold_skill_set") or []):
                    g_all.add((r["ad_id"], sk))
                for sk in (r.get("skill_set") or []):
                    e_all.add((r["ad_id"], sk))
            tp = len(g_all & e_all)
            fp = len(e_all - g_all)
            fn = len(g_all - e_all)
            p = tp / (tp + fp) if (tp + fp) else 0.0
            r_ = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * p * r_ / (p + r_) if (p + r_) else 0.0
            f1s = [r["skill_f1"] for r in frows if r.get("skill_f1") is not None]
            metrics[field] = {
                "scoring": "micro-average at skill level over the whole corpus "
                           "(no per-ad threshold)",
                "n": len(frows),
                "gold_skills": len(g_all), "extracted_skills": len(e_all),
                "tp": tp, "fp": fp, "fn": fn,
                "precision": round(p, 4), "recall": round(r_, 4), "f1": round(f1, 4),
                "mean_ad_f1_diagnostic": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
                "per_ad_f1_diagnostic": {str(r["ad_id"]): r.get("skill_f1") for r in frows},
                "missing_skills": sorted({s for _a, s in (g_all - e_all)}),
                "missing_pairs": sorted(f"{a}:{s}" for a, s in (g_all - e_all)),
                "extra_skills": sorted({s for _a, s in (e_all - g_all)}),
                "extra_pairs": sorted(f"{a}:{s}" for a, s in (e_all - g_all)),
                "not_stated_ads": sum(1 for r in frows if r["gold_status"] == "not_stated"),
                "not_stated_silent": sum(1 for r in frows if r.get("silence_correct")),
            }
            continue
        tp = sum(1 for r in frows if r["verdict"] == "TP")
        fp = sum(1 for r in frows if r["verdict"] == "FP")
        fn = sum(1 for r in frows if r["verdict"] == "FN")
        fn += sum(1 for r in frows if r["verdict"] == "FP" and r.get("also_fn"))
        tn = sum(1 for r in frows if r["verdict"] == "TN")
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r_ = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r_ / (p + r_) if (p + r_) else 0.0
        entry = {
            "n": len(frows), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(p, 4), "recall": round(r_, 4), "f1": round(f1, 4),
            "not_stated_total": sum(1 for r in frows if r["gold_status"] == "not_stated"),
            "not_stated_handled": tn,
        }
        if field == "skills":
            f1s = [r["skill_f1"] for r in frows if "skill_f1" in r]
            if f1s:
                entry["mean_skill_f1"] = round(sum(f1s) / len(f1s), 4)
                entry["strict_exact_cases"] = sum(1 for r in frows if r.get("skill_f1") == 1.0)
        metrics[field] = entry
    all_rows = [r for r in rows
                if r["ad_id"] not in exclude and r["field"] not in (["skills"] + LEGACY_FIELDS)]
    tp = sum(1 for r in all_rows if r["verdict"] == "TP")
    fp = sum(1 for r in all_rows if r["verdict"] == "FP")
    fn = sum(1 for r in all_rows if r["verdict"] == "FN")
    fn += sum(1 for r in all_rows if r["verdict"] == "FP" and r.get("also_fn"))
    tn = sum(1 for r in all_rows if r["verdict"] == "TN")
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r_ = tp / (tp + fn) if (tp + fn) else 0.0
    for lf in LEGACY_FIELDS:
        lrows = [r for r in rows if r["field"] == lf and r["ad_id"] not in exclude]
        if not lrows:
            continue
        tp = sum(1 for r in lrows if r["verdict"] == "TP")
        fp = sum(1 for r in lrows if r["verdict"] == "FP")
        fn = sum(1 for r in lrows if r["verdict"] == "FN")
        fn += sum(1 for r in lrows if r["verdict"] == "FP" and r.get("also_fn"))
        tn = sum(1 for r in lrows if r["verdict"] == "TN")
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r_ = tp / (tp + fn) if (tp + fn) else 0.0
        metrics[lf] = {
            "scoring": "LEGACY combined field, kept for comparison only - "
                       "not part of the headline metrics",
            "n": len(lrows), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(p, 4), "recall": round(r_, 4),
            "f1": round(2 * p * r_ / (p + r_) if (p + r_) else 0.0, 4),
        }

    tp = sum(1 for r in all_rows if r["verdict"] == "TP")
    fp = sum(1 for r in all_rows if r["verdict"] == "FP")
    fn = sum(1 for r in all_rows if r["verdict"] == "FN")
    fn += sum(1 for r in all_rows if r["verdict"] == "FP" and r.get("also_fn"))
    tn = sum(1 for r in all_rows if r["verdict"] == "TN")
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r_ = tp / (tp + fn) if (tp + fn) else 0.0
    metrics["__all__"] = {
        "scoring": "case level over the 5 single-value fields "
                   "(skills scored separately as a skill-level micro average; "
                   "legacy combined `education` excluded)",
        "n": len(all_rows), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(p, 4), "recall": round(r_, 4),
        "f1": round(2 * p * r_ / (p + r_) if (p + r_) else 0.0, 4),
    }
    everything = [r for r in rows if r["ad_id"] not in exclude]
    seen, emitted, valid = set(), [], []
    for r in everything:                       # unique spans only: the education
        sp = r.get("span")                     # sub-fields share one span
        if not sp:
            continue
        k = (r["ad_id"], sp["start"], sp["end"])
        if k in seen:
            continue
        seen.add(k)
        emitted.append(r)
        if r.get("evidence_valid"):
            valid.append(r)
    metrics["__evidence__"] = {
        "emitted_spans": len(emitted),
        "valid_spans": len(valid),
        "validity_rate": round(len(valid) / len(emitted), 4) if emitted else 1.0,
    }
    return metrics


# ---------------------------------------------------------------------------
# 9. SELF TEST (normalisation + alignment map)
# ---------------------------------------------------------------------------

def self_test(corpus=None, cases=None):
    failures = []
    pairs = [
        ("خبرةٌ", "خبره"),
        ("أحمد", "احمد"),
        ("إدارة", "اداره"),
        ("مستشفى", "مستشفي"),
        ("مسؤول", "مسوول"),
        ("٣ سنوات", "3 سنوات"),
        ("۵ سنوات", "5 سنوات"),
        ("سنـوات", "سنوات"),
        ("a\u200e4", "a4"),
        ("مُتَعَدِّد  الأساليب", "متعدد الاساليب"),
        ("POWER BI", "power bi"),
        ("وظيفة، أخرى", "وظيفه, اخري"),
    ]
    for src, expect in pairs:
        got = N(src)
        if got != expect:
            failures.append(f"normalise({src!r}) = {got!r} != {expect!r}")

    drift_rows = []
    if corpus:
        for rec in corpus:
            doc = NormDoc(rec.get("description") or "")
            # 1) every normalised char must round-trip through its own span
            bad = 0
            for k in range(len(doc.norm)):
                piece = doc.orig[doc.smap[k]:doc.emap[k]]
                if N(piece) != doc.norm[k]:
                    bad += 1
            if bad:
                failures.append(f"ad {rec['id']}: {bad} mapping cells do not round-trip")
            # 2) how far a naive (unmapped) offset would be
            if cases:
                for case in cases:
                    if case["ad_id"] != rec["id"] or case.get("evidence_text") is None:
                        continue
                    k = len(N(doc.orig[:case["start"]]))
                    drift = case["start"] - k
                    n = case["end"] - case["start"]
                    naive = doc.orig[k:k + n]
                    drift_rows.append({"ad_id": rec["id"], "field": case["field"],
                                       "gold_start": case["start"], "norm_start": k,
                                       "drift": drift,
                                       "naive_slice_ok": naive == case["evidence_text"]})
    return failures, drift_rows


# ---------------------------------------------------------------------------
# 10. CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Deterministic Arabic job-ad field extractor")
    ap.add_argument("--corpus", help="ads JSON (list of records with id/title/description)")
    ap.add_argument("--cases", help="gold test cases JSON (optional)")
    ap.add_argument("--out", default="results.json", help="results.json path")
    ap.add_argument("--exclude", default="", help="comma separated ad ids excluded from averages")
    ap.add_argument("--dict", dest="dict_path",
                    help="locked skill dictionary (json/csv); replaces the built-in one")
    ap.add_argument("--skills-scope", dest="skills_scope",
                    choices=["list", "all", "cued"],
                    help="list = discover from list shape, dictionary canonicalises "
                         "only (default with --dict); all = dictionary matches anywhere")
    ap.add_argument("--self-test", action="store_true", help="run normalisation/map tests and exit")
    args = ap.parse_args(argv)

    corpus = None
    cases = None
    if args.corpus:
        with open(args.corpus, encoding="utf-8") as fh:
            corpus = json.load(fh)
    if args.cases:
        with open(args.cases, encoding="utf-8") as fh:
            gold = json.load(fh)
        if isinstance(gold, dict):
            cases = gold.get("cases") or gold.get("testcases") or []
            for x in gold.get("excluded") or []:
                args.exclude = (args.exclude + "," + str(x)).strip(",")
        else:
            cases = gold
        cases = normalize_cases(cases)
        for c in cases:
            if c.get("excluded"):
                args.exclude = (args.exclude + "," + str(c["ad_id"])).strip(",")
        cases = expand_education_cases(cases)
    if args.dict_path:
        global SKILLS_SCOPE
        entries = load_dictionary(args.dict_path)
        n_alias = rebuild_skill_index(entries, build_regex=len(entries) <= 2000)
        SKILLS_SCOPE = args.skills_scope or "list"
        print(f"locked dictionary loaded: {len(SKILL_DICT)} entries / {n_alias} alias forms "
              f"(skills scope = {SKILLS_SCOPE})")

    if args.self_test:
        failures, drift = self_test(corpus, cases)
        print("=== self-test: normalisation + alignment map ===")
        if failures:
            print(f"FAILED ({len(failures)}):")
            for f in failures:
                print("  -", f)
        else:
            print("PASS: every normalised character round-trips to its original span")
        if drift:
            mx = max(drift, key=lambda d: abs(d["drift"]))
            print(f"offset drift (gold_start - naive norm_start): "
                  f"min={min(d['drift'] for d in drift)} max_abs={abs(mx['drift'])} "
                  f"(ad {mx['ad_id']} {mx['field']})")
            bad = [d for d in drift if not d["naive_slice_ok"]]
            print(f"spans where a naive unmapped offset slices the wrong text: "
                  f"{len(bad)}/{len(drift)}")
            for d in bad[:3]:
                print(f"  e.g. ad {d['ad_id']} {d['field']}: gold start {d['gold_start']} "
                      f"vs normalised start {d['norm_start']} (drift {d['drift']})")
        return 0 if not failures else 1

    if not corpus:
        ap.error("--corpus is required unless --self-test")

    exclude = {int(x) for x in args.exclude.split(",") if x.strip()}
    if cases:
        rows, metrics, _ = evaluate(corpus, cases, exclude)
    else:
        rows, metrics = dump_extractions(corpus), {}

    conflicts = []
    for row in rows:
        for c in row.get("conflicts_in_ad") or []:
            conflicts.append({
                "ad_id": row["ad_id"], "field": row["field"],
                "type": "body_vs_metadata" if c.get("section") == "metadata" else "multiple_mentions",
                "chosen": row.get("extracted"), "other": c.get("value"),
                "other_evidence": c.get("evidence"), "other_section": c.get("section"),
                "other_rule": c.get("rule"),
            })
    for rec in corpus:
        ad_id = rec.get("id")
        wt = (rec.get("work_type") or "").strip().lower()
        if wt not in ("remote", "on-site", "hybrid"):
            continue
        body_mode = None
        for case in (cases or []):
            if case["ad_id"] == ad_id and case["field"] == "work_mode":
                body_mode = case.get("value")
                break
        conflicts.append({
            "ad_id": ad_id, "field": "work_mode", "type": "record_vs_body",
            "record": wt, "body_value": body_mode,
            "note": ("record only, body silent" if body_mode is None
                     else ("agree" if body_mode == wt else "contradiction")),
        })

    payload = {
        "config": {
            "corpus": os.path.basename(args.corpus or ""),
            "cases": os.path.basename(args.cases or ""),
            "excluded_ads": sorted(exclude),
            "fields": FIELDS,
            "skills_scoring": "micro-average over the corpus skill sets; "
                              "per-ad F1 is diagnostic only",
            "skills_scope": SKILLS_SCOPE,
            "dictionary": (f"locked: {len(SKILL_DICT)} entries"
                           if args.dict_path else "built-in"),
            "thresholds": "none: years = exact tuple, work_mode = exact set, "
                          "job_title = equality or word-boundary prefix, "
                          "education = level class + subset of specialties",
        },
        "metrics": metrics,
        "conflicts": conflicts,
        "cases": rows,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)

    if metrics:
        print(f"{'field':18} {'n':>3} {'TP':>3} {'FP':>3} {'FN':>3} {'TN':>3} "
              f"{'P':>6} {'R':>6} {'F1':>6}")
        for field in FIELDS + LEGACY_FIELDS + ["__all__", "__evidence__"]:
            m = metrics.get(field)
            if m is None:
                continue
            if field == "__evidence__":
                print(f"evidence validity: {m['valid_spans']}/{m['emitted_spans']} "
                      f"= {m['validity_rate']*100:.2f}%")
                continue
            tn_txt = f"{m['tn']:>3}" if "tn" in m else "  -"
            print(f"{field:18} {m['n']:>3} {m['tp']:>3} {m['fp']:>3} {m['fn']:>3} "
                  f"{tn_txt} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f}")
            if field == "skills":
                print(f"  skills micro: gold={m['gold_skills']} extracted={m['extracted_skills']} "
                      f"| mean per-ad F1 (diagnostic)={m['mean_ad_f1_diagnostic']} "
                      f"| not_stated silent={m['not_stated_silent']}/{m['not_stated_ads']}")
        print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
