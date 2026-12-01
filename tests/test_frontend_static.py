"""
tests/test_frontend_static.py
-----------------------------
Static and structural regression checks for frontend/index.html.
"""

from pathlib import Path
import re

FRONTEND_HTML = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


def test_frontend_has_request_guard_and_clears_stale_results():
    src = FRONTEND_HTML.read_text(encoding="utf-8")
    assert "AbortController" in src
    assert "requestState" in src
    assert "clearResult(" in src
    assert "err.name === 'AbortError'" in src


def test_frontend_renders_metadata_and_educational_disclaimer():
    src = FRONTEND_HTML.read_text(encoding="utf-8")
    assert "metadataLimitationsBanner" in src
    assert "renderAcceptanceSummary" in src
    assert "stressResultModelTag" in src
    assert "burnoutResultModelTag" in src
    assert "does <strong>not</strong> diagnose stress-related or mental health conditions" in src


def test_frontend_handles_partial_combined_and_shap_unavailable():
    src = FRONTEND_HTML.read_text(encoding="utf-8")
    assert "renderCombinedResponse" in src
    assert "data.explanation && data.explanation.reason" in src


def test_frontend_guards_lucide_and_avoids_unsafe_innerhtml_for_results():
    src = FRONTEND_HTML.read_text(encoding="utf-8")
    assert "function initIcons()" in src
    assert "typeof lucide !== 'undefined'" in src
    # User/API text rendering uses textContent, not innerHTML
    assert "text.textContent = msg" in src
    assert "info.textContent =" in src


def test_frontend_uses_responsive_breakpoints_and_accessible_tabs():
    src = FRONTEND_HTML.read_text(encoding="utf-8")
    assert src.count('role="tabpanel"') == 2
    assert 'role="tablist"' in src
    assert 'aria-selected="true"' in src
    assert "ArrowLeft" in src and "ArrowRight" in src
    assert "id=\"apiStatusText\"" in src
    assert "refreshApiStatus()" in src


def test_frontend_guards_malformed_probability_payloads():
    src = FRONTEND_HTML.read_text(encoding="utf-8")
    assert "validProbabilities" in src
    assert "returned an incomplete result" in src
    assert "Object.values(probabilities).every" in src


def test_frontend_declares_canonical_screens_scale():
    src = FRONTEND_HTML.read_text(encoding="utf-8")
    screens_match = re.search(r"screens:\s*\{([^}]+)\}", src)
    assert screens_match, "Expected explicit tailwind.config theme.screens declaration"
    pairs = re.findall(r"['\"]?(\w+)['\"]?\s*:\s*['\"](\d+)px['\"]", screens_match.group(1))
    parsed = {k: int(v) for k, v in pairs}
    assert parsed == {"sm": 640, "md": 768, "lg": 1024, "xl": 1280, "2xl": 1536}


def test_frontend_custom_media_queries_are_mobile_first_and_on_scale():
    src = FRONTEND_HTML.read_text(encoding="utf-8")
    style_match = re.search(r"<style>(.*?)</style>", src, flags=re.DOTALL)
    assert style_match, "Expected <style> block"
    css = re.sub(r"/\*.*?\*/", "", style_match.group(1), flags=re.DOTALL)
    allowed_px = {640, 768, 1024, 1280, 1536}
    for query in re.findall(r"@media\s*([^{]+)\{", css):
        q = query.strip()
        if "prefers-reduced-motion" in q:
            continue
        assert "max-width" not in q, f"Disallowed max-width media query: @media {q}"
        m = re.fullmatch(r"\(\s*min-width\s*:\s*(\d+)px\s*\)", q)
        assert m, f"Custom @media must use only (min-width: <scale>px), got: @media {q}"
        assert int(m.group(1)) in allowed_px, f"Off-scale @media breakpoint {m.group(1)}px"


def test_frontend_class_responsive_prefixes_are_standard():
    src = FRONTEND_HTML.read_text(encoding="utf-8")
    allowed = {"sm", "md", "lg", "xl", "2xl"}
    for class_attr in re.findall(r'class="([^"]*)"', src):
        for token in class_attr.split():
            if ":" not in token:
                continue
            prefix = token.split(":", 1)[0]
            if prefix in {"hover", "focus", "disabled", "active", "group-hover", "selection"}:
                continue
            assert prefix in allowed, f"Non-standard responsive prefix '{prefix}' in class token '{token}'"


def test_frontend_cdn_dependencies_are_version_pinned():
    src = FRONTEND_HTML.read_text(encoding="utf-8")
    assert "@latest" not in src
    assert re.search(r"https://cdn\.tailwindcss\.com/\d+\.\d+\.\d+", src), "Tailwind CDN must be pinned to x.y.z"
    assert re.search(r"https://unpkg\.com/lucide@\d+\.\d+\.\d+", src), "Lucide CDN must be pinned to @x.y.z"


def test_frontend_surface_tokens_are_all_defined():
    src = FRONTEND_HTML.read_text(encoding="utf-8")
    surface_match = re.search(r"surface:\s*\{([^}]+)\}", src)
    assert surface_match, "Expected surface palette in tailwind.config"
    defined = set(re.findall(r"(\w+)\s*:", surface_match.group(1)))
    used = set(re.findall(r"(?:bg|text|border|from|to|via|ring|shadow)-surface-([a-zA-Z0-9_-]+)", src))
    undefined = used - defined
    assert not undefined, f"Undefined surface tokens used: {sorted(undefined)}"
