"""
Server-side regression tests for the 2026-12-28 security review: CSV formula
injection in the inference export, HTML injection in alert e-mails. The
SDK-side ones are in tests/test_security_review_2026_12.py.
"""
from __future__ import annotations

import pytest


# ── CSV export: spreadsheet formula injection ───────────────────────────────

@pytest.mark.parametrize("cell", ["=HYPERLINK(\"http://x\")", "+1+1", "-2+3", "@SUM(A1)", "\tx", "\rx"])
def test_csv_cells_that_start_a_formula_are_neutralised(cell):
    from app.routes.inference import _csv_safe
    assert _csv_safe(cell) == "'" + cell


@pytest.mark.parametrize("value", ["What is 2+2?", "", "plain text", 0.42, None, True])
def test_csv_ordinary_values_are_unchanged(value):
    from app.routes.inference import _csv_safe
    assert _csv_safe(value) == value


# ── Alert e-mails: HTML injection ───────────────────────────────────────────

@pytest.fixture
def sent(monkeypatch):
    import app.notifications as notifications
    captured = []
    monkeypatch.setattr(notifications, "_send", lambda subject, html, to=None: captured.append(html))
    return captured


PAYLOAD = '<a href="https://evil.example/login">Verify your account</a>'


def test_attack_alert_escapes_user_text(sent):
    from app.notifications import notify_attack_detected
    notify_attack_detected(tenant_id="t<1>", attack_type="JAILBREAK", confidence=0.9,
                           prompt=PAYLOAD, model_name="<b>m</b>", request_id="r&1")
    html = sent[0]
    assert PAYLOAD not in html and "<b>m</b>" not in html
    assert "&lt;a href=&quot;https://evil.example/login&quot;&gt;" in html
    assert "t&lt;1&gt;" in html and "r&amp;1" in html


def test_human_review_alert_escapes_user_text(sent):
    from app.notifications import notify_human_review
    notify_human_review(tenant_id="t", request_id="r", escalation_reason=PAYLOAD,
                        prompt=PAYLOAD, model_name="<i>m</i>")
    html = sent[0]
    assert PAYLOAD not in html and "<i>m</i>" not in html
    assert html.count("&lt;a href=") == 2
