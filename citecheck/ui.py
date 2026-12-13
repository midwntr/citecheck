"""A dependency-free report UI.

The page lists verified claims and their source passages. Clicking a claim
highlights the passage it cites. It is served with ``http.server`` so the demo
needs nothing beyond the standard library.
"""

from __future__ import annotations

import html
import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .models import Claim, ResearchResult

STYLE = """
body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; margin: 2rem auto;
       max-width: 60rem; color: #1b1b1b; line-height: 1.5; }
h1 { font-size: 1.4rem; }
h2 { font-size: 1.1rem; margin-top: 2rem; }
.claim { cursor: pointer; display: block; padding: .35rem .5rem; border-left: 3px solid #bbb;
         margin: .3rem 0; background: #fafafa; }
.claim:hover { background: #f0f0f0; }
.claim.supported { border-left-color: #2f8f46; }
.claim.partial { border-left-color: #c58a13; }
.claim.unsupported { border-left-color: #b8383b; }
.badge { font-size: .72rem; text-transform: uppercase; letter-spacing: .04em;
         padding: .05rem .35rem; border-radius: 3px; margin-right: .5rem; }
.badge.supported { background: #d9f0df; color: #1c5c2c; }
.badge.partial { background: #f6e7bd; color: #6b4a05; }
.badge.unsupported { background: #f3d3d4; color: #7a1f22; }
.passage { padding: .4rem .6rem; border: 1px solid #ddd; margin: .3rem 0; background: #fff; }
.passage.active { background: #fff6bf; border-color: #c58a13; }
.muted { color: #666; font-size: .85rem; }
.quote { color: #444; font-style: italic; }
"""

SCRIPT = """
document.querySelectorAll('.claim').forEach(function (el) {
  el.addEventListener('click', function () {
    document.querySelectorAll('.passage').forEach(function (p) { p.classList.remove('active'); });
    var target = document.getElementById(el.dataset.target);
    if (target) { target.classList.add('active'); target.scrollIntoView({block: 'nearest'}); }
  });
});
"""


def _claim_html(index: int, claim: Claim) -> str:
    verdict = claim.verdict if claim.verdict in ("supported", "partial", "unsupported") else "partial"
    reason = f' <span class="muted">({html.escape(claim.reason)})</span>' if claim.reason else ""
    return (
        f'<span class="claim {verdict}" data-target="passage-{index}">'
        f'<span class="badge {verdict}">{html.escape(str(claim.verdict))}</span>'
        f"{html.escape(claim.text)}"
        f' <span class="muted">[{html.escape(claim.doc_id)}]</span>{reason}</span>'
    )


def _passage_html(index: int, claim: Claim) -> str:
    return (
        f'<div class="passage" id="passage-{index}">'
        f'<span class="muted">source: {html.escape(claim.doc_id)}</span><br>'
        f'<span class="quote">&ldquo;{html.escape(claim.quote)}&rdquo;</span></div>'
    )


def render_report_html(result: ResearchResult) -> str:
    claims = result.claims
    claim_blocks = "\n".join(_claim_html(index, claim) for index, claim in enumerate(claims))
    passage_blocks = "\n".join(
        _passage_html(index, claim)
        for index, claim in enumerate(claims)
        if claim.verdict in ("supported", "partial")
    )
    summary = (
        f"{len(result.supported_claims)} supported, "
        f"{sum(1 for c in claims if c.verdict == 'partial')} partial, "
        f"{sum(1 for c in claims if c.verdict == 'unsupported')} unsupported "
        f"&middot; {result.steps}/{result.max_steps} steps &middot; "
        f"${result.cost_usd:.4f} &middot; {result.elapsed_s * 1000:.1f} ms"
    )
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>CiteCheck</title><style>{STYLE}</style></head>
<body>
<h1>CiteCheck</h1>
<p class="muted">Question: {html.escape(result.question)}</p>
<p class="muted">{summary}</p>
<h2>Claims</h2>
{claim_blocks or '<p class="muted">No supported claims. The agent refused.</p>'}
<h2>Source passages</h2>
{passage_blocks or '<p class="muted">No passages kept.</p>'}
<script>{SCRIPT}</script>
</body></html>"""


def result_to_dict(result: ResearchResult) -> dict:
    return asdict(result)


def make_handler(agent_factory, default_question: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002 - silence access logs
            return

        def _send(self, body: str, content_type: str, status: int = 200) -> None:
            encoded = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)
            question = params.get("q", [default_question])[0]
            agent = agent_factory()
            if parsed.path == "/api/result":
                result = agent.run(question)
                self._send(
                    json.dumps(result_to_dict(result), indent=2),
                    "application/json",
                )
                return
            if parsed.path in ("/", "/report"):
                result = agent.run(question)
                self._send(render_report_html(result), "text/html; charset=utf-8")
                return
            self._send("not found", "text/plain", status=404)

    return Handler


def serve(agent_factory, port: int = 8000, question: str = "What chunk size is used?") -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(agent_factory, question))
    print(f"serving CiteCheck on http://127.0.0.1:{port} (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
