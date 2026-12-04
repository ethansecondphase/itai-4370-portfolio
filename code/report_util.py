"""Tiny HTML report builder used by every ITAI 4370 lab script.
Style follows Ethan's earlier assignment PDFs: name + date header, bold headings, plain text."""
import html
import os
import base64

CSS = """
@page { size: Letter; margin: 0.8in 0.9in; }
body { font-family: 'Times New Roman', Times, serif; font-size: 12pt; line-height: 1.45; color: #000; }
.hdr { font-weight: bold; margin: 0; }
h1 { font-size: 22pt; margin: 18px 0 6px; }
h2 { font-size: 15pt; margin: 18px 0 4px; }
h3 { font-size: 13pt; margin: 14px 0 2px; }
p { margin: 4px 0 8px; }
ul { margin: 2px 0 8px; }
figure { margin: 8px 0 12px; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; max-height: 7.2in; }
figcaption { font-size: 10.5pt; color: #333; margin-top: 3px; }
table { border-collapse: collapse; margin: 6px 0 10px; font-size: 10.5pt; }
th, td { border: 1px solid #777; padding: 3px 8px; text-align: left; }
th { background: #eee; }
pre { font-family: Menlo, Consolas, monospace; font-size: 8.4pt; line-height: 1.25; background: #f6f6f6;
      border: 1px solid #ccc; padding: 6px 8px; white-space: pre-wrap; word-break: break-word; }
.pb { page-break-before: always; }
a { color: #1155cc; }
"""


class Report:
    def __init__(self, title, author="Ethan Phan", date="", course="ITAI 4370"):
        self.parts = []
        self.title = title
        self.parts.append(f"<p class='hdr'>{html.escape(author)}</p><p class='hdr'>{html.escape(date)}</p>"
                          f"<p class='hdr'>{html.escape(course)}</p><h1>{html.escape(title)}</h1>")

    def h2(self, t): self.parts.append(f"<h2>{html.escape(t)}</h2>")
    def h3(self, t): self.parts.append(f"<h3>{html.escape(t)}</h3>")
    def p(self, t): self.parts.append(f"<p>{t}</p>")
    def ul(self, items): self.parts.append("<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>")
    def pagebreak(self): self.parts.append("<div class='pb'></div>")

    def fig(self, path, caption=""):
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        self.parts.append(f"<figure><img src='data:image/png;base64,{b64}'>"
                          f"<figcaption>{html.escape(caption)}</figcaption></figure>")

    def table(self, df, floatfmt="{:.3f}"):
        rows = ["<tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns) + "</tr>"]
        for _, r in df.iterrows():
            cells = []
            for v in r:
                s = floatfmt.format(v) if isinstance(v, float) else str(v)
                cells.append(f"<td>{html.escape(s)}</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")
        self.parts.append("<table>" + "".join(rows) + "</table>")

    def pre(self, text, max_lines=None):
        lines = text.rstrip().splitlines()
        if max_lines and len(lines) > max_lines:
            lines = lines[:max_lines] + [f"... ({len(text.splitlines()) - max_lines} more lines)"]
        self.parts.append("<pre>" + html.escape("\n".join(lines)) + "</pre>")

    def code_file(self, path, title=None):
        self.h2(title or f"Appendix: {os.path.basename(path)}")
        self.pre(open(path, encoding="utf-8").read())

    def save(self, path):
        doc = (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(self.title)}</title>"
               f"<style>{CSS}</style></head><body>{''.join(self.parts)}</body></html>")
        with open(path, "w", encoding="utf-8") as f:
            f.write(doc)
        return path
