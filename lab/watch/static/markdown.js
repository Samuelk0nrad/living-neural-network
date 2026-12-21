// A small Markdown renderer for the lab notes: headings, paragraphs, lists (nested by
// indentation), tables, fenced code, block quotes, rules, and inline code, bold,
// italics and links. Everything else is shown as text; raw HTML is escaped.

const escape = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

export function inline(text) {
  const codes = [];
  let s = text.replace(/`([^`]+)`/g, (_, code) => {
    codes.push(`<code>${escape(code)}</code>`);
    return `\u0000${codes.length - 1}\u0000`;
  });
  s = escape(s)
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, href) => {
      const safe = /^(https?:|#|\.{0,2}\/|[\w-]+[./])/.test(href) ? href : "#";
      return `<a href="${safe}" target="_blank" rel="noopener">${label}</a>`;
    })
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^\w*])\*([^*\s][^*]*?)\*(?!\w)/g, "$1<em>$2</em>")
    .replace(/(^|[^\w])_([^_\s][^_]*?)_(?!\w)/g, "$1<em>$2</em>");
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => codes[Number(i)]);
}

const isTableRow = (line) => /^\s*\|.*\|\s*$/.test(line);
const isRule = (line) => /^\s*\|?[\s:|-]+\|?\s*$/.test(line) && line.includes("-");
const cells = (line) =>
  line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split(/(?<!\\)\|/)
    .map((c) => c.trim().replace(/\\\|/g, "|"));
const LIST = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;

function list(lines, start) {
  // Returns [html, next index]. Items are nested by their indentation.
  const out = [];
  let i = start;
  const indent = lines[i].match(LIST)[1].length;
  const ordered = /\d/.test(lines[i].match(LIST)[2]);
  out.push(ordered ? "<ol>" : "<ul>");
  while (i < lines.length) {
    const m = lines[i].match(LIST);
    if (!m || m[1].length < indent) {
      // continuation of the previous item: an indented line without a marker
      if (!m && lines[i].trim() && /^\s+/.test(lines[i]) && out.length > 1) {
        out[out.length - 1] = out[out.length - 1].replace(/<\/li>$/, ` ${inline(lines[i].trim())}</li>`);
        i++;
        continue;
      }
      break;
    }
    if (m[1].length > indent) {
      const [html, next] = list(lines, i);
      out[out.length - 1] = out[out.length - 1].replace(/<\/li>$/, `${html}</li>`);
      i = next;
      continue;
    }
    out.push(`<li>${inline(m[3])}</li>`);
    i++;
  }
  out.push(ordered ? "</ol>" : "</ul>");
  return [out.join(""), i];
}

export function markdown(source) {
  const lines = source.replace(/\r\n?/g, "\n").split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i++;
      continue;
    }
    const fence = line.match(/^\s*(```|~~~)\s*([\w-]*)/);
    if (fence) {
      const body = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith(fence[1])) body.push(lines[i++]);
      i++;
      out.push(`<pre><code>${escape(body.join("\n"))}</code></pre>`);
      continue;
    }
    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      const level = Math.min(heading[1].length + 1, 6); // the page has its own h1
      out.push(`<h${level}>${inline(heading[2])}</h${level}>`);
      i++;
      continue;
    }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
      out.push("<hr />");
      i++;
      continue;
    }
    if (isTableRow(line) && i + 1 < lines.length && isRule(lines[i + 1])) {
      const head = cells(line);
      const align = cells(lines[i + 1]).map((c) => (c.endsWith(":") ? (c.startsWith(":") ? "center" : "right") : ""));
      const style = (k) => (align[k] ? ` style="text-align:${align[k]}"` : "");
      const rows = [];
      i += 2;
      while (i < lines.length && isTableRow(lines[i])) rows.push(cells(lines[i++]));
      out.push(
        `<div class="md-table"><table><thead><tr>${head.map((c, k) => `<th${style(k)}>${inline(c)}</th>`).join("")}</tr></thead><tbody>` +
          rows.map((r) => `<tr>${r.map((c, k) => `<td${style(k)}>${inline(c)}</td>`).join("")}</tr>`).join("") +
          "</tbody></table></div>",
      );
      continue;
    }
    if (LIST.test(line)) {
      const [html, next] = list(lines, i);
      out.push(html);
      i = next;
      continue;
    }
    if (/^\s*>/.test(line)) {
      const body = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) body.push(lines[i++].replace(/^\s*>\s?/, ""));
      out.push(`<blockquote>${markdown(body.join("\n"))}</blockquote>`);
      continue;
    }
    const para = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,6})\s/.test(lines[i]) &&
      !/^\s*(```|~~~)/.test(lines[i]) &&
      !LIST.test(lines[i]) &&
      !(isTableRow(lines[i]) && i + 1 < lines.length && isRule(lines[i + 1]))
    ) {
      para.push(lines[i++].trim());
    }
    out.push(`<p>${inline(para.join(" "))}</p>`);
  }
  return out.join("\n");
}
