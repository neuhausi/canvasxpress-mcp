"""Tier-3 core: find the figure's underlying data table, pick the right one, map its columns, and
rebuild the chart from the data using the engine's NATIVE graph types (Volcano, KaplanMeier).

- resolve_links: data-availability links -> candidate table files (CSV/TSV/XLSX/zip members).
- select_table: score the candidate sheets and pick the one that is THIS figure's (or fall back).
- map_columns: rule-based schema mapping first (reuse cx_survival.detect_km_columns for KM), LLM second.
- build_from_table: {data, config} with graphType "Volcano" / "KaplanMeier".
"""

import csv
import io
import math
import re
import zipfile

from cx_figure.fetch import _server_fetch

_TABLE_ACCEPT = ("text/csv", "text/tab-separated-values",
                 "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                 "application/zip", "application/json")
_MAX_ZIP_MEMBER = 50 * 1024 * 1024

# Column-name patterns for rule-based mapping.
_LOG2FC_RE = re.compile(r"log_?2?\s*\(?\s*(fold ?change|fc)|logfc|log2foldchange|^l2fc$", re.I)
_PVAL_RE = re.compile(r"\b(p[\.\-_ ]?adj|padj|fdr|adj[\.\-_ ]?p|q[\.\-_ ]?val|p[\.\-_ ]?value|pvalue|p\.val)\b", re.I)
# Substring match (no \b): real headers are camelCase like "GeneSymbol" where \bgene\b fails.
_GENE_RE = re.compile(r"gene|symbol|ensembl|feature|probe|transcript|^id$|_id\b", re.I)


# ---------------------------------------------------------------------------- parsing

def _rows_from_csv(text, delimiter=None):
    if delimiter is None:
        delimiter = "\t" if (text[:2000].count("\t") > text[:2000].count(",")) else ","
    return [row for row in csv.reader(io.StringIO(text), delimiter=delimiter) if row]


def _rows_from_xlsx(raw):
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    sheets = {}
    for ws in wb.worksheets:
        rows = [[("" if c is None else c) for c in r] for r in ws.iter_rows(values_only=True)]
        rows = [r for r in rows if any(str(c).strip() for c in r)]
        if rows:
            sheets[ws.title] = rows
    wb.close()
    return sheets


def candidates_from_bytes(name, content_type, raw):
    """Turn a fetched file into a list of candidate tables: {name, headers, rows}. A workbook yields
    one candidate per sheet; a zip yields its CSV/TSV/XLSX members."""
    out = []
    lname = name.lower()
    if lname.endswith(".zip") or content_type == "application/zip":
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            for info in zf.infolist():
                if info.is_dir() or info.file_size > _MAX_ZIP_MEMBER:
                    continue
                if info.filename.lower().endswith((".csv", ".tsv", ".txt", ".xlsx")):
                    member = zf.read(info)
                    out.extend(candidates_from_bytes(info.filename, "", member))
        return out
    if lname.endswith(".xlsx") or content_type.endswith("spreadsheetml.sheet"):
        for sheet, rows in _rows_from_xlsx(raw).items():
            out.append({"name": "%s#%s" % (name, sheet), "headers": [str(c) for c in rows[0]],
                        "rows": rows[1:]})
        return out
    text = raw.decode("utf-8-sig", errors="replace") if isinstance(raw, bytes) else raw
    rows = _rows_from_csv(text)
    if rows:
        out.append({"name": name, "headers": [str(c) for c in rows[0]], "rows": rows[1:]})
    return out


# ---------------------------------------------------------------------------- resolve

def resolve_links(data_links, fetch=None):
    """Fetch candidate table files from data-availability links. Direct CSV/TSV/XLSX/zip URLs are
    fetched; figshare/Zenodo article URLs are resolved through their public file-list JSON API.
    Returns a list of candidate tables (see candidates_from_bytes)."""
    fetch = fetch or _server_fetch()
    candidates = []
    for link in data_links:
        try:
            if re.search(r"\.(csv|tsv|txt|xlsx|zip)(\?|$)", link, re.I):
                _f, ct, raw = fetch(link, _TABLE_ACCEPT)
                candidates.extend(candidates_from_bytes(link.rsplit("/", 1)[-1].split("?")[0], ct, raw))
            elif re.search(r"figshare\.com|zenodo\.org", link, re.I):
                candidates.extend(_resolve_repository(link, fetch))
        except Exception:  # noqa: BLE001 - one bad link must not sink the rest
            continue
    return candidates


def _resolve_repository(link, fetch):
    """figshare / Zenodo: hit the public API for the file list, fetch tabular files."""
    import json
    out = []
    m = re.search(r"figshare\.com/articles/[^/]+/[^/]+/(\d+)", link)
    if m:
        api = "https://api.figshare.com/v2/articles/%s" % m.group(1)
        _f, _ct, raw = fetch(api, ("application/json",))
        meta = json.loads(raw.decode("utf-8", "replace"))
        files = meta.get("files", [])
    else:
        m = re.search(r"zenodo\.org/records?/(\d+)", link)
        if not m:
            return out
        api = "https://zenodo.org/api/records/%s" % m.group(1)
        _f, _ct, raw = fetch(api, ("application/json",))
        meta = json.loads(raw.decode("utf-8", "replace"))
        files = [{"download_url": f["links"]["self"], "name": f["key"]}
                 for f in meta.get("files", [])]
    for f in files:
        url = f.get("download_url") or f.get("links", {}).get("self")
        nm = f.get("name", "")
        if url and re.search(r"\.(csv|tsv|txt|xlsx|zip)$", nm, re.I):
            _ff, ct, fraw = fetch(url, _TABLE_ACCEPT)
            out.extend(candidates_from_bytes(nm, ct, fraw))
    return out


# ---------------------------------------------------------------------------- select

def _caption_terms(caption):
    return [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", caption or "")]


def _required_cols(graph_type):
    return {"Volcano": ("log2fc", "pval", "gene"), "KM": ("time", "event")}.get(graph_type, ())


def _has_required(headers, graph_type):
    hdr = headers
    if graph_type == "Volcano":
        return (any(_LOG2FC_RE.search(h) for h in hdr) and any(_PVAL_RE.search(h) for h in hdr)
                and any(_GENE_RE.search(h) for h in hdr))
    if graph_type == "KM":
        from cx_survival import detect_km_columns
        d = detect_km_columns(hdr)
        return bool(d["time_col"] and d["event_col"])
    return True


def select_table(candidates, figure_n, caption, graph_type):
    """Score candidates and return (best, scores). best is None when the top score is <5 or does not
    beat the runner-up by >=2 (ambiguous -> fall back to the image path, never guess between ties)."""
    terms = set(_caption_terms(caption))
    scored = []
    for cand in candidates:
        score = 0
        name = cand["name"].lower()
        # Match "fig2" even inside "de_fig2_comparisonA" (no trailing word boundary — "_" is a word
        # char); S-prefixed supplementary numbering (figS2) counts too.
        if re.search(r"fig(?:ure)?\.?\s*s?0*%d(?!\d)" % int(figure_n), name):
            score += 3
        header_blob = " ".join(cand["headers"]).lower()
        score += 2 * sum(1 for t in terms if t in header_blob)
        if _has_required(cand["headers"], graph_type):
            score += 3
        else:
            score -= 5
        scored.append((score, cand))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return None, []
    top = scored[0][0]
    runner = scored[1][0] if len(scored) > 1 else -999
    best = scored[0][1] if (top >= 5 and top - runner >= 2) else None
    return best, [(s, c["name"]) for s, c in scored]


# ---------------------------------------------------------------------------- map

def _find(headers, regex):
    for i, h in enumerate(headers):
        if regex.search(h):
            return i, h
    return None, None


def map_columns(table, hint, ask_llm=None):
    """Return a column mapping for the figure's graph type. Rule-based first; `ask_llm` (callable
    given headers+samples+caption) is used only when the rules fall short, and the caller records
    method="data+llm-mapping" in that case."""
    headers = table["headers"]
    gt = hint.get("graphType")
    if gt == "Volcano":
        fc_i, fc = _find(headers, _LOG2FC_RE)
        p_i, p = _find(headers, _PVAL_RE)
        g_i, g = _find(headers, _GENE_RE)
        if None not in (fc_i, p_i, g_i):
            return {"method": "data", "gene": g_i, "log2fc": fc_i, "pval": p_i,
                    "gene_name": g, "log2fc_name": fc, "pval_name": p}
    elif gt == "KM":
        from cx_survival import detect_km_columns
        d = detect_km_columns(headers)
        if d["time_col"] and d["event_col"]:
            idx = {h: i for i, h in enumerate(headers)}
            return {"method": "data", "time": idx[d["time_col"]], "event": idx[d["event_col"]],
                    "group": idx[d["color_cols"][0]] if d["color_cols"] else None,
                    "time_name": d["time_col"], "event_name": d["event_col"],
                    "group_name": d["color_cols"][0] if d["color_cols"] else None}
    if ask_llm is not None:
        mapping = ask_llm(headers, table["rows"][:5], hint)
        if mapping:
            mapping["method"] = "data+llm-mapping"
            return mapping
    raise ValueError("could not map columns for %s" % gt)


# ---------------------------------------------------------------------------- build

def _num(v):
    try:
        f = float(str(v).strip())
    except (TypeError, ValueError):
        return None
    i = int(f)
    return i if f == i and not math.isinf(f) else f


def build_from_table(table, mapping, graph_type, title="", cutoffs=None):
    """Build {data, config} from a table using the native graph type. cutoffs (Volcano) overrides the
    engine's default fold-change / p-value lines with the caption's stated values when given."""
    rows = table["rows"]
    if graph_type == "Volcano":
        genes, fc_smp, lod_smp, data = [], "logFC", "negLog10P", []
        dropped = 0
        for r in rows:
            fc = _num(r[mapping["log2fc"]]) if mapping["log2fc"] < len(r) else None
            p = _num(r[mapping["pval"]]) if mapping["pval"] < len(r) else None
            gene = str(r[mapping["gene"]]).strip() if mapping["gene"] < len(r) else ""
            if fc is None or p is None or not gene or p <= 0:
                dropped += 1
                continue
            genes.append(gene)
            data.append([fc, -math.log10(p)])
        config = {"graphType": "Volcano", "xAxis": [fc_smp], "yAxis": [lod_smp], "title": title}
        if cutoffs:
            lines = []
            for x in cutoffs.get("fc", []):
                lines.append({"x": x, "width": 2, "color": "rgba(205,0,0,0.5)"})
            if cutoffs.get("p"):
                lines.append({"y": -math.log10(cutoffs["p"]), "width": 2, "color": "rgba(0,104,139,0.5)"})
            if lines:
                config["decorations"] = {"line": lines}
                config["showDecorations"] = True
        return {"data": {"y": {"vars": genes, "smps": [fc_smp, lod_smp], "data": data}},
                "config": config, "_dropped": dropped}

    if graph_type == "KM":
        has_group = mapping.get("group") is not None
        vars_, data, groups = [], [], []
        dropped = 0
        for i, r in enumerate(rows):
            t = _num(r[mapping["time"]]) if mapping["time"] < len(r) else None
            e = _num(r[mapping["event"]]) if mapping["event"] < len(r) else None
            if t is None or e is None:
                dropped += 1
                continue
            vars_.append("s%d" % i)
            data.append([t, e])
            if has_group:
                groups.append(str(r[mapping["group"]]).strip())
        out = {"y": {"vars": vars_, "smps": ["time", "event"], "data": data}}
        config = {"graphType": "KaplanMeier", "xAxis": ["time"], "yAxis": ["event"], "title": title}
        if has_group:
            out["x"] = {"Group": groups}   # grouping factor lives in the x annotation
            config["colorBy"] = "Group"
        return {"data": out, "config": config, "_dropped": dropped}

    raise ValueError("build_from_table does not handle %s" % graph_type)
