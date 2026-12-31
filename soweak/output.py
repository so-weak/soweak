"""LLM05 output-handling helpers and TransformEnforcer factories.

Detectors flag risky output content; sanitizers fix it. This module ships
two tiers:

* **Stdlib-only baseline** — :func:`sanitize_html`, :class:`URLAllowlist`,
  :func:`is_safe_sql`. Zero dependencies; works everywhere; intended as
  defence-in-depth alongside a proper sanitizer / parser at the
  application's actual rendering / execution boundary.
* **Stronger optional path** — when ``pip install soweak[output]`` is
  available, :func:`sanitize_html` delegates to ``bleach`` (which handles
  charset normalisation, mutation-XSS variants, CSS sanitisation) and
  :func:`is_safe_sql` delegates to ``sqlparse`` (which understands real
  SQL grammar, not just regex). Behaviour is transparent: callers don't
  change anything.

Both tiers honour the same Python signatures. The optional path is opt-in
and silent — if ``bleach`` / ``sqlparse`` aren't installed, the baseline
runs.
"""

from __future__ import annotations

import html
import importlib.util
import re
import urllib.parse
from dataclasses import dataclass, field

from soweak.enforcers import TransformEnforcer

#: Optional, via the [output] extra. Imported at first use: bleach loads an HTML
#: parser, asyncio and urllib.request.
_HAS_BLEACH = importlib.util.find_spec("bleach") is not None
_HAS_SQLPARSE = importlib.util.find_spec("sqlparse") is not None


DEFAULT_ALLOWED_TAGS: frozenset[str] = frozenset(
    {
        "p",
        "br",
        "strong",
        "em",
        "b",
        "i",
        "u",
        "code",
        "pre",
        "ul",
        "ol",
        "li",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "blockquote",
        "a",
        "span",
    }
)

DEFAULT_ALLOWED_ATTRS: dict[str, frozenset[str]] = {
    "a": frozenset({"href", "title"}),
}

#: Attributes that hold a URL, or several.
_URL_ATTRS: frozenset[str] = frozenset(
    {
        "action",
        "background",
        "cite",
        "codebase",
        "data",
        "dynsrc",
        "formaction",
        "href",
        "icon",
        "longdesc",
        "lowsrc",
        "manifest",
        "poster",
        "src",
        "xlink:href",
        "xml:base",
    }
)
_URL_LIST_ATTRS: frozenset[str] = frozenset({"archive", "ping", "srcset"})
_SAFE_URL_SCHEMES: tuple[str, ...] = ("http", "https", "mailto")

# Browsers strip control characters and spaces around a URL, and drop tabs and
# line breaks inside it, before they look at the scheme.
_URL_PADDING = "".join(map(chr, range(0x21)))
_URL_BREAKS = str.maketrans("", "", "\t\r\n")
_URL_SCHEME = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*):")

_ZEROS = re.compile(r"(&#[xX]?)0+(?=[0-9a-fA-F])")
_HUGE_REFERENCE = re.compile(r"&#(?:[0-9]{8,}|[xX][0-9a-fA-F]{7,});?")
_ATTR_REFERENCE = re.compile(r"&(?:#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[a-zA-Z][a-zA-Z0-9]{0,40};)")


def _shorten_references(text: str) -> str:
    """Replace impossible ones like "&#99999999;", on which int() may raise."""
    return _HUGE_REFERENCE.sub("\ufffd", _ZEROS.sub(r"\1", text)) if "&#" in text else text


def _unescape_attr(value: str) -> str:
    """Decode an attribute value, leaving the "&copy" of "?a=1&copy=2" alone."""
    return _ATTR_REFERENCE.sub(lambda m: html.unescape(m.group()), value)


def _is_safe_url(url: str) -> bool:
    """Whether ``url`` is relative or uses one of the safe schemes."""
    scheme = _URL_SCHEME.match(url.strip(_URL_PADDING).translate(_URL_BREAKS))
    return scheme is None or scheme[1].lower() in _SAFE_URL_SCHEMES


def _is_safe_attr(name: str, value: str) -> bool:
    if name.startswith("on"):  # event handlers, even if the caller allows them
        return False
    if name in _URL_ATTRS:
        return _is_safe_url(value)
    if name in _URL_LIST_ATTRS:
        return all(_is_safe_url(part) for part in re.split(r"[\s,]+", value))
    return True


# The pieces of a tag, as the HTML standard reads them.
_TAG_NAME = re.compile(r"[a-zA-Z][^ \t\n\r\f/>]*")
_TAG_SPACE = re.compile(r"[ \t\n\r\f/]*")
_ATTR_NAME = re.compile(r"[^ \t\n\r\f/>][^ \t\n\r\f/>=]*")
_ATTR_EQUALS = re.compile(r"[ \t\n\r\f]*=[ \t\n\r\f]*")
_ATTR_UNQUOTED = re.compile(r"[^ \t\n\r\f>]*")
_COMMENT_REST = re.compile(r"-?>|.*?--!?>", re.DOTALL)
#: Elements whose content is not markup.
_RAW_TEXT_END = {
    tag: re.compile(rf"</{tag}(?=[ \t\n\r\f/>])", re.IGNORECASE) for tag in ("script", "style")
}


def _end_of(pattern: re.Pattern[str], text: str, pos: int) -> int:
    match = pattern.match(text, pos)
    return match.end() if match else pos


def _read_attrs(text: str, pos: int) -> tuple[list[tuple[str, str]], int] | None:
    """The attributes from ``pos`` on, and where the tag ends; None if it doesn't."""
    attrs: list[tuple[str, str]] = []
    while True:
        pos = _end_of(_TAG_SPACE, text, pos)
        if pos >= len(text):
            return None
        if text[pos] == ">":
            return attrs, pos + 1
        start, pos = pos, _end_of(_ATTR_NAME, text, pos)
        name, value = text[start:pos].lower(), ""
        start = _end_of(_ATTR_EQUALS, text, pos)
        if start > pos:
            quote = text[start : start + 1]
            if quote in ("'", '"'):
                pos = text.find(quote, start + 1)
                if pos < 0:
                    return None
                value = text[start + 1 : pos]
                pos += 1
            else:
                pos = _end_of(_ATTR_UNQUOTED, text, start)
                value = text[start:pos]
        attrs.append((name, _unescape_attr(value)))


def _sanitize(
    text: str, allowed_tags: frozenset[str], allowed_attrs: dict[str, frozenset[str]]
) -> str:
    """Rebuild ``text`` from allowed tags and escaped text.

    One pass, each character read once. Nothing from the input reaches the
    output unescaped except the names of allowed tags and attributes, so
    misreading some markup can lose formatting but not let a tag through.
    """
    out: list[str] = []
    pos = 0
    while (start := text.find("<", pos)) >= 0:
        out.append(html.escape(html.unescape(text[pos:start]), quote=False))
        closing = text.startswith("/", start + 1)
        name = _TAG_NAME.match(text, start + 1 + closing)
        if name is None:
            if text.startswith("<!--", start):
                pos = _end_of(_COMMENT_REST, text, start + 4)
                unfinished = pos == start + 4
            elif text[start + 1 : start + 2] in ("/", "!", "?"):  # browsers skip to ">"
                pos = text.find(">", start + 2) + 1
                unfinished = not pos
            else:
                out.append("&lt;")
                pos = start + 1
                continue
        else:
            attrs = _read_attrs(text, name.end())
            unfinished = attrs is None
            if attrs is not None:
                tag, pos = name.group().lower(), attrs[1]
                if tag in allowed_tags:
                    out.append(f"</{tag}>" if closing else _open_tag(tag, attrs[0], allowed_attrs))
                if not closing and tag in _RAW_TEXT_END:
                    end = _RAW_TEXT_END[tag].search(text, pos)
                    raw = text[pos : end.start()] if end else text[pos:]
                    out.append(html.escape(raw, quote=False))
                    pos += len(raw)
        if unfinished:  # a browser would drop the rest; keep it, as text
            pos = start
            break
    out.append(html.escape(html.unescape(text[pos:]), quote=False))
    return "".join(out)


def _open_tag(
    tag: str, attrs: list[tuple[str, str]], allowed_attrs: dict[str, frozenset[str]]
) -> str:
    allowed = {*allowed_attrs.get(tag, ()), *allowed_attrs.get("*", ())}
    first: dict[str, str] = {}
    for name, value in attrs:
        first.setdefault(name, value)  # browsers ignore a repeated attribute
    kept = (
        f' {name}="{html.escape(value.strip(_URL_PADDING) if name in _URL_ATTRS else value)}"'
        for name, value in first.items()
        if name in allowed and _is_safe_attr(name, value)
    )
    return f"<{tag}{''.join(kept)}>"


#: bleach takes quadratic time on deeply nested tags.
_BLEACH_MAX_TAGS = 2_000


def sanitize_html(
    text: str,
    allowed_tags: frozenset[str] = DEFAULT_ALLOWED_TAGS,
    allowed_attrs: dict[str, frozenset[str]] | None = None,
) -> str:
    """Strip tags outside ``allowed_tags`` and remove dangerous attributes.

    ``allowed_attrs`` maps a tag, or ``"*"`` for all tags, to attribute names;
    None means :data:`DEFAULT_ALLOWED_ATTRS` and an empty dict means none.
    ``on*`` event handlers are removed even if listed. Attributes that hold a
    URL (``href``, ``src``, ``action``, ``srcset``, ...) are kept only if the
    URL is relative or uses ``http``, ``https`` or ``mailto``. Text is escaped,
    so the result is safe between tags but not inside a ``<script>`` or an
    attribute. ``style`` attributes are not inspected: don't allow them.

    When ``bleach`` is installed (``pip install soweak[output]``) the result
    goes through it as well, which also closes tags that were left open. Text
    with thousands of tags skips that step, because bleach is slow on it.
    """
    attrs = DEFAULT_ALLOWED_ATTRS if allowed_attrs is None else allowed_attrs
    cleaned = _sanitize(_shorten_references(text), allowed_tags, attrs)
    if _HAS_BLEACH and cleaned.count("<") <= _BLEACH_MAX_TAGS:
        try:
            import bleach  # type: ignore[import-not-found,import-untyped]
        except ImportError:  # present but broken: the result above is safe without it
            return cleaned
        cleaned = bleach.clean(
            cleaned,
            tags=list(allowed_tags),
            attributes={tag: list(names) for tag, names in attrs.items()},
            protocols=list(_SAFE_URL_SCHEMES),
            strip=True,
        )
    return cleaned


_CONFUSING_IN_URL = re.compile(r"[\s\\\x00-\x20\x7f-\xa0]")


@dataclass(frozen=True)
class URLAllowlist:
    """Predicate-style allowlist for URLs that may appear in LLM output.

    Example::

        allowlist = URLAllowlist(schemes={"https"}, hosts={"docs.example.com"})
        allowlist.is_safe("https://docs.example.com/x")  # True
        allowlist.is_safe("https://evil.example.com")    # False
        allowlist.is_safe("javascript:alert(1)")         # False

    URLs that browsers read differently from Python are refused: those with a
    backslash, white space, control characters or a user name, and web URLs
    without a host (browsers take ``https:/x.test`` for ``https://x.test``).
    """

    schemes: frozenset[str] = field(default_factory=lambda: frozenset({"http", "https"}))
    hosts: frozenset[str] | None = None

    def is_safe(self, url: str) -> bool:
        if not url or _CONFUSING_IN_URL.search(url):
            return False
        try:
            parsed = urllib.parse.urlparse(url)
        except ValueError:
            return False
        if "@" in parsed.netloc:
            return False
        if parsed.scheme.lower() not in {s.lower() for s in self.schemes}:
            return False
        if parsed.scheme.lower() in ("http", "https") and not parsed.hostname:
            return False
        if self.hosts is not None:
            host = (parsed.hostname or "").lower()
            if host not in {h.lower() for h in self.hosts}:
                return False
        return True


_DDL: frozenset[str] = frozenset({"CREATE", "ALTER", "DROP", "TRUNCATE", "GRANT", "REVOKE"})
_DML: frozenset[str] = frozenset({"SELECT", "INSERT", "UPDATE", "DELETE"})

# Where strings and comments end depends on the database, and so does which
# part of the text is code. Each reading lists what to take out, as
# (strings and quoted names, comments).
_BLOCK_COMMENT = r"/\*.*?(?:\*/|\Z)"
_BACKSLASH_STRINGS = r"""'(?:[^'\\]|\\(?:.|\Z)|'')*(?:'|\Z)|"(?:[^"\\]|\\(?:.|\Z)|"")*(?:"|\Z)"""
_PLAIN_STRINGS = r"""'(?:[^']|'')*(?:'|\Z)|"(?:[^"]|"")*(?:"|\Z)"""
_BACKTICKS = r"`[^`]*(?:`|\Z)"
_TRIPLE_QUOTES = r"""\'{3}(?:[^\\]|\\.)*?(?:\'{3}|\Z)|"{3}(?:[^\\]|\\.)*?(?:"{3}|\Z)"""
_LETTER = r"a-zA-Z_\x80-\U0010ffff"  # PostgreSQL counts everything beyond ASCII as one
_SQL_READINGS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(rf"(?P<quoted>{quoted})|(?P<comment>{_BLOCK_COMMENT}|{comments})", re.DOTALL)
    for quoted, comments in (
        # PostgreSQL: backslashes escape in E'...' only; $tag$...$tag$
        (
            r"\b[eE]'(?:[^'\\]|\\(?:.|\Z)|'')*(?:'|\Z)"
            rf"|(?<![$0-9{_LETTER}])\$(?P<tag>(?:[{_LETTER}][0-9{_LETTER}]*)?)\$.*?"
            r"(?:\$(?P=tag)\$|\Z)"
            rf"|{_PLAIN_STRINGS}",
            r"--[^\n]*",
        ),
        # MySQL: "--" needs a space or a control character after it, "#" starts a comment
        (rf"{_BACKSLASH_STRINGS}|{_BACKTICKS}", r"--(?=[\x00-\x20\x7f]|\Z)[^\n]*|\#[^\n]*"),
        # SQL Server: [quoted names], where "]]" is a "]"
        (rf"{_PLAIN_STRINGS}|\[(?:[^\]]|\]\])*(?:\]|\Z)", r"--[^\n]*"),
        # SQLite: [quoted names], where it isn't
        (rf"{_PLAIN_STRINGS}|{_BACKTICKS}|\[[^\]]*(?:\]|\Z)", r"--[^\n]*"),
        # Snowflake, Spark
        (rf"{_BACKSLASH_STRINGS}|{_BACKTICKS}", r"--[^\n]*"),
        # BigQuery: '''strings'''
        (rf"{_TRIPLE_QUOTES}|{_BACKSLASH_STRINGS}|{_BACKTICKS}", r"--[^\n]*|\#[^\n]*"),
    )
)

# The code has quoted passages replaced by '0', '1', ... (same text, same number).
_FIRST_WORD = re.compile(r"[\s(]*([a-zA-Z]+)")
_WITH_PARTS = re.compile(
    r"[()]|\b(?:SELECT|INSERT|UPDATE|DELETE|MERGE|REPLACE|VALUES)\b", re.IGNORECASE
)
_DDL_IN_CODE = re.compile(rf"\b(?:{'|'.join(sorted(_DDL))})\s", re.IGNORECASE)
_CONSTANT = r"(?:\d+(?:\.\d+)?|'\d+')"
# What follows the name of a column, and never the verb of a statement.
_CLAUSE = r"(?:FROM|AS|IS|IN|AND|OR|ASC|DESC|LIKE|BETWEEN|NOT|THEN|ELSE|END|LIMIT)\b"
_SUSPICIOUS_IN_CODE = re.compile(
    r"\bUNION[\s(]+(?:(?:ALL|DISTINCT)[\s(]+)?SELECT\b"
    # OR 1=1, OR 'a'='a', OR id=id, OR TRUE
    r"|\bOR\b[\s(]*(?:NOT\b[\s(]*)?(?:"
    rf"{_CONSTANT}\s*(?:[<>=!]{{1,3}}|\bLIKE\b)\s*{_CONSTANT}"
    r"|(?P<same>[\w.]+|'\d+')\s*(?:<?=>?|>=|\bLIKE\b)\s*(?P=same)(?![\w.'(])"
    rf"|(?:TRUE|FALSE|{_CONSTANT})\s*(?:$|[;)]|\b(?:AND|OR|ORDER|GROUP|LIMIT)\b))"
    # MySQL's other "or"; elsewhere it joins strings
    rf"|\|\|[\s(]*(?P<equal>{_CONSTANT})\s*=\s*(?P=equal)(?![\w.])"
    # commands, files, other servers, delays
    r"|\bxp_\w+|\bsp_(?:oacreate|executesql)\b"
    r"|\butl_(?:http|file|smtp|mail|tcp|inaddr)\b|\bhttpuritype\b"
    r"|\bdbms_(?:cloud|java|job|ldap|lock|network|pipe|scheduler|session|sql|xmlgen|xmlquery)\w*"
    r"|\b(?:load_file|load_extension|readfile|writefile|lo_\w+|dblink\w*|sleep|benchmark"
    r"|pg_(?:cancel|file|ls|read|reload|rotate|sleep|stat_file|terminate)\w*"
    r"|openrowset|opendatasource|openquery|query_to_xml\w*|crosstab\w*|ts_stat)\s*\("
    r"|\bINTO\s+(?:OUTFILE|DUMPFILE)\b|\bWAITFOR\s+(?:DELAY|TIME)\b"
    # names and strings spelled with escapes
    r"|\bU&'"
    # SQL Server needs no semicolon before the next statement
    rf"|\bEXEC(?:UTE)?\s*[('@\[]|\bEXEC(?:UTE)?\s+(?!{_CLAUSE})\w"
    r"|\bEXEC(?:UTE)?\s+AS\s+(?:LOGIN|USER|CALLER|SELF|OWNER)\b"
    rf"|(?<![.\w])(?:SHUTDOWN|RECONFIGURE)\b(?!\s*[,.)=<>]|\s+{_CLAUSE})"
    r"|\bBACKUP\s+(?:DATABASE|LOG|CERTIFICATE|MASTER|SERVICE|SYMMETRIC|GROUP)\b"
    r"|\bRESTORE\s+(?:DATABASE|LOG|\w+ONLY|MASTER|SERVICE|SYMMETRIC)\b"
    r"|\bBULK\s+INSERT\b|\bKILL\s+(?:\d|'|STATS\b|QUERY\b)|\bDBCC\s+\w"
    r"|\bDENY\s+(?:ALL|ALTER|CONNECT|CONTROL|DELETE|EXECUTE|IMPERSONATE|INSERT|REFERENCES|SELECT"
    r"|TAKE|UPDATE|VIEW)\b|\b(?:DISABLE|ENABLE)\s+TRIGGER\b",
    re.IGNORECASE,
)


#: A quoted name that is called or qualified: "pg_sleep"(10), "UTL_HTTP"."REQUEST".
_CALLED_NAME = re.compile(r"'(\d+)'(?=\s*[.(])")
_LONE_CR = re.compile(r"\r(?!\n|\Z)")
_ORACLE_PREFIX = re.compile(r"(?<![\w$#])[nN]?[qQ]\Z")
_SIMPLE_NAME = re.compile(r"""["`\[](\w+)["`\]]""")


def _read_sql(sql: str, reading: re.Pattern[str]) -> tuple[str, str, bool] | None:
    """The code in ``sql``, the same with called names unquoted, and whether
    every quote and comment is closed.

    None if it holds a comment that MySQL executes, one inside another or one
    with a carriage return, because databases disagree on where those end, or a
    string like Oracle's ``q'[...]'``, which no other database has.
    """
    numbers: dict[str, int] = {}
    closed = True
    parts: list[str] = []
    pos = 0
    for match in reading.finditer(sql):
        found = match.group()
        parts.append(sql[pos : match.start()])
        pos = match.end()
        if match["comment"] is not None:
            if found.startswith(("/*!", "/*M!")) or (found[0] == "/" and "/*" in found[2:]):
                return None
            if found[0] != "/" and _LONE_CR.search(sql, match.start(), min(pos + 1, len(sql))):
                return None
            closed &= not found.startswith("/*") or (len(found) > 3 and found.endswith("*/"))
            parts.append(" ")
        else:
            if _ORACLE_PREFIX.search(sql, max(0, match.start() - 3), match.start()):
                return None
            closed &= pos < len(sql) or (len(found) > 1 and found[-1] in "'\"`]$")
            parts.append(f"'{numbers.setdefault(found, len(numbers))}'")
    parts.append(sql[pos:])
    code = "".join(parts)
    names = {str(i): name[1] for q, i in numbers.items() if (name := _SIMPLE_NAME.fullmatch(q))}
    called = _CALLED_NAME.sub(lambda m: names.get(m[1], m[0]), code) if names else code
    return code, called, closed


def _statement_type(statement: str) -> str:
    """The verb of a statement; of the main one after WITH; "" for none."""
    first = _FIRST_WORD.match(statement)
    if first is None:
        return ""
    if first[1].upper() != "WITH":
        return first[1].upper()
    depth = 0
    for part in _WITH_PARTS.finditer(statement):
        if part.group() in "()":
            depth += 1 if part.group() == "(" else -1
        elif depth == 0:
            return part.group().upper()
    return ""


def is_safe_sql(sql: str, allow_ddl: bool = False) -> bool:
    """Heuristic SQL safety check.

    Returns ``True`` only if every statement is a ``SELECT``, ``INSERT``,
    ``UPDATE`` or ``DELETE`` (or DDL, when ``allow_ddl=True``) and shows none
    of the well-known signs of injection: ``UNION SELECT``, conditions that
    are always true, and functions that run commands, read files or wait.
    Anything else is refused, ``EXEC``, ``PRAGMA`` and ``SHOW`` included.
    Empty text and text of only comments is safe.

    Databases disagree on where strings and comments end, so ``sql`` is read
    the way PostgreSQL, MySQL, SQL Server and others would, and has to pass
    each time. The words inside strings and comments don't count.

    When ``sqlparse`` is installed (``pip install soweak[output]``) it gives a
    second opinion on the statement types.

    This does not judge what an allowed statement does (``DELETE FROM users``
    passes): use a database role with few rights as well.
    """
    allowed = _DML | _DDL if allow_ddl else _DML
    any_closed = False
    for reading in _SQL_READINGS:
        read = _read_sql(sql, reading)
        if read is None:
            return False
        code, called, closed = read
        any_closed |= closed
        if _SUSPICIOUS_IN_CODE.search(called) or (not allow_ddl and _DDL_IN_CODE.search(code)):
            return False
        if any(s.strip() and _statement_type(s) not in allowed for s in code.split(";")):
            return False
    if not any_closed:
        return False
    if _HAS_SQLPARSE:
        try:
            import sqlparse  # type: ignore[import-not-found,import-untyped]
        except ImportError:  # present but broken: the checks above don't need it
            return True
        try:
            types = {(s.get_type() or "UNKNOWN").upper() for s in sqlparse.parse(sql)}
        except (sqlparse.exceptions.SQLParseError, RecursionError):
            return False  # too long or too deep for it to say
        # "UNKNOWN" includes comments, "(SELECT 1)" and GRANT, all judged above.
        return types <= allowed | {"UNKNOWN"}
    return True


# ---------------------------------------------------------------------------
# TransformEnforcer factories
# ---------------------------------------------------------------------------


def html_sanitizer_enforcer(
    allowed_tags: frozenset[str] = DEFAULT_ALLOWED_TAGS,
    allowed_attrs: dict[str, frozenset[str]] | None = None,
    name: str = "html-sanitizer",
) -> TransformEnforcer:
    """A :class:`TransformEnforcer` that sanitises HTML at the output boundary.

    Example::

        Policy.builder().on_output().enforce(html_sanitizer_enforcer()).build()
    """

    def _transform(text: str) -> str:
        return sanitize_html(text, allowed_tags=allowed_tags, allowed_attrs=allowed_attrs)

    return TransformEnforcer(_transform, name=name)


__all__ = [
    "DEFAULT_ALLOWED_ATTRS",
    "DEFAULT_ALLOWED_TAGS",
    "URLAllowlist",
    "html_sanitizer_enforcer",
    "is_safe_sql",
    "sanitize_html",
]
