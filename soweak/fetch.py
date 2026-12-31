"""LLM06 — fetching a URL that a model chose, without reaching the internal network (SSRF).

A tool that opens any URL lets whoever writes the prompt, or a page the model
reads, use your server as a way in: to the cloud's metadata service with its
credentials, to an admin page on localhost, to a database port.
:class:`SafeFetcher` only talks to public addresses::

    from soweak.fetch import SafeFetcher, UnsafeURLError

    fetcher = SafeFetcher()  # or SafeFetcher(allowed_hosts=["docs.example.com"])
    try:
        page = fetcher.get(url)
    except (UnsafeURLError, OSError) as error:  # refused; or no answer in time
        return f"could not open the page: {error}"
    return page.text

A name is looked up once, every address it has is checked, and the connection
goes to exactly the checked address. TLS certificates are checked against the
name in the URL. Each redirect goes through all of this again.

Proxy settings in the environment (``HTTPS_PROXY`` and the like) are ignored,
because a proxy would look the name up again. Pass ``proxy=`` to use one.

What this does not do:

* **It doesn't make the page safe to read.** Give it to
  :meth:`~soweak.Pipeline.check_retrieval` or ``FlowSession.add_untrusted``.
* **A URL can carry data out**, in its path, its query or a host name that is
  looked up. Use ``allowed_hosts``, and declare the tool with
  ``ToolFlow(sends_out=True)``.
* **It can't tell that a public address is yours.** Servers inside many IPv6
  networks have one, and so does a service that only trusts your address. List
  those in ``blocked_networks``.
"""

from __future__ import annotations

import asyncio
import base64
import http.client
import io
import ipaddress
import math
import os
import queue
import re
import socket
import ssl
import threading
import time
import urllib.parse
import zlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

from soweak.output import _CONFUSING_IN_URL

#: Looks up a host name and returns its IP addresses.
Resolver = Callable[[str], Iterable[str]]

_Network = ipaddress.IPv4Network | ipaddress.IPv6Network


class UnsafeURLError(ValueError):
    """The fetcher refused: the URL, where it leads to, a redirect, or the size of the answer.

    ``address`` is the IP address that was the reason, if one was. It isn't in
    the message, because that often goes back to the model.
    """

    def __init__(self, message: str, address: str | None = None) -> None:
        super().__init__(message)
        self.address = address


# ---------------------------------------------------------------------------
# Addresses
# ---------------------------------------------------------------------------

# Listed here because ``ipaddress`` can't decide it: ``is_global`` is true for
# multicast, NAT64 and site-local addresses, and what ``is_private`` covers has
# changed in patch releases. From the IANA special-purpose address registries,
# and 168.63.129.16, where Azure machines get their settings.
_SPECIAL = """
    0.0.0.0/8 10.0.0.0/8 100.64.0.0/10 127.0.0.0/8 169.254.0.0/16 172.16.0.0/12 192.0.0.0/24
    192.0.2.0/24 192.88.99.0/24 192.168.0.0/16 198.18.0.0/15 198.51.100.0/24 203.0.113.0/24
    224.0.0.0/4 240.0.0.0/4 168.63.129.16/32 2001::/23 2001:db8::/32 2002::/16 3fff::/20
    """.split()  # noqa: SIM905 - easier to read than a list of strings
_NOT_PUBLIC = tuple(map(ipaddress.ip_network, _SPECIAL))
#: Every other IPv6 address is special: local, multicast, or one that holds an
#: IPv4 address (IPv4-mapped, NAT64), which could be any of the above.
_PUBLIC_V6 = ipaddress.ip_network("2000::/3")


def _is_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if ip.version == 6 and ip not in _PUBLIC_V6:
        return False
    return not any(ip in network for network in _NOT_PUBLIC)


def _networks(networks: Iterable[str]) -> tuple[_Network, ...]:
    if isinstance(networks, str):
        raise TypeError("networks must be a list, such as ['10.1.2.0/24']")
    return tuple(ipaddress.ip_network(network) for network in networks)


# ---------------------------------------------------------------------------
# URLs
# ---------------------------------------------------------------------------

_MAX_URL = 8192
# Strict, so that there is nothing in it that another parser reads differently.
_URL = re.compile(
    r"(https?)://(\[[0-9a-f:.]+\]|[^/?#:@\[\]]{1,253})(?::([0-9]{1,5}))?(/[^?#]*)?(\?[^#]*)?(?:#.*)?",
    re.IGNORECASE,
)
_NAME = re.compile(r"[a-z0-9_-]{1,63}(?:\.[a-z0-9_-]{1,63})*")
_NUMBER = re.compile(r"[0-9]+|0x[0-9a-f]*")
_PORTS = {"http": 80, "https": 443}


class _Target(NamedTuple):
    scheme: str
    host: str  # in lower case, without brackets
    port: int
    path: str

    @property
    def authority(self) -> str:
        host = _bracketed(self.host)
        return host if self.port == _PORTS[self.scheme] else f"{host}:{self.port}"

    @property
    def url(self) -> str:
        return f"{self.scheme}://{self.authority}{self.path}"


def _bracketed(host: str) -> str:
    return f"[{host}]" if ":" in host else host


def _host(host: str) -> str:
    """``host`` in the one spelling that is looked up and compared."""
    if host.startswith("["):
        return str(ipaddress.IPv6Address(host[1:-1]))
    name = host.lower().removesuffix(".")
    if not name.isascii():
        ascii_name = name.encode("idna").decode("ascii")
        if ascii_name.encode("ascii").decode("idna") != name:  # "faß.de", "①②⑦.⓪.⓪.①"
            raise ValueError("the host name can be read as another one; use its xn-- form")
        name = ascii_name
    if not _NAME.fullmatch(name):
        raise ValueError("the host name isn't valid")
    # Programs differ in what they make of "127.1", "0x7f.1" and "0177.0.0.1".
    if _NUMBER.fullmatch(name.rpartition(".")[2]) and str(ipaddress.IPv4Address(name)) != name:
        raise ValueError("the IP address is written in an unusual way")
    return name


def _quoted(text: str | bytes) -> str:
    return urllib.parse.quote(text, safe="%/:?#[]@!$&'()*+,;=")


def _parse(url: str) -> _Target:
    if not isinstance(url, str) or len(url) > _MAX_URL or _CONFUSING_IN_URL.search(url):
        raise UnsafeURLError("the URL is too long, or has spaces or backslashes in it")
    match = _URL.fullmatch(url)
    if match is None:
        raise UnsafeURLError("the URL must be http:// or https:// and a host, without a user name")
    scheme, host, port, path, query = match.groups()
    scheme = scheme.lower()
    try:
        target = _quoted((path or "/") + (query or ""))
        return _Target(scheme, _host(host), int(port or _PORTS[scheme]), target)
    except ValueError as e:  # from ipaddress too, and from text that isn't valid Unicode
        reason = "the text isn't valid" if isinstance(e, UnicodeError) else e
        raise UnsafeURLError(f"the URL can't be used: {reason}") from None


# ---------------------------------------------------------------------------
# The connection
# ---------------------------------------------------------------------------


class _Deadline:
    def __init__(self, seconds: float) -> None:
        self._seconds = seconds
        self._end = time.monotonic() + seconds

    def left(self) -> float:
        left = self._end - time.monotonic()
        if left <= 0:
            raise TimeoutError(f"no complete answer within {self._seconds:g} seconds")
        return left


class _Wire(io.RawIOBase):
    """A socket as :mod:`http.client` uses it, with one limit for the time of all reads
    together and one for everything received, headers included."""

    def __init__(self, sock: socket.socket, deadline: _Deadline, max_bytes: int) -> None:
        self._sock = sock
        self._deadline = deadline
        self._bytes_left = max_bytes

    def sendall(self, data: bytes) -> None:
        self._sock.settimeout(self._deadline.left())
        self._sock.sendall(data)

    def makefile(self, mode: str) -> io.BufferedReader:
        return io.BufferedReader(self)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        self._sock.settimeout(self._deadline.left())
        count = self._sock.recv_into(buffer)
        self._bytes_left -= count
        if self._bytes_left < 0:
            raise UnsafeURLError("the answer is too large")
        return count

    def close(self) -> None:
        """Nothing: http.client closes a socket before it reads the body."""


@dataclass(frozen=True)
class FetchResult:
    """An answer. ``url`` is where it came from in the end; error pages are answers too."""

    url: str
    status: int
    headers: http.client.HTTPMessage  # like a dict; names in any case
    content: bytes

    @property
    def text(self) -> str:
        kind = str(self.headers.get("Content-Type", ""))[:500]
        found = re.search(r"charset=[\"']?([\w-]{1,40})", kind, re.IGNORECASE | re.ASCII)
        # Only real character sets: some of Python's codecs take very long.
        known = r"utf-?(8|16|32)|(us-)?ascii|iso-?8859|windows-\d|cp\d|shift_?jis|euc|gb|big5|koi8"
        charset = found[1] if found and re.match(known, found[1], re.IGNORECASE) else "utf-8"
        try:
            return self.content.decode(charset, "replace")
        except LookupError:
            return self.content.decode("utf-8", "replace")


_DEFAULT_HEADERS = {"User-Agent": "python-urllib", "Accept": "*/*"}
#: Headers that decide how the request is read. The fetcher sets them.
_OWN_HEADERS = frozenset("""
    Host Connection Content-Length Transfer-Encoding Accept-Encoding Upgrade Te Trailer Expect
    """.split())  # noqa: SIM905 - easier to read than a list of strings
_REDIRECTS = (301, 302, 303, 307, 308)
_PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")


class SafeFetcher:
    """Fetches http and https URLs from public addresses only. Safe to share between threads.

    Raises :class:`UnsafeURLError` for what it refuses, and an :class:`OSError`,
    such as :class:`TimeoutError`, when there is no usable answer.

    Parameters:
      allowed_hosts: the only hosts that may be asked, also after a redirect.
        Exact names: a subdomain needs its own entry. Default: any public host.
      allowed_ports: 80 and 443 unless you say otherwise.
      allowed_networks: networks to accept although they aren't public, such as
        ``["10.1.2.0/24"]``. Every port in ``allowed_ports`` is open there.
      blocked_networks: networks to refuse although they are public.
      timeout: seconds for everything together: lookup, redirects and body.
      max_bytes: size of the answer, before and after it is unpacked.
      proxy: ``"http://user:password@proxy:3128"``. It is asked with CONNECT for
        the checked address, for http URLs too, and has to permit that.
      resolver: looks names up, instead of the operating system.
      ssl_context: for your own certificate authority. It has to verify.
    """

    def __init__(
        self,
        allowed_hosts: Iterable[str] | None = None,
        *,
        allowed_ports: Iterable[int] = (80, 443),
        allowed_networks: Iterable[str] = (),
        blocked_networks: Iterable[str] = (),
        timeout: float = 15.0,
        max_bytes: int = 5_000_000,
        max_redirects: int = 5,
        proxy: str | None = None,
        resolver: Resolver | None = None,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        if isinstance(allowed_hosts, str):
            raise TypeError("allowed_hosts must be a list of host names")
        self._hosts = None if allowed_hosts is None else frozenset(map(_host, allowed_hosts))
        self._ports = frozenset(allowed_ports)
        if not all(isinstance(port, int) and 0 < port < 65536 for port in self._ports):
            raise ValueError("allowed_ports must be numbers from 1 to 65535")
        if not (timeout > 0 and math.isfinite(timeout) and max_bytes > 0 and max_redirects >= 0):
            raise ValueError("timeout and max_bytes must be positive, max_redirects not negative")
        if ssl_context and not (ssl_context.check_hostname and ssl_context.verify_mode):
            raise ValueError("ssl_context must verify certificates and host names")
        self._allowed = _networks(allowed_networks)
        self._blocked = _networks(blocked_networks)
        self._timeout, self._max_bytes = timeout, max_bytes
        self._max_redirects = max_redirects
        self._proxy = urllib.parse.urlsplit(proxy) if proxy is not None else None
        if self._proxy and not (
            self._proxy.scheme == "http" and self._proxy.hostname and (self._proxy.port or 80)
        ):
            raise ValueError("proxy must look like 'http://proxy.example.com:3128'")
        self._resolver = resolver or _system_resolver
        self._ssl = ssl_context

    # ----- checking ----------------------------------------------------------

    def check(self, url: str) -> tuple[str, ...]:
        """The addresses ``url`` leads to, or :class:`UnsafeURLError`. See :func:`check_url`."""
        return self._addresses(_parse(url), _Deadline(self._timeout))

    def _addresses(self, target: _Target, deadline: _Deadline) -> tuple[str, ...]:
        if self._hosts is not None and target.host not in self._hosts:
            raise UnsafeURLError("the host isn't one of the allowed hosts")
        if target.port not in self._ports:
            raise UnsafeURLError(f"port {target.port} isn't one of the allowed ports")
        if ":" in target.host or _NUMBER.fullmatch(target.host.rpartition(".")[2]):
            found = [target.host]
        else:
            found = _in_time(lambda: list(self._resolver(target.host)), deadline)
        if not found:
            raise OSError(f"{target.host} has no address")
        return tuple(dict.fromkeys(self._checked(address) for address in found))

    def _checked(self, address: str) -> str:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            raise UnsafeURLError("the host leads to no valid address", str(address)) from None
        allowed = any(ip in network for network in self._allowed) or _is_public(ip)
        blocked = any(ip in network for network in self._blocked) or getattr(ip, "scope_id", None)
        if blocked or not allowed:
            raise UnsafeURLError("the host leads to an address that isn't public", str(address))
        return str(ip)

    # ----- fetching ----------------------------------------------------------

    def get(self, url: str, headers: Mapping[str, str] | None = None) -> FetchResult:
        """Fetch ``url``. ``headers`` go to its host only, not to where a redirect leads."""
        headers = {name.strip().title(): value for name, value in (headers or {}).items()}
        if refused := _OWN_HEADERS.intersection(headers):
            raise ValueError(f"these headers can't be set: {sorted(refused)}")
        deadline = _Deadline(self._timeout)
        target = _parse(url)
        addresses = self._addresses(target, deadline)
        for _ in range(self._max_redirects + 1):
            answer = self._ask(target, addresses, headers, deadline)
            if isinstance(answer, FetchResult):
                return answer
            try:
                following = _parse(urllib.parse.urljoin(target.url, answer))
                addresses = self._addresses(following, deadline)
            except ValueError as e:
                address = e.address if isinstance(e, UnsafeURLError) else None
                raise UnsafeURLError(f"refused a redirect: {e}", address) from None
            if following[:3] != target[:3]:
                headers = {}  # for good: the other host chooses what is asked next
            target = following
        raise UnsafeURLError(f"more than {self._max_redirects} redirects")

    async def aget(self, url: str, headers: Mapping[str, str] | None = None) -> FetchResult:
        """:meth:`get` in a thread."""
        return await asyncio.to_thread(self.get, url, headers)

    def _ask(
        self,
        target: _Target,
        addresses: tuple[str, ...],
        headers: Mapping[str, str],
        deadline: _Deadline,
    ) -> FetchResult | str:
        """One request. Returns the answer, or where a redirect leads."""
        sock = self._connect(target, addresses, deadline)
        try:
            connection = http.client.HTTPConnection(target.host, target.port)
            # Headers, and twice the body for the sizes of small chunks.
            wire = _Wire(sock, deadline, 2 * self._max_bytes + 1_000_000)
            connection.sock = wire  # type: ignore[assignment]
            connection.putrequest("GET", target.path, skip_host=True, skip_accept_encoding=True)
            fixed = {"Host": target.authority, "Accept-Encoding": "gzip", "Connection": "close"}
            for name, value in {**_DEFAULT_HEADERS, **headers, **fixed}.items():
                connection.putheader(name, value)
            connection.endheaders()
            response = connection.getresponse()
            location = response.getheader("Location")
            if response.status in _REDIRECTS and location:
                return _quoted(location.encode("latin-1"))  # that is how the bytes were read
            content = self._body(response)
            return FetchResult(target.url, response.status, response.headers, content)
        except (http.client.HTTPException, zlib.error) as e:
            raise OSError(f"{target.host} sent no valid answer ({type(e).__name__})") from e
        finally:
            sock.close()

    def _body(self, response: http.client.HTTPResponse) -> bytes:
        too_large = UnsafeURLError(f"the answer is larger than {self._max_bytes} bytes")
        if (response.length or 0) > self._max_bytes:
            raise too_large
        body = bytearray()
        while chunk := response.read(min(65536, self._max_bytes + 1 - len(body))):
            body += chunk
            if len(body) > self._max_bytes:
                raise too_large
        if response.length:  # http.client doesn't report this
            raise OSError("the answer ended early")
        encoding = response.getheader("Content-Encoding", "").strip().lower()
        if not body or encoding in ("", "identity"):
            return bytes(body)
        if encoding not in ("gzip", "x-gzip"):
            raise UnsafeURLError("the answer is packed in a way that wasn't asked for")
        unpacker = zlib.decompressobj(wbits=31)
        content = unpacker.decompress(body, self._max_bytes + 1)
        if len(content) > self._max_bytes:
            raise too_large
        if not unpacker.eof or unpacker.unused_data:
            raise OSError("the packed answer is incomplete, or has more behind it")
        return content

    def _connect(
        self, target: _Target, addresses: tuple[str, ...], deadline: _Deadline
    ) -> socket.socket:
        for i, address in enumerate(addresses):
            try:
                # An address that doesn't answer leaves time for the others.
                sock = self._open(address, target.port, deadline, len(addresses) - i)
                break
            except OSError as e:
                if i + 1 < len(addresses):
                    continue
                note = ""
                if self._proxy is None and any(
                    os.environ.get(name) or os.environ.get(name.lower())
                    for name in _PROXY_VARIABLES
                ):
                    note = (
                        " (proxy settings in the environment are ignored; pass proxy= to use one)"
                    )
                kind = TimeoutError if isinstance(e, TimeoutError) else OSError
                raise kind(f"can't connect to {target.host}: {e}{note}") from e
        if target.scheme == "http":
            return sock
        if self._ssl is None:
            self._ssl = ssl.create_default_context()
        try:
            sock.settimeout(deadline.left())
            return self._ssl.wrap_socket(sock, server_hostname=target.host)
        except BaseException:
            sock.close()
            raise

    def _open(self, address: str, port: int, deadline: _Deadline, share: int) -> socket.socket:
        if self._proxy is None:
            return socket.create_connection((address, port), deadline.left() / share)
        proxy = (str(self._proxy.hostname), self._proxy.port or 80)
        sock = socket.create_connection(proxy, deadline.left() / share)
        try:
            to = f"{_bracketed(address)}:{port}"
            request = f"CONNECT {to} HTTP/1.1\r\nHost: {to}\r\n"
            if self._proxy.username is not None:
                user = f"{self._proxy.username}:{self._proxy.password or ''}"
                token = base64.b64encode(urllib.parse.unquote(user).encode()).decode()
                request += f"Proxy-Authorization: Basic {token}\r\n"
            wire = _Wire(sock, deadline, 1_000_000)
            wire.sendall(f"{request}\r\n".encode("ascii"))
            answer = http.client.HTTPResponse(wire, method="CONNECT")  # type: ignore[arg-type]
            answer.begin()
            if answer.status != 200:
                raise OSError(f"the proxy answered {answer.status}")
            return sock
        except BaseException as e:
            sock.close()
            if isinstance(e, http.client.HTTPException):
                raise OSError(f"no valid answer from the proxy ({type(e).__name__})") from e
            raise


def _system_resolver(host: str) -> list[str]:
    return [str(found[4][0]) for found in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]


def _in_time(function: Callable[[], list[str]], deadline: _Deadline) -> list[str]:
    """Call ``function``, which has no time limit of its own."""
    results: queue.SimpleQueue[list[str] | Exception] = queue.SimpleQueue()

    def run() -> None:
        try:
            results.put(function())
        except Exception as e:
            results.put(e)

    threading.Thread(target=run, daemon=True).start()
    try:
        result = results.get(timeout=deadline.left())
    except queue.Empty:
        raise TimeoutError("the host name could not be looked up in time") from None
    if isinstance(result, Exception):
        raise result
    return result


def check_url(url: str, **options: Any) -> tuple[str, ...]:
    """Check a URL that something else will fetch, such as httpx or requests.

    Takes the options of :class:`SafeFetcher`. Returns the addresses the URL
    leads to right now, or raises :class:`UnsafeURLError`.

    This is weaker than :meth:`SafeFetcher.get`. The other client looks the name
    up again and may get another address: whoever owns the name can arrange
    that. It also follows redirects without asking, may use a proxy, and has its
    own limits, or none. At least turn its redirects off and check each one
    here. To close the gap, connect to one of the returned addresses.
    """
    return SafeFetcher(**options).check(url)


__all__ = ["FetchResult", "Resolver", "SafeFetcher", "UnsafeURLError", "check_url"]
