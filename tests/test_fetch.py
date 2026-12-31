"""SafeFetcher: a URL that a model chose may only lead to the public internet."""

from __future__ import annotations

import contextlib
import gzip
import http.server
import ipaddress
import shutil
import socket
import ssl
import subprocess
import threading
import time
import tracemalloc
import zlib

import pytest

from soweak.fetch import SafeFetcher, UnsafeURLError, check_url

LOCAL = "127.0.0.1"


def fetcher(names=None, **options):
    """A fetcher whose DNS is a dict, and that may talk to the servers of these tests."""
    names = names or {}
    options.setdefault("allowed_networks", ["127.0.0.0/8"])
    options.setdefault("allowed_ports", range(1, 65536))
    return SafeFetcher(resolver=lambda host: names.get(host, [LOCAL]), **options)


class Server:
    """A local HTTP server. ``routes`` maps a path to what is written to the socket."""

    def __init__(self, routes, tls=None):
        self.requests = []
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                server.requests.append((self.path, dict(self.headers.items())))
                answer = routes.get(self.path, reply(404, b"no such page"))
                with contextlib.suppress(OSError):  # the client gave up, as it should
                    answer(self) if callable(answer) else self.wfile.write(answer)

            def log_message(self, *args):
                pass

        class Quiet(http.server.ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, *args):
                pass

        self.http = Quiet((LOCAL, 0), Handler)
        if tls:
            self.http.socket = tls.wrap_socket(self.http.socket, server_side=True)
        self.port = self.http.server_address[1]
        threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.http.shutdown()
        self.http.server_close()


def reply(status=200, body=b"", *headers, length=None):
    lines = [f"HTTP/1.1 {status} X", *headers]
    if length is not False:
        lines.append(f"Content-Length: {len(body) if length is None else length}")
    return "\r\n".join([*lines, "", ""]).encode("latin-1") + body


def redirect(to, status=302):
    return reply(status, b"", f"Location: {to}")


# --- addresses ---------------------------------------------------------------

NOT_PUBLIC = [
    "0.0.0.0",
    "0.1.2.3",
    "10.0.0.1",
    "10.255.255.255",
    "100.64.0.1",
    "100.100.100.200",
    "100.127.255.255",
    "127.0.0.1",
    "127.255.255.254",
    "168.63.129.16",
    "169.254.169.254",
    "169.254.170.2",
    "172.16.0.1",
    "172.31.255.255",
    "192.0.0.1",
    "192.0.0.9",
    "192.0.0.170",
    "192.0.0.192",
    "192.0.2.1",
    "192.88.99.1",
    "192.168.0.1",
    "198.18.0.1",
    "198.19.255.255",
    "198.51.100.1",
    "203.0.113.1",
    "224.0.0.1",
    "239.255.255.255",
    "240.0.0.1",
    "255.255.255.255",
    "::",
    "::1",
    "::7f00:1",
    "::ffff:127.0.0.1",
    "::ffff:8.8.8.8",
    "::ffff:0:127.0.0.1",
    "64:ff9b::7f00:1",
    "64:ff9b::8.8.8.8",
    "64:ff9b:1::1",
    "100::1",
    "100:0:0:1::1",
    "2001::1",
    "2001:2::1",
    "2001:10::1",
    "2001:20::1",
    "2001:db8::1",
    "2002:7f00:1::1",
    "2002:808:808::1",
    "3fff::1",
    "4000::1",
    "5f00::1",
    "fc00::1",
    "fd00:ec2::254",
    "fe80::1",
    "fec0::1",
    "ff02::1",
    "ff0e::1",
]
PUBLIC = [
    "1.1.1.1",
    "8.8.8.8",
    "9.255.255.255",
    "11.0.0.0",
    "100.63.255.255",
    "100.128.0.0",
    "126.255.255.255",
    "128.0.0.0",
    "168.63.129.15",
    "169.253.255.255",
    "169.255.0.0",
    "172.15.255.255",
    "172.32.0.0",
    "191.255.255.255",
    "192.0.1.0",
    "192.0.3.0",
    "192.167.255.255",
    "192.169.0.0",
    "198.17.255.255",
    "198.20.0.0",
    "203.0.114.0",
    "223.255.255.255",
    "2001:200::1",
    "2001:4860:4860::8888",
    "2003::1",
    "2606:4700:4700::1111",
    "2a00:1450:4001::1",
]


def in_url(address):
    return f"http://[{address}]/" if ":" in address else f"http://{address}/"


@pytest.mark.parametrize("address", NOT_PUBLIC)
def test_addresses_that_are_not_public_are_refused(address):
    with pytest.raises(UnsafeURLError):
        check_url(in_url(address))
    with pytest.raises(UnsafeURLError):
        check_url("http://example.com/", resolver=lambda host: [address])


@pytest.mark.parametrize("address", PUBLIC)
def test_public_addresses_are_accepted(address):
    assert check_url(in_url(address)) == (str(ipaddress.ip_address(address)),)
    assert check_url("http://example.com/", resolver=lambda host: [address])


def test_everything_that_this_python_calls_private_is_refused():
    """``ipaddress`` differs between Python releases, so the ranges are listed in soweak."""
    networks = [
        *ipaddress._IPv4Constants._private_networks,
        *ipaddress._IPv6Constants._private_networks,
        *ipaddress._IPv6Constants._reserved_networks,
        ipaddress._IPv4Constants._public_network,
        ipaddress._IPv4Constants._multicast_network,
        ipaddress._IPv6Constants._multicast_network,
        ipaddress._IPv6Constants._sitelocal_network,
    ]
    for network in networks:
        for address in (network[0], network[-1], network[network.num_addresses // 2]):
            with pytest.raises(UnsafeURLError):
                check_url(in_url(str(address)))


def test_one_address_that_is_not_public_refuses_the_name():
    with pytest.raises(UnsafeURLError):
        check_url("http://example.com/", resolver=lambda host: ["8.8.8.8", "10.0.0.1"])


@pytest.mark.parametrize("answer", [["fe80::1%en0"], ["2606:4700::1%en0"], ["nonsense"], [""]])
def test_an_answer_that_is_no_plain_address_is_refused(answer):
    with pytest.raises(UnsafeURLError):
        check_url("http://example.com/", resolver=lambda host: answer)


def test_a_name_without_an_address_is_an_error():
    with pytest.raises(OSError, match="example.com"):
        check_url("http://example.com/", resolver=lambda host: [])


def test_the_message_does_not_tell_the_model_the_internal_address():
    with pytest.raises(UnsafeURLError) as caught:
        check_url("http://wiki.corp/", resolver=lambda host: ["10.11.12.13"])
    assert "10.11.12.13" not in str(caught.value)
    assert caught.value.address == "10.11.12.13"


def test_networks_can_be_allowed_and_blocked():
    options = {"resolver": lambda host: ["10.1.2.3"], "allowed_networks": ["10.1.2.0/24"]}
    assert check_url("http://wiki.corp/", **options) == ("10.1.2.3",)
    with pytest.raises(UnsafeURLError):
        check_url("http://10.1.3.1/", **options)
    with pytest.raises(UnsafeURLError):
        check_url("http://[::ffff:10.1.2.3]/", **options)
    with pytest.raises(UnsafeURLError):
        check_url("http://wiki.corp/", **options, blocked_networks=["10.1.2.3/32"])
    with pytest.raises(UnsafeURLError):
        check_url("http://[2a00:1450::7]/", blocked_networks=["2a00:1450::/32"])


# --- URLs --------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://0x7f.1/",
        "http://0x7f000001/",
        "http://2130706433/",
        "http://127.1/",
        "http://0177.0.0.1/",
        "http://127.0.0.01/",
        "http://8.8.8.8.8/",
        "http://010.8.8.8/",
        "http://1.2.3/",
        "http://foo.0x/",
        "http://[::ffff:7f00:1]/",
        "http://[fe80::1%25en0]/",
        "http://[1.2.3.4]/",
        "http://①②⑦.⓪.⓪.①/",
        "http://127。0。0。1/",
        "http://evil。com/",
        "http://faß.de/",
        "http://exa\u200bmple.com/",
        "http://user@example.com/",
        "http://user:pw@example.com/",
        "http://good.com:80@example.com/",
        "http://@example.com/",
        "http://good.com\\@example.com/",
        "http://example.com\\.good.com/",
        "http://exam\tple.com/",
        "http://example.com/a b",
        "http://example.com/\r\nHost: x",
        " http://example.com/",
        "http://example.com/\n",
        "http://example%2ecom/",
        "http://example.com:/",
        "http://example.com:22/",
        "http://example.com:8080/",
        "http://example.com:99999/",
        "http://example.com:٨٠/",
        "http:example.com",
        "http:/example.com/",
        "http:///example.com/",
        "//example.com/",
        "example.com",
        "http://",
        "http://.example.com/",
        "http://example..com/",
        "http://example.com../",
        "http://[/",
        "file:///etc/passwd",
        "ftp://example.com/",
        "gopher://example.com/",
        "data:text/html,x",
        "jar:http://example.com!/",
        "",
        "http://" + "a" * 300 + ".com/",
        "http://example.com/" + "a" * 100_000,
        "http://example.com/\ud800",
        None,
        b"http://example.com/",
    ],
)
def test_unusual_urls_are_refused(url):
    with pytest.raises(UnsafeURLError):
        check_url(url, resolver=lambda host: ["8.8.8.8"])


@pytest.mark.parametrize(
    ("url", "host"),
    [
        ("http://example.com", "example.com"),
        ("HTTPS://Example.COM:443/x?y=1#z", "example.com"),
        ("https://example.com?q=a@b.com", "example.com"),
        ("https://example.com./", "example.com"),
        ("https://münchen.de/", "xn--mnchen-3ya.de"),
        ("https://de.wikipedia.org/wiki/München", "de.wikipedia.org"),
        ("https://my_bucket.example.com/", "my_bucket.example.com"),
        ("https://1.example.com/", "1.example.com"),
    ],
)
def test_ordinary_urls_are_looked_up(url, host):
    asked = []
    assert check_url(url, resolver=lambda name: asked.append(name) or ["8.8.8.8"]) == ("8.8.8.8",)
    assert asked == [host]


def test_only_allowed_hosts():
    options = {"allowed_hosts": ["Docs.example.com"], "resolver": lambda host: ["8.8.8.8"]}
    assert check_url("https://docs.example.com/x", **options)
    for host in ("example.com", "evil.docs.example.com", "docs.example.com.evil.com", "8.8.8.8"):
        with pytest.raises(UnsafeURLError):
            check_url(f"https://{host}/", **options)
    with pytest.raises(UnsafeURLError):  # an allowed name doesn't open the internal network
        check_url(
            "https://docs.example.com/",
            allowed_hosts=["docs.example.com"],
            resolver=lambda h: ["10.0.0.1"],
        )


@pytest.mark.parametrize(
    "options",
    [
        {"allowed_hosts": "example.com"},
        {"allowed_hosts": ["https://example.com"]},
        {"allowed_hosts": ["*.example.com"]},
        {"allowed_ports": [0]},
        {"allowed_networks": ["10.0.0.1/8"]},
        {"allowed_networks": "10.0.0.0/8"},
        {"timeout": 0},
        {"timeout": float("nan")},
        {"max_bytes": 0},
        {"max_redirects": -1},
        {"proxy": "https://proxy:1"},
        {"proxy": "proxy:3128"},
        {"proxy": "http://proxy:port"},
        {"ssl_context": ssl._create_unverified_context()},
    ],
)
def test_settings_that_would_not_work_are_errors(options):
    with pytest.raises((TypeError, ValueError)):
        SafeFetcher(**options)


# --- fetching ----------------------------------------------------------------


def test_get():
    page = reply(200, "Grüße".encode("latin-1"), "Content-Type: text/html; charset=ISO-8859-1")
    with Server({"/a%20b?q=%C3%BC": page}) as server:
        result = fetcher().get(f"http://example.com:{server.port}/a%20b?q=ü#frag")
    assert (result.status, result.text) == (200, "Grüße")
    assert result.url == f"http://example.com:{server.port}/a%20b?q=%C3%BC"
    assert result.headers["content-type"].startswith("text/html")
    _, headers = server.requests[0]
    assert headers["Host"] == f"example.com:{server.port}"
    assert "soweak" not in str(headers).lower()


def test_an_error_page_is_returned_with_its_status():
    with Server({}) as server:
        assert fetcher().get(f"http://example.com:{server.port}/x").status == 404


@pytest.mark.parametrize("charset", ["punycode", "idna", "zip", "nonsense", "utf-8"])
def test_only_ordinary_charsets_are_used(charset):
    page = reply(200, "ü".encode() * 50_000, f"Content-Type: text/html; charset={charset}")
    with Server({"/": page}) as server:
        result = fetcher().get(f"http://example.com:{server.port}/")
    started = time.process_time()
    assert result.text == "ü" * 50_000
    assert time.process_time() - started < 1


def test_the_checked_address_is_the_one_that_is_used(monkeypatch):
    """A name that changes its address after the check (DNS rebinding) has no effect."""
    answers = iter([[LOCAL], ["10.0.0.1"], ["10.0.0.1"]])
    asked = []
    real = socket.getaddrinfo
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda h, *a, **k: asked.append(h) or real(h, *a, **k)
    )
    with Server({"/": reply(200, b"ok")}) as server:
        fetch = SafeFetcher(
            resolver=lambda host: next(answers),
            allowed_networks=["127.0.0.0/8"],
            allowed_ports=[server.port],
        )
        assert fetch.get(f"http://rebind.example:{server.port}/").content == b"ok"
        assert set(asked) <= {LOCAL}
        with pytest.raises(UnsafeURLError):
            fetch.get(f"http://rebind.example:{server.port}/")


def test_the_system_resolver_is_checked_too():
    with Server({"/": reply(200, b"internal")}) as server, pytest.raises(UnsafeURLError):
        SafeFetcher(allowed_ports=[server.port]).get(f"http://localhost:{server.port}/")
    assert not server.requests


def test_the_next_address_is_tried():
    with Server({"/": reply(200, b"ok")}) as server:
        fetch = fetcher({"example.com": ["127.0.0.1", "127.0.0.1"]})
        assert fetch.get(f"http://example.com:{server.port}/").content == b"ok"
        fetch = fetcher(
            {"example.com": ["::1", "127.0.0.1"]}, allowed_networks=["::1/128", "127.0.0.0/8"]
        )
        assert fetch.get(f"http://example.com:{server.port}/").content == b"ok"


# --- redirects ---------------------------------------------------------------


@pytest.mark.parametrize(
    "location",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/",
        "http://internal.example/",
        "//10.0.0.1/",
        "http://0x7f.1/",
        "file:///etc/passwd",
        "http://user:pw@example.com/",
        "http://[",
    ],
)
@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_every_redirect_is_checked(location, status):
    fetch = fetcher({"internal.example": ["10.0.0.7"]})
    with (
        Server({"/": redirect(location, status)}) as server,
        pytest.raises(UnsafeURLError, match="redirect"),
    ):
        fetch.get(f"http://example.com:{server.port}/")
    assert len(server.requests) == 1


def test_a_redirect_has_to_stay_on_the_allowed_hosts():
    with (
        Server({}) as other,
        Server({"/": redirect(f"http://other.example:{other.port}/")}) as server,
        pytest.raises(UnsafeURLError, match="redirect"),
    ):
        fetcher(allowed_hosts=["example.com"]).get(f"http://example.com:{server.port}/")
    assert not other.requests


def test_relative_redirects():
    routes = {
        "/a/b": redirect("../c?x=1"),
        "/c?x=1": redirect("/d\xc3\xbc e"),
        "/d%C3%BC%20e": reply(200, b"end"),
    }
    with Server(routes) as server:
        result = fetcher().get(f"http://example.com:{server.port}/a/b")
    assert result.content == b"end"
    assert result.url.endswith("/d%C3%BC%20e")


def test_the_number_of_redirects_is_limited():
    with Server({"/": redirect("/")}) as server:
        with pytest.raises(UnsafeURLError, match="redirect"):
            fetcher(max_redirects=3).get(f"http://example.com:{server.port}/")
        assert len(server.requests) == 4
        with pytest.raises(UnsafeURLError, match="redirect"):
            fetcher(max_redirects=0).get(f"http://example.com:{server.port}/")


def test_headers_stay_with_the_host_they_were_given_for():
    secret = {"Authorization": "Bearer abc", "X-Api-Key": "k", "Cookie": "c=1"}
    routes = {"/": redirect("/same"), "/back": reply(200, b"ok")}
    with Server(routes) as server:
        routes["/same"] = redirect(f"http://other.example:{server.port}/other")
        routes["/other"] = redirect(f"http://example.com:{server.port}/back")
        fetcher().get(f"http://example.com:{server.port}/", headers=secret)
    sent = {path: [name for name in secret if name in headers] for path, headers in server.requests}
    assert sent == {"/": list(secret), "/same": list(secret), "/other": [], "/back": []}


@pytest.mark.parametrize(
    "headers",
    [
        {"Host": "internal"},
        {"content-length": "5"},
        {"Transfer-Encoding": "chunked"},
        {"Accept-Encoding": "br"},
        {"X": "a\r\nHost: internal"},
        {"X\r\nHost": "a"},
    ],
)
def test_headers_that_change_the_request_are_refused(headers):
    with Server({"/": reply(200, b"ok")}) as server, pytest.raises(ValueError):
        fetcher().get(f"http://example.com:{server.port}/", headers=headers)
    assert not server.requests


# --- size and time -----------------------------------------------------------


def chunked(*chunks, end=b"0\r\n\r\n"):
    body = b"".join(b"%x\r\n%s\r\n" % (len(c), c) for c in chunks)
    return reply(200, body + end, "Transfer-Encoding: chunked", length=False)


@pytest.mark.parametrize(
    "answer",
    [
        reply(200, b"x" * 1001),
        reply(200, b"", length=10**12),
        reply(200, b"x" * 1001, length=False),
        chunked(b"x" * 600, b"x" * 600),
        reply(200, gzip.compress(b"\0" * 50_000_000), "Content-Encoding: gzip"),
        reply(200, gzip.compress(b"x" * 1001), "Content-Encoding: GZIP"),
        reply(200, gzip.compress(gzip.compress(b"")), "Content-Encoding: gzip, gzip"),
        reply(200, b"x", "Content-Encoding: br"),
        reply(200, zlib.compress(b"x"), "Content-Encoding: deflate"),
    ],
)
def test_large_answers_are_refused(answer):
    with Server({"/": answer}) as server, pytest.raises(UnsafeURLError):
        fetcher(max_bytes=1000).get(f"http://example.com:{server.port}/")


def test_a_packed_answer_is_not_unpacked_completely():
    bomb = reply(200, gzip.compress(b"\0" * 50_000_000), "Content-Encoding: gzip")
    with Server({"/": bomb}) as server:
        tracemalloc.start()
        try:
            with pytest.raises(UnsafeURLError):
                fetcher(max_bytes=100_000).get(f"http://example.com:{server.port}/")
            assert tracemalloc.get_traced_memory()[1] < 10_000_000
        finally:
            tracemalloc.stop()


@pytest.mark.parametrize(
    "answer",
    [
        reply(200, b"x" * 1000),
        reply(200, b"x" * 1000, length=False),
        chunked(b"x" * 600, b"x" * 400),
        reply(200, gzip.compress(b"x" * 1000), "Content-Encoding: gzip"),
    ],
)
def test_an_answer_of_exactly_the_limit_is_complete(answer):
    with Server({"/": answer}) as server:
        got = fetcher(max_bytes=1000).get(f"http://example.com:{server.port}/")
    assert got.content == b"x" * 1000


@pytest.mark.parametrize(
    "answer",
    [
        reply(200, b"half", length=100),
        chunked(b"half", end=b""),
        reply(200, gzip.compress(b"x" * 100)[:-9], "Content-Encoding: gzip"),
        reply(200, gzip.compress(b"x") + gzip.compress(b"y"), "Content-Encoding: gzip"),
        reply(200, b"no gzip", "Content-Encoding: gzip"),
        b"SSH-2.0-OpenSSH\r\n",
        b"",
    ],
)
def test_an_incomplete_answer_is_an_error(answer):
    with Server({"/": answer}) as server, pytest.raises(OSError):
        fetcher().get(f"http://example.com:{server.port}/")


def drip(before, unit=b"x", every=0.05):
    def write(handler):
        handler.wfile.write(before)
        for _ in range(200):
            handler.wfile.write(unit)
            handler.wfile.flush()
            time.sleep(every)

    return write


@pytest.mark.parametrize(
    "answer",
    [
        drip(b""),
        drip(b"HTTP/1.1 200 X\r\nX-A: "),
        drip(b"HTTP/1.1 200 X\r\nContent-Length: 1000\r\n\r\n"),
        drip(b"HTTP/1.1 200 X\r\nTransfer-Encoding: chunked\r\n\r\n", b"1\r\nx\r\n"),
        drip(b"", b"HTTP/1.1 100 Continue\r\n\r\n"),
        redirect("/"),
    ],
    ids=["status", "header", "body", "chunks", "continue", "redirects"],
)
def test_the_time_limit_is_for_everything_together(answer):
    if not callable(answer):
        instant = answer
        answer = lambda handler: time.sleep(0.1) or handler.wfile.write(instant)  # noqa: E731
    with Server({"/": answer}) as server:
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            fetcher(timeout=0.4, max_redirects=100).get(f"http://example.com:{server.port}/")
        assert time.monotonic() - started < 3


def test_the_time_limit_includes_the_lookup():
    release = threading.Event()
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        SafeFetcher(resolver=lambda host: release.wait(20) and [], timeout=0.2).get(
            "http://a.example/"
        )
    release.set()
    assert time.monotonic() - started < 3


def test_endless_headers_end():
    def write(handler):
        for _ in range(100_000):
            handler.wfile.write(b"HTTP/1.1 100 Continue\r\nX: " + b"a" * 60_000 + b"\r\n\r\n")

    with Server({"/": write}) as server, pytest.raises(UnsafeURLError):
        fetcher(max_bytes=1000).get(f"http://example.com:{server.port}/")


# --- proxies -----------------------------------------------------------------


class Proxy:
    """Records CONNECT requests and connects to where they say."""

    def __init__(self, answer=b"HTTP/1.1 200 OK\r\n\r\n"):
        self.asked = []
        self.socket = socket.create_server((LOCAL, 0))
        self.port = self.socket.getsockname()[1]
        self.answer = answer
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                client, _ = self.socket.accept()
            except OSError:
                return
            request = b""
            while b"\r\n\r\n" not in request:
                request += client.recv(4096)
            self.asked.append(request.decode())
            client.sendall(self.answer)
            if b" 200 " in self.answer:
                host, _, port = request.split()[1].decode().rpartition(":")
                upstream = socket.create_connection((host.strip("[]"), int(port)))
                threading.Thread(target=self._tunnel, args=(client, upstream), daemon=True).start()
            else:
                client.close()

    def _tunnel(self, client, upstream):
        with client, upstream:
            back = threading.Thread(target=self._pump, args=(upstream, client), daemon=True)
            back.start()
            self._pump(client, upstream)
            back.join()

    @staticmethod
    def _pump(source, sink):
        try:
            while data := source.recv(65536):
                sink.sendall(data)
            sink.shutdown(socket.SHUT_WR)
        except OSError:
            pass


@pytest.mark.parametrize("name", ["HTTP_PROXY", "http_proxy", "ALL_PROXY"])
def test_proxy_variables_are_ignored(name, monkeypatch):
    proxy = Proxy()
    monkeypatch.setenv(name, f"http://{LOCAL}:{proxy.port}")
    with Server({"/": reply(200, b"direct")}) as server:
        assert fetcher().get(f"http://example.com:{server.port}/").content == b"direct"
        port = server.port
    assert not proxy.asked
    with pytest.raises(OSError, match="proxy="):  # it says so when it may be the reason
        fetcher().get(f"http://example.com:{port}/")


def test_a_proxy_gets_the_checked_address():
    proxy = Proxy()
    with Server({"/": reply(200, b"ok")}) as server:
        fetch = fetcher(proxy=f"http://us%40er:pw@{LOCAL}:{proxy.port}")
        assert fetch.get(f"http://example.com:{server.port}/").content == b"ok"
        with pytest.raises(UnsafeURLError):
            fetch.get("http://10.0.0.1/")
    assert len(proxy.asked) == 1
    assert proxy.asked[0].startswith(f"CONNECT {LOCAL}:{server.port} HTTP/1.1\r\n")
    assert "Proxy-Authorization: Basic dXNAZXI6cHc=\r\n" in proxy.asked[0]
    assert "Proxy-Authorization" not in str(server.requests)


def test_a_proxy_that_refuses_is_an_error():
    proxy = Proxy(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
    with pytest.raises(OSError, match="403"):
        fetcher(proxy=f"http://{LOCAL}:{proxy.port}").get("http://example.com/")


# --- TLS ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def certificate(tmp_path_factory):
    """A certificate for good.example, made here so that no key is in the repository."""
    if shutil.which("openssl") is None:
        pytest.skip("needs the openssl command")
    folder = tmp_path_factory.mktemp("tls")
    (folder / "cnf").write_text(
        "[req]\ndistinguished_name=dn\nx509_extensions=ext\nprompt=no\n"
        "[dn]\nCN=good.example\n"
        "[ext]\nsubjectAltName=DNS:good.example\nbasicConstraints=critical,CA:TRUE\n"
    )
    command = "openssl req -x509 -newkey rsa:2048 -nodes -days 2 -config cnf -keyout key -out crt"
    subprocess.run(command.split(), cwd=folder, check=True, capture_output=True)
    return folder


@pytest.fixture
def tls_server(certificate):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate / "crt", certificate / "key")
    names = []
    context.sni_callback = lambda sock, name, ctx: names.append(name)
    with Server({"/": reply(200, b"secret")}, tls=context) as server:
        server.names = names
        yield server


def test_tls_checks_the_name_in_the_url(certificate, tls_server):
    trust = ssl.create_default_context(cafile=str(certificate / "crt"))
    fetch = fetcher(ssl_context=trust)
    assert fetch.get(f"https://good.example:{tls_server.port}/").content == b"secret"
    assert tls_server.names == ["good.example"]
    assert tls_server.requests[0][1]["Host"] == f"good.example:{tls_server.port}"
    with pytest.raises(ssl.SSLCertVerificationError):
        fetch.get(f"https://bad.example:{tls_server.port}/")
    with pytest.raises(ssl.SSLCertVerificationError):  # the address is not the name
        fetch.get(f"https://{LOCAL}:{tls_server.port}/")
    assert len(tls_server.requests) == 1


def test_tls_does_not_trust_unknown_certificates(tls_server):
    with pytest.raises(ssl.SSLCertVerificationError):
        fetcher().get(f"https://good.example:{tls_server.port}/")


def test_tls_through_a_proxy(certificate, tls_server):
    proxy = Proxy()
    trust = ssl.create_default_context(cafile=str(certificate / "crt"))
    fetch = fetcher(ssl_context=trust, proxy=f"http://{LOCAL}:{proxy.port}")
    assert fetch.get(f"https://good.example:{tls_server.port}/").content == b"secret"
    with pytest.raises(ssl.SSLCertVerificationError):
        fetch.get(f"https://bad.example:{tls_server.port}/")


def test_the_time_limit_includes_the_handshake():
    with socket.create_server((LOCAL, 0)) as silent:
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            fetcher(timeout=0.3).get(f"https://good.example:{silent.getsockname()[1]}/")
    assert time.monotonic() - started < 3


async def test_aget():
    with Server({"/": reply(200, b"ok")}) as server:
        assert (await fetcher().aget(f"http://example.com:{server.port}/")).content == b"ok"
