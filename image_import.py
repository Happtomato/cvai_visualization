"""Fetch a public raster image without following requests into the local network."""
import ipaddress
import socket
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from time import monotonic
from urllib.parse import quote, urljoin, urlsplit

MAX_IMAGE_BYTES = 10 * 1024 * 1024
IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif", "image/avif", "image/bmp"}
REDIRECTS = {301, 302, 303, 307, 308}


def public_addresses(host, port):
    addresses = []
    for *_, endpoint in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
        address = ipaddress.ip_address(endpoint[0])
        if not address.is_global or address.is_multicast:
            raise ValueError("Nur öffentlich erreichbare Bildlinks sind möglich.")
        if endpoint[0] not in addresses:
            addresses.append(endpoint[0])
    return addresses


def public_image(url):
    if not isinstance(url, str):
        raise ValueError("Gib einen direkten Bildlink ein.")
    deadline = monotonic() + 14

    for _ in range(4):
        if len(url) > 2048 or any(ord(char) < 33 or ord(char) == 127 for char in url):
            raise ValueError("Diese URL ist ungültig oder zu lang.")
        try:
            parsed = urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None:
                raise ValueError()
            secure = parsed.scheme == "https"
            port = 443 if secure else 80
            if parsed.port not in (None, port):
                raise ValueError()
            host = parsed.hostname.encode("idna").decode("ascii")
        except (ValueError, UnicodeError) as error:
            raise ValueError("Gib einen öffentlichen HTTP- oder HTTPS-Bildlink ein.") from error
        target = quote(parsed.path or "/", safe="/%:@!$&'()*+,;=-._~")
        if parsed.query:
            target += "?" + quote(parsed.query, safe="/%?:@!$&'()*+,;=-._~")

        try:
            addresses = public_addresses(host, port)
            connection_type = HTTPSConnection if secure else HTTPConnection
            response = None
            for address in addresses:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                connection = connection_type(host, port, timeout=min(4, remaining))
                # Connect to the already-validated address. HTTPS still verifies the original host.
                connection._create_connection = (
                    lambda _address, timeout, source_address, ip=address:
                    socket.create_connection((ip, port), timeout, source_address)
                )
                try:
                    connection.request("GET", target, headers={
                        "Accept": "image/png,image/jpeg,image/webp,image/gif,image/avif,image/bmp",
                        "User-Agent": "LatentLab/1.0",
                    })
                    response = connection.getresponse()
                    break
                except (OSError, HTTPException):
                    connection.close()
            if response is None:
                raise OSError()

            try:
                if response.status in REDIRECTS:
                    location = response.getheader("Location")
                    if not location:
                        raise ValueError("Der Bildlink leitet auf keine gültige Adresse weiter.")
                    url = urljoin(url, location)
                    continue
                if response.status != 200:
                    raise ValueError(f"Der Bildserver antwortet mit HTTP {response.status}.")
                content_type = response.headers.get_content_type()
                if content_type not in IMAGE_TYPES:
                    raise ValueError("Dieser Link liefert kein unterstütztes Bild. Verwende die direkte Bildadresse.")
                if response.length is not None and response.length > MAX_IMAGE_BYTES:
                    raise ValueError("Das Bild ist grösser als 10 MB.")

                content = bytearray()
                while True:
                    if monotonic() >= deadline:
                        raise TimeoutError()
                    chunk = response.read1(65536)
                    if not chunk:
                        break
                    content.extend(chunk)
                    if len(content) > MAX_IMAGE_BYTES:
                        raise ValueError("Das Bild ist grösser als 10 MB.")
                if not content:
                    raise ValueError("Der Bildserver hat eine leere Datei geliefert.")
                return content_type, content
            finally:
                response.close()
                connection.close()
        except (OSError, HTTPException) as error:
            raise ValueError("Der Bildserver war nicht erreichbar.") from error

    raise ValueError("Der Bildlink enthält zu viele Weiterleitungen.")
