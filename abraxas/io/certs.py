"""Self-signed TLS certificate for the LAN stream server (Milestone 5.2).

Phone browsers expose ``DeviceMotionEvent`` and ``navigator.geolocation`` only in secure contexts, so the
server speaks HTTPS/WSS. Offline-first: a self-signed EC P-256 certificate, 30-day validity, SAN =
``localhost``, ``127.0.0.1`` and the detected LAN IPv4 addresses. Files go to ``certs/`` (gitignored).
LAN addresses come from the local resolver only; nothing is sent on the network.
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import os
import socket
from pathlib import Path

CERT_NAME = "server.crt"
KEY_NAME = "server.key"
VALID_DAYS = 30


def lan_ipv4() -> list[str]:
    """Non-loopback, non-link-local IPv4 addresses of this host (local lookup only)."""
    ips: set[str] = set()
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
    except OSError:
        infos = []
    for info in infos:
        ip = info[4][0]
        a = ipaddress.ip_address(ip)
        if not (a.is_loopback or a.is_link_local or a.is_unspecified):
            ips.add(ip)
    return sorted(ips, key=lambda s: (not ipaddress.ip_address(s).is_private, s))


def generate_cert(cert_dir: str | Path, extra_ips: list[str] | None = None, days: int = VALID_DAYS,
                  now: dt.datetime | None = None) -> tuple[Path, Path]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    d = Path(cert_dir)
    d.mkdir(parents=True, exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    now = now or dt.datetime.now(dt.UTC)
    ips = ["127.0.0.1", *lan_ipv4(), *(extra_ips or [])]
    san = [x509.DNSName("localhost")] + [x509.IPAddress(ipaddress.ip_address(i)) for i in dict.fromkeys(ips)]
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Abraxas DR local stream server")])
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(minutes=5)).not_valid_after(now + dt.timedelta(days=days))
            .add_extension(x509.SubjectAlternativeName(san), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(key, hashes.SHA256()))
    kp, cp = d / KEY_NAME, d / CERT_NAME
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(kp, flags, 0o600)  # owner-only where the OS supports POSIX modes
    with os.fdopen(fd, "wb") as fh:
        fh.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                   serialization.NoEncryption()))
    os.chmod(kp, 0o600)
    cp.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cp, kp


def ensure_cert(cert_dir: str | Path) -> tuple[Path, Path]:
    """Reuse a still-valid certificate that covers the current LAN addresses, else generate a new one."""
    from cryptography import x509

    d = Path(cert_dir)
    cp, kp = d / CERT_NAME, d / KEY_NAME
    if cp.exists() and kp.exists():
        cert = x509.load_pem_x509_certificate(cp.read_bytes())
        left = cert.not_valid_after_utc - dt.datetime.now(dt.UTC)
        have = {str(i) for i in cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
                .get_values_for_type(x509.IPAddress)}
        if left > dt.timedelta(days=1) and set(lan_ipv4()) <= have:
            return cp, kp
    return generate_cert(d)
