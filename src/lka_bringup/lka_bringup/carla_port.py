"""Automatic CARLA RPC and Traffic Manager port detection helper.

Pure stdlib (zero rclpy/carla dependency) so both ROS 2 launch files and nodes
can share one deterministic port discovery routine.
"""

from __future__ import annotations

import os
import re
import socket
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

DEFAULT_CANDIDATE_PORTS: Tuple[int, ...] = (2000, 2002, 2004, 2006, 2008, 2010, 3000, 3002, 4000, 5000)


def _is_tcp_open(host: str, port: int, timeout_s: float = 0.15) -> bool:
    if not (1 <= int(port) <= 65535):
        return False
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def _is_carla_pair_open(host: str, port: int, timeout_s: float = 0.15) -> bool:
    """CARLA listens on RPC port P and streaming port P+1."""
    return _is_tcp_open(host, port, timeout_s) and _is_tcp_open(host, port + 1, timeout_s)


def _is_local_host(host: str) -> bool:
    return host.lower() in ("localhost", "127.0.0.1", "0.0.0.0", "::1")


def _discover_ports_from_proc() -> List[int]:
    """Read running CARLA server command lines from /proc for -carla-rpc-port/-carla-port."""
    found: List[int] = []
    proc = Path("/proc")
    if not proc.is_dir():
        return found

    port_re = re.compile(r"-carla-(?:rpc-)?port[=\s]+(\d+)")
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if b"CarlaUE4" not in raw and b"Carla-" not in raw:
            continue
        cmd = raw.replace(b"\x00", b" ").decode("utf-8", errors="ignore")
        match = port_re.search(cmd)
        if match:
            p = int(match.group(1))
            if 1 <= p <= 65534 and p not in found:
                found.append(p)
        elif 2000 not in found:
            found.append(2000)
    return found


def detect_carla_port(
    host: str = "localhost",
    preferred_port: int = 0,
    candidate_ports: Optional[Iterable[int]] = None,
    timeout_s: float = 0.15,
    fallback_port: int = 2000,
) -> int:
    """Return the active CARLA RPC port using explicit override -> env -> /proc -> TCP scan.

    Checks both port P and P+1 (CARLA RPC + streaming pair) to avoid false positives.
    """
    if int(preferred_port) > 0:
        return int(preferred_port)

    env_port = os.environ.get("CARLA_PORT", "").strip()
    if env_port.isdigit() and int(env_port) > 0:
        return int(env_port)

    ordered: List[int] = []
    if _is_local_host(host):
        ordered.extend(_discover_ports_from_proc())

    for p in candidate_ports or DEFAULT_CANDIDATE_PORTS:
        pi = int(p)
        if pi not in ordered:
            ordered.append(pi)

    # First pass: strict CARLA RPC + streaming pair check
    for p in ordered:
        if _is_carla_pair_open(host, p, timeout_s=timeout_s):
            return p

    # Second pass: fallback if streaming port isn't ready yet during startup
    for p in ordered:
        if _is_tcp_open(host, p, timeout_s=timeout_s):
            return p

    return int(fallback_port)


def detect_tm_port(preferred_port: int = 0, start_port: int = 8000, max_tries: int = 20) -> int:
    """Return an explicit or free local TCP port for CARLA Traffic Manager."""
    if int(preferred_port) > 0:
        return int(preferred_port)

    env_tm = os.environ.get("CARLA_TM_PORT", "").strip()
    if env_tm.isdigit() and int(env_tm) > 0:
        return int(env_tm)

    for offset in range(max_tries):
        port = int(start_port) + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return int(start_port)
