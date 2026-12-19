"""SSH key automation and connection helpers for remote Slurm/COMPSs clusters."""

from __future__ import annotations

import os
import shlex
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import paramiko


DEFAULT_KEY_NAME = "id_ed25519_tensygrid"

# Persistent SSH connection pool keyed by (host, port, username)
_SSH_POOL_LOCK = threading.Lock()
_SSH_POOL: dict[tuple[str, int, str], paramiko.SSHClient] = {}


class _PooledSSHClient:
    """Wrapper around a pooled Paramiko SSHClient whose close() returns it to the pool."""

    def __init__(self, key: tuple[str, int, str], client: paramiko.SSHClient):
        self._key = key
        self._client = client

    def __getattr__(self, name: str):
        return getattr(self._client, name)

    def close(self) -> None:
        # Keep healthy connection alive in pool; evict only if dead
        transport = self._client.get_transport()
        if transport is None or not transport.is_active():
            with _SSH_POOL_LOCK:
                if _SSH_POOL.get(self._key) is self._client:
                    _SSH_POOL.pop(self._key, None)
            try:
                self._client.close()
            except Exception:
                pass


def evict_ssh_client(host: str, port: int, username: str) -> None:
    """Close and remove any cached SSH connection for (host, port, username)."""
    key = (host, int(port), username)
    with _SSH_POOL_LOCK:
        client = _SSH_POOL.pop(key, None)
    if client is not None:
        try:
            client.close()
        except Exception:
            pass


@dataclass
class ClusterConnectionConfig:
    host: str = "iocex.upc.edu"
    port: int = 1022
    username: str = ""
    partition: str = "all"


def _ssh_dir() -> Path:
    d = Path.home() / ".ssh"
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(d, 0o700)
    except OSError:
        pass
    return d


def find_local_private_keys() -> list[Path]:
    """Return candidate local SSH private keys in priority order."""
    ssh_dir = _ssh_dir()
    names = [
        DEFAULT_KEY_NAME,
        "id_ed25519",
        "id_ecdsa",
        "id_rsa",
    ]
    found: list[Path] = []
    for name in names:
        p = ssh_dir / name
        if p.exists() and p.is_file():
            found.append(p)
    return found


def _read_public_key(priv_path: Path) -> str:
    pub_path = Path(f"{priv_path}.pub")
    if pub_path.exists():
        return pub_path.read_text(encoding="utf-8").strip()
    # Derive public key from private key if .pub is missing
    for key_cls in (paramiko.Ed25519Key, paramiko.RSAKey, paramiko.ECDSAKey):
        try:
            k = key_cls.from_private_key_file(str(priv_path))
            return f"{k.get_name()} {k.get_base64()} tensygrid"
        except Exception:
            continue
    return ""


def get_or_create_local_key() -> tuple[Path, str]:
    """Return an existing local SSH key pair or generate a dedicated Ed25519 key."""
    existing = find_local_private_keys()
    if existing:
        priv = existing[0]
        pub = _read_public_key(priv)
        if pub:
            return priv, pub

    ssh_dir = _ssh_dir()
    priv = ssh_dir / DEFAULT_KEY_NAME
    pub_path = Path(f"{priv}.pub")

    # Prefer OpenSSH ssh-keygen so the generated key is 100% compatible with CLI ssh and COMPSs
    try:
        subprocess.run(
            [
                "ssh-keygen",
                "-t", "ed25519",
                "-N", "",
                "-C", "tensygrid-compss-gui",
                "-f", str(priv),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        # Pure-Python fallback via cryptography (bundled with paramiko)
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ed25519

        key = ed25519.Ed25519PrivateKey.generate()
        priv_bytes = key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.OpenSSH,
            encryption_algorithm=serialization.NoEncryption(),
        )
        pub_bytes = key.public_key().public_bytes(
            encoding=serialization.Encoding.OpenSSH,
            format=serialization.PublicFormat.OpenSSH,
        )
        priv.write_bytes(priv_bytes)
        pub_path.write_text(pub_bytes.decode("utf-8") + " tensygrid-compss-gui\n", encoding="utf-8")

    try:
        os.chmod(priv, 0o600)
        if pub_path.exists():
            os.chmod(pub_path, 0o644)
    except OSError:
        pass

    return priv, _read_public_key(priv)


def _save_host_key_to_known_hosts(host: str, port: int, client: paramiko.SSHClient) -> None:
    """Persist the remote server's host key into ~/.ssh/known_hosts."""
    transport = client.get_transport()
    if transport is None:
        return
    server_key = transport.get_remote_server_key()
    if server_key is None:
        return

    known_hosts_path = _ssh_dir() / "known_hosts"
    host_entry = f"[{host}]:{port}" if port != 22 else host
    try:
        hk = paramiko.HostKeys()
        if known_hosts_path.exists():
            hk.load(str(known_hosts_path))
        if not hk.check(host_entry, server_key):
            hk.add(host_entry, server_key.get_name(), server_key)
            hk.save(str(known_hosts_path))
    except Exception:
        pass


def open_ssh_client(
    host: str,
    port: int,
    username: str,
    password: Optional[str] = None,
    timeout: int = 12,
) -> paramiko.SSHClient:
    """Open an authenticated Paramiko SSH client (key-based connections are pooled with keepalive)."""
    if not host or not username:
        raise ValueError("Host and username are required")

    key = (host, int(port), username)
    if password is None:
        with _SSH_POOL_LOCK:
            cached = _SSH_POOL.get(key)
        if cached is not None:
            transport = cached.get_transport()
            if transport is not None and transport.is_active():
                return _PooledSSHClient(key, cached)  # type: ignore[return-value]
            evict_ssh_client(host, port, username)

    client = paramiko.SSHClient()
    try:
        client.load_system_host_keys()
    except Exception:
        pass
    known_hosts_path = _ssh_dir() / "known_hosts"
    if known_hosts_path.exists():
        try:
            client.load_host_keys(str(known_hosts_path))
        except Exception:
            pass
    # Reject unknown SSH host keys rather than blindly trusting them (prevents MITM
    # attacks, especially before password-based setup).
    client.set_missing_host_key_policy(paramiko.RejectPolicy())

    connect_kwargs: dict = {
        "hostname": host,
        "port": int(port),
        "username": username,
        "timeout": timeout,
        "banner_timeout": timeout,
        "auth_timeout": timeout,
    }

    if password is not None:
        connect_kwargs["password"] = password
        connect_kwargs["look_for_keys"] = False
        connect_kwargs["allow_agent"] = False
    else:
        keys = [str(k) for k in find_local_private_keys()]
        connect_kwargs["key_filename"] = keys if keys else None
        connect_kwargs["look_for_keys"] = True
        connect_kwargs["allow_agent"] = True

    try:
        client.connect(**connect_kwargs)
    except paramiko.SSHException as exc:
        if "not found in known_hosts" in str(exc).lower():
            raise paramiko.SSHException(
                f"Unknown SSH host key for {host}:{port}. Verify the server fingerprint "
                f"and add it to ~/.ssh/known_hosts first (e.g. run 'ssh {username}@{host}' in a terminal)."
            ) from exc
        raise

    if password is None:
        transport = client.get_transport()
        if transport is not None:
            transport.set_keepalive(20)
        duplicate_to_close = None
        with _SSH_POOL_LOCK:
            existing = _SSH_POOL.get(key)
            if existing is not None and existing is not client:
                ex_t = existing.get_transport()
                if ex_t is not None and ex_t.is_active():
                    # Another thread published a healthy client first; reuse it
                    # and close our duplicate instead of tearing down active I/O.
                    chosen = existing
                    duplicate_to_close = client
                else:
                    _SSH_POOL[key] = client
                    chosen = client
                    duplicate_to_close = existing
            else:
                _SSH_POOL[key] = client
                chosen = client
        if duplicate_to_close is not None:
            try:
                duplicate_to_close.close()
            except Exception:
                pass
        return _PooledSSHClient(key, chosen)  # type: ignore[return-value]

    return client


def run_remote_command(
    client: paramiko.SSHClient,
    command: str,
    timeout: int = 60,
) -> tuple[int, str, str]:
    """Execute a command over an open Paramiko SSHClient and return (rc, stdout, stderr)."""
    _, stdout, stderr = client.exec_command(command, timeout=timeout)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    rc = stdout.channel.recv_exit_status()
    return rc, out, err


def check_ssh_status(host: str, port: int, username: str) -> dict:
    """Check whether local SSH keys exist and passwordless login works."""
    keys = find_local_private_keys()
    has_key = len(keys) > 0
    key_path = str(keys[0]) if has_key else None
    public_key = _read_public_key(keys[0]) if has_key else ""

    if not username or not host:
        return {
            "has_local_key": has_key,
            "key_path": key_path,
            "public_key": public_key,
            "connected": False,
            "remote_home": None,
            "message": "Enter the cluster host and username.",
        }

    client = None
    try:
        client = open_ssh_client(host=host, port=port, username=username, timeout=10)
        rc, out, err = run_remote_command(client, "printf '%s' \"$HOME\"", timeout=10)
        remote_home = out.strip() if rc == 0 else None
        return {
            "has_local_key": has_key,
            "key_path": key_path,
            "public_key": public_key,
            "connected": True,
            "remote_home": remote_home,
            "message": f"Connected passwordlessly to {username}@{host}:{port}",
        }
    except paramiko.AuthenticationException:
        return {
            "has_local_key": has_key,
            "key_path": key_path,
            "public_key": public_key,
            "connected": False,
            "remote_home": None,
            "message": "SSH key is not authorized on the cluster yet. Click 'Auto-Setup SSH Key'.",
        }
    except Exception as exc:
        return {
            "has_local_key": has_key,
            "key_path": key_path,
            "public_key": public_key,
            "connected": False,
            "remote_home": None,
            "message": f"Could not connect to {host}:{port}: {exc}",
        }
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


def setup_ssh_key(host: str, port: int, username: str, password: str) -> dict:
    """Generate a local Ed25519 key if needed and install it on the cluster using a one-time password."""
    if not password:
        raise ValueError("Please provide your cluster password once to install the SSH key.")

    priv_path, pub_key = get_or_create_local_key()
    if not pub_key:
        raise RuntimeError(f"Could not read generated public key at {priv_path}.pub")

    client = None
    try:
        client = open_ssh_client(
            host=host,
            port=port,
            username=username,
            password=password,
            timeout=15,
        )
        quoted_key = shlex.quote(pub_key)
        install_cmd = (
            "mkdir -p ~/.ssh && chmod 700 ~/.ssh && "
            "touch ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && "
            f"grep -qxF {quoted_key} ~/.ssh/authorized_keys || printf '%s\\n' {quoted_key} >> ~/.ssh/authorized_keys"
        )
        rc, _, err = run_remote_command(client, install_cmd, timeout=15)
        if rc != 0:
            raise RuntimeError(f"Failed to install key into ~/.ssh/authorized_keys: {err.strip()}")
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    # Verify passwordless login immediately
    status = check_ssh_status(host=host, port=port, username=username)
    if not status["connected"]:
        raise RuntimeError(
            "Key was copied but passwordless verification failed: "
            + status["message"]
        )
    status["message"] = f"SSH key configured and verified for {username}@{host}:{port}."
    return status
