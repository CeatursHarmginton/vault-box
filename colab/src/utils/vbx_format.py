"""Self-contained VaultBox encrypted container (``.vbx``) format v1.

Standalone module (depends only on Python stdlib and ``cryptography``) so
both the VaultBox backend and standalone Colab workers share the exact same
binary format and key derivation rules.

Binary layout (v1):
    [0..64)   Fixed 64-byte prefix:
                magic[8]        = b"VBXENC01"
                version[2]      = uint16 (1)
                flags[2]        = uint16 (bit0=hidden_name, bit1=faststart)
                cipher_id[1]    = uint8  (1=AES-256-GCM, 2=ChaCha20-Poly1305)
                chunk_size[4]   = uint32 (default 524288 = 512 KiB)
                file_salt[16]   = random 16 bytes for HKDF header key
                header_nonce[12]= random 12 bytes for header AEAD
                enc_hdr_len[2]  = uint16 length of encrypted header (with 16B tag)
                reserved[17]    = zero-filled
    [64..64+enc_hdr_len)  AEAD-encrypted JSON header (contains fek_b64, orig_name,
                          orig_mime, media_kind, plaintext_size, created_at, file_uuid)
    [64+enc_hdr_len..]    Sequence of independent encrypted chunks of `chunk_size`
                          plaintext bytes (+ 16-byte AEAD tag per chunk).
"""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import secrets
import struct
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator, Sequence
from urllib.parse import quote

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

VBX_MAGIC = b"VBXENC01"
VBX_VERSION = 1
VBX_PREFIX_SIZE = 64
VBX_TAG_SIZE = 16
VBX_NONCE_SIZE = 12
VBX_DEFAULT_CHUNK_SIZE = 512 * 1024  # 512 KiB
VBX_MIN_CHUNK_SIZE = 64 * 1024       # 64 KiB
VBX_MAX_CHUNK_SIZE = 4 * 1024 * 1024 # 4 MiB

CIPHER_AES_256_GCM = 1
CIPHER_CHACHA20_POLY1305 = 2

FLAG_HIDDEN_NAME = 1 << 0
FLAG_FASTSTART = 1 << 1

_PREFIX_STRUCT = struct.Struct("<8sHHBI16s12sH17s")
assert _PREFIX_STRUCT.size == VBX_PREFIX_SIZE

_ROOT_KDF_SALT = b"VaultBox-DriveVault-v1-RootMasterKey"
_HEADER_HKDF_INFO = b"VBX1-HEADER-KEY"
_HEADER_AAD_PREFIX = b"VBX1HDR"
_CHUNK_NONCE_PREFIX = b"VBXC"
_CHUNK_AAD_PREFIX = b"VBX1"


class VbxFormatError(ValueError):
    """Raised when a file or buffer is not a valid VBX container."""


class VbxAuthError(ValueError):
    """Raised when the provided key/password cannot decrypt or verify a VBX container."""


@dataclass(frozen=True)
class VbxPrefix:
    version: int
    flags: int
    cipher_id: int
    chunk_size: int
    file_salt: bytes
    header_nonce: bytes
    enc_header_len: int

    @property
    def data_offset(self) -> int:
        return VBX_PREFIX_SIZE + self.enc_header_len

    @property
    def hidden_name(self) -> bool:
        return bool(self.flags & FLAG_HIDDEN_NAME)

    @property
    def faststart(self) -> bool:
        return bool(self.flags & FLAG_FASTSTART)


@dataclass(frozen=True)
class VbxHeader:
    prefix: VbxPrefix
    fek: bytes
    orig_name: str
    orig_mime: str
    media_kind: str
    plaintext_size: int
    created_at: int
    file_uuid: bytes

    @property
    def data_offset(self) -> int:
        return self.prefix.data_offset

    @property
    def chunk_count(self) -> int:
        if self.plaintext_size <= 0:
            return 0
        p = self.prefix.chunk_size
        return (self.plaintext_size + p - 1) // p

    @property
    def encrypted_total_size(self) -> int:
        if self.plaintext_size <= 0:
            return self.data_offset
        return self.data_offset + self.plaintext_size + (self.chunk_count * VBX_TAG_SIZE)

    def public_meta(self) -> dict[str, Any]:
        return {
            "version": self.prefix.version,
            "flags": self.prefix.flags,
            "hidden_name": self.prefix.hidden_name,
            "faststart": self.prefix.faststart,
            "cipher_id": self.prefix.cipher_id,
            "chunk_size": self.prefix.chunk_size,
            "orig_name": self.orig_name,
            "orig_mime": self.orig_mime,
            "media_kind": self.media_kind,
            "plaintext_size": self.plaintext_size,
            "encrypted_size": self.encrypted_total_size,
            "created_at": self.created_at,
            "file_uuid": uuid.UUID(bytes=self.file_uuid).hex,
        }


def is_vbx_magic(head: bytes) -> bool:
    return isinstance(head, (bytes, bytearray)) and len(head) >= len(VBX_MAGIC) and bytes(head[:8]) == VBX_MAGIC


def is_vbx_filename(name: str | None) -> bool:
    return str(name or "").strip().lower().endswith(".vbx")


def build_rfc5987_content_disposition(filename: str | None, disposition: str = "attachment") -> str:
    """Build a Latin-1-safe RFC 5987 Content-Disposition header supporting Unicode filenames."""
    raw_name = Path(str(filename or "download").replace("\r", "").replace("\n", "")).name or "download"
    ascii_chars: list[str] = []
    needs_utf8 = False
    for ch in raw_name:
        code = ord(ch)
        if 32 <= code <= 126 and ch not in {'"', "\\", ";"}:
            ascii_chars.append(ch)
        else:
            ascii_chars.append("_")
            if code > 126 or ch in {'"', "\\", ";"}:
                needs_utf8 = True
    ascii_fallback = "".join(ascii_chars).strip() or "download"
    if not needs_utf8 and ascii_fallback == raw_name:
        return f'{disposition}; filename="{ascii_fallback}"'
    encoded_utf8 = quote(raw_name.encode("utf-8"), safe="!#$&+-.^_`|~")
    return f"{disposition}; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded_utf8}"


def make_hidden_vbx_name(seed: str | None = None) -> str:
    token = secrets.token_hex(8)
    if seed:
        digest = hashlib.sha256(f"{seed}:{token}".encode("utf-8", errors="ignore")).hexdigest()[:16]
    else:
        digest = token
    return f"vb_{digest}.vbx"


def guess_media_kind(mime_type: str | None, filename: str | None = None) -> str:
    mime = str(mime_type or "").strip().lower()
    if mime.startswith("video/"):
        return "video"
    if mime.startswith("image/"):
        return "image"
    if mime.startswith("audio/"):
        return "audio"
    ext = Path(str(filename or "")).suffix.lower()
    if ext in {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts", ".mts", ".m2ts", ".flv", ".wmv", ".mpg", ".mpeg", ".3gp"}:
        return "video"
    if ext in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".avif", ".heic", ".heif", ".jxl", ".ico"}:
        return "image"
    if ext in {".mp3", ".flac", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".wma"}:
        return "audio"
    return "other"


def guess_mime_from_name(filename: str | None, fallback: str = "application/octet-stream") -> str:
    name = str(filename or "").strip()
    if not name:
        return fallback
    ext = Path(name).suffix.lower()
    overrides = {
        ".mkv": "video/x-matroska",
        ".webp": "image/webp",
        ".avif": "image/avif",
        ".heic": "image/heic",
        ".heif": "image/heif",
        ".m4v": "video/mp4",
        ".ts": "video/mp2t",
        ".mts": "video/mp2t",
        ".m2ts": "video/mp2t",
        ".flv": "video/x-flv",
        ".flac": "audio/flac",
        ".opus": "audio/opus",
    }
    if ext in overrides:
        return overrides[ext]
    guessed, _ = mimetypes.guess_type(name)
    return guessed or fallback


def derive_root_master_key(password: str) -> bytes:
    """Deterministically derive the 32-byte Root Master Key from user password.

    Deterministic root derivation lets any VaultBox instance (or Colab worker)
    open self-contained ``.vbx`` files using only the Master Password, while each
    file derives a unique per-file wrapping key via HKDF + random 16B ``file_salt``.
    """
    pw = str(password or "")
    if not pw:
        raise ValueError("Master password cannot be empty.")
    kdf = Scrypt(
        salt=_ROOT_KDF_SALT,
        length=32,
        n=2**14,
        r=8,
        p=1,
    )
    return kdf.derive(pw.encode("utf-8"))


def compute_key_verifier(root_master_key: bytes) -> str:
    """Compute a non-reversible verifier string to check Master Password on unlock."""
    digest = hashlib.sha256(b"VBX1-VERIFIER:" + root_master_key).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii")


def derive_header_key(root_master_key: bytes, file_salt: bytes) -> bytes:
    if len(root_master_key) != 32:
        raise ValueError("root_master_key must be 32 bytes.")
    if len(file_salt) != 16:
        raise ValueError("file_salt must be 16 bytes.")
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=file_salt,
        info=_HEADER_HKDF_INFO,
    )
    return hkdf.derive(root_master_key)


def _aead_for_cipher(cipher_id: int, key: bytes) -> AESGCM | ChaCha20Poly1305:
    if cipher_id == CIPHER_AES_256_GCM:
        return AESGCM(key)
    if cipher_id == CIPHER_CHACHA20_POLY1305:
        return ChaCha20Poly1305(key)
    raise VbxFormatError(f"Unsupported VBX cipher id: {cipher_id}")


def _prefix_aad(prefix_bytes: bytes) -> bytes:
    # Bind fixed header fields (magic..enc_hdr_len) so tampering with chunk_size/cipher_id fails AEAD.
    return _HEADER_AAD_PREFIX + prefix_bytes[:47]


def _chunk_nonce(chunk_index: int) -> bytes:
    return _CHUNK_NONCE_PREFIX + struct.pack(">Q", chunk_index)


def _chunk_aad(file_uuid: bytes, chunk_index: int) -> bytes:
    return _CHUNK_AAD_PREFIX + file_uuid + struct.pack(">Q", chunk_index)


def parse_vbx_prefix(raw: bytes) -> VbxPrefix:
    if len(raw) < VBX_PREFIX_SIZE:
        raise VbxFormatError("Buffer too short for VBX prefix.")
    magic, version, flags, cipher_id, chunk_size, file_salt, header_nonce, enc_hdr_len, _ = _PREFIX_STRUCT.unpack(
        raw[:VBX_PREFIX_SIZE]
    )
    if magic != VBX_MAGIC:
        raise VbxFormatError("Invalid VBX magic bytes.")
    if version != VBX_VERSION:
        raise VbxFormatError(f"Unsupported VBX version: {version}")
    if cipher_id not in (CIPHER_AES_256_GCM, CIPHER_CHACHA20_POLY1305):
        raise VbxFormatError(f"Unsupported VBX cipher: {cipher_id}")
    if not (VBX_MIN_CHUNK_SIZE <= chunk_size <= VBX_MAX_CHUNK_SIZE):
        raise VbxFormatError(f"Invalid VBX chunk size: {chunk_size}")
    if enc_hdr_len < VBX_TAG_SIZE + 2:
        raise VbxFormatError(f"Invalid VBX encrypted header length: {enc_hdr_len}")
    return VbxPrefix(
        version=version,
        flags=flags,
        cipher_id=cipher_id,
        chunk_size=chunk_size,
        file_salt=file_salt,
        header_nonce=header_nonce,
        enc_header_len=enc_hdr_len,
    )


def build_vbx_header_bytes(
    root_master_key: bytes,
    *,
    orig_name: str,
    orig_mime: str,
    plaintext_size: int,
    media_kind: str | None = None,
    cipher_id: int = CIPHER_AES_256_GCM,
    chunk_size: int = VBX_DEFAULT_CHUNK_SIZE,
    flags: int = 0,
    fek: bytes | None = None,
    file_uuid: bytes | None = None,
    created_at: int | None = None,
) -> tuple[bytes, VbxHeader]:
    if not (VBX_MIN_CHUNK_SIZE <= chunk_size <= VBX_MAX_CHUNK_SIZE):
        raise ValueError(f"chunk_size must be between {VBX_MIN_CHUNK_SIZE} and {VBX_MAX_CHUNK_SIZE}")
    fek_bytes = fek if fek is not None else secrets.token_bytes(32)
    if len(fek_bytes) != 32:
        raise ValueError("FEK must be 32 bytes.")
    uuid_bytes = file_uuid if file_uuid is not None else uuid.uuid4().bytes
    if len(uuid_bytes) != 16:
        raise ValueError("file_uuid must be 16 bytes.")
    created = int(created_at if created_at is not None else time.time())
    clean_name = Path(str(orig_name or "file.bin")).name or "file.bin"
    clean_mime = str(orig_mime or "").strip() or guess_mime_from_name(clean_name)
    kind = str(media_kind or "").strip() or guess_media_kind(clean_mime, clean_name)

    payload_dict = {
        "fek_b64": base64.b64encode(fek_bytes).decode("ascii"),
        "orig_name": clean_name,
        "orig_mime": clean_mime,
        "media_kind": kind,
        "plaintext_size": int(plaintext_size),
        "created_at": created,
        "file_uuid_b64": base64.b64encode(uuid_bytes).decode("ascii"),
    }
    payload_bytes = json.dumps(payload_dict, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    enc_hdr_len = len(payload_bytes) + VBX_TAG_SIZE
    if enc_hdr_len > 65535:
        raise ValueError("VBX header payload exceeds maximum 65535 bytes.")

    file_salt = secrets.token_bytes(16)
    header_nonce = secrets.token_bytes(VBX_NONCE_SIZE)
    prefix_bytes = _PREFIX_STRUCT.pack(
        VBX_MAGIC,
        VBX_VERSION,
        int(flags),
        int(cipher_id),
        int(chunk_size),
        file_salt,
        header_nonce,
        enc_hdr_len,
        b"\x00" * 17,
    )
    hk = derive_header_key(root_master_key, file_salt)
    enc_header = _aead_for_cipher(cipher_id, hk).encrypt(header_nonce, payload_bytes, _prefix_aad(prefix_bytes))
    if len(enc_header) != enc_hdr_len:
        raise RuntimeError("Unexpected encrypted header length mismatch.")

    prefix = parse_vbx_prefix(prefix_bytes)
    header_obj = VbxHeader(
        prefix=prefix,
        fek=fek_bytes,
        orig_name=clean_name,
        orig_mime=clean_mime,
        media_kind=kind,
        plaintext_size=int(plaintext_size),
        created_at=created,
        file_uuid=uuid_bytes,
    )
    return prefix_bytes + enc_header, header_obj


def parse_vbx_header(raw_header_bytes: bytes, root_master_key: bytes) -> VbxHeader:
    prefix = parse_vbx_prefix(raw_header_bytes)
    total_needed = prefix.data_offset
    if len(raw_header_bytes) < total_needed:
        raise VbxFormatError(f"Need {total_needed} bytes for VBX header, got {len(raw_header_bytes)}.")
    prefix_bytes = raw_header_bytes[:VBX_PREFIX_SIZE]
    enc_header = raw_header_bytes[VBX_PREFIX_SIZE:total_needed]
    hk = derive_header_key(root_master_key, prefix.file_salt)
    try:
        plain = _aead_for_cipher(prefix.cipher_id, hk).decrypt(prefix.header_nonce, enc_header, _prefix_aad(prefix_bytes))
    except InvalidTag as exc:
        raise VbxAuthError("Incorrect Master Password or corrupted VBX header.") from exc
    try:
        data = json.loads(plain.decode("utf-8"))
        fek = base64.b64decode(data["fek_b64"])
        file_uuid = base64.b64decode(data["file_uuid_b64"])
    except Exception as exc:
        raise VbxFormatError("Malformed VBX header JSON.") from exc
    if len(fek) != 32 or len(file_uuid) != 16:
        raise VbxFormatError("Invalid key or UUID length in VBX header.")
    orig_name = str(data.get("orig_name") or "file.bin")
    orig_mime = str(data.get("orig_mime") or "application/octet-stream")
    media_kind = str(data.get("media_kind") or guess_media_kind(orig_mime, orig_name))
    plaintext_size = int(data.get("plaintext_size") or 0)
    created_at = int(data.get("created_at") or 0)
    return VbxHeader(
        prefix=prefix,
        fek=fek,
        orig_name=orig_name,
        orig_mime=orig_mime,
        media_kind=media_kind,
        plaintext_size=plaintext_size,
        created_at=created_at,
        file_uuid=file_uuid,
    )


def rewrap_vbx_header(raw_header_bytes: bytes, old_rmk: bytes, new_rmk: bytes) -> bytes:
    """Re-encrypt only the VBX header with a new Root Master Key without touching chunks."""
    hdr = parse_vbx_header(raw_header_bytes, old_rmk)
    new_bytes, _ = build_vbx_header_bytes(
        new_rmk,
        orig_name=hdr.orig_name,
        orig_mime=hdr.orig_mime,
        plaintext_size=hdr.plaintext_size,
        media_kind=hdr.media_kind,
        cipher_id=hdr.prefix.cipher_id,
        chunk_size=hdr.prefix.chunk_size,
        flags=hdr.prefix.flags,
        fek=hdr.fek,
        file_uuid=hdr.file_uuid,
        created_at=hdr.created_at,
    )
    if len(new_bytes) != len(raw_header_bytes[: hdr.data_offset]):
        # Length stays identical since salt/nonce/cipher_id/JSON fields are unchanged
        raise VbxFormatError("Re-wrapped header size mismatch; cannot rewrap in-place.")
    return new_bytes


def encrypt_vbx_chunk(header: VbxHeader, chunk_index: int, plain_chunk: bytes) -> bytes:
    aead = _aead_for_cipher(header.prefix.cipher_id, header.fek)
    return aead.encrypt(_chunk_nonce(chunk_index), plain_chunk, _chunk_aad(header.file_uuid, chunk_index))


def decrypt_vbx_chunk(header: VbxHeader, chunk_index: int, enc_chunk: bytes) -> bytes:
    aead = _aead_for_cipher(header.prefix.cipher_id, header.fek)
    try:
        return aead.decrypt(_chunk_nonce(chunk_index), enc_chunk, _chunk_aad(header.file_uuid, chunk_index))
    except InvalidTag as exc:
        raise VbxAuthError(f"Decryption failed or tampered chunk at index {chunk_index}.") from exc


@dataclass(frozen=True)
class EncryptedRangePlan:
    plain_start: int
    plain_end: int
    first_chunk: int
    last_chunk: int
    enc_start: int
    enc_end: int
    chunk_size: int
    data_offset: int

    @property
    def enc_chunk_stride(self) -> int:
        return self.chunk_size + VBX_TAG_SIZE

    @property
    def first_chunk_trim_start(self) -> int:
        return self.plain_start - (self.first_chunk * self.chunk_size)

    @property
    def expected_plain_len(self) -> int:
        return max(0, self.plain_end - self.plain_start + 1)


def map_plaintext_range_to_encrypted(header: VbxHeader, start: int, end: int | None = None) -> EncryptedRangePlan:
    """Map a plaintext HTTP Range [start, end] (inclusive) onto encrypted container byte offsets."""
    total = header.plaintext_size
    if total <= 0:
        raise ValueError("Cannot map byte range on empty VBX file.")
    s = max(0, int(start))
    e = (total - 1) if end is None else min(int(end), total - 1)
    if s >= total or s > e:
        raise ValueError(f"Requested range {start}-{end} out of bounds for size {total}.")

    p = header.prefix.chunk_size
    stride = p + VBX_TAG_SIZE
    first_chunk = s // p
    last_chunk = e // p
    enc_total = header.encrypted_total_size
    enc_start = header.data_offset + (first_chunk * stride)
    enc_end = min(header.data_offset + ((last_chunk + 1) * stride) - 1, enc_total - 1)
    return EncryptedRangePlan(
        plain_start=s,
        plain_end=e,
        first_chunk=first_chunk,
        last_chunk=last_chunk,
        enc_start=enc_start,
        enc_end=enc_end,
        chunk_size=p,
        data_offset=header.data_offset,
    )


def iter_decrypted_range_from_encrypted_stream(
    header: VbxHeader,
    plan: EncryptedRangePlan,
    enc_chunks_iter: Iterator[bytes],
) -> Iterator[bytes]:
    """Consume arbitrary byte slices covering [plan.enc_start, plan.enc_end] and yield exact plaintext [plan.plain_start, plan.plain_end]."""
    buf = bytearray()
    chunk_idx = plan.first_chunk
    stride = plan.enc_chunk_stride
    last_plain_chunk_len = (header.plaintext_size - ((header.chunk_count - 1) * plan.chunk_size)) if header.chunk_count > 0 else 0
    last_enc_chunk_len = (last_plain_chunk_len + VBX_TAG_SIZE) if header.chunk_count > 0 else 0

    def _expected_enc_len(idx: int) -> int:
        if idx >= header.chunk_count - 1:
            return last_enc_chunk_len
        return stride

    emitted = 0
    target_total = plan.expected_plain_len

    for piece in enc_chunks_iter:
        if not piece:
            continue
        buf.extend(piece)
        while chunk_idx <= plan.last_chunk:
            need = _expected_enc_len(chunk_idx)
            if len(buf) < need:
                break
            enc_block = bytes(buf[:need])
            del buf[:need]
            plain_block = decrypt_vbx_chunk(header, chunk_idx, enc_block)
            trim_start = plan.first_chunk_trim_start if chunk_idx == plan.first_chunk else 0
            remaining = target_total - emitted
            slice_bytes = plain_block[trim_start : trim_start + remaining]
            if slice_bytes:
                emitted += len(slice_bytes)
                yield slice_bytes
            chunk_idx += 1

    if chunk_idx <= plan.last_chunk:
        raise VbxFormatError(f"Truncated VBX stream: expected chunk {chunk_idx}..{plan.last_chunk}.")


def read_vbx_header_from_file(path: str | Path, root_master_key: bytes) -> VbxHeader:
    return read_vbx_header_from_file_with_keys(path, [root_master_key])


def parse_vbx_header_with_keys(raw_header_bytes: bytes, candidate_keys: Sequence[bytes]) -> VbxHeader:
    if not candidate_keys:
        raise VbxAuthError("No decryption key available.")
    last_err: Exception | None = None
    for rmk in candidate_keys:
        try:
            return parse_vbx_header(raw_header_bytes, rmk)
        except VbxAuthError as exc:
            last_err = exc
    raise VbxAuthError("Incorrect Master Password or corrupted VBX header.") from last_err


def read_vbx_header_from_file_with_keys(path: str | Path, candidate_keys: Sequence[bytes]) -> VbxHeader:
    with open(path, "rb") as fh:
        prefix_bytes = fh.read(VBX_PREFIX_SIZE)
        prefix = parse_vbx_prefix(prefix_bytes)
        enc_hdr = fh.read(prefix.enc_header_len)
        return parse_vbx_header_with_keys(prefix_bytes + enc_hdr, candidate_keys)


def inspect_vbx_file_prefix(path: str | Path) -> VbxPrefix | None:
    try:
        with open(path, "rb") as fh:
            raw = fh.read(VBX_PREFIX_SIZE)
        if not is_vbx_magic(raw):
            return None
        return parse_vbx_prefix(raw)
    except Exception:
        return None


def encrypt_file_to_vbx(
    src_path: str | Path,
    dst_path: str | Path,
    root_master_key: bytes,
    *,
    orig_name: str | None = None,
    orig_mime: str | None = None,
    cipher_id: int = CIPHER_AES_256_GCM,
    chunk_size: int = VBX_DEFAULT_CHUNK_SIZE,
    hidden_name: bool = False,
    faststart: bool = False,
    progress_cb: Callable[[int, int], None] | None = None,
) -> VbxHeader:
    src = Path(src_path)
    dst = Path(dst_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source file not found: {src}")
    with open(src, "rb") as probe_fh:
        head = probe_fh.read(len(VBX_MAGIC))
    if is_vbx_magic(head):
        raise VbxFormatError("Source file is already encrypted (.vbx).")

    plaintext_size = src.stat().st_size
    resolved_name = Path(str(orig_name or src.name)).name or src.name
    resolved_mime = str(orig_mime or "").strip() or guess_mime_from_name(resolved_name)
    flags = (FLAG_HIDDEN_NAME if hidden_name else 0) | (FLAG_FASTSTART if faststart else 0)

    hdr_bytes, header = build_vbx_header_bytes(
        root_master_key,
        orig_name=resolved_name,
        orig_mime=resolved_mime,
        plaintext_size=plaintext_size,
        cipher_id=cipher_id,
        chunk_size=chunk_size,
        flags=flags,
    )

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    processed = 0
    try:
        with open(src, "rb") as fin, open(tmp_dst, "wb") as fout:
            fout.write(hdr_bytes)
            idx = 0
            while True:
                chunk = fin.read(chunk_size)
                if not chunk:
                    break
                fout.write(encrypt_vbx_chunk(header, idx, chunk))
                idx += 1
                processed += len(chunk)
                if progress_cb:
                    progress_cb(processed, plaintext_size)
        if plaintext_size == 0 and progress_cb:
            progress_cb(0, 0)
        os.replace(tmp_dst, dst)
    except Exception:
        try:
            tmp_dst.unlink(missing_ok=True)
        except Exception:
            pass
        raise
    return header


def decrypt_vbx_to_file(
    src_path: str | Path,
    dst_path: str | Path,
    root_master_key: bytes | Sequence[bytes],
    *,
    progress_cb: Callable[[int, int], None] | None = None,
) -> VbxHeader:
    src = Path(src_path)
    dst = Path(dst_path)
    if not src.is_file():
        raise FileNotFoundError(f"Encrypted file not found: {src}")

    keys: Sequence[bytes] = (
        [bytes(root_master_key)]
        if isinstance(root_master_key, (bytes, bytearray))
        else list(root_master_key)
    )
    header = read_vbx_header_from_file_with_keys(src, keys)
    actual_size = src.stat().st_size
    expected_size = header.encrypted_total_size
    if actual_size != expected_size:
        raise VbxFormatError(f"Corrupted VBX file size: expected {expected_size}, got {actual_size}.")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    written = 0
    try:
        with open(src, "rb") as fin, open(tmp_dst, "wb") as fout:
            fin.seek(header.data_offset)
            p = header.prefix.chunk_size
            total_chunks = header.chunk_count
            for idx in range(total_chunks):
                if idx == total_chunks - 1:
                    rem_plain = header.plaintext_size - (idx * p)
                    enc_len = rem_plain + VBX_TAG_SIZE
                else:
                    enc_len = p + VBX_TAG_SIZE
                enc_block = fin.read(enc_len)
                if len(enc_block) != enc_len:
                    raise VbxFormatError(f"Truncated VBX chunk {idx}.")
                plain_chunk = decrypt_vbx_chunk(header, idx, enc_block)
                fout.write(plain_chunk)
                written += len(plain_chunk)
                if progress_cb:
                    progress_cb(written, header.plaintext_size)
        if header.plaintext_size == 0 and progress_cb:
            progress_cb(0, 0)
        os.replace(tmp_dst, dst)
    except Exception:
        try:
            tmp_dst.unlink(missing_ok=True)
        except Exception:
            pass
        raise
    return header


def verify_vbx_file_integrity(path: str | Path, root_master_key: bytes | Sequence[bytes]) -> VbxHeader:
    """Quickly verify header, total size, first chunk, and last chunk AEAD tags."""
    src = Path(path)
    keys: Sequence[bytes] = (
        [bytes(root_master_key)]
        if isinstance(root_master_key, (bytes, bytearray))
        else list(root_master_key)
    )
    header = read_vbx_header_from_file_with_keys(src, keys)
    actual_size = src.stat().st_size
    if actual_size != header.encrypted_total_size:
        raise VbxFormatError(f"VBX size mismatch: expected {header.encrypted_total_size}, got {actual_size}.")
    if header.chunk_count > 0:
        p = header.prefix.chunk_size
        with open(src, "rb") as fh:
            # Verify first chunk
            fh.seek(header.data_offset)
            first_plain_len = min(p, header.plaintext_size)
            first_enc = fh.read(first_plain_len + VBX_TAG_SIZE)
            decrypt_vbx_chunk(header, 0, first_enc)
            # Verify last chunk if > 1
            if header.chunk_count > 1:
                last_idx = header.chunk_count - 1
                last_plain_len = header.plaintext_size - (last_idx * p)
                last_offset = header.data_offset + (last_idx * (p + VBX_TAG_SIZE))
                fh.seek(last_offset)
                last_enc = fh.read(last_plain_len + VBX_TAG_SIZE)
                decrypt_vbx_chunk(header, last_idx, last_enc)
    return header


def read_decrypted_bytes_from_file(
    path: str | Path,
    header: VbxHeader,
    start: int,
    end: int | None = None,
) -> Iterator[bytes]:
    """Yield decrypted bytes for inclusive plaintext range [start, end] from a local file."""
    if header.plaintext_size <= 0:
        return
    plan = map_plaintext_range_to_encrypted(header, start, end)

    def _enc_iter() -> Iterator[bytes]:
        remaining = plan.enc_end - plan.enc_start + 1
        with open(path, "rb") as fh:
            fh.seek(plan.enc_start)
            while remaining > 0:
                piece = fh.read(min(256 * 1024, remaining))
                if not piece:
                    break
                remaining -= len(piece)
                yield piece

    yield from iter_decrypted_range_from_encrypted_stream(header, plan, _enc_iter())
