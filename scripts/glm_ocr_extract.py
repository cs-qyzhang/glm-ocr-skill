#!/usr/bin/env python3
"""
Call GLM OCR API for local files or remote links (PDF/PNG/JPG), then download
returned crop images and rewrite markdown image links to local paths.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List
import urllib.error
import urllib.parse
import urllib.request


DEFAULT_API_URL = "https://open.bigmodel.cn/api/paas/v4/layout_parsing"
LAYOUT_PARSING_PATH = "/api/paas/v4/layout_parsing"
SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}
IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".bmp",
    ".tif",
    ".tiff",
    ".svg",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract markdown from local files or links using GLM OCR API."
    )
    parser.add_argument(
        "input",
        help="Input local path or URL: PDF/PNG/JPG/JPEG",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        help="Output directory. Default: outputs/<input_stem>",
    )
    parser.add_argument("--api-key", help="GLM API key. If omitted, read from env/.env")
    parser.add_argument(
        "--env-file",
        help="Optional .env file path. Default: auto search in current/project directory",
    )
    parser.add_argument("--model", default="glm-ocr", help="Model name. Default: glm-ocr")
    parser.add_argument(
        "--api-url",
        default=None,
        help="GLM OCR API URL. If omitted, read GLM_OCR_API_URL/GLM_API_BASE_URL/env/.env",
    )
    parser.add_argument(
        "--timeout", type=int, default=120, help="HTTP timeout in seconds. Default: 120"
    )
    parser.add_argument(
        "--start-page-id",
        "--start-page",
        dest="start_page_id",
        type=int,
        help="Start page for PDF parsing (1-indexed, inclusive)",
    )
    parser.add_argument(
        "--end-page-id",
        "--end-page",
        dest="end_page_id",
        type=int,
        help="End page for PDF parsing (1-indexed, inclusive)",
    )
    parser.add_argument("--user-id", help="Optional user_id field for request")
    parser.add_argument(
        "--no-return-crop-images",
        dest="return_crop_images",
        action="store_false",
        help="Disable return_crop_images (enabled by default)",
    )
    parser.set_defaults(return_crop_images=True)
    return parser.parse_args()


def read_dotenv_value(dotenv_path: Path, key: str) -> str | None:
    if not dotenv_path.exists():
        return None
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() != key:
            continue
        value = v.strip().strip('"').strip("'")
        return value
    return None


def dotenv_candidates(env_file: str | None) -> List[Path]:
    candidates: List[Path] = []
    if env_file:
        candidates.append(Path(env_file).expanduser())
    candidates.append(Path.cwd() / ".env")
    candidates.append(Path(__file__).resolve().parent.parent / ".env")
    return candidates


def load_api_key(cli_key: str | None, env_file: str | None) -> str:
    if cli_key:
        return cli_key
    env_key = os.getenv("GLM_API_KEY")
    if env_key:
        return env_key

    seen = set()
    for candidate in dotenv_candidates(env_file):
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        value = read_dotenv_value(resolved, "GLM_API_KEY")
        if value:
            return value

    raise RuntimeError(
        "GLM_API_KEY not found. Provide --api-key or put GLM_API_KEY in env/.env."
    )


def build_api_url_from_base(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    return f"{base}{LAYOUT_PARSING_PATH}"


def load_api_url(cli_url: str | None, env_file: str | None) -> str:
    if cli_url:
        return cli_url

    env_full = os.getenv("GLM_OCR_API_URL")
    if env_full:
        return env_full
    env_base = os.getenv("GLM_API_BASE_URL")
    if env_base:
        return build_api_url_from_base(env_base)

    seen = set()
    for candidate in dotenv_candidates(env_file):
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        file_full = read_dotenv_value(resolved, "GLM_OCR_API_URL")
        if file_full:
            return file_full
        file_base = read_dotenv_value(resolved, "GLM_API_BASE_URL")
        if file_base:
            return build_api_url_from_base(file_base)

    return DEFAULT_API_URL


def encode_file_base64(path: Path) -> str:
    raw = path.read_bytes()
    return base64.b64encode(raw).decode("ascii")


def mime_type_for(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if mime:
        return mime
    if path.suffix.lower() == ".pdf":
        return "application/pdf"
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if path.suffix.lower() == ".png":
        return "image/png"
    return "application/octet-stream"


def is_http_url(value: str) -> bool:
    parsed = urllib.parse.urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def sanitize_stem(value: str) -> str:
    sanitized = re.sub(r"[^0-9A-Za-z._-]+", "_", value).strip("._")
    return sanitized or "remote_input"


def resolve_input_source(input_value: str) -> Dict[str, object]:
    if is_http_url(input_value):
        parsed = urllib.parse.urlparse(input_value)
        ext = Path(parsed.path).suffix.lower()
        if ext and ext not in SUPPORTED_EXTENSIONS:
            allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise RuntimeError(f"Unsupported URL extension: {ext}. Allowed: {allowed}")
        return {
            "kind": "url",
            "display": input_value,
            "value": input_value,
            "ext": ext,
        }

    local_path = Path(input_value).expanduser().resolve()
    if not local_path.exists():
        raise RuntimeError(f"Input file not found: {local_path}")
    ext = local_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise RuntimeError(f"Unsupported input type: {ext}. Allowed: {allowed}")
    return {
        "kind": "local",
        "display": str(local_path),
        "value": local_path,
        "ext": ext,
    }


def default_output_stem(source: Dict[str, object]) -> str:
    if source["kind"] == "local":
        return Path(str(source["value"])).stem

    parsed = urllib.parse.urlparse(str(source["value"]))
    path_stem = Path(parsed.path).stem
    if path_stem:
        return sanitize_stem(path_stem)
    if parsed.netloc:
        return sanitize_stem(parsed.netloc)
    return "remote_input"


def source_mime_hint(source: Dict[str, object]) -> str:
    if source["kind"] == "local":
        return mime_type_for(Path(str(source["value"])))
    ext = str(source.get("ext") or "").lower()
    if ext == ".pdf":
        return "application/pdf (url)"
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg (url)"
    if ext == ".png":
        return "image/png (url)"
    return "unknown (url)"


def call_glm_ocr(
    api_url: str, api_key: str, payload: Dict[str, object], timeout: int
) -> Dict[str, object]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        api_url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response_text = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"API network error: {exc}") from exc

    try:
        return json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON response: {response_text[:500]}") from exc


def get_markdown_from_response(response: Dict[str, object]) -> str:
    md_results = response.get("md_results")
    if isinstance(md_results, str):
        return md_results

    data = response.get("data")
    if isinstance(data, dict):
        nested_md = data.get("md_results")
        if isinstance(nested_md, str):
            return nested_md

    raise RuntimeError("No md_results found in API response.")


def extract_image_urls(markdown_text: str) -> List[str]:
    urls: List[str] = []

    md_pattern = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
    html_img_pattern = re.compile(r'<img\b[^>]*\bsrc=["\']([^"\']+)["\']', re.IGNORECASE)

    def normalize(candidate: str) -> str | None:
        token = candidate.strip()
        if token.startswith("<") and token.endswith(">"):
            token = token[1:-1].strip()
        if token.startswith(("http://", "https://")):
            return token
        return None

    for match in md_pattern.finditer(markdown_text):
        inner = match.group(1).strip()
        if " " in inner and not inner.startswith("<http"):
            inner = inner.split(" ", 1)[0]
        maybe_url = normalize(inner)
        if maybe_url:
            urls.append(maybe_url)

    for match in html_img_pattern.finditer(markdown_text):
        maybe_url = normalize(match.group(1))
        if maybe_url:
            urls.append(maybe_url)

    deduped: List[str] = []
    seen = set()
    for url in urls:
        if url in seen:
            continue
        seen.add(url)
        deduped.append(url)
    return deduped


def image_extension_from_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    ext = Path(parsed.path).suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return ext
    return ".png"


def download_file(url: str, output_path: Path, timeout: int) -> None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "glm-ocr-skill/1.0"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        output_path.write_bytes(response.read())


def rewrite_markdown_urls(markdown_text: str, replacements: Dict[str, str]) -> str:
    result = markdown_text
    for source, target in replacements.items():
        result = result.replace(source, target)
    return result


def build_payload(
    args: argparse.Namespace,
    file_value: str,
    include_pdf_page_window: bool,
) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "model": args.model,
        # file can be http(s) URL or data URI.
        "file": file_value,
        "return_crop_images": args.return_crop_images,
    }
    if include_pdf_page_window and args.start_page_id is not None:
        payload["start_page_id"] = args.start_page_id
    if include_pdf_page_window and args.end_page_id is not None:
        payload["end_page_id"] = args.end_page_id
    if args.user_id:
        payload["user_id"] = args.user_id
    return payload


def create_data_uri(path: Path) -> str:
    mime_type = mime_type_for(path)
    file_b64 = encode_file_base64(path)
    return f"data:{mime_type};base64,{file_b64}"


def page_number_from_png_name(path: Path) -> int:
    match = re.search(r"-(\d+)$", path.stem)
    if not match:
        return 0
    return int(match.group(1))


def convert_pdf_to_png_pages(
    pdf_path: Path,
    start_page_id: int | None,
    end_page_id: int | None,
    work_dir: Path,
) -> List[Path]:
    if not shutil.which("pdftoppm"):
        raise RuntimeError("pdftoppm not found. Install poppler to enable PDF fallback.")

    work_dir.mkdir(parents=True, exist_ok=True)
    output_prefix = work_dir / "page"
    cmd = ["pdftoppm", "-png"]
    if start_page_id is not None:
        cmd.extend(["-f", str(start_page_id)])
    if end_page_id is not None:
        cmd.extend(["-l", str(end_page_id)])
    cmd.extend([str(pdf_path), str(output_prefix)])

    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise RuntimeError(f"pdftoppm failed: {detail}") from exc

    png_files = sorted(
        work_dir.glob("page-*.png"),
        key=page_number_from_png_name,
    )
    if not png_files:
        raise RuntimeError("No PNG pages were generated from PDF.")
    return png_files


def ocr_one_file_value(
    args: argparse.Namespace,
    api_key: str,
    file_value: str,
    include_pdf_page_window: bool,
) -> tuple[Dict[str, object], str]:
    payload = build_payload(args, file_value, include_pdf_page_window=include_pdf_page_window)
    response = call_glm_ocr(args.api_url, api_key, payload, args.timeout)
    markdown = get_markdown_from_response(response)
    return response, markdown


def is_pdf_format_rejection(error: RuntimeError) -> bool:
    message = str(error)
    return '"code":"1214"' in message


def ocr_with_pdf_fallback(
    args: argparse.Namespace,
    api_key: str,
    source: Dict[str, object],
) -> tuple[Dict[str, object], str, str]:
    source_kind = str(source["kind"])
    source_value = source["value"]
    source_ext = str(source.get("ext") or "").lower()

    if source_kind == "local":
        local_path = Path(str(source_value))
        direct_file_value = create_data_uri(local_path)
    else:
        local_path = None
        direct_file_value = str(source_value)

    if source_ext != ".pdf":
        response, markdown = ocr_one_file_value(
            args,
            api_key,
            direct_file_value,
            include_pdf_page_window=False,
        )
        return response, markdown, "direct"

    try:
        response, markdown = ocr_one_file_value(
            args,
            api_key,
            direct_file_value,
            include_pdf_page_window=True,
        )
        return response, markdown, "direct"
    except RuntimeError as exc:
        if not is_pdf_format_rejection(exc):
            raise

    page_responses: List[Dict[str, object]] = []
    markdown_parts: List[str] = []
    with tempfile.TemporaryDirectory(prefix="glm_ocr_pdf_") as temp_dir:
        temp_dir_path = Path(temp_dir)
        if local_path is not None:
            pdf_path = local_path
        else:
            pdf_path = temp_dir_path / "remote_input.pdf"
            download_file(str(source_value), pdf_path, args.timeout)
        page_images = convert_pdf_to_png_pages(
            pdf_path,
            start_page_id=args.start_page_id,
            end_page_id=args.end_page_id,
            work_dir=temp_dir_path / "pages",
        )
        for page_image in page_images:
            page_number = page_number_from_png_name(page_image)
            response, page_markdown = ocr_one_file_value(
                args,
                api_key,
                create_data_uri(page_image),
                include_pdf_page_window=False,
            )
            page_responses.append(
                {
                    "page_id": page_number,
                    "response": response,
                }
            )
            markdown_parts.append(f"## Page {page_number}\n\n{page_markdown.strip()}")

    combined_response: Dict[str, object] = {
        "mode": "pdf_page_image_fallback",
        "source_file": str(source["display"]),
        "pages": page_responses,
    }
    combined_markdown = "\n\n".join(markdown_parts).strip() + "\n"
    return combined_response, combined_markdown, "pdf_page_image_fallback"


def main() -> int:
    args = parse_args()

    try:
        if args.start_page_id is not None and args.start_page_id < 1:
            raise RuntimeError("--start-page-id must be >= 1")
        if args.end_page_id is not None and args.end_page_id < 1:
            raise RuntimeError("--end-page-id must be >= 1")
        if (
            args.start_page_id is not None
            and args.end_page_id is not None
            and args.start_page_id > args.end_page_id
        ):
            raise RuntimeError("--start-page-id cannot be greater than --end-page-id")
        source = resolve_input_source(args.input)
        api_key = load_api_key(args.api_key, args.env_file)
        args.api_url = load_api_url(args.api_url, args.env_file)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        output_dir = (Path.cwd() / "outputs" / default_output_stem(source)).resolve()

    images_dir = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    mime_type = source_mime_hint(source)

    try:
        response, markdown, mode = ocr_with_pdf_fallback(args, api_key, source)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    (output_dir / "response.json").write_text(
        json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "result.raw.md").write_text(markdown, encoding="utf-8")

    image_urls = extract_image_urls(markdown)
    replacements: Dict[str, str] = {}
    failed_downloads: List[str] = []
    for idx, url in enumerate(image_urls, start=1):
        ext = image_extension_from_url(url)
        local_name = f"crop_{idx:03d}{ext}"
        local_path = images_dir / local_name
        try:
            download_file(url, local_path, args.timeout)
            replacements[url] = str(Path("images") / local_name)
        except Exception as exc:  # noqa: BLE001
            failed_downloads.append(f"{url}\t{exc}")

    local_markdown = rewrite_markdown_urls(markdown, replacements)
    (output_dir / "result.md").write_text(local_markdown, encoding="utf-8")

    if failed_downloads:
        (output_dir / "download_errors.log").write_text(
            "\n".join(failed_downloads), encoding="utf-8"
        )

    print(f"Input: {source['display']}")
    print(f"MIME: {mime_type}")
    print(f"API URL: {args.api_url}")
    print(f"OCR mode: {mode}")
    print(f"Output directory: {output_dir}")
    print(f"Saved response JSON: {output_dir / 'response.json'}")
    print(f"Saved raw markdown: {output_dir / 'result.raw.md'}")
    print(f"Saved local markdown: {output_dir / 'result.md'}")
    print(f"Found image URLs: {len(image_urls)}")
    print(f"Downloaded images: {len(replacements)}")
    if failed_downloads:
        print(f"Image download failures: {len(failed_downloads)}")
        print(f"See: {output_dir / 'download_errors.log'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
