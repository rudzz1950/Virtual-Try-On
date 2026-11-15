"""HD try-on backend for the Fitroom app.

A small FastAPI service that calls Google Vertex AI Virtual Try-On on behalf of
the app, so cloud credentials never ship inside the APK.

    POST /v1/tryon   multipart: person (jpeg/png), top (png, optional), bottom (png, optional)
                     header: Authorization: Bearer <APP_TOKEN>
                     -> image/png

Configuration (environment):
    GCP_PROJECT      Google Cloud project id (required)
    GCP_REGION       default us-central1
    APP_TOKENS       comma-separated tokens the app may use (required)
    MAX_UPLOAD_MB    default 8
    RATE_PER_MINUTE  per-token request limit, default 6

Credentials come from Application Default Credentials: the Cloud Run service
account in production, `gcloud auth application-default login` locally.
"""
import base64
import hmac
import io
import logging
import os
import time
from collections import defaultdict, deque

import google.auth
import httpx
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import Response
from google.auth.transport.requests import Request as AuthRequest
from PIL import Image, UnidentifiedImageError

MODEL = "virtual-try-on-preview-08-04"
PROJECT = os.environ.get("GCP_PROJECT", "")
REGION = os.environ.get("GCP_REGION", "us-central1")
TOKENS = [t.strip() for t in os.environ.get("APP_TOKENS", "").split(",") if t.strip()]
MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "8")) * 1024 * 1024
RATE = int(os.environ.get("RATE_PER_MINUTE", "6"))
MAX_SIDE = 2048

log = logging.getLogger("fitroom")
app = FastAPI(title="Fitroom HD try-on", docs_url=None, redoc_url=None)

_credentials = None
_recent: dict[str, deque] = defaultdict(deque)


def access_token() -> str:
    global _credentials
    if _credentials is None:
        _credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    if not _credentials.valid:
        _credentials.refresh(AuthRequest())
    return _credentials.token


def authorize(authorization: str = Header(default="")) -> str:
    token = authorization.removeprefix("Bearer ").strip()
    if not TOKENS or not any(hmac.compare_digest(token, t) for t in TOKENS):
        raise HTTPException(401, "invalid app token")
    window = _recent[token]
    now = time.monotonic()
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= RATE:
        raise HTTPException(429, "rate limit")
    window.append(now)
    return token


async def read_image(upload: UploadFile | None, flatten: bool) -> str | None:
    """Validates an upload and returns base64 JPEG/PNG for Vertex."""
    if upload is None:
        return None
    data = await upload.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"{upload.filename} is too large")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, f"{upload.filename} is not an image")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    if flatten or img.mode not in ("RGBA", "LA"):
        img.convert("RGB").save(buf, "JPEG", quality=92)
    else:
        # Garment cut-outs: composite onto white, as product photos usually are.
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.getchannel("A"))
        bg.save(buf, "JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


async def vertex_tryon(client: httpx.AsyncClient, person_b64: str, product_b64: str) -> str:
    url = (f"https://{REGION}-aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/{REGION}"
           f"/publishers/google/models/{MODEL}:predict")
    body = {
        "instances": [{
            "personImage": {"image": {"bytesBase64Encoded": person_b64}},
            "productImages": [{"image": {"bytesBase64Encoded": product_b64}}],
        }],
        "parameters": {"sampleCount": 1},
    }
    for attempt in range(3):
        resp = await client.post(url, json=body, headers={"Authorization": f"Bearer {access_token()}"})
        if resp.status_code in (429, 500, 503) and attempt < 2:
            await _sleep(2 ** attempt * 2)
            continue
        if resp.status_code != 200:
            log.warning("vertex error %s: %s", resp.status_code, resp.text[:500])
            raise HTTPException(502, "try-on model error")
        preds = resp.json().get("predictions") or []
        if not preds or "bytesBase64Encoded" not in preds[0]:
            raise HTTPException(422, "no image returned (the request may have been filtered)")
        return preds[0]["bytesBase64Encoded"]
    raise HTTPException(503, "try-on model busy")


async def _sleep(seconds: float):
    import asyncio
    await asyncio.sleep(seconds)


@app.get("/healthz")
def health():
    return {"ok": True, "configured": bool(PROJECT and TOKENS)}


@app.post("/v1/tryon")
async def tryon(
    person: UploadFile = File(...),
    top: UploadFile | None = File(None),
    bottom: UploadFile | None = File(None),
    _token: str = Depends(authorize),
):
    if not PROJECT:
        raise HTTPException(500, "server not configured")
    if top is None and bottom is None:
        raise HTTPException(400, "send a top and/or bottom")
    current = await read_image(person, flatten=True)
    garments = [g for g in (await read_image(top, False), await read_image(bottom, False)) if g]
    async with httpx.AsyncClient(timeout=120) as client:
        # The model dresses one garment per call; apply the top, then the bottom.
        for garment in garments:
            current = await vertex_tryon(client, current, garment)
    return Response(content=base64.b64decode(current), media_type="image/png")
