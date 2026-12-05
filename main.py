import os
import json
import uuid
import hmac
import base64
import hashlib
import subprocess
from datetime import datetime
from pathlib import Path

import httpx
import edge_tts
import imageio_ffmpeg
from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from google import genai
from google.genai import types

app = FastAPI(title="Cross-Language Friendly Workplace AI Copilot")

# --- Environment Variables ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
LINE_CHANNEL_ACCESS_TOKEN = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "")
LINE_CHANNEL_SECRET = os.environ.get("LINE_CHANNEL_SECRET", "")
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "https://line-ai-copilot-us.onrender.com").rstrip("/")

client = genai.Client(api_key=GEMINI_API_KEY)
MODEL_NAME = "gemini-2.5-flash"

# --- Storage for Audio & Live Dashboard Logs ---
AUDIO_DIR = Path("/tmp/copilot_audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
DASHBOARD_LOGS = []


# --- Helpers ---
def verify_line_signature(body: bytes, signature: str) -> bool:
    if not LINE_CHANNEL_SECRET:
        return True
    mac = hmac.new(LINE_CHANNEL_SECRET.encode("utf-8"), body, hashlib.sha256).digest()
    expected = base64.b64encode(mac).decode("utf-8")
    return hmac.compare_digest(expected, signature or "")


async def line_reply(reply_token: str, messages: list):
    """Send up to 5 messages using LINE's free Reply API (0 monthly push quota)."""
    url = "https://api.line.me/v2/bot/message/reply"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}",
    }
    payload = {"replyToken": reply_token, "messages": messages[:5]}
    async with httpx.AsyncClient(timeout=30.0) as http:
        resp = await http.post(url, headers=headers, json=payload)
        if resp.status_code != 200:
            print(f"LINE reply error {resp.status_code}: {resp.text}")


async def download_line_content(message_id: str) -> bytes:
    url = f"https://api-data.line.me/v2/bot/message/{message_id}/content"
    headers = {"Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}"}
    async with httpx.AsyncClient(timeout=30.0) as http:
        resp = await http.get(url, headers=headers)
        resp.raise_for_status()
        return resp.content


def convert_m4a_to_mp3(m4a_bytes: bytes) -> bytes:
    """Convert LINE's m4a (AAC) voice message to mp3 so Gemini reads it reliably."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    uid = uuid.uuid4().hex
    in_path = AUDIO_DIR / f"in_{uid}.m4a"
    out_path = AUDIO_DIR / f"in_{uid}.mp3"
    in_path.write_bytes(m4a_bytes)
    try:
        subprocess.run(
            [ffmpeg, "-y", "-i", str(in_path), "-vn", "-ar", "16000", "-ac", "1", "-b:a", "64k", str(out_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return out_path.read_bytes()
    finally:
        in_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)


async def generate_indonesian_audio(text: str) -> tuple[str, int]:
    """Generate Indonesian TTS as .m4a (required by LINE) and return (public_url, duration_ms)."""
    uid = uuid.uuid4().hex
    mp3_path = AUDIO_DIR / f"{uid}.mp3"
    m4a_path = AUDIO_DIR / f"{uid}.m4a"

    communicate = edge_tts.Communicate(text, voice="id-ID-GadisNeural")
    await communicate.save(str(mp3_path))

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ffmpeg, "-y", "-i", str(mp3_path), "-c:a", "aac", "-b:a", "64k", str(m4a_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    mp3_path.unlink(missing_ok=True)

    # Estimate duration in ms (safe fallback for LINE AudioMessage)
    duration_ms = max(2000, min(60000, len(text) * 85))
    return f"{PUBLIC_BASE_URL}/audio/{uid}.m4a", duration_ms


def clean_json_response(raw_text: str) -> dict:
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3]
    return json.loads(text.strip())


# --- AI Processing Functions ---
def analyze_receipt_image(image_bytes: bytes, mime_type: str = "image/jpeg") -> dict:
    prompt = """
You are a Taiwan egg delivery AI receiving assistant helping an Indonesian delivery driver and a Taiwanese manager (Ms. Zhou / 周小姐).
Analyze this delivery slip / receipt photo carefully.

Return ONLY valid JSON with these exact keys:
{
  "status": "OK" or "ALERT",
  "chinese_summary": "A concise Traditional Chinese summary for Ms. Zhou: store name (if visible), items and quantities, whether signed, and any anomaly/warning (start with ✅ 驗收摘要 if normal, or 🚨 異常提醒 if not a delivery slip, unreadable, unsigned, or quantity issue).",
  "indonesian_text": "Clear, friendly Indonesian instruction for the driver. MUST start with 'Halo Pak/Bu,'. Summarize the items/quantities and tell them either to stock shelves and proceed, or stop and check with Ms. Zhou if there is an issue."
}
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
    )
    try:
        return clean_json_response(response.text)
    except Exception:
        return {
            "status": "ALERT",
            "chinese_summary": "🚨 無法完整辨識單據，請重新拍攝清晰的送貨單。",
            "indonesian_text": "Halo Pak/Bu, foto surat jalan kurang jelas. Tolong foto ulang dengan lebih jelas ya.",
        }


def translate_text_message(user_text: str) -> dict:
    prompt = f"""
You are a real-time bilingual translator in a Taiwan workplace LINE group between a Taiwanese manager (Traditional Chinese) and an Indonesian delivery driver (Indonesian).

Detect the language of this message:
\"\"\"{user_text}\"\"\"

- If the message is in Indonesian: translate it naturally into Traditional Chinese for the manager.
- If the message is in Chinese (or English): translate it naturally into polite Indonesian for the driver.

Return ONLY valid JSON:
{{
  "source_lang": "id" or "zh",
  "translated_text": "the translation"
}}
"""
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return clean_json_response(response.text)


def translate_voice_message(mp3_bytes: bytes) -> dict:
    prompt = """
You are a real-time bilingual voice translator in a Taiwan workplace LINE group between a Taiwanese manager (Traditional Chinese) and an Indonesian delivery driver (Indonesian).

Listen to this voice message:
1. Transcribe what was said.
2. Detect if the speaker is speaking Indonesian ("id") or Chinese ("zh").
3. If Indonesian -> translate into Traditional Chinese for the manager.
4. If Chinese -> translate into polite, clear Indonesian for the driver.

Return ONLY valid JSON:
{
  "source_lang": "id" or "zh",
  "transcript": "original words",
  "translated_text": "the translation"
}
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Part.from_bytes(data=mp3_bytes, mime_type="audio/mp3"),
            prompt,
        ],
    )
    return clean_json_response(response.text)


# --- Routes ---
@app.get("/")
async def root():
    return {"status": "ok", "service": "Cross-Language AI Copilot (US)"}


@app.get("/audio/{filename}")
async def serve_audio(filename: str):
    file_path = AUDIO_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(file_path, media_type="audio/mp4")


@app.post("/webhook")
async def line_webhook(request: Request):
    body = await request.body()
    signature = request.headers.get("X-Line-Signature", "")
    if not verify_line_signature(body, signature):
        raise HTTPException(status_code=400, detail="Invalid signature")

    data = json.loads(body.decode("utf-8"))
    for event in data.get("events", []):
        if event.get("type") != "message":
            continue

        reply_token = event.get("replyToken")
        msg = event.get("message", {})
        msg_type = msg.get("type")
        msg_id = msg.get("id")

        try:
            # 1. RECEIPT PHOTO -> Indonesian Text + Indonesian Voice + Chinese Summary
            if msg_type == "image":
                img_bytes = await download_line_content(msg_id)
                result = analyze_receipt_image(img_bytes)
                id_text = result["indonesian_text"]
                zh_summary = result["chinese_summary"]
                audio_url, duration_ms = await generate_indonesian_audio(id_text)

                DASHBOARD_LOGS.insert(0, {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "type": "Receipt",
                    "status": result.get("status", "OK"),
                    "chinese": zh_summary,
                    "indonesian": id_text,
                })

                await line_reply(reply_token, [
                    {"type": "text", "text": f"🇮🇩 {id_text}"},
                    {"type": "audio", "originalContentUrl": audio_url, "duration": duration_ms},
                    {"type": "text", "text": f"🇹🇼 {zh_summary}"},
                ])

            # 2. VOICE MESSAGE -> Auto-convert m4a -> Two-Way Translation
            elif msg_type == "audio":
                m4a_bytes = await download_line_content(msg_id)
                mp3_bytes = convert_m4a_to_mp3(m4a_bytes)
                result = translate_voice_message(mp3_bytes)

                if result.get("source_lang") == "id":
                    # Driver spoke Indonesian -> Chinese text for Ms. Zhou
                    zh_text = result["translated_text"]
                    await line_reply(reply_token, [
                        {"type": "text", "text": f"🇹🇼 司機語音翻譯：\n{zh_text}"}
                    ])
                else:
                    # Ms. Zhou spoke Chinese -> Indonesian text + voice for driver
                    id_text = result["translated_text"]
                    audio_url, duration_ms = await generate_indonesian_audio(id_text)
                    await line_reply(reply_token, [
                        {"type": "text", "text": f"🇮🇩 {id_text}"},
                        {"type": "audio", "originalContentUrl": audio_url, "duration": duration_ms},
                    ])

            # 3. TEXT MESSAGE -> Two-Way Translation
            elif msg_type == "text":
                user_text = msg.get("text", "").strip()
                if not user_text:
                    continue
                result = translate_text_message(user_text)

                if result.get("source_lang") == "id":
                    # Driver typed Indonesian -> Chinese text for Ms. Zhou
                    zh_text = result["translated_text"]
                    await line_reply(reply_token, [
                        {"type": "text", "text": f"🇹🇼 司機訊息翻譯：\n{zh_text}"}
                    ])
                else:
                    # Ms. Zhou typed Chinese -> Indonesian text + voice for driver
                    id_text = result["translated_text"]
                    audio_url, duration_ms = await generate_indonesian_audio(id_text)
                    await line_reply(reply_token, [
                        {"type": "text", "text": f"🇮🇩 {id_text}"},
                        {"type": "audio", "originalContentUrl": audio_url, "duration": duration_ms},
                    ])

        except Exception as e:
            print(f"Error handling event: {e}")

    return JSONResponse({"status": "ok"})


# --- Web Test Page (/test) & Dashboard (/dashboard) ---
@app.get("/test", response_class=HTMLResponse)
async def test_page():
    return """
    <html><head><meta charset="utf-8"><title>AI Receipt Test</title>
    <style>body{font-family:sans-serif;max-width:600px;margin:40px auto;padding:20px;}
    button{background:#06C755;color:#fff;border:none;padding:12px 24px;font-size:16px;border-radius:8px;cursor:pointer;}</style>
    </head><body>
    <h2>📸 AI 驗收測試頁 (Web Test)</h2>
    <form action="/test" method="post" enctype="multipart/form-data">
      <input type="file" name="file" accept="image/*" required><br><br>
      <button type="submit">送出驗收</button>
    </form>
    </body></html>
    """


@app.post("/test", response_class=HTMLResponse)
async def test_upload(file: UploadFile = File(...)):
    img_bytes = await file.read()
    result = analyze_receipt_image(img_bytes, file.content_type or "image/jpeg")
    audio_url, _ = await generate_indonesian_audio(result["indonesian_text"])
    DASHBOARD_LOGS.insert(0, {
        "time": datetime.now().strftime("%H:%M:%S"),
        "type": "WebTest",
        "status": result.get("status", "OK"),
        "chinese": result["chinese_summary"],
        "indonesian": result["indonesian_text"],
    })
    return f"""
    <html><head><meta charset="utf-8"><title>Result</title>
    <style>body{{font-family:sans-serif;max-width:600px;margin:40px auto;padding:20px;}}</style>
    </head><body>
    <h3>🇹🇼 中文摘要</h3><p>{result['chinese_summary']}</p>
    <h3>🇮🇩 印尼語指示</h3><p>{result['indonesian_text']}</p>
    <audio controls autoplay src="{audio_url}"></audio><br><br>
    <a href="/test">← 再測一張</a> | <a href="/dashboard">查看儀表板 →</a>
    </body></html>
    """


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard():
    rows = "".join(
        f"<tr><td>{r['time']}</td><td>{r['status']}</td><td>{r['chinese']}</td><td>{r['indonesian']}</td></tr>"
        for r in DASHBOARD_LOGS[:30]
    )
    return f"""
    <html><head><meta charset="utf-8"><title>Live Dashboard</title>
    <style>body{{font-family:sans-serif;margin:30px;}} table{{border-collapse:collapse;width:100%;}}
    th,td{{border:1px solid #ddd;padding:10px;text-align:left;}} th{{background:#f4f4f4;}}</style>
    </head><body>
    <h2>📊 即時驗收儀表板 (Live Dashboard)</h2>
    <p>Total Records: <b>{len(DASHBOARD_LOGS)}</b></p>
    <table><tr><th>Time</th><th>Status</th><th>Chinese Summary</th><th>Indonesian Reply</th></tr>{rows}</table>
    </body></html>
    """
