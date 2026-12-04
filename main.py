import os, json, uuid, subprocess, datetime, traceback
from pathlib import Path
from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import httpx
import edge_tts
import imageio_ffmpeg
from google import genai
from google.genai import types

app = FastAPI()

Path("static/audio").mkdir(parents=True, exist_ok=True)
Path("static/uploads").mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
LINE_TOKEN = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "").strip()

# Auto-detect Vertex AI Express key (starts with AQ.) vs AI Studio key (AIza)
if GEMINI_API_KEY.startswith("AQ."):
    client = genai.Client(vertexai=True, api_key=GEMINI_API_KEY)
else:
    client = genai.Client(api_key=GEMINI_API_KEY)

LOG_FILE = Path("delivery_logs.json")
MANAGER_FILE = Path("manager_id.txt")

DISPATCH_LIST = [
    {"store": "竹北農會", "item": "平飼精典特色蛋", "expected_qty": 20},
    {"store": "楓康超市", "item": "平飼精典特色蛋", "expected_qty": 30},
    {"store": "億客來超市", "item": "古早味茶葉蛋", "expected_qty": 15},
]

def load_logs():
    return json.loads(LOG_FILE.read_text(encoding="utf-8")) if LOG_FILE.exists() else []

def save_log(entry):
    logs = load_logs()
    logs.insert(0, entry)
    LOG_FILE.write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")

async def analyze_slip_with_gemini(image_bytes: bytes, mime_type: str = "image/jpeg"):
    prompt = f"""
    You are a cross-lingual logistics AI copilot in Taiwan.
    Compare this Chinese delivery slip photo against today's dispatch list:
    {json.dumps(DISPATCH_LIST, ensure_ascii=False)}

    Extract the store name, item name, and actual received quantity from the photo.
    If the store matches the dispatch list, compare actual_qty vs expected_qty.
    If the slip shows fewer items than expected (or any damage/return), set status to "SHORTAGE". Otherwise "OK".

    Return ONLY valid JSON with these exact keys:
    {{
      "store_name": "string (Chinese)",
      "item_name": "string (Chinese)",
      "expected_qty": integer,
      "actual_qty": integer,
      "status": "OK" or "SHORTAGE",
      "indonesian_reply": "Clear, friendly spoken Indonesian instruction for the driver (tell them if it matches and is safe to sign, OR warn them about the exact shortage and tell them NOT to sign yet and contact the boss)",
      "chinese_alert": "Concise Traditional Chinese summary for the boss (start with 🚨 異常警報 if SHORTAGE, or ✅ 驗收完成 if OK)"
    }}
    """
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(resp.text)

async def make_indonesian_audio(text: str):
    file_id = str(uuid.uuid4())[:8]
    mp3_path = f"static/audio/{file_id}.mp3"
    m4a_path = f"static/audio/{file_id}.m4a"

    communicate = edge_tts.Communicate(text, voice="id-ID-GadisNeural")
    await communicate.save(mp3_path)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ffmpeg_exe, "-y", "-i", mp3_path, "-c:a", "aac", "-b:a", "64k", m4a_path],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
    )
    duration_ms = max(3000, len(text) * 75)
    return f"/static/audio/{file_id}.m4a", duration_ms

async def line_reply(reply_token: str, messages: list):
    async with httpx.AsyncClient() as http:
        await http.post(
            "https://api.line.me/v2/bot/message/reply",
            headers={"Authorization": f"Bearer {LINE_TOKEN}", "Content-Type": "application/json"},
            json={"replyToken": reply_token, "messages": messages},
        )

async def line_push(to_id: str, text: str):
    async with httpx.AsyncClient() as http:
        await http.post(
            "https://api.line.me/v2/bot/message/push",
            headers={"Authorization": f"Bearer {LINE_TOKEN}", "Content-Type": "application/json"},
            json={"to": to_id, "messages": [{"type": "text", "text": text}]},
        )

@app.post("/webhook")
async def line_webhook(request: Request):
    body = await request.json()
    base_url = str(request.base_url).rstrip("/").replace("http://", "https://")

    for event in body.get("events", []):
        reply_token = event.get("replyToken")
        msg = event.get("message", {})
        source = event.get("source", {})

        if msg.get("type") == "text" and msg.get("text", "").strip().lower() in ["管理員", "boss", "admin"]:
            target_id = source.get("groupId") or source.get("userId")
            MANAGER_FILE.write_text(target_id, encoding="utf-8")
            await line_reply(reply_token, [{"type": "text", "text": "✅ 已綁定此聊天室為管理端！發現簽單短少時將立即發送紅燈警報。"}])
            continue

        if msg.get("type") == "image":
            msg_id = msg["id"]
            async with httpx.AsyncClient() as http:
                img_res = await http.get(
                    f"https://api-data.line.me/v2/bot/message/{msg_id}/content",
                    headers={"Authorization": f"Bearer {LINE_TOKEN}"},
                )
            img_bytes = img_res.content
            img_name = f"{uuid.uuid4().hex[:8]}.jpg"
            Path(f"static/uploads/{img_name}").write_bytes(img_bytes)

            result = await analyze_slip_with_gemini(img_bytes)
            audio_rel, duration_ms = await make_indonesian_audio(result["indonesian_reply"])

            await line_reply(reply_token, [
                {"type": "text", "text": f"🇮🇩 {result['indonesian_reply']}"},
                {"type": "audio", "originalContentUrl": f"{base_url}{audio_rel}", "duration": duration_ms},
            ])

            if result["status"] == "SHORTAGE" and MANAGER_FILE.exists():
                await line_push(MANAGER_FILE.read_text(encoding="utf-8").strip(), result["chinese_alert"])

            save_log({
                "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                "photo": f"/static/uploads/{img_name}",
                **result,
            })

    return {"status": "ok"}

@app.post("/api/test")
async def web_test_upload(file: UploadFile = File(...)):
    try:
        img_bytes = await file.read()
        img_name = f"{uuid.uuid4().hex[:8]}.jpg"
        Path(f"static/uploads/{img_name}").write_bytes(img_bytes)

        result = await analyze_slip_with_gemini(img_bytes, file.content_type or "image/jpeg")
        audio_url = ""
        audio_error = ""
        try:
            audio_url, _ = await make_indonesian_audio(result["indonesian_reply"])
        except Exception as ae:
            audio_error = str(ae)

        save_log({
            "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "photo": f"/static/uploads/{img_name}",
            **result,
        })
        return JSONResponse({**result, "audio_url": audio_url, "audio_error": audio_error})
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/test", response_class=HTMLResponse)
async def test_page():
    return """
    <html><head><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>AI 驗收副駕測試</title>
    <style>body{font-family:sans-serif;max-width:480px;margin:20px auto;padding:15px;background:#f4f6f8}
    .card{background:#fff;padding:18px;border-radius:12px;box-shadow:0 2px 8px rgba(0,0,0,.08)}
    button{background:#06c755;color:#fff;border:none;padding:12px 20px;border-radius:8px;width:100%;font-size:16px;cursor:pointer;margin-top:10px}
    .alert{background:#fee2e2;color:#b91c1c;padding:12px;border-radius:8px;margin-top:12px;font-weight:bold}
    .ok{background:#dcfce7;color:#15803d;padding:12px;border-radius:8px;margin-top:12px;font-weight:bold}</style></head>
    <body><div class="card">
    <h2>📸 跨語系 AI 驗收副駕（實機測試）</h2>
    <p>上傳中文簽單照片，立即測試 Gemini 讀單、印尼語語音與中文紅燈警報：</p>
    <input type="file" id="slip" accept="image/*" capture="environment">
    <button onclick="runTest()">送出驗收</button>
    <div id="out"></div>
    <p style="margin-top:16px"><a href="/dashboard">📊 查看多通路即時營運看板 →</a></p>
    </div><script>
    async function runTest(){
      const f=document.getElementById('slip').files[0]; if(!f)return alert('請先選擇簽單照片');
      document.getElementById('out').innerHTML='<p>⏳ AI 辨識與生成印尼語語音中...</p>';
      const fd=new FormData(); fd.append('file',f);
      try {
        const r=await fetch('/api/test',{method:'POST',body:fd});
        const d=await r.json();
        if(!r.ok || d.error){
          document.getElementById('out').innerHTML=`<div class="alert">❌ Error: ${d.error || r.statusText}</div>`;
          return;
        }
        const cls=d.status==='SHORTAGE'?'alert':'ok';
        const audioHtml=d.audio_url
          ? `<audio controls autoplay src="${d.audio_url}" style="width:100%"></audio>`
          : `<div class="alert">⚠️ 語音生成失敗：${d.audio_error}</div>`;
        document.getElementById('out').innerHTML=`
          <div class="${cls}">管理端通知：${d.chinese_alert}</div>
          <p><b>🇮🇩 司機端印尼文：</b><br>${d.indonesian_reply}</p>
          ${audioHtml}`;
      } catch(err) {
        document.getElementById('out').innerHTML=`<div class="alert">❌ Network/JS Error: ${err.message}</div>`;
      }
    }</script></body></html>
    """

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard():
    logs = load_logs()
    total = len(logs)
    shortages = sum(1 for x in logs if x["status"] == "SHORTAGE")
    rows = "".join(f"""
      <tr><td>{x['time']}</td><td>{x['store_name']}</td><td>{x['item_name']}</td>
      <td>{x['expected_qty']}</td><td>{x['actual_qty']}</td>
      <td style="color:{'#dc2626' if x['status']=='SHORTAGE' else '#16a34a'};font-weight:bold">{x['status']}</td>
      <td><a href="{x['photo']}" target="_blank">查看簽單</a></td></tr>""" for x in logs)
    return f"""
    <html><head><meta charset="utf-8"><title>多通路營運與異常損耗看板</title>
    <style>body{{font-family:sans-serif;max-width:900px;margin:24px auto;padding:16px;background:#f8fafc}}
    .kpis{{display:flex;gap:16px;margin-bottom:20px}}.kpi{{flex:1;background:#fff;padding:16px;border-radius:10px;box-shadow:0 1px 4px rgba(0,0,0,.08)}}
    table{{width:100%;border-collapse:collapse;background:#fff;border-radius:10px;overflow:hidden}}
    th,td{{padding:10px;border-bottom:1px solid #e2e8f0;text-align:left}}th{{background:#1e293b;color:#fff}}</style></head>
    <body><h2>📊 跨語系 AI 驗收 — 多通路營運與異常損耗看板</h2>
    <p><small>構想與指導：張中明博士｜實作與產出：Manjeet Kaur</small></p>
    <div class="kpis">
      <div class="kpi"><div>累積驗收單數</div><h2>{total}</h2></div>
      <div class="kpi"><div>異常短少紅燈</div><h2 style="color:#dc2626">{shortages}</h2></div>
      <div class="kpi"><div>正常簽收率</div><h2>{round((total-shortages)/total*100,1) if total else 0}%</h2></div>
    </div>
    <table><tr><th>時間</th><th>通路門市</th><th>品項</th><th>派單數</th><th>實收數</th><th>狀態</th><th>單據</th></tr>{rows}</table>
    <p style="margin-top:16px"><a href="/test">← 回到單據測試頁</a></p></body></html>
    """

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
