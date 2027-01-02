"""简易墩桶（dunto）对话工具：支持本地 Web 端口 (http://127.0.0.1:7860) 与终端 TUI (--tui)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import List, Tuple

import torch
from tokenizers import Tokenizer

from config import ASSISTANT_TOKEN, IM_END_TOKEN, USER_TOKEN, ModelConfig
from model import ChatLLM

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>墩桶 (dunto) 0.1B</title>
<style>
  :root { --bg:#0f1117; --card:#171a23; --user:#2b5cff; --bot:#232736; --text:#eef1f6; --muted:#9aa3b2; --line:#282d3d; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--text); font-family:system-ui,-apple-system,"Segoe UI",sans-serif; height:100vh; display:flex; flex-direction:column; }
  header { padding:14px 20px; border-bottom:1px solid var(--line); display:flex; justify-content:space-between; align-items:center; background:var(--card); }
  header h1 { font-size:16px; font-weight:600; }
  header span { font-size:12px; color:var(--muted); margin-left:8px; }
  .controls { display:flex; gap:10px; align-items:center; font-size:12px; color:var(--muted); }
  .controls input[type=range] { width:70px; }
  button { background:#2a3042; color:var(--text); border:1px solid var(--line); border-radius:8px; padding:6px 12px; cursor:pointer; font-size:12px; }
  button:hover { background:#353d54; }
  #chat { flex:1; overflow-y:auto; padding:20px; display:flex; flex-direction:column; gap:12px; max-width:860px; width:100%; margin:0 auto; }
  .msg { max-width:80%; padding:10px 14px; border-radius:14px; line-height:1.55; font-size:14px; white-space:pre-wrap; word-break:break-word; }
  .user { align-self:flex-end; background:var(--user); color:#fff; border-bottom-right-radius:4px; }
  .bot { align-self:flex-start; background:var(--bot); border:1px solid var(--line); border-bottom-left-radius:4px; }
  .meta { font-size:11px; color:var(--muted); margin-bottom:3px; }
  footer { padding:14px 20px; border-top:1px solid var(--line); background:var(--card); }
  form { max-width:860px; margin:0 auto; display:flex; gap:10px; }
  input[type=text] { flex:1; background:var(--bg); border:1px solid var(--line); color:var(--text); border-radius:10px; padding:10px 14px; font-size:14px; outline:none; }
  input[type=text]:focus { border-color:var(--user); }
  button.send { background:var(--user); border:none; padding:0 18px; font-weight:600; }
  button.send:disabled { opacity:0.5; cursor:not-allowed; }
</style>
</head>
<body>
<header>
  <div><h1>墩桶 (dunto) 0.1B<span>20B 退火 → 30k SFT → SimPO v3.1</span></h1></div>
  <div class="controls">
    <label>temp <span id="tv">0.70</span> <input id="temp" type="range" min="0.1" max="1.2" step="0.05" value="0.7"></label>
    <button id="reset">清空对话</button>
  </div>
</header>
<div id="chat">
  <div class="msg bot"><div class="meta">墩桶</div>嗨！我是墩桶（dunto）v3.1（20B 预训练 + 30k 多轮 SFT + SimPO 去莉莉补丁版）。直接跟我聊聊吧～</div>
</div>
<footer>
  <form id="form">
    <input id="inp" type="text" placeholder="跟墩桶说点什么..." autocomplete="off" autofocus>
    <button class="send" id="btn" type="submit">发送</button>
  </form>
</footer>
<script>
const chat = document.getElementById('chat');
const form = document.getElementById('form');
const inp = document.getElementById('inp');
const btn = document.getElementById('btn');
const temp = document.getElementById('temp');
const tv = document.getElementById('tv');
temp.oninput = () => tv.textContent = Number(temp.value).toFixed(2);
let history = [];

function addMsg(cls, label, text) {
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  const m = document.createElement('div');
  m.className = 'meta';
  m.textContent = label;
  const t = document.createElement('div');
  t.textContent = text;
  d.appendChild(m); d.appendChild(t);
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
  return t;
}

document.getElementById('reset').onclick = () => {
  history = [];
  chat.innerHTML = '';
  addMsg('bot', '墩桶', '好嘞，重新开始聊！');
};

form.onsubmit = async (e) => {
  e.preventDefault();
  const q = inp.value.trim();
  if (!q) return;
  inp.value = ''; btn.disabled = true;
  addMsg('user', '你', q);
  const replyNode = addMsg('bot', '墩桶', '思考中...');
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: q, history, temperature: Number(temp.value)})
    });
    const data = await res.json();
    replyNode.textContent = data.reply || '（空回复）';
    history.push([q, data.reply || '']);
  } catch (err) {
    replyNode.textContent = '请求失败: ' + err;
  } finally {
    btn.disabled = false; inp.focus();
  }
};
</script>
</body>
</html>
"""


class DuntoEngine:
    def __init__(self, ckpt_path: str, tokenizer_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = Tokenizer.from_file(tokenizer_path)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        mcfg = ModelConfig(**ckpt.get("model_config", {}))
        self.model = ChatLLM(mcfg).to(self.device).eval()
        self.model.load_state_dict(ckpt["model"])
        self.u_id = self.tok.token_to_id(USER_TOKEN)
        self.a_id = self.tok.token_to_id(ASSISTANT_TOKEN)
        self.e_id = self.tok.token_to_id(IM_END_TOKEN)
        self.lock = threading.Lock()
        print(f"[dunto] loaded {ckpt_path} on {self.device}", flush=True)

    @torch.no_grad()
    def reply(
        self,
        message: str,
        history: List[Tuple[str, str]],
        temperature: float = 0.7,
        top_p: float = 0.9,
        rep_penalty: float = 1.12,
        max_new_tokens: int = 96,
    ) -> str:
        ids: List[int] = []
        # Keep the last 6 turns so prompt stays snappy and inside context
        for u, a in history[-6:]:
            ids.extend([self.u_id] + self.tok.encode(u).ids + [self.e_id])
            ids.extend([self.a_id] + self.tok.encode(a).ids + [self.e_id])
        ids.extend([self.u_id] + self.tok.encode(message).ids + [self.e_id, self.a_id])

        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        with self.lock:
            out = self.model.generate(
                inp,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=rep_penalty,
                eos_token_ids=(self.e_id,),
            )
        new_ids = out[0, inp.size(1) :].tolist()
        return self.tok.decode(new_ids, skip_special_tokens=True).strip()


def run_tui(engine: DuntoEngine, temperature: float) -> None:
    print("\n=== 墩桶 (dunto) v3.1 终端对话 ===")
    print("输入 /reset 清空记忆，输入 /exit 退出\n")
    history: List[Tuple[str, str]] = []
    while True:
        try:
            q = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n拜拜！")
            break
        if not q:
            continue
        if q in ("/exit", "/quit"):
            print("拜拜！")
            break
        if q == "/reset":
            history.clear()
            print("[已清空对话记忆]")
            continue
        r = engine.reply(q, history, temperature=temperature)
        print(f"墩桶 > {r}")
        history.append((q, r))


def run_web(engine: DuntoEngine, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/api/chat":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            msg = str(payload.get("message", "")).strip()
            hist = [(str(x[0]), str(x[1])) for x in payload.get("history", []) if len(x) == 2]
            temp = float(payload.get("temperature", 0.7))
            reply = engine.reply(msg, hist, temperature=temp)
            data = json.dumps({"reply": reply}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            return

    server = HTTPServer((host, port), Handler)
    print(f"[dunto] Web TUI ready at http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/dunto_v2_sft_fp32/epoch_3.pt")
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--tui", action="store_true")
    args = parser.parse_args()

    engine = DuntoEngine(args.ckpt, args.tokenizer)
    if args.tui:
        run_tui(engine, args.temperature)
    else:
        run_web(engine, args.host, args.port)


if __name__ == "__main__":
    main()
