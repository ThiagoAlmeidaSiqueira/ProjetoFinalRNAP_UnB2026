#!/usr/bin/env python3
"""Chat web (Flask) que conversa com a âncora rodando no ESP32-S3.

Uso:
    python tools/chat_esp32.py --port COM13 --http-port 5000

O PC faz a tokenizacao (SentencePiece do corpus) e a decodificacao; o ESP32 roda
o forward e a geracao greedy. O firmware aceita prompt + geracao <= 16 tokens.
"""
from __future__ import annotations

import argparse
import os
import threading
import time
from pathlib import Path

import sentencepiece as spm
import serial
from serial.tools import list_ports
from flask import Flask, jsonify, render_template_string, request

ROOT = Path(__file__).resolve().parents[1]
MAXT = 16

app = Flask(__name__)
STATE: dict = {"device": None, "sp": None}


class Device:
    def __init__(self, port: str, baud: int = 115200, boot_wait: float = 45.0) -> None:
        self.port = port
        self.baud = baud
        self.boot_wait = boot_wait
        self.lock = threading.Lock()
        self.ser: serial.Serial | None = None
        self.info: dict = {}

    def _open(self) -> None:
        self.ser = serial.Serial(self.port, self.baud, timeout=0.3)
        self.ser.dtr = False
        self.ser.rts = False
        time.sleep(0.2)
        self.ser.reset_input_buffer()
        if not self._probe():
            self._wait_ready()

    def _probe(self) -> bool:
        """A placa ja esta rodando? O comando S responde [estado] se estiver."""
        assert self.ser is not None
        self.ser.write(b"S\n")
        self.ser.flush()
        buf = ""
        end = time.time() + 4.0
        while time.time() < end:
            chunk = self.ser.read(4096)
            if not chunk:
                continue
            buf += chunk.decode("utf-8", "replace")
            if "[estado]" in buf:
                self.info = self._parse_boot(buf)
                return True
        return False

    def _wait_ready(self) -> None:
        assert self.ser is not None
        buf = ""
        end = time.time() + self.boot_wait
        while time.time() < end:
            chunk = self.ser.read(4096)
            if not chunk:
                continue
            buf += chunk.decode("utf-8", "replace")
            if "READY" in buf:
                self.info = self._parse_boot(buf)
                return
        raise RuntimeError("o firmware nao respondeu READY (veja o cabo/porta)")

    @staticmethod
    def _parse_boot(texto: str) -> dict:
        info: dict = {}
        for line in texto.splitlines():
            line = line.strip()
            if line.startswith("[ancora] sha256="):
                info["anchor_sha256"] = line.split("=", 1)[1]
            elif "verificacao=" in line:
                info["cartao"] = line.split("verificacao=", 1)[1]
            elif line.startswith("[cartao] banco:"):
                info["banco"] = line.split("banco:", 1)[1].strip()
            elif line.startswith("[estado] cartao="):
                info["cartao_estado"] = line.split("=", 1)[1]
        return info

    def ensure(self) -> None:
        if self.ser is None or not self.ser.is_open:
            self._open()

    def close(self) -> None:
        if self.ser is not None and self.ser.is_open:
            self.ser.close()
        self.ser = None

    def restart(self) -> None:
        self.close()
        self.ensure()

    def select_port(self, port: str) -> None:
        with self.lock:
            if self.port != port:
                self.close()
                self.port = port
            try:
                self.ensure()
            except Exception:
                self.close()
                raise

    def _cmd(self, cmd: str, limite: float) -> list[str]:
        assert self.ser is not None
        self.ser.reset_input_buffer()
        self.ser.write((cmd + "\n").encode())
        self.ser.flush()
        linhas: list[str] = []
        end = time.time() + limite
        while time.time() < end:
            raw = self.ser.readline()
            if not raw:
                continue
            linha = raw.decode("utf-8", "replace").strip()
            if not linha:
                continue
            linhas.append(linha)
            if linha.startswith("END") or linha.startswith("ERRO"):
                break
        return linhas

    def generate(self, ids: list[int], gen: int) -> dict:
        with self.lock:
            self.ensure()
            t0 = time.time()
            linhas = self._cmd("P %d %s" % (gen, " ".join(str(i) for i in ids)), limite=15 + 6 * gen)
            gerados: list[dict] = []
            ms = per_tok = 0.0
            for linha in linhas:
                if linha.startswith("GEN "):
                    _, tid, logit = linha.split()
                    gerados.append({"id": int(tid), "logit": float(logit)})
                elif linha.startswith("MS "):
                    _, total, per = linha.split()
                    ms, per_tok = float(total), float(per)
            if not gerados:
                raise RuntimeError("sem resposta do dispositivo")
            return {"gerados": gerados, "ms": ms, "ms_por_token": per_tok,
                    "wall": (time.time() - t0) * 1000.0, "linhas": linhas}

    def top5(self, ids: list[int]) -> dict:
        with self.lock:
            self.ensure()
            linhas = self._cmd("T " + " ".join(str(i) for i in ids), limite=20 + 2 * len(ids))
            topo = []
            ms = per_tok = 0.0
            for linha in linhas:
                if linha.startswith("TOK "):
                    _, tid, logit = linha.split()
                    topo.append({"id": int(tid), "logit": float(logit)})
                elif linha.startswith("MS "):
                    _, total, per = linha.split()
                    ms, per_tok = float(total), float(per)
            if not topo:
                raise RuntimeError("sem resposta do dispositivo")
            return {"topo": topo, "ms": ms, "ms_por_token": per_tok}

    def status(self) -> dict:
        ser = self.ser
        return {"porta": self.port, "conectado": ser is not None and ser.is_open,
                "boot": self.info, "maxt": MAXT}


PAGINA = """<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chat · âncora no ESP32-S3</title>
<style>
:root { --bg:#0f1720; --card:#18222e; --linha:#27333f; --txt:#e6edf3; --dim:#8b9bab;
        --azul:#4c9be8; --verde:#3fb27f; --laranja:#e0913a; }
* { box-sizing:border-box; }
body { margin:0; font-family:'Segoe UI',system-ui,sans-serif; background:var(--bg); color:var(--txt);
       display:flex; flex-direction:column; height:100vh; }
header { padding:14px 20px; border-bottom:1px solid var(--linha); display:flex; gap:16px;
         align-items:baseline; flex-wrap:wrap; }
header h1 { font-size:16px; margin:0; font-weight:600; }
header .meta { font-size:12px; color:var(--dim); }
header .meta b { color:var(--azul); font-weight:600; }
.serial-control { display:flex; align-items:center; gap:6px; font-size:12px; color:var(--dim); }
.serial-control select { max-width:220px; background:var(--card); color:var(--txt);
                         border:1px solid var(--linha); border-radius:7px; padding:7px; }
.port-button { height:32px; padding:0 10px; border-radius:7px; font-size:12px; }
#chip { margin-left:auto; font-size:12px; color:var(--dim); display:flex; gap:12px; align-items:center; }
.dot { width:8px; height:8px; border-radius:50%; background:var(--verde); display:inline-block; }
.dot.off { background:#c9584f; }
main { flex:1; overflow-y:auto; padding:20px; display:flex; flex-direction:column; gap:14px; }
.msg { max-width:min(760px,88%); padding:12px 15px; border-radius:12px; line-height:1.45;
       font-size:15px; white-space:pre-wrap; word-break:break-word; }
.user { align-self:flex-end; background:#1d3a57; border:1px solid #2b527a; }
.bot  { background:var(--card); border:1px solid var(--linha); }
.bot .saida { font-family:ui-monospace,Consolas,monospace; font-size:14px; }
.tag { font-size:11px; color:var(--dim); margin-top:8px; font-family:ui-monospace,Consolas,monospace; }
footer { border-top:1px solid var(--linha); padding:14px 20px; display:flex; gap:12px; align-items:center; }
textarea { flex:1; resize:none; height:56px; background:var(--card); color:var(--txt);
           border:1px solid var(--linha); border-radius:10px; padding:10px 12px; font-size:15px;
           font-family:inherit; }
textarea:focus { outline:2px solid #2b527a; }
.ctrl { display:flex; flex-direction:column; font-size:11px; color:var(--dim); gap:4px; }
input[type=range] { width:120px; }
button { background:var(--azul); color:#06121d; border:0; border-radius:10px; padding:0 18px;
         height:56px; font-size:15px; font-weight:700; cursor:pointer; }
button:disabled { background:#2b3946; color:#66788a; cursor:default; }
.pensando { color:var(--dim); font-size:13px; font-style:italic; }
</style></head>
<body>
<header>
  <h1>Chat com a âncora no ESP32-S3</h1>
  <span class="meta">firmware int4 · <b>656 ms/token</b> medidos · geração greedy</span>
  <div class="serial-control">
    <label for="serial-port">Porta:</label>
    <select id="serial-port"><option value="">carregando portas…</option></select>
    <button class="port-button" id="refresh-ports" type="button">Atualizar</button>
    <button class="port-button" id="connect-port" type="button">Conectar</button>
  </div>
  <div id="chip"><span class="dot" id="dot"></span><span id="status">verificando…</span></div>
</header>
<main id="log">
  <div class="msg bot">Olá. Eu sou a âncora de 15,4M de parâmetros rodando num ESP32-S3.
Escreva um começo de frase em inglês (o corpus é DCLM) e eu continuo, um token por vez.</div>
</main>
<footer>
  <textarea id="txt" placeholder="The capital of Brazil is"></textarea>
  <div class="ctrl"><label for="gen">tokens gerados: <b id="genv">4</b></label>
    <input id="gen" type="range" min="1" max="30" value="4"></div>
  <button id="send">Enviar</button>
</footer>
<script>
const log = document.getElementById('log'), txt = document.getElementById('txt');
const gen = document.getElementById('gen'), genv = document.getElementById('genv');
const send = document.getElementById('send');
const serialPort = document.getElementById('serial-port');
const refreshPorts = document.getElementById('refresh-ports');
const connectPort = document.getElementById('connect-port');
gen.oninput = () => genv.textContent = gen.value;
function esperado(n, prompt) {
  const soma = n * (2 * prompt + n + 1) / 2;
  return Math.round(0.66 * soma);
}

async function status() {
  try {
    const r = await fetch('/api/status'); const j = await r.json();
    document.getElementById('dot').className = 'dot' + (j.conectado ? '' : ' off');
    const cartao = j.boot && j.boot.cartao ? j.boot.cartao.split('->')[0].trim() : 'sem cartão';
    document.getElementById('status').textContent =
      j.porta + ' · ' + (j.conectado ? 'pronto' : 'desconectado') + ' · cartão: ' + cartao;
  } catch (e) { document.getElementById('status').textContent = 'sem servidor'; }
}

async function carregarPortas() {
  const selecionada = serialPort.value;
  refreshPorts.disabled = true;
  try {
    const r = await fetch('/api/ports'); const j = await r.json();
    if (!r.ok) throw new Error(j.erro || 'falha ao listar portas');
    serialPort.replaceChildren();
    if (!j.portas.length) {
      const option = document.createElement('option');
      option.value = ''; option.textContent = 'Nenhuma porta disponível';
      serialPort.appendChild(option);
      return;
    }
    for (const porta of j.portas) {
      const option = document.createElement('option');
      option.value = porta.device;
      option.textContent = porta.device + (porta.description ? ' — ' + porta.description : '');
      option.selected = porta.device === selecionada || porta.device === j.selecionada;
      serialPort.appendChild(option);
    }
  } catch (e) {
    document.getElementById('status').textContent = 'erro ao listar portas: ' + e.message;
  } finally { refreshPorts.disabled = false; }
}

refreshPorts.onclick = carregarPortas;
connectPort.onclick = async () => {
  if (!serialPort.value) return;
  connectPort.disabled = true;
  connectPort.textContent = 'Conectando…';
  try {
    const r = await fetch('/api/port', {method:'POST', headers:{'Content-Type':'application/json'},
                                        body: JSON.stringify({port: serialPort.value})});
    const j = await r.json();
    if (!r.ok) throw new Error(j.erro || 'falha ao conectar');
    await status();
  } catch (e) {
    document.getElementById('status').textContent = 'falha na conexão: ' + e.message;
  } finally {
    connectPort.disabled = false;
    connectPort.textContent = 'Conectar';
  }
};

status(); carregarPortas(); setInterval(() => { status(); carregarPortas(); }, 8000);

function bolha(cls, html) {
  const d = document.createElement('div'); d.className = 'msg ' + cls; d.innerHTML = html;
  log.appendChild(d); log.scrollTop = log.scrollHeight; return d;
}

async function enviar() {
  const texto = txt.value.trim(); if (!texto) return;
  send.disabled = true;
  bolha('user', texto.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])));
  const n = parseInt(gen.value, 10);
  const previsao = esperado(n, Math.min(12, texto.split(' ').length + 3));
  const espera = bolha('bot', '<span class="pensando">gerando no microcontrolador… ~' +
        previsao.toFixed(0) + ' s (sem cache de KV)</span>');
  try {
    const r = await fetch('/api/chat', {method:'POST', headers:{'Content-Type':'application/json'},
                                        body: JSON.stringify({text: texto, gen: n})});
    const j = await r.json();
    if (!r.ok) throw new Error(j.erro || 'falha');
    espera.innerHTML = '<div class="saida">' +
      j.saida.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])) + '</div>' +
      '<div class="tag">' + j.prompt_ids.length + ' tokens de prompt + ' + j.tokens.length +
      ' gerados · ' + Math.round(j.ms) + ' ms no chip (' + j.ms_por_token.toFixed(0) +
      ' ms/token) · peças: ' + j.tokens.map(t => t.piece + ' ' + t.logit.toFixed(2)).join(' | ') +
      '</div>';
  } catch (e) {
    espera.innerHTML = '<span style="color:#e07a72">erro: ' + e.message + '</span>';
  } finally { send.disabled = false; txt.focus(); }
}
send.onclick = enviar;
txt.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); enviar(); } });
txt.focus();
</script>
</body></html>"""


@app.get("/")
def index():
    return render_template_string(PAGINA)


@app.get("/api/status")
def api_status():
    dev: Device = STATE["device"]
    return jsonify(dev.status())


@app.get("/api/ports")
def api_ports():
    dev: Device = STATE["device"]
    portas = [
        {"device": porta.device, "description": porta.description}
        for porta in list_ports.comports()
    ]
    return jsonify({"portas": portas, "selecionada": dev.port})


@app.post("/api/port")
def api_select_port():
    dev: Device = STATE["device"]
    corpo = request.get_json(silent=True) or {}
    port = corpo.get("port")
    if not isinstance(port, str) or not port:
        return jsonify({"erro": "porta serial invalida"}), 400
    if port not in {porta.device for porta in list_ports.comports()}:
        return jsonify({"erro": "porta serial nao esta disponivel"}), 400
    try:
        dev.select_port(port)
    except Exception as exc:  # noqa: BLE001 - devolve o erro para a UI
        return jsonify({"erro": str(exc)}), 503
    return jsonify(dev.status())


@app.post("/api/chat")
def api_chat():
    dev: Device = STATE["device"]
    sp: spm.SentencePieceProcessor = STATE["sp"]
    corpo = request.get_json(force=True, silent=True) or {}
    texto = (corpo.get("text") or "").strip()
    gen = int(corpo.get("gen") or 6)
    if not texto:
        return jsonify({"erro": "texto vazio"}), 400
    gen = max(1, min(gen, MAXT - 2))

    ids = sp.encode(texto, out_type=int)
    if len(ids) >= MAXT:
        ids = ids[-(MAXT - gen):]
    if not ids:
        return jsonify({"erro": "texto sem tokens"}), 400

    try:
        res = dev.generate(ids, min(gen, MAXT - len(ids)))
    except Exception as exc:  # noqa: BLE001 - devolve o erro para a UI
        return jsonify({"erro": str(exc)}), 503

    gerados = [g["id"] for g in res["gerados"]]
    return jsonify({
        "saida": sp.decode(gerados),
        "continuacao": sp.decode(ids + gerados),
        "prompt_ids": ids,
        "tokens": [{"id": g["id"], "logit": g["logit"], "piece": sp.id_to_piece(g["id"])}
                   for g in res["gerados"]],
        "ms": res["ms"],
        "ms_por_token": res["ms_por_token"],
    })


@app.post("/api/top5")
def api_top5():
    dev: Device = STATE["device"]
    sp: spm.SentencePieceProcessor = STATE["sp"]
    corpo = request.get_json(force=True, silent=True) or {}
    texto = (corpo.get("text") or "").strip()
    if not texto:
        return jsonify({"erro": "texto vazio"}), 400
    ids = sp.encode(texto, out_type=int)[:MAXT]
    try:
        topo = dev.top5(ids)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"erro": str(exc)}), 503
    return jsonify({"prompt_ids": ids, "ms": topo["ms"],
                    "topo": [{"id": t["id"], "logit": t["logit"], "piece": sp.id_to_piece(t["id"])}
                             for t in topo["topo"]]})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM13", help="porta serial do ESP32")
    ap.add_argument("--http-port", type=int, default=5000)
    ap.add_argument("--tokenizer", default="data/dclm/tokenizer/tokenizer.model")
    ap.add_argument("--no-serial", action="store_true", help="sobe a UI sem conectar")
    args = ap.parse_args()
    os.chdir(ROOT)

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    dev = Device(args.port)
    STATE["device"], STATE["sp"] = dev, sp

    if not args.no_serial:
        try:
            dev.ensure()
            print(f"[chat] {args.port} pronto: {dev.info}")
        except Exception as exc:  # noqa: BLE001 - servidor sobe mesmo sem placa
            print(f"[chat] aviso: {exc}. A UI sobe e tenta reconectar a cada mensagem.")

    print(f"[chat] http://127.0.0.1:{args.http_port}")
    app.run(host="127.0.0.1", port=args.http_port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
