#!/usr/bin/env python3
"""Informativos do STJ e do STF -> episódios de podcast (MP3 + feed RSS).

Fluxo: baixa o PDF da próxima edição -> extrai o texto -> Gemini gera roteiros
falados (um por julgado) -> edge-tts converte em MP3 -> atualiza o feed RSS.
"""
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from xml.sax.saxutils import escape

import edge_tts
import pymupdf  # PyMuPDF
import requests
from google import genai
from google.genai import types
from mutagen.mp3 import MP3

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
EPISODES_DIR = DOCS / "episodes"
STATE_FILE = ROOT / "state.json"      # último número processado por tribunal
CATALOG_FILE = ROOT / "episodes.json"  # metadados dos episódios (gera o feed)

OWNER, _, REPO = os.environ.get("GITHUB_REPOSITORY", "usuario/repo").partition("/")
BASE_URL = os.environ.get("BASE_URL", f"https://{OWNER}.github.io/{REPO}").rstrip("/")

VOICE = os.environ.get("TTS_VOICE", "pt-BR-FranciscaNeural")  # ou pt-BR-AntonioNeural
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
# "informativo": 1 episódio por edição (julgados em sequência) | "caso": 1 episódio por julgado
EPISODE_MODE = os.environ.get("EPISODE_MODE", "informativo")
MAX_PER_RUN = int(os.environ.get("MAX_PER_RUN", "3"))  # edições por tribunal em cada execução

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/pdf,*/*",
}

# "seed": número de uma edição que sabidamente existe; usado só na primeira execução
# para descobrir a edição mais recente.
COURTS = {
    "stj": {
        "nome": "STJ",
        "seed": 885,
        "urls": lambda n: [
            f"https://www.stj.jus.br/docs_internet/informativos/PDF/Inf{n:04d}.pdf",
            f"https://processo.stj.jus.br/docs_internet/informativos/PDF/Inf{n:04d}.pdf",
        ],
    },
    "stf": {
        "nome": "STF",
        "seed": 1201,
        "urls": lambda n: [
            "https://www.stf.jus.br/arquivo/cms/informativoSTF/anexo/"
            f"Informativo_PDF/Informativo_stf_{n}.pdf",
        ],
    },
}

PROMPT = """Você prepara roteiros de áudio para um estudante de concursos jurídicos.
Abaixo está o texto do Informativo de Jurisprudência do TRIBUNAL n. NUMERO.

Para CADA julgado (nota) do informativo, escreva um roteiro falado em português do Brasil.

Regras:
- Use EXCLUSIVAMENTE o que está no texto. Não acrescente doutrina, jurisprudência ou
  dispositivos que não constem dele. Se algo não estiver claro, omita.
- Preserve com exatidão a tese, a conclusão e o resultado do julgamento. Não generalize
  nem inverta o sentido.
- Estrutura: órgão julgador e identificação do processo; ramo do direito e tema; tese em
  destaque; fundamentos essenciais; dispositivos legais e precedentes qualificados citados.
- Linguagem para ser ouvida: frases curtas, sem listas, sem markdown, sem parênteses.
  Escreva por extenso siglas como REsp (Recurso Especial), AgInt, HC, RE, art. (artigo),
  § (parágrafo), inc. (inciso). Mantenha números de processo em algarismos.
- De 120 a 250 palavras por julgado.
- Ignore o que não for julgado (sumário, expediente, inovações normativas, rodapés).

Responda somente com JSON neste formato:
{"data_publicacao": "...", "julgados": [{"titulo": "...", "orgao": "...", "processo": "...", "ramo": "...", "roteiro": "..."}]}
"""


# ---------------------------------------------------------------- utilidades
def load_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ------------------------------------------------------------------- coleta
def fetch_pdf(court, n):
    """Retorna (url, bytes) se a edição existe; None se ainda não foi publicada."""
    for url in COURTS[court]["urls"](n):
        try:
            r = requests.get(url, headers=HEADERS, timeout=90)
        except requests.RequestException as e:
            print(f"  falha de rede em {url}: {e}")
            continue
        if r.status_code == 200 and r.content[:4] == b"%PDF":
            return url, r.content
        print(f"  {url} -> HTTP {r.status_code}")
    return None


def discover_latest(court, seed):
    n = seed
    while fetch_pdf(court, n + 1):
        n += 1
    return n


def pdf_text(pdf_bytes):
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc)


# ------------------------------------------------------------------- roteiro
def summarize(text, tribunal, n):
    client = genai.Client()  # lê GEMINI_API_KEY do ambiente
    prompt = PROMPT.replace("TRIBUNAL", tribunal).replace("NUMERO", str(n))
    last_err = None
    for attempt in range(1, 5):
        try:
            resp = client.models.generate_content(
                model=MODEL,
                contents=f"{prompt}\n\n=== TEXTO DO INFORMATIVO ===\n{text}",
                config=types.GenerateContentConfig(
                    response_mime_type="application/json", temperature=0.2
                ),
            )
            data = json.loads(resp.text)
            if data.get("julgados"):
                return data
            raise ValueError("JSON sem julgados")
        except Exception as e:  # limite de taxa, JSON inválido, etc.
            last_err = e
            print(f"  Gemini, tentativa {attempt}: {e}")
            time.sleep(20 * attempt)
    raise RuntimeError(f"Gemini falhou: {last_err}")


# ----------------------------------------------------------------------- voz
async def _synth(text):
    buf = bytearray()
    async for chunk in edge_tts.Communicate(text, VOICE).stream():
        if chunk["type"] == "audio":
            buf += chunk["data"]
    if not buf:
        raise RuntimeError("áudio vazio")
    return bytes(buf)


def synth(text):
    for attempt in range(1, 4):
        try:
            return asyncio.run(_synth(text))
        except Exception as e:
            print(f"  edge-tts, tentativa {attempt}: {e}")
            time.sleep(5 * attempt)
    raise RuntimeError("edge-tts falhou")


# ------------------------------------------------------------------- episódios
def make_episode(ep_id, title, description, parts, pub, catalog):
    audio = b"".join(synth(p) for p in parts)
    EPISODES_DIR.mkdir(parents=True, exist_ok=True)
    (EPISODES_DIR / f"{ep_id}.mp3").write_bytes(audio)
    try:
        duration = int(MP3(EPISODES_DIR / f"{ep_id}.mp3").info.length)
    except Exception:
        duration = len(audio) // 6000  # estimativa grosseira (~48 kbps)
    catalog[:] = [e for e in catalog if e["id"] != ep_id]
    catalog.append({
        "id": ep_id, "title": title, "description": description,
        "file": f"episodes/{ep_id}.mp3", "bytes": len(audio),
        "duration": duration, "pub": pub.isoformat(),
    })
    print(f"  episódio {ep_id}: {len(audio) / 1e6:.1f} MB, {duration // 60} min")


def process_edition(court, n, url, pdf, catalog):
    nome = COURTS[court]["nome"]
    data = summarize(pdf_text(pdf), nome, n)
    julgados = data["julgados"]
    total = len(julgados)
    data_pub = data.get("data_publicacao") or ""
    desc = (f"{nome}, Informativo de Jurisprudência n. {n}. Fonte oficial: {url}. "
            "Resumo gerado por IA a partir do texto do informativo; confira a tese "
            "no original antes de citar.")
    now = datetime.now(timezone.utc)

    if EPISODE_MODE == "caso":
        for i, j in enumerate(julgados, 1):
            script = f"{nome}, informativo {n}. Julgado {i} de {total}. {j['roteiro']}"
            title = f"{nome} Inf. {n} ({i}/{total}): {j.get('titulo', '')}"
            make_episode(f"{court}-{n}-{i:02d}", title, f"{desc}\nProcesso: "
                         f"{j.get('processo', '')}", [script], now + timedelta(seconds=i), catalog)
    else:
        intro = f"Informativo de Jurisprudência do {nome}, número {n}"
        intro += f", de {data_pub}." if data_pub else "."
        intro += f" Esta edição traz {total} julgados."
        parts = [intro] + [f"Julgado {i}. {j['roteiro']}" for i, j in enumerate(julgados, 1)]
        temas = "; ".join(f"{i}. {j.get('titulo', '')}" for i, j in enumerate(julgados, 1))
        make_episode(f"{court}-{n}", f"{nome} - Informativo {n}", f"{desc}\nJulgados: {temas}",
                     parts, now, catalog)


# ---------------------------------------------------------------------- feed
def write_feed(catalog):
    items = []
    for e in sorted(catalog, key=lambda e: e["pub"], reverse=True):
        pub = format_datetime(datetime.fromisoformat(e["pub"]))
        items.append(f"""    <item>
      <title>{escape(e['title'])}</title>
      <description>{escape(e['description'])}</description>
      <enclosure url="{BASE_URL}/{e['file']}" length="{e['bytes']}" type="audio/mpeg"/>
      <guid isPermaLink="false">{escape(e['id'])}</guid>
      <pubDate>{pub}</pubDate>
      <itunes:duration>{e['duration']}</itunes:duration>
    </item>""")
    feed = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>Informativos STJ e STF em áudio</title>
    <link>{BASE_URL}</link>
    <language>pt-br</language>
    <description>Resumos em áudio dos Informativos de Jurisprudência do STJ e do STF, gerados por IA para estudo.</description>
    <itunes:author>Informativos em áudio</itunes:author>
    <itunes:explicit>false</itunes:explicit>
{chr(10).join(items)}
  </channel>
</rss>
"""
    DOCS.mkdir(exist_ok=True)
    (DOCS / "feed.xml").write_text(feed, encoding="utf-8")


# ---------------------------------------------------------------------- main
def main():
    state = load_json(STATE_FILE, {})
    catalog = load_json(CATALOG_FILE, [])
    failed = False

    for court, cfg in COURTS.items():
        print(f"== {cfg['nome']} ==")
        last = state.get(court)
        if last is None:
            latest = discover_latest(court, cfg["seed"])
            last = latest - 1  # processa só a edição mais recente na primeira vez
            state[court] = last
            save_json(STATE_FILE, state)
            print(f"  primeira execução: edição mais recente = {latest}")

        for _ in range(MAX_PER_RUN):
            n = last + 1
            got = fetch_pdf(court, n)
            if not got:
                print(f"  edição {n} ainda não publicada")
                break
            url, pdf = got
            print(f"  processando edição {n}")
            try:
                process_edition(court, n, url, pdf, catalog)
            except Exception as e:
                print(f"::error::{cfg['nome']} edição {n}: {e}")
                failed = True
                break  # não avança o contador; tenta de novo na próxima execução
            last = n
            state[court] = last
            save_json(STATE_FILE, state)
            save_json(CATALOG_FILE, catalog)

    write_feed(catalog)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
