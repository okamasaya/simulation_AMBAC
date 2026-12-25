"""記事の下書きから、投稿サイトに貼る形のファイルを作る。

    python tools/article_export.py

- 記事どうしのリンクは、下書きでは (DEVTO_URL_01) (ZENN_URL_01) (QIITA_URL_01) と書く
- docs/article_urls.json に URL が入っている記事だけリンクにし、まだの記事は文字だけにする
- HTML のコメント（自分用のメモ）は取り除く
- Zenn は Web の画面に貼る形にする：画像は GitHub の URL、先頭の設定は外す。
  題名・絵文字・トピックは publish/zenn/00_題名とトピック.md にまとめる
- 題名の長さ、タグの数、画像の有無を点検する
- 出力は publish/（git には入れない）。下書きは書き換えない
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "publish"
SITES = {  # 置き場所, 題名の上限, タグの上限
    "DEVTO": ("docs/Dev_Comminuty", 128, 4),
    "ZENN": ("articles", 70, 5),
    "QIITA": ("docs/Qiita", 255, 5),
}
RAW = "https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/"
LINK = re.compile(r"\[([^\]\n]*)\]\((DEVTO|ZENN|QIITA)_URL_(\d\d)\)")


def convert(text, urls):
    waiting = set()

    def link(m):
        url = urls[m[2]].get(m[3], "").strip()
        if url:
            return f"[{m[1]}]({url})"
        waiting.add(f"{m[2]} {m[3]}")
        return m[1]

    # コードの中は変えない
    parts = re.split(r"(^```.*?^```[^\n]*$)", text, flags=re.M | re.S)
    for i in range(0, len(parts), 2):
        parts[i] = LINK.sub(link, re.sub(r"[ \t]*<!--.*?-->\n?", "", parts[i], flags=re.S))
    return "".join(parts), waiting


def check(site, text):
    _, max_title, max_tags = SITES[site]
    bad = []
    head = text.split("\n---\n", 1)[0]
    m = re.search(r'^title: *(.*)$', head, re.M)
    title = m[1].strip().strip('"').replace('\\"', '"') if m else ""
    if not 0 < len(title) <= max_title:
        bad.append(f"題名が {len(title)} 文字（上限 {max_title}）")
    m = re.search(r"^(?:tags|topics): *\[(.*)\]", head, re.M)
    tags = m[1].split(",") if m else re.findall(r"^  - (.+)$", head, re.M)
    if not 0 < len(tags) <= max_tags:
        bad.append(f"タグが {len(tags)} 個（上限 {max_tags}）")
    if re.search(r"(DEVTO|ZENN|QIITA)_URL|TODO|https://zenn\.dev/\)", text):
        bad.append("仮のリンクか TODO が残っている")
    for src in re.findall(r"!\[[^\]]*\]\(([^)\s]+)", text):
        path = src[len(RAW):] if src.startswith(RAW) else src.lstrip("/")
        if not path.startswith("http") and not (ROOT / path).is_file():
            bad.append(f"画像がない：{src}")
    return bad


def zenn_paste(name, text):
    """先頭の設定を外し、画像を GitHub の URL にする。設定は一覧の 1 項目として返す"""
    head, body = text.split("\n---\n", 1)
    body = re.sub(r"(!\[[^\]]*\]\()/images/", r"\1" + RAW + "images/", body).lstrip("\n")

    def item(key):
        return re.search(rf"^{key}: *(.*)$", head, re.M)[1].strip().strip('"').replace('\\"', '"')

    topics = " ".join(re.findall(r'"([^"]+)"', item("topics")))
    info = f"## {name}\n\n- 題名：{item('title')}\n- 絵文字：{item('emoji')}\n- 種類：{item('type')}\n- トピック：{topics}\n"
    return body, info


def main():
    urls = json.loads((ROOT / "docs/article_urls.json").read_text(encoding="utf8"))
    failed = False
    infos = ["# Zenn の画面の欄に入れるもの\n"]
    for site, (folder, _, _) in SITES.items():
        out = OUT / site.lower()
        out.mkdir(parents=True, exist_ok=True)
        for src in sorted((ROOT / folder).glob("*.md")):
            if src.name == "README.md":
                continue
            text, waiting = convert(src.read_text(encoding="utf8"), urls)
            bad = check(site, text)
            if site == "ZENN":
                text, info = zenn_paste(src.name, text)
                infos.append(info)
            (out / src.name).write_text(text, encoding="utf8", newline="\n")
            failed |= bool(bad)
            note = "NG " + "、".join(bad) if bad else "OK"
            if waiting:
                note += f"（まだリンクにしていない記事：{', '.join(sorted(waiting))}）"
            print(f"{site.lower()}/{src.name}: {note}")
    (OUT / "zenn" / "00_題名とトピック.md").write_text("\n".join(infos), encoding="utf8", newline="\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
