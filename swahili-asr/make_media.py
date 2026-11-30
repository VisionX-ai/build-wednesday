#!/usr/bin/env python3
"""Render a feed-friendly LinkedIn video + still + bar chart for the Swahili ASR benchmark."""
import argparse, csv, json, os, shutil, subprocess, tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

W = H = 1080; FPS = 30; M = 40; PAD = 28
def hx(s): s = s.lstrip("#"); return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
BG, PANEL, TEXT, MUTED, TEAL = map(hx, ("#0B1020", "#141B2E", "#F2F4F8", "#8A93A8", "#2EC4B6"))
CORAL, AMBER, SLATE, CHIP = map(hx, ("#FF6B6B", "#FFB703", "#3A4560", "#1E2740"))
def mix(a, b, t): return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))
def clamp(x): return min(max(x, 0.0), 1.0)
def ease(x): return 1 - (1 - clamp(x)) ** 3

INTER = "/usr/share/fonts/truetype/sand-box/google/Inter/Inter-VariableFont_opsz,wght.ttf"
DEJAVU = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
_fonts = {}
def font(size, weight="Regular"):
    key = (size, weight)
    if key not in _fonts:
        try:
            f = ImageFont.truetype(INTER, size)
            try: f.set_variation_by_name(weight)
            except Exception: pass
        except Exception:
            bold = DEJAVU.replace(".ttf", "-Bold.ttf")
            try: f = ImageFont.truetype(bold if weight != "Regular" and os.path.exists(bold) else DEJAVU, size)
            except Exception: f = ImageFont.load_default(size)
        _fonts[key] = f
    return _fonts[key]

def wrap(text, f, maxw):
    lines, cur = [], ""
    for w in str(text).split():
        cand = f"{cur} {w}".strip()
        if cur and f.getlength(cand) > maxw: lines.append(cur); cur = w
        else: cur = cand
    return lines + ([cur] if cur else [])

def fit_font(text, maxw, size, weight, min_size=22):
    while size > min_size and font(size, weight).getlength(text) > maxw: size -= 1
    return font(size, weight)

# ---------- alignment helpers ----------
OPMAP = {"e": "equal", "c": "equal", "m": "equal", "s": "sub", "r": "sub", "d": "del", "i": "ins"}
def norm_ops(ops):
    out = []
    for o in ops or []:
        if isinstance(o, dict):
            op, r, h = o.get("op") or o.get("type"), o.get("ref", o.get("ref_word")), o.get("hyp", o.get("hyp_word"))
        else:
            o = list(o) + [None, None]; op, r, h = o[0], o[1], o[2]
        out.append((OPMAP.get(str(op).lower()[:1], "equal"), r, h))
    return out

def align(ref, hyp):  # fallback word-level Levenshtein alignment
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), int); d[:, 0] = range(n + 1); d[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1)
    i, j, out = n, m, []
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            out.append(("equal" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1])); i -= 1; j -= 1
        elif i and d[i, j] == d[i - 1, j] + 1: out.append(("del", ref[i - 1], None)); i -= 1
        else: out.append(("ins", None, hyp[j - 1])); j -= 1
    return out[::-1]

def clip_wer(ops):
    errs = sum(op != "equal" for op, _, _ in ops)
    return errs / max(sum(op != "ins" for op, _, _ in ops), 1)

def op_tokens(ops):
    style = {"equal": (TEXT, "eq"), "sub": (CORAL, "sub"), "ins": (AMBER, "ins"), "del": (MUTED, "del")}
    return [("·" if op == "del" else str(h or r or "?"), *style[op]) for op, r, h in ops]

def layout(tokens, f, maxw, max_lines):
    space, lines, x = f.getlength(" "), [[]], 0.0
    for tok in tokens:
        w = f.getlength(tok[0])
        if lines[-1] and x + space + w > maxw: lines.append([]); x = 0.0
        if lines[-1]: x += space
        lines[-1].append((tok, x, w)); x += w
    if len(lines) > max_lines:
        lines = lines[:max_lines]; last = lines[-1]; ell = f.getlength(" …")
        while last and last[-1][1] + last[-1][2] + ell > maxw: last.pop()
        end = last[-1][1] + last[-1][2] if last else 0
        last.append((("…", MUTED, "eq"), end + space, f.getlength("…")))
    return lines

def draw_lines(d, lines, x, y, f, lh):
    s = f.size
    for row, line in enumerate(lines):
        yy = y + row * lh
        for (txt, col, kind), dx, w in line:
            if kind == "sub":
                d.rounded_rectangle((x + dx - 4, yy + s * 0.04, x + dx + w + 4, yy + s * 1.24), 8, fill=mix(PANEL, CORAL, 0.16))
                d.line((x + dx, yy + s * 1.18, x + dx + w, yy + s * 1.18), fill=CORAL, width=2)
            d.text((x + dx, yy), txt, font=f, fill=col)

# ---------- scenes ----------
def title_scene(args):
    def frame(t):
        img = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(img)
        tl, sl = wrap(args.title, font(76, "Bold"), W - 160), wrap(args.subtitle, font(38), W - 160)
        block = 40 + 30 + len(tl) * 92 + 24 + len(sl) * 52
        y = (H - block) // 2 + int((1 - ease(t / 0.7)) * 30); x = 80
        d.text((x, y), "BUILD WEDNESDAY #1", font=font(28, "Bold"), fill=TEAL)
        d.rounded_rectangle((x, y + 48, x + 64, y + 54), 3, fill=TEAL); y += 76
        for ln in tl: d.text((x, y), ln, font=font(76, "Bold"), fill=TEXT); y += 92
        y += 24
        for ln in sl: d.text((x, y), ln, font=font(38), fill=MUTED); y += 52
        d.text((x, H - 90), args.repo, font=font(24, "SemiBold"), fill=MUTED)
        return img
    return frame

def transcript_scene(args, ex, systems, labels, audio, sr):
    dur = len(audio) / sr
    ref = str(ex.get("ref") or ex.get("reference") or "")
    hyps = ex.get("hyps") or ex.get("hyp") or {}
    allops = ex.get("ops") or ex.get("alignments") or ex.get("alignment") or {}
    rows = []
    for s, lab in zip(systems, labels):
        if isinstance(allops, dict) and allops.get(s): ops = norm_ops(allops[s])
        else: ops = align(ref.split(), str(hyps.get(s, "") if isinstance(hyps, dict) else "").split())
        rows.append((lab, clip_wer(ops), op_tokens(ops)))
    best = min((r[1] for r in rows), default=0)
    tw, WAVE_H, GAP = W - 2 * M - 2 * PAD, 150, 14
    ref_tokens = [(w, TEXT, "eq") for w in ref.split()]
    for size, ml in ((34, 4), (32, 4), (30, 4), (30, 3), (30, 2), (30, 1)):
        f = font(size); lh = int(size * 1.42)
        ref_lines = layout(ref_tokens, f, tw, ml)
        mlines = [layout(tk, f, tw, ml) for _, _, tk in rows]
        ref_h = 22 + 30 + 8 + len(ref_lines) * lh + 16
        m_h = [20 + 38 + 10 + len(l) * lh + 14 for l in mlines]
        if 28 + WAVE_H + GAP + ref_h + sum(h + GAP for h in m_h) + 40 + 40 <= H: break
    base = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(base)
    wy = 28; cw = W - 2 * M
    d.rounded_rectangle((M, wy, W - M, wy + WAVE_H), 24, fill=PANEL)
    d.text((M + PAD, wy + 20), f"LISTEN · CLIP {ex.get('id', '')}".strip(), font=font(24, "SemiBold"), fill=MUTED)
    x0, x1, wt, wb = M + PAD, W - M - PAD, wy + 60, wy + WAVE_H - 18
    bright = base.crop((x0, wt, x1, wb)).copy(); bd = ImageDraw.Draw(bright)
    ncol = max((x1 - x0) // 4, 1); peak = float(np.abs(audio).max()) or 1.0
    cy, hh = (wb - wt) / 2, (wb - wt) / 2
    for k, c in enumerate(np.array_split(audio, ncol)):
        hi, lo = (float(c.max()) / peak, float(c.min()) / peak) if len(c) else (0.0, 0.0)
        ya, yb = cy - hi * hh, max(cy - lo * hh, cy - hi * hh + 2)
        d.line((x0 + k * 4, wt + ya, x0 + k * 4, wt + yb), fill=mix(PANEL, TEAL, 0.3), width=2)
        bd.line((k * 4, ya, k * 4, yb), fill=TEAL, width=2)
    ry = wy + WAVE_H + GAP
    d.rounded_rectangle((M, ry, W - M, ry + ref_h), 24, fill=PANEL)
    d.text((M + PAD, ry + 22), "REFERENCE (human transcript)", font=font(24, "SemiBold"), fill=TEAL)
    draw_lines(d, ref_lines, M + PAD, ry + 60, f, lh)
    cards, y = [], ry + ref_h + GAP
    for (lab, wer, _), lines, h in zip(rows, mlines, m_h):
        c = Image.new("RGBA", (cw, h), (0, 0, 0, 0)); cd = ImageDraw.Draw(c)
        cd.rounded_rectangle((0, 0, cw - 1, h - 1), 24, fill=PANEL + (255,))
        cd.text((PAD, 24), lab, font=font(28, "SemiBold"), fill=TEXT)
        txt = f"WER {round(wer * 100)}%"; ft = font(26, "Bold"); pw = ft.getlength(txt) + 32
        cd.rounded_rectangle((cw - PAD - pw, 18, cw - PAD, 58), 20, fill=CHIP + (255,))
        cd.text((cw - PAD - pw / 2, 38), txt, font=ft, fill=TEAL if wer == best else TEXT, anchor="mm")
        draw_lines(cd, lines, PAD, 68, f, lh)
        cards.append((c, (M, y))); y += h + GAP
    # legend + credit
    lf, items, ly = font(24), [(CORAL, "wrong word"), (AMBER, "extra word"), (None, "missed word")], H - 76
    widths = [26 + lf.getlength(t) for _, t in items]; x = (W - sum(widths) - 40 * (len(items) - 1)) / 2
    for (col, t), wdt in zip(items, widths):
        if col: d.rounded_rectangle((x, ly + 5, x + 16, ly + 21), 4, fill=col)
        else: d.text((x + 8, ly + 13), "·", font=font(34, "Bold"), fill=MUTED, anchor="mm")
        d.text((x + 26, ly), t, font=lf, fill=MUTED); x += wdt + 40
    d.text((W // 2, H - 22), args.credit, font=font(20), fill=MUTED, anchor="ms")
    fmt = lambda s: f"{int(s) // 60}:{int(s) % 60:02d}"

    def frame(t):
        img = base.copy(); dd = ImageDraw.Draw(img)
        px = int(x0 + clamp(t / dur) * (x1 - x0))
        if px > x0: img.paste(bright.crop((0, 0, px - x0, bright.height)), (x0, wt))
        dd.line((px, wt - 6, px, wb + 6), fill=TEXT, width=2)
        dd.ellipse((px - 6, wt - 12, px + 6, wt), fill=TEXT)
        dd.text((W - M - PAD, wy + 20), f"{fmt(min(t, dur))} / {fmt(dur)}", font=font(24, "SemiBold"), fill=TEXT, anchor="ra")
        for k, (c, (cx, cy_)) in enumerate(cards):
            a = ease((t - 0.6 * (k + 1)) / 0.45)
            if a <= 0: continue
            alpha = c.getchannel("A")
            img.paste(c, (cx, cy_ + int((1 - a) * 24)), alpha if a >= 1 else alpha.point(lambda v: int(v * a)))
        return img
    return frame, dur + 1.5, dur

def results_scene(args, rows, n_clips):  # rows: (label, wer, cer)
    best = min((r[1] for r in rows), default=0); maxv = max((r[1] for r in rows), default=1) or 1
    lab_f = font(30, "SemiBold")
    lw = min(340, max((lab_f.getlength(r[0]) for r in rows), default=100)) + 24
    def frame(t, still=False):
        img = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(img); y = 64
        if still:
            for ln in wrap(args.title, font(60, "Bold"), W - 2 * M): d.text((M, y), ln, font=font(60, "Bold"), fill=TEXT); y += 74
        else:
            d.text((M, y), "RESULTS", font=font(28, "Bold"), fill=TEAL); y += 44
        top = y + 20; d.rounded_rectangle((M, top, W - M, H - 90), 24, fill=PANEL); y = top + 32
        for ln in wrap(f"Word error rate on {n_clips} Swahili clips (lower is better)", font(30, "SemiBold"), W - 2 * M - 2 * PAD):
            d.text((M + PAD, y), ln, font=font(30, "SemiBold"), fill=TEXT); y += 42
        p = ease(t / 1.2); bx0 = M + PAD + lw; bx1 = W - M - PAD - 110
        rh = min(150, (H - 130 - y) / max(len(rows), 1)); y += 10
        for lab, wer, cer in rows:
            cy = y + rh / 2
            d.text((M + PAD, cy - 6), lab, font=fit_font(lab, lw - 20, 30, "SemiBold"), fill=TEXT, anchor="ls")
            sub = f"CER {round(cer * 100)}%" + ("  ·  (baseline)" if lab == args.baseline_label else "")
            d.text((M + PAD, cy + 26), sub, font=font(22), fill=MUTED, anchor="ls")
            d.rounded_rectangle((bx0, cy - 26, bx1, cy + 26), 14, fill=CHIP)
            ln = (wer / maxv) * (bx1 - bx0) * p
            if ln > 1: d.rounded_rectangle((bx0, cy - 26, bx0 + max(ln, 28), cy + 26), 14, fill=TEAL if wer == best else SLATE)
            d.text((bx0 + max(ln, 28) + 14, cy), f"{round(wer * 100 * p)}%", font=font(32, "Bold"), fill=TEXT, anchor="lm")
            y += rh
        d.text((W // 2, H - 40), args.credit, font=font(22), fill=MUTED, anchor="ms")
        return img
    return frame

def end_scene(args):
    def frame(t):
        img = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(img)
        lines = wrap(args.takeaway or args.title, font(52, "Bold"), W - 160)
        y = (H - (len(lines) * 66 + 220)) // 2 + int((1 - ease(t / 0.7)) * 20)
        for ln in lines: d.text((W // 2, y), ln, font=font(52, "Bold"), fill=TEXT, anchor="ma"); y += 66
        d.rounded_rectangle((W // 2 - 32, y + 30, W // 2 + 32, y + 36), 3, fill=TEAL); y += 76
        d.text((W // 2, y), args.repo, font=font(32, "SemiBold"), fill=TEAL, anchor="ma"); y += 56
        d.text((W // 2, y), args.credit, font=font(26), fill=MUTED, anchor="ma"); y += 44
        d.text((W // 2, y), "CPU only · faster-whisper / transformers", font=font(24), fill=MUTED, anchor="ma")
        return img
    return frame

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    A = ap.add_argument
    A("--summary", default="results/summary.csv"); A("--examples", default="results/examples.json")
    A("--example-id"); A("--systems", default="fw-tiny-forced,fw-base-forced,fw-small-forced")
    A("--labels", default="Whisper tiny,Whisper base,Whisper small")
    A("--chart-systems"); A("--chart-labels"); A("--baseline-label", default="")
    A("--out-video", default="media/swahili_asr_demo.mp4"); A("--out-still", default="media/swahili_asr_still.png")
    A("--out-chart", default="media/wer_by_model.png")
    A("--title", default="Can Whisper hear Swahili?")
    A("--subtitle", default="Open speech-to-text models on real Kenyan Swahili audio")
    A("--takeaway", default=""); A("--credit", default="Audio + text: Google FLEURS sw_ke (CC BY 4.0)")
    A("--repo", default="github.com/VisionX-ai/build-wednesday")
    args = ap.parse_args()
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()]
    def pair(sys_s, lab_s):
        ss, ls = split(sys_s), split(lab_s or "")
        return ss, ls + ss[len(ls):]
    systems, labels = pair(args.systems, args.labels)
    csys, clab = pair(args.chart_systems, args.chart_labels) if args.chart_systems else (systems, labels)

    data = json.loads(Path(args.examples).read_text(encoding="utf-8"))
    if isinstance(data, dict): data = data.get("examples") or list(data.values())
    ex = next((e for e in data if args.example_id is None or str(e.get("id")) == str(args.example_id)), None)
    if ex is None: raise SystemExit(f"example id {args.example_id!r} not found")
    apath = str(ex.get("audio") or ex.get("audio_path") or ex.get("wav") or "")
    cands = [Path(apath), Path(args.examples).parent / apath, Path(args.examples).parent.parent / apath]
    wav = next((p for p in cands if p.is_file()), None)
    if wav is None: raise SystemExit(f"audio not found: {apath}")
    audio, sr = sf.read(str(wav), dtype="float32", always_2d=True); audio = audio.mean(axis=1)

    with open(args.summary, newline="", encoding="utf-8") as fh: summ = {r["system"]: r for r in csv.DictReader(fh)}
    num = lambda r, k: float(r.get(k) or 0)
    crows, n_clips = [], None
    for s, lab in zip(csys, clab):
        if s not in summ: print(f"warning: {s} missing from {args.summary}"); continue
        crows.append((lab, num(summ[s], "wer"), num(summ[s], "cer"))); n_clips = n_clips or int(num(summ[s], "n"))

    for p in (args.out_video, args.out_still, args.out_chart): Path(p).parent.mkdir(parents=True, exist_ok=True)
    tframe, tdur, adur = transcript_scene(args, ex, systems, labels, audio, sr)
    rframe = results_scene(args, crows, n_clips or 100)
    tframe(tdur + 10).save(args.out_still)
    rframe(10, still=True).save(args.out_chart)

    scenes = [(2.5, title_scene(args)), (tdur, tframe), (4.5, rframe), (2.5, end_scene(args))]
    bg_img, nframes = Image.new("RGB", (W, H), BG), [round(d * FPS) for d, _ in scenes]
    tmpdir = tempfile.mkdtemp(); tmp_v = os.path.join(tmpdir, "video.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", tmp_v]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for (dur, fn), n in zip(scenes, nframes):
            for i in range(n):
                t = i / FPS; img = fn(t)
                a = clamp(min(t / 0.35, (n - 1 - i) / FPS / 0.25))
                if a < 1: img = Image.blend(bg_img, img, a)
                proc.stdin.write(img.tobytes())
    finally:
        proc.stdin.close(); rc = proc.wait()
    if rc: raise subprocess.CalledProcessError(rc, cmd)

    delay, total = round(nframes[0] / FPS * 1000), sum(nframes) / FPS
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp_v, "-i", str(wav), "-filter_complex",
                    f"[1:a]aformat=channel_layouts=stereo,adelay={delay}|{delay},apad[a]",
                    "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                    "-t", f"{total:.3f}", "-movflags", "+faststart", args.out_video], check=True)
    shutil.rmtree(tmpdir, ignore_errors=True)
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                              args.out_video], check=True, capture_output=True, text=True).stdout.strip()
        vdur = float(out)
    except Exception:
        vdur = total
    print(f"video : {args.out_video}  ({vdur:.2f} s, clip {adur:.2f} s)")
    print(f"still : {args.out_still}")
    print(f"chart : {args.out_chart}")

if __name__ == "__main__":
    main()
