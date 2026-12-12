# Render 720p (1280x720) 20 fps H.264 showcase videos from live 3D CraftGround rollouts.
# Pipeline: roll out agent in live Minecraft 1.21, trim static ticks, composite Pillow HUD
# and top-down minimap inset (PiP, picture-in-picture), and pipe raw RGB frames to ffmpeg H.264.
# Run from the repository root with: python -m src.render_3d_demos --help

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import time

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from src.cave_maps import get_cave_map
from src.environment import ACTION_NAMES, EGO_ACTION_NAMES, MCEnv
from src.procedural_caves import sample_procedural_cave


# video dimensions, frame rates, and overlay palette

VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
MINECRAFT_TPS = 20 # minecraft runs at 20 game ticks per second
DEFAULT_FPS = 20
TOP_BAR_H = 48

# dark translucent overlay colors (rgba) for the status bar, minimap card, and banners
BAR_BG = (12, 16, 24, 236)
CARD_BG = (12, 16, 24, 236)
BORDER_COL = (190, 206, 228, 224)
TEXT_WHITE = (245, 248, 252, 255)
TEXT_MUTED = (182, 194, 210, 255)
ACCENT_CYAN = (72, 232, 245, 255)
ACCENT_GREEN = (68, 222, 118, 255)
ACCENT_ORANGE = (250, 140, 58, 255)
ACCENT_RED = (245, 88, 88, 255)
ACCENT_YELLOW = (252, 225, 92, 255)


@dataclass
class StepClipData:
    """ Recorded CraftGround tick frames and HUD metadata for one episode rollout. """
    # frames: list of HxWx3 uint8 RGB first-person minecraft frames (one per captured tick)
    # minimaps: matching list of HxWx3 uint8 RGB top-down 2d cave maps aligned to frames
    # hud_states: matching list of dicts with keys {"step", "action", "diamonds", "elevation"}
    model_label: str
    cave_label: str
    action_mode: str
    total_diamonds: int
    max_steps: int
    frames: list
    minimaps: list
    hud_states: list
    is_success: bool
    in_lava: bool
    diamonds_collected: int
    total_steps: int


# font lookup and ffmpeg h.264 video encoder

def _load_font(size, bold=False):
    """ Load a sans-serif TrueType font with standard macOS and Linux fallbacks. """
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def find_ffmpeg_exe():
    """ Return system ffmpeg if installed, otherwise fall back to imageio_ffmpeg binary. """
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def encode_h264_mp4(frames, out_path, fps=DEFAULT_FPS, crf=20):
    """ Encode a list of HxWx3 uint8 RGB frames to browser-safe H.264 yuv420p MP4. """
    if not frames:
        raise ValueError("Cannot encode empty frame list")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    height, width, channels = frames[0].shape
    if channels != 3:
        raise ValueError(f"Expected RGB frames with 3 channels, got shape {frames[0].shape}")

    ffmpeg_exe = find_ffmpeg_exe()
    # stream raw rgb24 bytes over stdin (-i -) so we never write thousands of temp pngs to disk:
    # -an drops audio, yuv420p works in quicktime/slides/browsers, crf sets quality (lower = sharper),
    # and +faststart puts the mp4 index at the front so videos play immediately on drive or the web
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for frame in frames:
        # ffmpeg expects tightly packed uint8 bytes in row-major rgb order
        arr = np.ascontiguousarray(frame, dtype=np.uint8)
        proc.stdin.write(arr.tobytes())
    proc.stdin.close()
    stderr_bytes = proc.stderr.read()
    ret = proc.wait()
    if ret != 0:
        err_msg = stderr_bytes.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg H.264 encoding failed (exit {ret}): {err_msg}")
    return out_path


# pillow hud, minimap card, and title card overlays

def _draw_minimap_legend(draw, start_x, y, font):
    """ Draw the 3-swatch color key (Ore, Lava, Agent) underneath a 2D minimap. """
    items = (
        ((42, 222, 238, 255), "Ore"),
        ((235, 82, 26, 255), "Lava"),
        ((40, 205, 78, 255), "Agent"),
    )
    cur_x = start_x
    for color, label in items:
        draw.rectangle([cur_x, y + 2, cur_x + 10, y + 12], fill=color, outline=(255, 255, 255, 180))
        draw.text((cur_x + 14, y), label, font=font, fill=TEXT_WHITE)
        lb = draw.textbbox((0, 0), label, font=font)
        cur_x += 14 + (lb[2] - lb[0]) + 10


def _draw_minimap_card(canvas, minimap_rgb, elevation, target_box_px=216, margin_right=18, top_y=60):
    """ Overlay a top-right 2D minimap inset with border, elevation readout, and legend. """
    # top_y=60 leaves a 12px gap below the 48px top status bar
    mm_h, mm_w = minimap_rgb.shape[:2]
    scale = min(target_box_px / float(mm_w), target_box_px / float(mm_h))
    disp_w = max(64, int(round(mm_w * scale)))
    disp_h = max(64, int(round(mm_h * scale)))

    # use nearest-neighbor resize so grid tiles and block borders stay sharp
    mm_img = Image.fromarray(minimap_rgb).resize((disp_w, disp_h), Image.Resampling.NEAREST)

    pad = 8
    header_h = 22
    legend_h = 22
    card_w = max(disp_w + 2 * pad, 196)
    card_h = header_h + disp_h + legend_h + 2 * pad

    x0 = canvas.width - margin_right - card_w
    y0 = top_y
    x1 = x0 + card_w
    y1 = y0 + card_h

    # pillow ImageDraw overwrites pixels rather than alpha-blending translucent fills,
    # so draw semi-transparent boxes onto a blank RGBA layer and alpha_composite it over the frame
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=CARD_BG, outline=BORDER_COL, width=2)

    font_hdr = _load_font(13, bold=True)
    font_leg = _load_font(12, bold=False)

    # card header: title on left, minecraft vertical floor altitude (Y) on right
    draw.text((x0 + pad, y0 + 5), "TOP-DOWN MAP", font=font_hdr, fill=TEXT_MUTED)
    elev_txt = f"Y={elevation}"
    eb = draw.textbbox((0, 0), elev_txt, font=font_hdr)
    draw.text((x1 - pad - (eb[2] - eb[0]), y0 + 5), elev_txt, font=font_hdr, fill=ACCENT_YELLOW)

    # paste minimap centered horizontally inside card
    mm_x = x0 + (card_w - disp_w) // 2
    mm_y = y0 + pad + header_h - 4
    canvas = Image.alpha_composite(canvas, overlay)
    canvas.paste(mm_img.convert("RGBA"), (mm_x, mm_y))

    # second overlay pass draws the 1px frame and color legend on top of the pasted minimap
    overlay2 = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw2 = ImageDraw.Draw(overlay2)
    draw2.rectangle([mm_x - 1, mm_y - 1, mm_x + disp_w, mm_y + disp_h], outline=(215, 224, 236, 220), width=1)
    _draw_minimap_legend(draw2, x0 + pad, mm_y + disp_h + 6, font_leg)

    return Image.alpha_composite(canvas, overlay2)


def _draw_top_status_bar(canvas, model_label, cave_label, hud_state, max_steps, total_diamonds):
    """ Draw a translucent top HUD bar showing model, cave, step, action, and diamonds. """
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([0, 0, canvas.width, TOP_BAR_H], fill=BAR_BG)
    draw.line([(0, TOP_BAR_H - 1), (canvas.width, TOP_BAR_H - 1)], fill=(90, 110, 138, 200), width=2)

    font_title = _load_font(19, bold=True)
    font_sub = _load_font(17, bold=False)
    font_metric = _load_font(19, bold=True)

    # left side: model name and cave tag
    draw.text((18, 13), model_label, font=font_title, fill=TEXT_WHITE)
    mb = draw.textbbox((0, 0), model_label, font=font_title)
    sep_x = 18 + (mb[2] - mb[0]) + 14
    draw.text((sep_x, 14), f"|  {cave_label}", font=font_sub, fill=TEXT_MUTED)

    # right side: diamonds badge, step counter, and active action name
    diamonds = hud_state["diamonds"]
    step_num = hud_state["step"]
    action_txt = hud_state["action"]
    dia_txt = f"Diamonds: {diamonds}/{total_diamonds}"
    step_txt = f"Step: {step_num}/{max_steps}"

    db = draw.textbbox((0, 0), dia_txt, font=font_metric)
    dia_w = db[2] - db[0]
    dia_x = canvas.width - 18 - dia_w
    dia_col = ACCENT_GREEN if diamonds >= total_diamonds else ACCENT_CYAN
    draw.text((dia_x, 13), dia_txt, font=font_metric, fill=dia_col)

    sb = draw.textbbox((0, 0), step_txt, font=font_sub)
    step_w = sb[2] - sb[0]
    step_x = dia_x - 24 - step_w
    draw.text((step_x, 14), step_txt, font=font_sub, fill=TEXT_WHITE)

    if action_txt:
        ab = draw.textbbox((0, 0), action_txt, font=font_sub)
        act_w = ab[2] - ab[0]
        act_x = step_x - 24 - act_w
        # only draw the action label if there is at least 190px of room after the cave name
        if act_x > sep_x + 190:
            draw.text((act_x, 14), action_txt, font=font_sub, fill=ACCENT_YELLOW)

    return Image.alpha_composite(canvas, overlay)


def _draw_outcome_banner(canvas, text, color):
    """ Draw a centered outcome banner near the upper-middle frame at episode end. """
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font_big = _load_font(30, bold=True)
    tb = draw.textbbox((0, 0), text, font=font_big)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_x, pad_y = 28, 14
    cx = canvas.width // 2
    cy = 128 # sits below the top bar while keeping the center view and bottom pickaxe clear
    box = [cx - tw // 2 - pad_x, cy - th // 2 - pad_y, cx + tw // 2 + pad_x, cy + th // 2 + pad_y]
    draw.rounded_rectangle(box, radius=10, fill=(10, 14, 22, 226), outline=color, width=3)
    draw.text((cx - tw // 2, cy - th // 2 - 2), text, font=font_big, fill=color)
    return Image.alpha_composite(canvas, overlay)


def make_title_card(title, subtitle, width=VIDEO_WIDTH, height=VIDEO_HEIGHT, accent=ACCENT_CYAN):
    """ Render a dark divider card between sequential showcase chapters. """
    img = Image.new("RGBA", (width, height), (14, 18, 28, 255))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([42, 42, width - 42, height - 42], radius=16, outline=(62, 78, 104, 255), width=2)
    draw.line([(width // 2 - 140, height // 2 + 6), (width // 2 + 140, height // 2 + 6)], fill=accent, width=4)

    font_title = _load_font(42, bold=True)
    font_sub = _load_font(24, bold=False)

    tb = draw.textbbox((0, 0), title, font=font_title)
    draw.text(((width - (tb[2] - tb[0])) // 2, height // 2 - 68), title, font=font_title, fill=TEXT_WHITE)

    sb = draw.textbbox((0, 0), subtitle, font=font_sub)
    draw.text(((width - (sb[2] - sb[0])) // 2, height // 2 + 28), subtitle, font=font_sub, fill=TEXT_MUTED)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


# minecraft toast suppression and episode rollout recording

def _trim_duplicate_ticks(frames, minimaps, hud_states, max_frames=None, diff_thresh=0.25):
    """ Drop motionless duplicate ticks only when a clip exceeds max_frames. """
    if max_frames is None or len(frames) <= max_frames:
        return frames, minimaps, hud_states

    kept_f = [frames[0]]
    kept_m = [minimaps[0]]
    kept_h = [hud_states[0]]
    for i in range(1, len(frames)):
        # always preserve step boundaries and ticks with visible camera motion
        if hud_states[i]["step"] != hud_states[i - 1]["step"]:
            kept_f.append(frames[i])
            kept_m.append(minimaps[i])
            kept_h.append(hud_states[i])
            continue
        # diff_thresh is mean absolute rgb change on a 0 to 255 pixel scale
        diff = float(np.mean(np.abs(frames[i].astype(np.int16) - frames[i - 1].astype(np.int16))))
        if diff >= diff_thresh:
            kept_f.append(frames[i])
            kept_m.append(minimaps[i])
            kept_h.append(hud_states[i])

    # if still slightly above max_frames, subsample uniformly while preserving the final frame
    if len(kept_f) > max_frames:
        idxs = np.linspace(0, len(kept_f) - 1, max_frames).round().astype(int)
        kept_f = [kept_f[idx] for idx in idxs]
        kept_m = [kept_m[idx] for idx in idxs]
        kept_h = [kept_h[idx] for idx in idxs]
    return kept_f, kept_m, kept_h


def suppress_minecraft_toasts(env, wait_seconds=12.0):
    """ Pre-unlock mining recipes and story advancements, then wait for popups to clear. """
    # minecraft's ToastManager slides achievement and recipe popups into the top-right corner,
    # right over our minimap card, the first time an agent mines stone or diamond.
    # triggering them up front during warm-up keeps the actual recorded clips unobstructed.
    # env.env is the underlying raw craftground client created lazily by MCEnv.reset();
    # callers must run env.reset() first to boot minecraft or this returns early
    if env.mode != "craftground" or env.env is None:
        return

    from craftground.environment.action_space import no_op_v2

    # disable frame recording during warm-up so idle wait ticks are not saved into memory
    prev_record = env.record_frames
    env.record_frames = False
    try:
        # grant only the mining advancements that can trigger in our caves so they finish in ~2 toast batches
        cave_advancements = (
            "minecraft:story/mine_stone",
            "minecraft:story/iron_tools",
            "minecraft:story/mine_diamond",
        )
        env.env.add_command("gamerule announceAdvancements false")
        for adv in cave_advancements:
            env.env.add_command(f"advancement grant @p only {adv}")
        env.env.add_command("recipe give @p *")

        # ToastManager expires popups on real wall-clock time (~5s per batch, so 12s covers 2 batches);
        # stepping no_op_v2 every 0.05s (20 ticks/s) keeps the minecraft client ticking so popups animate out
        deadline = time.monotonic() + float(wait_seconds)
        while time.monotonic() < deadline:
            env.env.step(no_op_v2())
            time.sleep(0.05)
    finally:
        env.record_frames = prev_record


def record_episode_clip(
    env,
    select_action_fn,
    model_label,
    cave_label,
    reset_options=None,
    seed=50,
    max_steps=None,
    minimap_cell_px=24,
):
    """ Roll out one live CraftGround episode and collect tick frames, minimaps, and HUD states. """
    # reset_options={"cave_map": ...} swaps the cave inside a running craftground session without rebooting
    obs, info = env.reset(seed=seed, options=reset_options)
    limit = env.max_steps if max_steps is None else int(max_steps)
    # cardinal mode has 6 compass/jump/mine actions; egocentric mode has 5 heading-relative turn/move/jump/mine actions
    action_table = EGO_ACTION_NAMES if env.action_mode == "egocentric" else ACTION_NAMES
    total_diamonds = max(1, int(env.cave_map.total_diamonds))

    frames = []
    minimaps = []
    hud_states = []

    init_frame = env.render()
    prev_minimap = env.render_minimap(cell_px=minimap_cell_px)
    init_hud = {
        "step": 0,
        "action": "Spawn",
        "diamonds": int(info["diamonds_collected"]),
        "elevation": int(info["pos"][1]),
    }
    if init_frame is not None:
        frames.append(np.asarray(init_frame, dtype=np.uint8))
        minimaps.append(prev_minimap)
        hud_states.append(init_hud)

    terminated = False
    truncated = False
    steps = 0
    while not (terminated or truncated) and steps < limit:
        action = int(select_action_fn(obs, info))
        action_name = action_table.get(action, f"Action {action}")
        obs, _, terminated, truncated, info = env.step(action)
        steps += 1

        # with record_frames=True, craftground returns every 20-tps animation frame from this rl step in info["frames"]
        step_frames = info.get("frames", [])
        if not step_frames:
            fallback = env.render()
            if fallback is not None:
                step_frames = [np.asarray(fallback, dtype=np.uint8)]

        # flip the 2d minimap halfway through the step's animation ticks so the dot moves in sync with the 3d walk/turn
        curr_minimap = env.render_minimap(cell_px=minimap_cell_px)
        mid = len(step_frames) // 2
        curr_hud = {
            "step": steps,
            "action": action_name,
            "diamonds": int(info["diamonds_collected"]),
            "elevation": int(info["pos"][1]),
        }
        for idx, frm in enumerate(step_frames):
            frames.append(frm)
            minimaps.append(prev_minimap if idx < mid else curr_minimap)
            hud_states.append(curr_hud)
        prev_minimap = curr_minimap

    return StepClipData(
        model_label=model_label,
        cave_label=cave_label,
        action_mode=env.action_mode,
        total_diamonds=total_diamonds,
        max_steps=limit,
        frames=frames,
        minimaps=minimaps,
        hud_states=hud_states,
        is_success=bool(info["is_success"]),
        in_lava=bool(info["in_lava"]),
        diamonds_collected=int(info["diamonds_collected"]),
        total_steps=steps,
    )


# video compositors (fullscreen, side-by-side, 4x4 mosaic) and keyframe extraction

def _compose_pip_canvas(raw_rgb, mm_rgb, hud, clip):
    """ Draw the top status bar and top-right minimap card onto one 1280x720 POV frame. """
    img = Image.fromarray(raw_rgb)
    if img.size != (VIDEO_WIDTH, VIDEO_HEIGHT):
        img = img.resize((VIDEO_WIDTH, VIDEO_HEIGHT), Image.Resampling.BILINEAR)
    canvas = img.convert("RGBA")
    canvas = _draw_top_status_bar(
        canvas, clip.model_label, clip.cave_label, hud, clip.max_steps, clip.total_diamonds
    )
    return _draw_minimap_card(canvas, mm_rgb, hud["elevation"])


def compose_fullscreen_pip(clip, intro_hold=12, outro_hold=26, max_body_frames=420):
    """ Composite a full 1280x720 PiP video sequence with status bar, minimap, and end banner. """
    # intro_hold and outro_hold are frame counts at 20 fps (e.g. 12 frames = 0.6s, 26 frames = 1.3s)
    frames, minimaps, hud_states = _trim_duplicate_ticks(
        clip.frames, clip.minimaps, clip.hud_states, max_frames=max_body_frames
    )
    rendered = [
        np.asarray(_compose_pip_canvas(raw_rgb, mm_rgb, hud, clip).convert("RGB"), dtype=np.uint8)
        for raw_rgb, mm_rgb, hud in zip(frames, minimaps, hud_states)
    ]
    if not rendered:
        return []

    out = [rendered[0]] * max(0, intro_hold) + rendered

    # reuse the last frame with a closing win, lava, or timeout banner held for outro_hold frames
    end_canvas = _compose_pip_canvas(frames[-1], minimaps[-1], hud_states[-1], clip)
    if clip.is_success:
        banner = f"ALL DIAMONDS FOUND! ({clip.diamonds_collected}/{clip.total_diamonds} in {clip.total_steps} steps)"
        bcol = ACCENT_GREEN
    elif clip.in_lava:
        banner = f"FELL IN LAVA ({clip.diamonds_collected}/{clip.total_diamonds} diamonds)"
        bcol = ACCENT_RED
    else:
        banner = f"TIMEOUT ({clip.diamonds_collected}/{clip.total_diamonds} diamonds in {clip.total_steps} steps)"
        bcol = ACCENT_ORANGE
    end_canvas = _draw_outcome_banner(end_canvas, banner, bcol)
    end_rgb = np.asarray(end_canvas.convert("RGB"), dtype=np.uint8)
    out.extend([end_rgb] * max(0, outro_hold))
    return out


def compose_side_by_side_pip(
    left_clip,
    right_clip,
    header_title,
    cave_subtitle,
    intro_hold=12,
    outro_hold=30,
    max_body_frames=420,
):
    """ Composite two 16:9 CraftGround rollouts side-by-side inside a 1280x720 comparison frame. """
    lf, lm, lh = _trim_duplicate_ticks(
        left_clip.frames, left_clip.minimaps, left_clip.hud_states, max_frames=max_body_frames
    )
    rf, rm, rh = _trim_duplicate_ticks(
        right_clip.frames, right_clip.minimaps, right_clip.hud_states, max_frames=max_body_frames
    )
    n_frames = max(len(lf), len(rf))

    # two 16:9 panels (616x346) fit across 1280px with 16px outer margins and a 16px center gutter
    pov_w, pov_h = 616, 346
    left_x, right_x = 16, 648
    pov_y = 92
    mm_box = 204
    mm_y = pov_y + pov_h + 18

    font_hdr = _load_font(20, bold=True)
    font_sub = _load_font(16, bold=False)
    font_panel = _load_font(18, bold=True)
    font_stat = _load_font(17, bold=False)
    font_badge = _load_font(20, bold=True)
    font_leg = _load_font(12, bold=False)

    def _status_text(clip):
        if clip.is_success:
            return f"WIN: {clip.diamonds_collected}/{clip.total_diamonds} ({clip.total_steps} steps)", ACCENT_GREEN
        if clip.in_lava:
            return f"LAVA DEATH ({clip.diamonds_collected}/{clip.total_diamonds})", ACCENT_RED
        return f"TIMEOUT ({clip.diamonds_collected}/{clip.total_diamonds})", ACCENT_ORANGE

    composed = []
    for idx in range(n_frames):
        # whichever agent finishes first stays frozen on its final frame with its status badge
        li = min(idx, len(lf) - 1)
        ri = min(idx, len(rf) - 1)
        left_done = idx >= len(lf) - 1
        right_done = idx >= len(rf) - 1

        canvas = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (14, 18, 28, 255))
        draw = ImageDraw.Draw(canvas)

        # top title strip
        draw.rectangle([0, 0, VIDEO_WIDTH, TOP_BAR_H], fill=BAR_BG)
        draw.line([(0, TOP_BAR_H - 1), (VIDEO_WIDTH, TOP_BAR_H - 1)], fill=(90, 110, 138, 200), width=2)
        draw.text((18, 12), header_title, font=font_hdr, fill=TEXT_WHITE)
        sb = draw.textbbox((0, 0), cave_subtitle, font=font_sub)
        draw.text((VIDEO_WIDTH - 18 - (sb[2] - sb[0]), 15), cave_subtitle, font=font_sub, fill=TEXT_MUTED)

        # vertical divider between left and right halves
        draw.line([(VIDEO_WIDTH // 2, TOP_BAR_H + 8), (VIDEO_WIDTH // 2, VIDEO_HEIGHT - 16)], fill=(65, 80, 105, 255), width=2)

        panels = [
            (left_x, left_clip, lf[li], lm[li], lh[li], left_done, ACCENT_ORANGE),
            (right_x, right_clip, rf[ri], rm[ri], rh[ri], right_done, ACCENT_CYAN),
        ]
        for px, clip, pov_rgb, mm_rgb, hud, is_done, accent in panels:
            # panel title and diamond counter above the 3d view
            draw.text((px + 2, 58), clip.model_label, font=font_panel, fill=accent)
            dia_txt = f"Diamonds: {hud['diamonds']}/{clip.total_diamonds}"
            db = draw.textbbox((0, 0), dia_txt, font=font_panel)
            dcol = ACCENT_GREEN if hud["diamonds"] >= clip.total_diamonds else ACCENT_CYAN
            draw.text((px + pov_w - (db[2] - db[0]) - 2, 58), dia_txt, font=font_panel, fill=dcol)

            # 3d minecraft pov frame
            pov_img = Image.fromarray(pov_rgb).resize((pov_w, pov_h), Image.Resampling.LANCZOS)
            canvas.paste(pov_img.convert("RGBA"), (px, pov_y))
            border_c = ACCENT_GREEN if (is_done and clip.is_success) else (ACCENT_RED if (is_done and clip.in_lava) else BORDER_COL)
            draw.rectangle([px - 1, pov_y - 1, px + pov_w, pov_y + pov_h], outline=border_c, width=2)

            # bottom row: top-down minimap on left, step/elevation/action stats on right
            mm_h, mm_w = mm_rgb.shape[:2]
            scale = min(mm_box / float(mm_w), mm_box / float(mm_h))
            dw, dh = max(64, int(round(mm_w * scale))), max(64, int(round(mm_h * scale)))
            mm_img = Image.fromarray(mm_rgb).resize((dw, dh), Image.Resampling.NEAREST)
            canvas.paste(mm_img.convert("RGBA"), (px + 4, mm_y))
            draw.rectangle([px + 3, mm_y - 1, px + 4 + dw, mm_y + dh], outline=BORDER_COL, width=1)
            _draw_minimap_legend(draw, px + 4, mm_y + dh + 6, font_leg)

            info_x = px + dw + 24
            draw.text((info_x, mm_y + 8), f"Step: {hud['step']} / {clip.max_steps}", font=font_stat, fill=TEXT_WHITE)
            draw.text((info_x, mm_y + 38), f"Elevation: Y = {hud['elevation']}", font=font_stat, fill=ACCENT_YELLOW)
            draw.text((info_x, mm_y + 68), f"Action: {hud['action']}", font=font_stat, fill=TEXT_MUTED)
            draw.text((info_x, mm_y + 98), f"Mode: {clip.action_mode}", font=font_stat, fill=TEXT_MUTED)

            if is_done:
                st_txt, st_col = _status_text(clip)
                draw.rounded_rectangle(
                    [info_x - 6, mm_y + 136, px + pov_w - 4, mm_y + 182],
                    radius=8,
                    fill=(18, 24, 36, 235),
                    outline=st_col,
                    width=2,
                )
                draw.text((info_x + 8, mm_y + 147), st_txt, font=font_badge, fill=st_col)

        composed.append(np.asarray(canvas.convert("RGB"), dtype=np.uint8))

    if not composed:
        return []
    return [composed[0]] * max(0, intro_hold) + composed + [composed[-1]] * max(0, outro_hold)


def compose_4x4_mosaic(tiles, fps=30, speed_factor=2.0, intro_hold=12, outro_hold=54):
    """ Composite 16 live 320x180 CraftGround rollouts into one 1280x720 4x4 grid with no minimap. """
    # each item in tiles is a dict built by render_16_caves_mosaic with keys:
    #   "frames": list of 320x180x3 uint8 RGB frames, "diamonds_per_frame": matching int counts,
    #   "total_diamonds": int, "tier": "in_dist" or "ood" (larger out-of-distribution cave),
    #   "seed": int cave seed, "win": bool
    if len(tiles) != 16:
        raise ValueError(f"Expected exactly 16 tiles for 4x4 mosaic, got {len(tiles)}")

    tile_w, tile_h = 320, 180
    max_ticks = max(len(t["frames"]) for t in tiles)
    # minecraft captures at 20 ticks/s; at 2x speed (40 ticks/s) into 30 fps output, each frame advances 1.33 ticks
    ticks_per_out_frame = (MINECRAFT_TPS * float(speed_factor)) / float(fps)
    n_body = max(1, int(np.ceil((max_ticks - 1) / ticks_per_out_frame)) + 1)

    font_tag = _load_font(12, bold=True)
    font_clear = _load_font(11, bold=True)

    composed = []
    for out_i in range(n_body):
        tick_idx = min(max_ticks - 1, int(round(out_i * ticks_per_out_frame)))
        canvas = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (12, 16, 24, 255))
        overlay = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        for slot, tile in enumerate(tiles):
            row = slot // 4
            col = slot % 4
            x0 = col * tile_w
            y0 = row * tile_h

            n_f = len(tile["frames"])
            fi = min(tick_idx, n_f - 1)
            is_done = tick_idx >= n_f - 1 and tile["win"]

            frm = Image.fromarray(tile["frames"][fi])
            if frm.size != (tile_w, tile_h):
                frm = frm.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            canvas.paste(frm.convert("RGBA"), (x0, y0))

            # top-left cave seed and live diamond counter pill (no minimap in 4x4 mode)
            dia = tile["diamonds_per_frame"][fi]
            tot = tile["total_diamonds"]
            prefix = "OOD " if tile["tier"] == "ood" else ""
            tag_txt = f"{prefix}#{tile['seed']}  {dia}/{tot}"
            tb = draw.textbbox((0, 0), tag_txt, font=font_tag)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            draw.rounded_rectangle(
                [x0 + 6, y0 + 6, x0 + 6 + tw + 12, y0 + 6 + th + 6],
                radius=4,
                fill=(10, 14, 22, 200),
            )
            tag_col = ACCENT_GREEN if is_done else TEXT_WHITE
            draw.text((x0 + 12, y0 + 8), tag_txt, font=font_tag, fill=tag_col)

            if is_done:
                # freeze cleared tiles on their winning frame with a green border and CLEAR badge
                cb = draw.textbbox((0, 0), "CLEAR", font=font_clear)
                cw, ch = cb[2] - cb[0], cb[3] - cb[1]
                cx1 = x0 + tile_w - 6
                cx0 = cx1 - cw - 12
                draw.rounded_rectangle(
                    [cx0, y0 + 6, cx1, y0 + 6 + ch + 6],
                    radius=4,
                    fill=(14, 48, 26, 225),
                    outline=ACCENT_GREEN,
                    width=1,
                )
                draw.text((cx0 + 6, y0 + 8), "CLEAR", font=font_clear, fill=ACCENT_GREEN)
                draw.rectangle(
                    [x0 + 1, y0 + 1, x0 + tile_w - 2, y0 + tile_h - 2],
                    outline=ACCENT_GREEN,
                    width=2,
                )
            else:
                draw.rectangle(
                    [x0, y0, x0 + tile_w - 1, y0 + tile_h - 1],
                    outline=(24, 30, 42, 255),
                    width=1,
                )

        # 2px dark dividers separating the 4x4 grid cells
        for k in (1, 2, 3):
            gx = k * tile_w
            gy = k * tile_h
            draw.line([(gx, 0), (gx, VIDEO_HEIGHT)], fill=(12, 16, 24, 255), width=2)
            draw.line([(0, gy), (VIDEO_WIDTH, gy)], fill=(12, 16, 24, 255), width=2)

        merged = Image.alpha_composite(canvas, overlay).convert("RGB")
        composed.append(np.asarray(merged, dtype=np.uint8))

    # outro_hold=54 at 30 fps holds the final 16/16 cleared mosaic for 1.8s
    return [composed[0]] * max(0, intro_hold) + composed + [composed[-1]] * max(0, outro_hold)


def extract_keyframes(frames, out_dir, prefix, count=4):
    """ Save evenly spaced showcase keyframe PNGs for visual inspection and slide backups. """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not frames:
        return []

    # sample between 12% and 94% of the clip to skip identical intro/outro hold frames
    start_idx = min(len(frames) - 1, max(0, int(len(frames) * 0.12)))
    end_idx = min(len(frames) - 1, max(start_idx, int(len(frames) * 0.94)))
    idxs = np.linspace(start_idx, end_idx, count).round().astype(int)
    saved = []
    for k, idx in enumerate(idxs, start=1):
        path = out_dir / f"{prefix}_kf{k}.png"
        Image.fromarray(frames[int(idx)]).save(path)
        saved.append(path)
    return saved


# model checkpoint loaders
# "sb3" = Stable-Baselines3 PPO models trained on procedural caves;
# "flagship" = sb3_c_ego_7x5x7 (egocentric 2.5d-cnn stacking 5 vertical 7x7 slices as 2d conv channels);
# "scratch" = our custom from-scratch PyTorch/NumPy agents saved under src/outputs/

def load_sb3_agent(checkpoint_path, env):
    """ Load a trained Stable-Baselines3 PPO checkpoint via our cross-NumPy loader. """
    from src.models.sb3_ppo import load_sb3_checkpoint, predict_sb3_action

    path = Path(checkpoint_path)
    # fall back to sibling .pt weights when bulky .zip archives are not stored in git
    # (colab saves .zip pickles with numpy 2, while local runs use numpy 1.26;
    # src/models/sb3_ppo/checkpoint.py handles both formats)
    if not path.exists() and path.suffix == ".zip" and path.with_suffix(".pt").is_file():
        path = path.with_suffix(".pt")
    model = load_sb3_checkpoint(path, env=env, device="cpu")

    # use deterministic greedy actions so showcase clips are reproducible
    def _select(obs, info):
        return predict_sb3_action(model, obs, deterministic=True)

    return _select


def load_dqn_checkpoint(checkpoint_path, seed=50):
    """ Load a saved from-scratch DQN .pt checkpoint directly on CPU using its embedded metadata. """
    from src.models.dqn.agent import DQN

    path = Path(checkpoint_path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    s_size, a_size, h_size = data["architecture"]
    agent = DQN(
        s_size=s_size,
        a_size=a_size,
        h_size=h_size,
        device="cpu",
        metadata=data["metadata"],
        seed=seed,
    )
    agent.load(path)

    def _select(obs, info):
        with torch.no_grad():
            return int(agent.act(obs))

    return _select


def load_scratch_agent(agent_name, scratch_dir, env, seed=50):
    """ Load one of our custom from-scratch agents from scratch_dir (usually src/outputs). """
    from src.evaluate import CHECKPOINTS, load_agents, q_policy_for_cave

    scratch_dir = Path(scratch_dir)
    if agent_name == "DQN":
        # delegate to load_dqn_checkpoint so DQN loads with its own saved cave metadata
        # and runs zero-shot on unseen caves (also supports the procedural_study fallback path)
        dqn_path = scratch_dir / "dqn_easy_cave.pt"
        if not dqn_path.is_file():
            dqn_path = scratch_dir / "procedural_study" / "dqn_easy_cave.pt"
        return load_dqn_checkpoint(dqn_path, seed=seed)

    agents, _ = load_agents(output_dir=scratch_dir, seed=seed, checkpoints={agent_name: CHECKPOINTS[agent_name]})
    agent = agents[agent_name]
    if agent_name == "Q-learning":
        # wrap the saved Q-table with target-cave dimensions from env (caller must reset env to that cave first)
        agent = q_policy_for_cave(agent, env, seed)

    def _select(obs, info):
        with torch.no_grad():
            return int(agent.act(obs))

    return _select


# showcase clip render pipelines
# CraftGround notes shared by the render functions below:
# - each minecraft client process locks its render resolution (640x360, 1280x720, or 320x180)
#   and action/obs mode (cardinal + legacy 34-dim vs egocentric + 7x5x7 voxels), so we group clips
#   that share the same resolution/mode into one session and swap caves via reset(options={"cave_map": ...})
# - incrementing port (port, port + 1, port + 2, ...) prevents bind collisions while a closed jvm exits
# - calling env.reset(seed=50) before suppress_minecraft_toasts boots the minecraft client first;
#   record_episode_clip then resets to start the recorded episode
# - cave tiers: in_dist = training-scale procedural caves (2000xx seeds);
#   ood = larger out-of-distribution caves (3000xx seeds)
#
# showcase video catalog (grouped by cli mode flag):
#   --render-all (clips 1 to 3):
#     clip 1: cardinal_vs_egocentric_3d.mp4 (6-action scratch PPO vs 5-action flagship on medium_cave)
#     clip 2: flagship_unseen_procedural_3d.mp4 (full-screen 720p flagship on unseen in_dist cave)
#     clip 3: flagship_ood_or_contrast_3d.mp4 (scratch baseline vs flagship on ood cave; also --only-clip3)
#   --render-followup (videos 4 to 6):
#     video 4: scratch_easy_med_fail_proc_3d.mp4 (3-chapter reel: easy win, medium transfer, 3d failure)
#     video 5: multicave_dqn_procedural_3d.mp4 (multi-cave 34-dim DQN vs flagship 7x5x7 PPO side-by-side)
#     video 6: flagship_hard_ood_solo_3d.mp4 (full-screen 720p flagship solo on larger 3-diamond ood cave)
#   --render-mosaic:
#     mosaic: flagship_16_caves_4x4_grid_3d.mp4 (16 unseen caves in one 4x4 grid at 2x speed)

def _run_smoke_demo(out_mp4, keyframe_dir, port=8027):
    """ Run a quick scripted 720p PiP test on procedural seed 200021 to verify encoding and HUD. """
    from src.environment import EgocentricAction

    cave = sample_procedural_cave("in_dist", seed=200021)
    scripted = [
        EgocentricAction.TURN_LEFT,
        EgocentricAction.MOVE_FORWARD,
        EgocentricAction.TURN_LEFT,
        EgocentricAction.MOVE_FORWARD,
        EgocentricAction.MOVE_FORWARD,
        EgocentricAction.TURN_LEFT,
        EgocentricAction.MINE_FRONT,
        EgocentricAction.TURN_RIGHT,
        EgocentricAction.MOVE_FORWARD,
        EgocentricAction.TURN_RIGHT,
        EgocentricAction.MOVE_FORWARD,
        EgocentricAction.TURN_LEFT,
        EgocentricAction.JUMP_FORWARD,
        EgocentricAction.MOVE_FORWARD,
        EgocentricAction.MOVE_FORWARD,
        EgocentricAction.JUMP_FORWARD,
        EgocentricAction.TURN_LEFT,
        EgocentricAction.MOVE_FORWARD,
        EgocentricAction.TURN_RIGHT,
        EgocentricAction.MOVE_FORWARD,
        EgocentricAction.MINE_FRONT,
    ]
    step_idx = {"i": 0}

    def _script_policy(obs, info):
        act = int(scripted[min(step_idx["i"], len(scripted) - 1)])
        step_idx["i"] += 1
        return act

    env = MCEnv(
        cave_map=cave,
        mode="craftground",
        action_mode="egocentric",
        obs_mode="voxel_7x5x7",
        max_steps=len(scripted),
        port=port,
        image_width=VIDEO_WIDTH,
        image_height=VIDEO_HEIGHT,
        record_frames=True,
    )
    try:
        env.reset(seed=50)
        suppress_minecraft_toasts(env)
        clip = record_episode_clip(
            env,
            _script_policy,
            model_label="Egocentric 3D Preview",
            cave_label="Unseen Procedural Cave (Seed 200021)",
            max_steps=len(scripted),
        )
    finally:
        env.close()

    final_frames = compose_fullscreen_pip(clip)
    encode_h264_mp4(final_frames, out_mp4, fps=DEFAULT_FPS)
    saved_kf = extract_keyframes(final_frames, keyframe_dir, "smoke_720p", count=4)
    print(f"encoded {len(final_frames)} frames ({len(final_frames)/DEFAULT_FPS:.1f}s) to {out_mp4}")
    print(f"saved {len(saved_kf)} keyframes to {keyframe_dir}")


def _encode_ood_contrast_clip(clip_left, clip_right, ood_cave, ood_seed, contrast_agent, out_dir, keyframes_dir):
    """ Composite, encode, and summarize Clip 3 (scratch vs flagship side-by-side on an OOD cave). """
    frames = compose_side_by_side_pip(
        clip_left,
        clip_right,
        header_title="Zero-Shot on Unseen Harder OOD 3D Cave (3 Multi-Level Diamonds)",
        cave_subtitle=f"OOD Procedural Cave #{ood_seed} ({ood_cave.width}x{ood_cave.height}x{ood_cave.length}, 3 levels)",
        intro_hold=10,
        outro_hold=32,
        max_body_frames=420,
    )
    mp4_path = encode_h264_mp4(frames, out_dir / "flagship_ood_or_contrast_3d.mp4", fps=DEFAULT_FPS)
    kf_paths = extract_keyframes(frames, keyframes_dir, "flagship_ood_or_contrast_3d", count=4)
    return {
        "path": str(mp4_path),
        "frames": len(frames),
        "duration_s": round(len(frames) / DEFAULT_FPS, 2),
        "ood_seed": ood_seed,
        "left": {
            "agent": contrast_agent,
            "steps": clip_left.total_steps,
            "win": clip_left.is_success,
            "lava": clip_left.in_lava,
            "diamonds": clip_left.diamonds_collected,
        },
        "right": {
            "steps": clip_right.total_steps,
            "win": clip_right.is_success,
            "lava": clip_right.in_lava,
            "diamonds": clip_right.diamonds_collected,
        },
        "keyframes": [str(p) for p in kf_paths],
    }


def render_clip3_contrast(
    out_dir,
    keyframes_dir,
    flagship_ckpt="src/outputs/procedural_study/sb3_c_ego_7x5x7/best_model.zip",
    scratch_dir="src/outputs",
    ood_seed=300036,
    contrast_agent="REINFORCE",
    port=8031,
):
    """ Render only Clip 3 (side-by-side zero-shot harder OOD contrast) live in CraftGround. """
    out_dir = Path(out_dir)
    keyframes_dir = Path(keyframes_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keyframes_dir.mkdir(parents=True, exist_ok=True)
    ood_cave = sample_procedural_cave("ood", seed=ood_seed)

    # left panel: cardinal 640x360 session for the from-scratch baseline (capped at 50 steps for pacing)
    print(f"[render] booting CraftGround (cardinal 640x360) for Scratch {contrast_agent} on OOD {ood_seed}", flush=True)
    env_card = MCEnv(
        cave_map=ood_cave,
        mode="craftground",
        action_mode="cardinal",
        obs_mode="legacy",
        max_steps=60,
        port=port,
        image_width=640,
        image_height=360,
        record_frames=True,
    )
    try:
        env_card.reset(seed=50)
        suppress_minecraft_toasts(env_card)
        # reset to ood_cave before loading contrast_agent so q_policy_for_cave sees ood_cave if Q-learning is chosen
        env_card.reset(seed=50, options={"cave_map": ood_cave})
        contrast_policy = load_scratch_agent(contrast_agent, scratch_dir, env_card, seed=50)
        clip3_left = record_episode_clip(
            env_card,
            contrast_policy,
            model_label=f"Single-Cave Scratch {contrast_agent} (Zero-Shot)",
            cave_label=f"Unseen OOD 3D Cave (Seed {ood_seed})",
            reset_options={"cave_map": ood_cave},
            seed=50,
            max_steps=50,
        )
        print(
            f"[render] clip3_left (Scratch {contrast_agent} on OOD {ood_seed}): steps={clip3_left.total_steps}, "
            f"win={clip3_left.is_success}, lava={clip3_left.in_lava}, "
            f"diam={clip3_left.diamonds_collected}/{clip3_left.total_diamonds}, raw_frames={len(clip3_left.frames)}",
            flush=True,
        )
    finally:
        env_card.close()

    # right panel: egocentric 640x360 session on port + 1 for the flagship 2.5d-cnn ppo checkpoint
    print(f"[render] booting CraftGround (egocentric 640x360) for Flagship on OOD {ood_seed}", flush=True)
    env_ego = MCEnv(
        cave_map=ood_cave,
        mode="craftground",
        action_mode="egocentric",
        obs_mode="voxel_7x5x7",
        max_steps=80,
        port=port + 1,
        image_width=640,
        image_height=360,
        record_frames=True,
    )
    try:
        env_ego.reset(seed=50)
        suppress_minecraft_toasts(env_ego)
        flagship_policy = load_sb3_agent(flagship_ckpt, env_ego)
        clip3_right = record_episode_clip(
            env_ego,
            flagship_policy,
            model_label="Flagship Egocentric SB3 PPO (2.5D-CNN, Zero-Shot)",
            cave_label=f"Unseen OOD 3D Cave (Seed {ood_seed})",
            reset_options={"cave_map": ood_cave},
            seed=50,
            max_steps=80,
        )
        print(
            f"[render] clip3_right (Flagship Ego on OOD {ood_seed}): steps={clip3_right.total_steps}, "
            f"win={clip3_right.is_success}, lava={clip3_right.in_lava}, "
            f"diam={clip3_right.diamonds_collected}/{clip3_right.total_diamonds}, raw_frames={len(clip3_right.frames)}",
            flush=True,
        )
    finally:
        env_ego.close()

    entry = _encode_ood_contrast_clip(
        clip3_left, clip3_right, ood_cave, ood_seed, contrast_agent, out_dir, keyframes_dir
    )
    summary_path = out_dir / "render_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    summary["flagship_ood_or_contrast_3d"] = entry
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[render] done clip 3: {entry['duration_s']}s ({entry['frames']} frames)", flush=True)
    return entry


def render_showcase_trilogy(
    out_dir,
    keyframes_dir,
    flagship_ckpt="src/outputs/procedural_study/sb3_c_ego_7x5x7/best_model.zip",
    scratch_dir="src/outputs",
    in_dist_seed=200033,
    ood_seed=300036,
    contrast_agent="REINFORCE",
    port=8028,
):
    """ Render the first 3 720p 20fps H.264 showcase clips live in CraftGround Minecraft 1.21. """
    # clips 1 and 3 are recorded first so both side-by-side comparisons share the same 640x360 sessions
    # before we launch a separate 1280x720 fullscreen session for clip 2
    out_dir = Path(out_dir)
    keyframes_dir = Path(keyframes_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keyframes_dir.mkdir(parents=True, exist_ok=True)

    medium_cave = get_cave_map("medium_cave")
    in_dist_cave = sample_procedural_cave("in_dist", seed=in_dist_seed)
    ood_cave = sample_procedural_cave("ood", seed=ood_seed)

    # merge into render_summary.json if it already exists so previous follow-up or mosaic entries stay intact
    summary_path = out_dir / "render_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}

    # session 1: cardinal 640x360 rollouts for the left panels of clip 1 (medium_cave) and clip 3 (ood)
    print("[render] booting CraftGround (cardinal 640x360) for scratch baseline rollouts", flush=True)
    env_card = MCEnv(
        cave_map=medium_cave,
        mode="craftground",
        action_mode="cardinal",
        obs_mode="legacy",
        max_steps=80,
        port=port,
        image_width=640,
        image_height=360,
        record_frames=True,
    )
    try:
        env_card.reset(seed=50)
        suppress_minecraft_toasts(env_card)

        ppo_policy = load_scratch_agent("PPO", scratch_dir, env_card, seed=50)
        clip1_left = record_episode_clip(
            env_card,
            ppo_policy,
            model_label="Cardinal Scratch PPO (6 Actions)",
            cave_label="medium_cave (10x4x10)",
            reset_options={"cave_map": medium_cave},
            seed=50,
            max_steps=60,
        )
        print(
            f"[render] clip1_left (Cardinal PPO on medium_cave): steps={clip1_left.total_steps}, "
            f"win={clip1_left.is_success}, diam={clip1_left.diamonds_collected}/{clip1_left.total_diamonds}, "
            f"raw_frames={len(clip1_left.frames)}",
            flush=True,
        )

        # reset to ood_cave before loading contrast_agent so q_policy_for_cave sees ood_cave if Q-learning is chosen
        env_card.reset(seed=50, options={"cave_map": ood_cave})
        contrast_policy = load_scratch_agent(contrast_agent, scratch_dir, env_card, seed=50)
        clip3_left = record_episode_clip(
            env_card,
            contrast_policy,
            model_label=f"Single-Cave Scratch {contrast_agent} (Zero-Shot)",
            cave_label=f"Unseen OOD 3D Cave (Seed {ood_seed})",
            reset_options={"cave_map": ood_cave},
            seed=50,
            max_steps=50,
        )
        print(
            f"[render] clip3_left (Scratch {contrast_agent} on OOD {ood_seed}): steps={clip3_left.total_steps}, "
            f"win={clip3_left.is_success}, lava={clip3_left.in_lava}, "
            f"diam={clip3_left.diamonds_collected}/{clip3_left.total_diamonds}, raw_frames={len(clip3_left.frames)}",
            flush=True,
        )
    finally:
        env_card.close()

    # session 2: egocentric 640x360 rollouts on port + 1 for the right panels of clip 1 and clip 3
    print("[render] booting CraftGround (egocentric 640x360) for side-by-side Flagship rollouts", flush=True)
    env_ego_side_by_side = MCEnv(
        cave_map=medium_cave,
        mode="craftground",
        action_mode="egocentric",
        obs_mode="voxel_7x5x7",
        max_steps=80,
        port=port + 1,
        image_width=640,
        image_height=360,
        record_frames=True,
    )
    try:
        env_ego_side_by_side.reset(seed=50)
        suppress_minecraft_toasts(env_ego_side_by_side)
        flagship_policy = load_sb3_agent(flagship_ckpt, env_ego_side_by_side)

        clip1_right = record_episode_clip(
            env_ego_side_by_side,
            flagship_policy,
            model_label="Egocentric SB3 PPO (5 Actions, Smooth Turns)",
            cave_label="medium_cave (10x4x10)",
            reset_options={"cave_map": medium_cave},
            seed=50,
            max_steps=60,
        )
        print(
            f"[render] clip1_right (Flagship Ego on medium_cave): steps={clip1_right.total_steps}, "
            f"win={clip1_right.is_success}, diam={clip1_right.diamonds_collected}/{clip1_right.total_diamonds}, "
            f"raw_frames={len(clip1_right.frames)}",
            flush=True,
        )

        clip3_right = record_episode_clip(
            env_ego_side_by_side,
            flagship_policy,
            model_label="Flagship Egocentric SB3 PPO (2.5D-CNN, Zero-Shot)",
            cave_label=f"Unseen OOD 3D Cave (Seed {ood_seed})",
            reset_options={"cave_map": ood_cave},
            seed=50,
            max_steps=80,
        )
        print(
            f"[render] clip3_right (Flagship Ego on OOD {ood_seed}): steps={clip3_right.total_steps}, "
            f"win={clip3_right.is_success}, lava={clip3_right.in_lava}, "
            f"diam={clip3_right.diamonds_collected}/{clip3_right.total_diamonds}, raw_frames={len(clip3_right.frames)}",
            flush=True,
        )
    finally:
        env_ego_side_by_side.close()

    # encode clip 1: cardinal vs egocentric side-by-side
    frames_c1 = compose_side_by_side_pip(
        clip1_left,
        clip1_right,
        header_title="Cardinal 6-Action vs Egocentric 5-Action (Smooth 3D Turns)",
        cave_subtitle="medium_cave (10x4x10, lava trench + stone wall)",
        intro_hold=10,
        outro_hold=30,
        max_body_frames=360,
    )
    mp4_c1 = encode_h264_mp4(frames_c1, out_dir / "cardinal_vs_egocentric_3d.mp4", fps=DEFAULT_FPS)
    kf_c1 = extract_keyframes(frames_c1, keyframes_dir, "cardinal_vs_egocentric_3d", count=4)
    summary["cardinal_vs_egocentric_3d"] = {
        "path": str(mp4_c1),
        "frames": len(frames_c1),
        "duration_s": round(len(frames_c1) / DEFAULT_FPS, 2),
        "left": {"steps": clip1_left.total_steps, "win": clip1_left.is_success, "diamonds": clip1_left.diamonds_collected},
        "right": {"steps": clip1_right.total_steps, "win": clip1_right.is_success, "diamonds": clip1_right.diamonds_collected},
        "keyframes": [str(p) for p in kf_c1],
    }

    # encode clip 3: zero-shot harder ood contrast side-by-side
    summary["flagship_ood_or_contrast_3d"] = _encode_ood_contrast_clip(
        clip3_left, clip3_right, ood_cave, ood_seed, contrast_agent, out_dir, keyframes_dir
    )

    # session 3: native 1280x720 egocentric session on port + 2 for clip 2 (unseen in_dist cave)
    print(f"[render] booting CraftGround (egocentric native 1280x720) for unseen procedural seed {in_dist_seed}", flush=True)
    env_ego_hd = MCEnv(
        cave_map=in_dist_cave,
        mode="craftground",
        action_mode="egocentric",
        obs_mode="voxel_7x5x7",
        max_steps=80,
        port=port + 2,
        image_width=VIDEO_WIDTH,
        image_height=VIDEO_HEIGHT,
        record_frames=True,
    )
    try:
        env_ego_hd.reset(seed=50)
        suppress_minecraft_toasts(env_ego_hd)
        flagship_hd = load_sb3_agent(flagship_ckpt, env_ego_hd)

        clip2 = record_episode_clip(
            env_ego_hd,
            flagship_hd,
            model_label="Flagship Egocentric SB3 PPO (2.5D-CNN)",
            cave_label=f"Unseen 3D Procedural Cave #{in_dist_seed} ({in_dist_cave.width}x{in_dist_cave.height}x{in_dist_cave.length})",
            reset_options={"cave_map": in_dist_cave},
            seed=50,
            max_steps=80,
        )
        print(
            f"[render] clip2 (Flagship HD on in_dist {in_dist_seed}): steps={clip2.total_steps}, "
            f"win={clip2.is_success}, lava={clip2.in_lava}, "
            f"diam={clip2.diamonds_collected}/{clip2.total_diamonds}, raw_frames={len(clip2.frames)}",
            flush=True,
        )
    finally:
        env_ego_hd.close()

    frames_c2 = compose_fullscreen_pip(clip2, intro_hold=12, outro_hold=30, max_body_frames=420)
    mp4_c2 = encode_h264_mp4(frames_c2, out_dir / "flagship_unseen_procedural_3d.mp4", fps=DEFAULT_FPS)
    kf_c2 = extract_keyframes(frames_c2, keyframes_dir, "flagship_unseen_procedural_3d", count=4)
    summary["flagship_unseen_procedural_3d"] = {
        "path": str(mp4_c2),
        "frames": len(frames_c2),
        "duration_s": round(len(frames_c2) / DEFAULT_FPS, 2),
        "steps": clip2.total_steps,
        "win": clip2.is_success,
        "lava": clip2.in_lava,
        "diamonds": clip2.diamonds_collected,
        "total_diamonds": clip2.total_diamonds,
        "keyframes": [str(p) for p in kf_c2],
    }

    summary_path = out_dir / "render_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[render] done all 3 showcase clips, saved summary to {summary_path}", flush=True)
    return summary


def render_followup_trilogy(
    out_dir,
    keyframes_dir,
    flagship_ckpt="src/outputs/procedural_study/sb3_c_ego_7x5x7/best_model.zip",
    multicave_dqn_ckpt="src/outputs/procedural_study/dqn_multicave/best_model.pt",
    scratch_dir="src/outputs",
    proc_seed=200042,
    ood_solo_seed=300037,
    port=8033,
):
    """ Render videos 4, 5, and 6 (720p 20fps H.264) live in CraftGround Minecraft 1.21. """
    # video 4: 3-chapter scratch progression (easy win, medium transfer, procedural 3d failure)
    # video 5: multi-cave 34-dim scratch DQN vs flagship 7x5x7 egocentric PPO side-by-side
    # video 6: full-screen 720p flagship solo run on a larger 3-diamond ood cave
    out_dir = Path(out_dir)
    keyframes_dir = Path(keyframes_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keyframes_dir.mkdir(parents=True, exist_ok=True)

    easy_cave = get_cave_map("easy_cave")
    medium_cave = get_cave_map("medium_cave")
    proc_cave = sample_procedural_cave("in_dist", seed=proc_seed)
    ood_cave = sample_procedural_cave("ood", seed=ood_solo_seed)

    summary_path = out_dir / "render_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}

    # session 1: cardinal 640x360 rollouts shared by video 4 (chapters 2 and 3) and video 5 (left panel)
    print("[render] booting CraftGround (cardinal 640x360) for scratch progression and Multi-Cave DQN", flush=True)
    env_card = MCEnv(
        cave_map=medium_cave,
        mode="craftground",
        action_mode="cardinal",
        obs_mode="legacy",
        max_steps=60,
        port=port,
        image_width=640,
        image_height=360,
        record_frames=True,
    )
    try:
        env_card.reset(seed=50)
        suppress_minecraft_toasts(env_card)

        # video 4 chapter 2 left: scratch q-learning zero-shot on medium_cave
        # reset to medium_cave before loading q-learning because q_policy_for_cave reads env_card's active cave
        env_card.reset(seed=50, options={"cave_map": medium_cave})
        ql_med_policy = load_scratch_agent("Q-learning", scratch_dir, env_card, seed=50)
        ch2_left = record_episode_clip(
            env_card,
            ql_med_policy,
            model_label="Scratch Q-Learning (easy_cave)",
            cave_label="medium_cave (Zero-Shot)",
            reset_options={"cave_map": medium_cave},
            seed=50,
            max_steps=40, # shorter cap keeps failing rollouts brief in the 3-chapter reel
        )
        print(
            f"[render] ch2_left (Scratch Q-Learning on medium_cave): steps={ch2_left.total_steps}, "
            f"win={ch2_left.is_success}, lava={ch2_left.in_lava}, raw_frames={len(ch2_left.frames)}",
            flush=True,
        )

        # video 4 chapter 2 right: scratch ppo zero-shot on medium_cave
        ppo_policy = load_scratch_agent("PPO", scratch_dir, env_card, seed=50)
        ch2_right = record_episode_clip(
            env_card,
            ppo_policy,
            model_label="Scratch PPO (easy_cave)",
            cave_label="medium_cave (Zero-Shot)",
            reset_options={"cave_map": medium_cave},
            seed=50,
            max_steps=40,
        )
        print(
            f"[render] ch2_right (Scratch PPO on medium_cave): steps={ch2_right.total_steps}, "
            f"win={ch2_right.is_success}, lava={ch2_right.in_lava}, raw_frames={len(ch2_right.frames)}",
            flush=True,
        )

        # video 4 chapter 3 left: scratch a2c zero-shot on unseen procedural cave
        a2c_policy = load_scratch_agent("A2C", scratch_dir, env_card, seed=50)
        ch3_left = record_episode_clip(
            env_card,
            a2c_policy,
            model_label="Scratch A2C (easy_cave)",
            cave_label=f"Unseen 3D Cave #{proc_seed}",
            reset_options={"cave_map": proc_cave},
            seed=50,
            max_steps=25,
        )
        print(
            f"[render] ch3_left (Scratch A2C on proc {proc_seed}): steps={ch3_left.total_steps}, "
            f"win={ch3_left.is_success}, lava={ch3_left.in_lava}, raw_frames={len(ch3_left.frames)}",
            flush=True,
        )

        # video 4 chapter 3 right: scratch ppo on unseen procedural cave (18 steps is enough to show it stalling)
        ch3_right = record_episode_clip(
            env_card,
            ppo_policy,
            model_label="Scratch PPO (easy_cave)",
            cave_label=f"Unseen 3D Cave #{proc_seed}",
            reset_options={"cave_map": proc_cave},
            seed=50,
            max_steps=18,
        )
        print(
            f"[render] ch3_right (Scratch PPO on proc {proc_seed}): steps={ch3_right.total_steps}, "
            f"win={ch3_right.is_success}, lava={ch3_right.in_lava}, raw_frames={len(ch3_right.frames)}",
            flush=True,
        )

        # video 5 left: multi-cave scratch dqn on unseen procedural cave (34-step cap matches flagship runtime)
        mc_dqn_policy = load_dqn_checkpoint(multicave_dqn_ckpt, seed=50)
        dqn_left = record_episode_clip(
            env_card,
            mc_dqn_policy,
            model_label="Multi-Cave DQN (Procedural 3D, 34-dim)",
            cave_label=f"Unseen 3D Cave #{proc_seed}",
            reset_options={"cave_map": proc_cave},
            seed=50,
            max_steps=34,
        )
        print(
            f"[render] dqn_left (Multi-Cave DQN on proc {proc_seed}): steps={dqn_left.total_steps}, "
            f"win={dqn_left.is_success}, lava={dqn_left.in_lava}, "
            f"diam={dqn_left.diamonds_collected}/{dqn_left.total_diamonds}, raw_frames={len(dqn_left.frames)}",
            flush=True,
        )
    finally:
        env_card.close()

    # session 2: native 1280x720 cardinal session on port + 1 for video 4 chapter 1 (scratch ppo on easy_cave)
    print("[render] booting CraftGround (cardinal native 1280x720) for Scratch PPO easy_cave chapter", flush=True)
    env_card_hd = MCEnv(
        cave_map=easy_cave,
        mode="craftground",
        action_mode="cardinal",
        obs_mode="legacy",
        max_steps=30,
        port=port + 1,
        image_width=VIDEO_WIDTH,
        image_height=VIDEO_HEIGHT,
        record_frames=True,
    )
    try:
        env_card_hd.reset(seed=50)
        suppress_minecraft_toasts(env_card_hd)
        ppo_hd = load_scratch_agent("PPO", scratch_dir, env_card_hd, seed=50)
        ch1_clip = record_episode_clip(
            env_card_hd,
            ppo_hd,
            model_label="Scratch PPO | Trained on: fixed easy_cave",
            cave_label="easy_cave (Same-Map Eval)",
            reset_options={"cave_map": easy_cave},
            seed=50,
            max_steps=30,
        )
        print(
            f"[render] ch1_clip (Scratch PPO HD on easy_cave): steps={ch1_clip.total_steps}, "
            f"win={ch1_clip.is_success}, diam={ch1_clip.diamonds_collected}/{ch1_clip.total_diamonds}, "
            f"raw_frames={len(ch1_clip.frames)}",
            flush=True,
        )
    finally:
        env_card_hd.close()

    # assemble and encode video 4 (scratch_easy_med_fail_proc_3d.mp4) with title divider cards
    card_ch1 = make_title_card(
        "Chapter 1: Same-Map Check (easy_cave)",
        "Scratch PPO  |  Trained on: fixed easy_cave",
        accent=ACCENT_GREEN,
    )
    card_ch2 = make_title_card(
        "Chapter 2: Flat Zero-Shot (medium_cave)",
        "Both agents trained on: fixed easy_cave",
        accent=ACCENT_CYAN,
    )
    card_ch3 = make_title_card(
        f"Chapter 3: Unseen Procedural 3D Cave (#{proc_seed})",
        "Fixed-cave scratch agents break zero-shot on multi-elevation 3D",
        accent=ACCENT_RED,
    )

    frames_ch1 = compose_fullscreen_pip(ch1_clip, intro_hold=6, outro_hold=18, max_body_frames=100)
    frames_ch2 = compose_side_by_side_pip(
        ch2_left,
        ch2_right,
        header_title="Trained on: fixed easy_cave  |  Zero-Shot on medium_cave",
        cave_subtitle="medium_cave (10x4x10): Q-Learning fails vs PPO wins",
        intro_hold=6,
        outro_hold=20,
        max_body_frames=165,
    )
    frames_ch3 = compose_side_by_side_pip(
        ch3_left,
        ch3_right,
        header_title="Trained on: fixed easy_cave  |  Zero-Shot on Procedural 3D",
        cave_subtitle=f"Unseen Cave #{proc_seed} ({proc_cave.width}x{proc_cave.height}x{proc_cave.length}): A2C lava vs PPO stuck",
        intro_hold=6,
        outro_hold=24,
        max_body_frames=165,
    )
    # named card durations (at 20 fps: 16 = 0.8s, 18 = 0.9s) so chapter offsets stay clear
    ch1_card_frames = 16
    ch2_card_frames = 18
    ch3_card_frames = 18
    frames_v4 = (
        [card_ch1] * ch1_card_frames
        + frames_ch1
        + [card_ch2] * ch2_card_frames
        + frames_ch2
        + [card_ch3] * ch3_card_frames
        + frames_ch3
    )
    mp4_v4 = encode_h264_mp4(frames_v4, out_dir / "scratch_easy_med_fail_proc_3d.mp4", fps=DEFAULT_FPS)

    # pick 4 keyframes landing inside the action/outcome banners of each chapter instead of on title cards
    c1_end = ch1_card_frames + len(frames_ch1)
    c2_start = c1_end + ch2_card_frames
    c2_end = c2_start + len(frames_ch2)
    c3_start = c2_end + ch3_card_frames
    v4_idxs = [
        ch1_card_frames + max(0, len(frames_ch1) - 10),
        c2_start + max(0, len(frames_ch2) - 12),
        c3_start + len(frames_ch3) // 2,
        len(frames_v4) - 8,
    ]
    kf_v4 = []
    for k, idx in enumerate(v4_idxs, start=1):
        p = keyframes_dir / f"scratch_easy_med_fail_proc_3d_kf{k}.png"
        Image.fromarray(frames_v4[int(idx)]).save(p)
        kf_v4.append(p)
    summary["scratch_easy_med_fail_proc_3d"] = {
        "path": str(mp4_v4),
        "frames": len(frames_v4),
        "duration_s": round(len(frames_v4) / DEFAULT_FPS, 2),
        "proc_seed": proc_seed,
        "ch1_ppo_easy": {"steps": ch1_clip.total_steps, "win": ch1_clip.is_success},
        "ch2_ql_med": {"steps": ch2_left.total_steps, "lava": ch2_left.in_lava},
        "ch2_ppo_med": {"steps": ch2_right.total_steps, "win": ch2_right.is_success},
        "ch3_a2c_proc": {"steps": ch3_left.total_steps, "lava": ch3_left.in_lava},
        "ch3_ppo_proc": {"steps": ch3_right.total_steps, "diamonds": ch3_right.diamonds_collected},
        "keyframes": [str(p) for p in kf_v4],
    }
    print(f"[render] done video 4: {summary['scratch_easy_med_fail_proc_3d']['duration_s']}s ({len(frames_v4)} frames)", flush=True)

    # session 3: egocentric 640x360 session on port + 2 for video 5 right panel (flagship vs multi-cave dqn)
    print(f"[render] booting CraftGround (egocentric 640x360) for Flagship vs Multi-Cave DQN on {proc_seed}", flush=True)
    env_ego_side_by_side = MCEnv(
        cave_map=proc_cave,
        mode="craftground",
        action_mode="egocentric",
        obs_mode="voxel_7x5x7",
        max_steps=60,
        port=port + 2,
        image_width=640,
        image_height=360,
        record_frames=True,
    )
    try:
        env_ego_side_by_side.reset(seed=50)
        suppress_minecraft_toasts(env_ego_side_by_side)
        flagship_policy = load_sb3_agent(flagship_ckpt, env_ego_side_by_side)
        flagship_proc_clip = record_episode_clip(
            env_ego_side_by_side,
            flagship_policy,
            model_label="Flagship Egocentric SB3 PPO (7x5x7 2.5D-CNN)",
            cave_label=f"Unseen 3D Cave #{proc_seed}",
            reset_options={"cave_map": proc_cave},
            seed=50,
            max_steps=60,
        )
        print(
            f"[render] flagship_proc_clip (Flagship Ego on proc {proc_seed}): steps={flagship_proc_clip.total_steps}, "
            f"win={flagship_proc_clip.is_success}, lava={flagship_proc_clip.in_lava}, "
            f"diam={flagship_proc_clip.diamonds_collected}/{flagship_proc_clip.total_diamonds}, raw_frames={len(flagship_proc_clip.frames)}",
            flush=True,
        )
    finally:
        env_ego_side_by_side.close()

    frames_v5 = compose_side_by_side_pip(
        dqn_left,
        flagship_proc_clip,
        header_title="Trained on: Procedural 3D  |  34-dim DQN vs 7x5x7 Egocentric PPO",
        cave_subtitle=f"Unseen Cave #{proc_seed} ({proc_cave.width}x{proc_cave.height}x{proc_cave.length}, 2 diamonds)",
        intro_hold=10,
        outro_hold=30,
        max_body_frames=380,
    )
    mp4_v5 = encode_h264_mp4(frames_v5, out_dir / "multicave_dqn_procedural_3d.mp4", fps=DEFAULT_FPS)
    kf_v5 = extract_keyframes(frames_v5, keyframes_dir, "multicave_dqn_procedural_3d", count=4)
    summary["multicave_dqn_procedural_3d"] = {
        "path": str(mp4_v5),
        "frames": len(frames_v5),
        "duration_s": round(len(frames_v5) / DEFAULT_FPS, 2),
        "proc_seed": proc_seed,
        "left": {
            "agent": "Multi-Cave Scratch DQN",
            "steps": dqn_left.total_steps,
            "win": dqn_left.is_success,
            "lava": dqn_left.in_lava,
            "diamonds": dqn_left.diamonds_collected,
        },
        "right": {
            "agent": "Flagship Egocentric SB3 PPO",
            "steps": flagship_proc_clip.total_steps,
            "win": flagship_proc_clip.is_success,
            "lava": flagship_proc_clip.in_lava,
            "diamonds": flagship_proc_clip.diamonds_collected,
        },
        "keyframes": [str(p) for p in kf_v5],
    }
    print(f"[render] done video 5: {summary['multicave_dqn_procedural_3d']['duration_s']}s ({len(frames_v5)} frames)", flush=True)

    # session 4: native 1280x720 egocentric session on port + 3 for video 6 (solo ood 3-diamond cave)
    print(f"[render] booting CraftGround (egocentric native 1280x720) for solo OOD cave {ood_solo_seed}", flush=True)
    env_ego_hd = MCEnv(
        cave_map=ood_cave,
        mode="craftground",
        action_mode="egocentric",
        obs_mode="voxel_7x5x7",
        max_steps=80,
        port=port + 3,
        image_width=VIDEO_WIDTH,
        image_height=VIDEO_HEIGHT,
        record_frames=True,
    )
    try:
        env_ego_hd.reset(seed=50)
        suppress_minecraft_toasts(env_ego_hd)
        flagship_hd = load_sb3_agent(flagship_ckpt, env_ego_hd)
        ood_solo_clip = record_episode_clip(
            env_ego_hd,
            flagship_hd,
            model_label="Flagship Egocentric SB3 PPO (2.5D-CNN)",
            cave_label=f"Unseen Large OOD Cave #{ood_solo_seed} ({ood_cave.width}x{ood_cave.height}x{ood_cave.length})",
            reset_options={"cave_map": ood_cave},
            seed=50,
            max_steps=80,
        )
        print(
            f"[render] ood_solo_clip (Flagship HD on OOD {ood_solo_seed}): steps={ood_solo_clip.total_steps}, "
            f"win={ood_solo_clip.is_success}, lava={ood_solo_clip.in_lava}, "
            f"diam={ood_solo_clip.diamonds_collected}/{ood_solo_clip.total_diamonds}, raw_frames={len(ood_solo_clip.frames)}",
            flush=True,
        )
    finally:
        env_ego_hd.close()

    frames_v6 = compose_fullscreen_pip(ood_solo_clip, intro_hold=10, outro_hold=30, max_body_frames=440)
    mp4_v6 = encode_h264_mp4(frames_v6, out_dir / "flagship_hard_ood_solo_3d.mp4", fps=DEFAULT_FPS)
    kf_v6 = extract_keyframes(frames_v6, keyframes_dir, "flagship_hard_ood_solo_3d", count=4)
    summary["flagship_hard_ood_solo_3d"] = {
        "path": str(mp4_v6),
        "frames": len(frames_v6),
        "duration_s": round(len(frames_v6) / DEFAULT_FPS, 2),
        "ood_seed": ood_solo_seed,
        "steps": ood_solo_clip.total_steps,
        "win": ood_solo_clip.is_success,
        "lava": ood_solo_clip.in_lava,
        "diamonds": ood_solo_clip.diamonds_collected,
        "total_diamonds": ood_solo_clip.total_diamonds,
        "keyframes": [str(p) for p in kf_v6],
    }
    print(f"[render] done video 6: {summary['flagship_hard_ood_solo_3d']['duration_s']}s ({len(frames_v6)} frames)", flush=True)

    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[render] done videos 4 to 6, updated {summary_path}", flush=True)
    return summary


# 16-cave 4x4 mosaic seeds: 10 unseen in_dist + 6 larger ood caves, plus 2 backup seeds
# in case any live craftground rollout misses a step and needs to be skipped
DEFAULT_MOSAIC_SEEDS = (
    ("in_dist", 200001),
    ("in_dist", 200007),
    ("in_dist", 200012),
    ("in_dist", 200015),
    ("in_dist", 200018),
    ("in_dist", 200023),
    ("in_dist", 200027),
    ("in_dist", 200033),
    ("in_dist", 200042),
    ("in_dist", 200047),
    ("ood", 300004),
    ("ood", 300015),
    ("ood", 300027),
    ("ood", 300039),
    ("ood", 300006),
    ("ood", 300037),
    # backup seeds in case a live rollout fails to finish in time
    ("in_dist", 200048),
    ("ood", 300036),
)


def render_16_caves_mosaic(
    out_dir,
    keyframes_dir,
    flagship_ckpt="src/outputs/procedural_study/sb3_c_ego_7x5x7/best_model.zip",
    candidate_seeds=DEFAULT_MOSAIC_SEEDS,
    port=8037,
):
    """ Record 16 unseen procedural 3D caves in one CraftGround session and encode a 4x4 2x-speed MP4. """
    out_dir = Path(out_dir)
    keyframes_dir = Path(keyframes_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keyframes_dir.mkdir(parents=True, exist_ok=True)

    first_tier, first_seed = candidate_seeds[0]
    first_cave = sample_procedural_cave(first_tier, seed=first_seed)

    # render natively at 320x180 (exact 4x4 tile size inside 1280x720) in one reused craftground session
    print("[render] booting single CraftGround (egocentric 320x180) session for 16-cave 4x4 mosaic", flush=True)
    env = MCEnv(
        cave_map=first_cave,
        mode="craftground",
        action_mode="egocentric",
        obs_mode="voxel_7x5x7",
        max_steps=60,
        port=port,
        image_width=320,
        image_height=180,
        record_frames=True,
    )
    tiles = []
    try:
        env.reset(seed=50)
        suppress_minecraft_toasts(env)
        flagship_policy = load_sb3_agent(flagship_ckpt, env)

        # inline rollout loop instead of record_episode_clip so we skip unused 2d minimap rendering across 16 caves
        for tier, seed in candidate_seeds:
            if len(tiles) >= 16:
                break
            cave = sample_procedural_cave(tier, seed=seed)
            obs, info = env.reset(seed=50, options={"cave_map": cave})
            frames = []
            diamonds_per_frame = []

            init_f = env.render()
            if init_f is not None:
                frames.append(np.asarray(init_f, dtype=np.uint8))
                diamonds_per_frame.append(int(info["diamonds_collected"]))

            terminated = False
            truncated = False
            steps = 0
            # stop at 55 steps (just below env max_steps=60) so every mosaic tile finishes within ~15s at 2x speed
            while not (terminated or truncated) and steps < 55:
                act = flagship_policy(obs, info)
                obs, _, terminated, truncated, info = env.step(act)
                steps += 1
                step_frames = info.get("frames", [])
                if not step_frames:
                    fb = env.render()
                    if fb is not None:
                        step_frames = [np.asarray(fb, dtype=np.uint8)]
                d_now = int(info["diamonds_collected"])
                for sf in step_frames:
                    frames.append(sf)
                    diamonds_per_frame.append(d_now)

            print(
                f"[render] mosaic slot {len(tiles) + 1:02d}/16 ({tier:7s} #{seed}): "
                f"steps={steps:2d}, win={info['is_success']}, "
                f"diam={info['diamonds_collected']}/{cave.total_diamonds}, ticks={len(frames)}",
                flush=True,
            )
            # keep only winning rollouts; the 2 backup seeds at the end of DEFAULT_MOSAIC_SEEDS cover any miss
            if info["is_success"]:
                tiles.append(
                    {
                        "tier": tier,
                        "seed": seed,
                        "steps": steps,
                        "win": True,
                        "total_diamonds": int(cave.total_diamonds),
                        "frames": frames,
                        "diamonds_per_frame": diamonds_per_frame,
                    }
                )
    finally:
        env.close()

    if len(tiles) != 16:
        raise RuntimeError(f"Only collected {len(tiles)} winning live episodes for 4x4 mosaic")

    fps_out = 30
    mosaic_frames = compose_4x4_mosaic(tiles, fps=fps_out, speed_factor=2.0, intro_hold=12, outro_hold=54)
    # slightly lower crf (19 vs 20) keeps small 320x180 tile text readable after h.264 compression
    out_mp4 = encode_h264_mp4(mosaic_frames, out_dir / "flagship_16_caves_4x4_grid_3d.mp4", fps=fps_out, crf=19)
    kf_paths = extract_keyframes(mosaic_frames, keyframes_dir, "flagship_16_caves_4x4_grid_3d", count=4)

    summary_path = out_dir / "render_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    summary["flagship_16_caves_4x4_grid_3d"] = {
        "path": str(out_mp4),
        "fps": fps_out,
        "frames": len(mosaic_frames),
        "duration_s": round(len(mosaic_frames) / float(fps_out), 2),
        "seeds": [{"tier": t["tier"], "seed": t["seed"], "steps": t["steps"], "diamonds": t["total_diamonds"]} for t in tiles],
        "keyframes": [str(p) for p in kf_paths],
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[render] done 4x4 mosaic: {summary['flagship_16_caves_4x4_grid_3d']['duration_s']}s "
        f"({len(mosaic_frames)} frames @ {fps_out}fps)",
        flush=True,
    )
    return summary["flagship_16_caves_4x4_grid_3d"]


# cli entrypoint

def main():
    """ Parse CLI arguments and run the requested CraftGround demo video render mode. """
    parser = argparse.ArgumentParser(
        description="Render 720p H.264 3D CraftGround demo videos with PiP minimap (run via python -m src.render_3d_demos)."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--smoke", action="store_true", help="Run a scripted 720p PiP smoke test on procedural seed 200021")
    mode_group.add_argument("--render-all", action="store_true", help="Render the initial 3 showcase 720p MP4 videos (clips 1 to 3)")
    mode_group.add_argument("--render-followup", action="store_true", help="Render videos 4 to 6 (scratch reel, DQN contrast, solo OOD)")
    mode_group.add_argument("--render-mosaic", action="store_true", help="Render the 4x4 16-cave Flagship mosaic MP4")
    mode_group.add_argument("--only-clip3", action="store_true", help="Render only Clip 3 (OOD zero-shot contrast)")
    parser.add_argument("--out-dir", type=str, default="demos/showcase", help="Output folder for final showcase MP4 videos")
    parser.add_argument("--keyframes", type=str, default="demos/showcase/keyframes", help="Keyframe PNG output folder")
    parser.add_argument(
        "--flagship-ckpt",
        type=str,
        default="src/outputs/procedural_study/sb3_c_ego_7x5x7/best_model.zip",
        help="Path to the Flagship SB3 PPO checkpoint (.zip or .pt; falls back to sibling .pt)",
    )
    parser.add_argument(
        "--multicave-dqn-ckpt",
        type=str,
        default="src/outputs/procedural_study/dqn_multicave/best_model.pt",
        help="Path to the multi-cave scratch DQN .pt checkpoint (used by --render-followup)",
    )
    parser.add_argument(
        "--scratch-dir",
        type=str,
        default="src/outputs",
        help="Folder holding single-cave from-scratch model weights (Q-learning, DQN, REINFORCE, A2C, PPO)",
    )
    parser.add_argument("--in-dist-seed", type=int, default=200033, help="Procedural in_dist cave seed for Clip 2")
    parser.add_argument("--ood-seed", type=int, default=300036, help="Procedural OOD cave seed for Clip 3")
    parser.add_argument("--proc-seed", type=int, default=200042, help="Procedural in_dist cave seed for Videos 4 and 5")
    parser.add_argument("--ood-solo-seed", type=int, default=300037, help="Procedural OOD cave seed for Video 6")
    parser.add_argument(
        "--contrast-agent",
        type=str,
        default="REINFORCE",
        help="From-scratch baseline agent compared against Flagship in Clip 3",
    )
    parser.add_argument("--out", type=str, default="demos/smoke_720p.mp4", help="Output MP4 path for --smoke")
    parser.add_argument("--port", type=int, default=8028, help="Starting CraftGround local server port")
    args = parser.parse_args()

    if args.smoke:
        _run_smoke_demo(args.out, args.keyframes, port=args.port)
    elif args.only_clip3:
        render_clip3_contrast(
            out_dir=args.out_dir,
            keyframes_dir=args.keyframes,
            flagship_ckpt=args.flagship_ckpt,
            scratch_dir=args.scratch_dir,
            ood_seed=args.ood_seed,
            contrast_agent=args.contrast_agent,
            port=args.port,
        )
    elif args.render_followup:
        render_followup_trilogy(
            out_dir=args.out_dir,
            keyframes_dir=args.keyframes,
            flagship_ckpt=args.flagship_ckpt,
            multicave_dqn_ckpt=args.multicave_dqn_ckpt,
            scratch_dir=args.scratch_dir,
            proc_seed=args.proc_seed,
            ood_solo_seed=args.ood_solo_seed,
            port=args.port,
        )
    elif args.render_mosaic:
        render_16_caves_mosaic(
            out_dir=args.out_dir,
            keyframes_dir=args.keyframes,
            flagship_ckpt=args.flagship_ckpt,
            port=args.port,
        )
    elif args.render_all:
        render_showcase_trilogy(
            out_dir=args.out_dir,
            keyframes_dir=args.keyframes,
            flagship_ckpt=args.flagship_ckpt,
            scratch_dir=args.scratch_dir,
            in_dist_seed=args.in_dist_seed,
            ood_seed=args.ood_seed,
            contrast_agent=args.contrast_agent,
            port=args.port,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
