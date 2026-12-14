"""MOSS-TARD (Transformative Artist Retrieval Diffusion) Extension for SD WebUI Forge Neo.

Auto-activates whenever a single-file `MossTard_v1_bf16.safetensors` or
`MossTard_v1_int8_convrot.safetensors` checkpoint is loaded (even with the accordion collapsed!),
and also supports external standalone engram `.safetensors` tables.

Supports:
  - `by <artist>` / `(by <artist>:0.8)`
  - `@<artist>` / `(@<artist>:0.8)`
  - Normal / bare `<artist>` / `(<artist>:0.8)` (collision-safe: 0% FP on Danbooru tags)
  - `<engram:<artist>:0.8>`
  - Typo-tolerant fuzzy search & live Artist Search inside the Forge Neo UI
  - Multi-artist mixing (`auto`, `concat`, `blend`)
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import gradio as gr
import torch

_EXT_ROOT = Path(__file__).resolve().parent.parent
if str(_EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXT_ROOT))

from mosstard_core.engram_store import (
    ENGRAM_CACHE,
    LoadedEngramTable,
    build_engram_prefix,
    has_embedded_engrams,
)
from mosstard_core.fuzzy_tokenizer import ResolvedEngram

from modules import scripts, shared
from modules.processing import StableDiffusionProcessing
from modules.prompt_parser import SdConditioning
from modules.ui_components import InputAccordion

log = logging.getLogger("sd-forge-mosstard")


def _checkpoint_path(sd_model) -> str | None:
    info = getattr(sd_model, "sd_checkpoint_info", None)
    p = getattr(info, "filename", None) or getattr(sd_model, "filename", None)
    return str(p) if p else None


def _is_moss_model(sd_model) -> bool:
    return getattr(sd_model, "text_processing_engine_qwen", None) is not None


def _list_external_tables() -> list[str]:
    out = ["(auto: embedded in checkpoint)"]
    roots = [
        Path(shared.models_path) / "embeddings",
        Path(shared.models_path) / "engrams",
        Path(shared.models_path) / "Stable-diffusion",
    ]
    seen: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for fp in sorted(root.glob("*.safetensors")):
            if root.name == "Stable-diffusion" and "mosstard" not in fp.name.lower():
                continue
            s = str(fp)
            if s not in seen and has_embedded_engrams(fp):
                seen.add(s)
                out.append(s)
    return out


def _resolve_table(sd_model, external_choice: str) -> LoadedEngramTable | None:
    if external_choice and not external_choice.startswith("(") and Path(external_choice).is_file():
        return ENGRAM_CACHE.get_table(external_choice)
    ckpt = _checkpoint_path(sd_model)
    if ckpt and has_embedded_engrams(ckpt):
        return ENGRAM_CACHE.get_table(ckpt)
    return None


def _format_summary(resolved: list[ResolvedEngram]) -> str:
    if not resolved:
        return ""
    parts = []
    for r in resolved:
        w = f":{r.weight:.2g}" if abs(r.weight - 1.0) > 1e-4 else ""
        parts.append(f"{r.name}{w}")
    return ", ".join(parts)


def _search_artists_ui(query: str, external_choice: str) -> str:
    tbl = None
    try:
        sd_model = getattr(shared, "sd_model", None)
        tbl = _resolve_table(sd_model, external_choice)
    except Exception:
        tbl = None
    if tbl is None:
        for cand in _list_external_tables()[1:]:
            try:
                tbl = ENGRAM_CACHE.get_table(cand)
                break
            except Exception:
                continue
    if tbl is None:
        return "Load a MOSS-TARD checkpoint (or select an external table) to search 5,002 artists."
    hits = tbl.index.search(query or "", limit=15, min_score=0.35)
    if not hits:
        return f"No matches for {query!r} in {len(tbl.index.names):,d} artists."
    lines = [f"Found in {Path(tbl.path).name} ({len(tbl.index.names):,d} artists):"]
    for h in hits:
        lines.append(f"  - {h['name']}  ({h['count']} posts | {h['kind']} {int(h['score']*100)}%)")
    return "\n".join(lines)


class MossTardForgeScript(scripts.Script):
    sorting_priority = 260209350

    def __init__(self):
        super().__init__()
        self._orig_get_cond = None
        self._hooked_model = None

    def title(self):
        return "MOSS-TARD (5,002 Artist Engrams)"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        choices = _list_external_tables()
        with InputAccordion(False, label="MOSS-TARD (5,002 Artist Engrams — Auto on Bundled Checkpoints)") as enabled:
            gr.Markdown(
                "Bundled **`MossTard_v1_bf16`** & **`MossTard_v1_int8_convrot`** checkpoints activate **automatically** "
                "even when collapsed. Supports `by artist`, `@artist`, bare `artist`, `(artist:0.7)` weights, typos, and mixing."
            )
            with gr.Row():
                external_table = gr.Dropdown(
                    label="Engram Source",
                    choices=choices,
                    value=choices[0],
                    allow_custom_value=True,
                )
                mix_mode = gr.Dropdown(
                    label="Artist Mix Mode",
                    choices=["auto", "concat", "blend"],
                    value="auto",
                    info="auto = concat for equal weights, norm-preserving blend for fractional weights",
                )
            with gr.Row():
                strength = gr.Slider(label="Engram Strength", minimum=0.0, maximum=2.0, value=1.0, step=0.05)
                fuzzy_threshold = gr.Slider(label="Fuzzy Threshold", minimum=0.55, maximum=0.98, value=0.74, step=0.02)
            with gr.Row():
                match_by = gr.Checkbox(label="Match `by artist`", value=True)
                match_at = gr.Checkbox(label="Match `@artist`", value=True)
                match_bare = gr.Checkbox(label="Match normal/bare `artist`", value=True)
                strip_triggers = gr.Checkbox(label="Strip matched triggers from text", value=True)
            extra_artists = gr.Textbox(
                label="Extra Artists (optional, comma-separated)",
                placeholder="e.g. by chen bin, (@mika pikazo:0.7), diives",
                lines=1,
            )
            with gr.Row():
                search_q = gr.Textbox(label="Fuzzy Artist Search (5,002 artists)", placeholder="Type e.g. fangdoye, pikazo, wlop...")
                search_btn = gr.Button("Search", scale=0)
            search_out = gr.Textbox(label="Search Results", lines=5, interactive=False)
            search_btn.click(
                fn=_search_artists_ui,
                inputs=[search_q, external_table],
                outputs=[search_out],
                show_progress=False,
                queue=False,
            )
        return [
            enabled,
            external_table,
            mix_mode,
            strength,
            fuzzy_threshold,
            match_by,
            match_at,
            match_bare,
            strip_triggers,
            extra_artists,
        ]

    def _uninstall(self) -> None:
        if self._hooked_model is not None and self._orig_get_cond is not None:
            self._hooked_model.get_learned_conditioning = self._orig_get_cond
        self._hooked_model = None
        self._orig_get_cond = None

    def process_batch(
        self,
        p: StableDiffusionProcessing,
        enabled: bool,
        external_table: str = "(auto: embedded in checkpoint)",
        mix_mode: str = "auto",
        strength: float = 1.0,
        fuzzy_threshold: float = 0.74,
        match_by: bool = True,
        match_at: bool = True,
        match_bare: bool = True,
        strip_triggers: bool = True,
        extra_artists: str = "",
        **kwargs,
    ):
        self._uninstall()
        sd_model = getattr(p, "sd_model", None)
        if sd_model is None or not _is_moss_model(sd_model):
            return

        ckpt = _checkpoint_path(sd_model)
        is_bundled = bool(ckpt and has_embedded_engrams(ckpt))
        if not enabled and not is_bundled:
            return
        if float(strength) <= 0.0:
            return

        table = _resolve_table(sd_model, external_table)
        if table is None:
            return

        box_res, unknown, warnings = table.index.parse_engram_box(extra_artists or "", fuzzy_threshold=float(fuzzy_threshold))
        for w in warnings:
            log.warning(w)

        orig_get_cond = sd_model.get_learned_conditioning
        self._hooked_model = sd_model
        self._orig_get_cond = orig_get_cond

        def _wrapped_get_learned_conditioning(prompt: SdConditioning):
            # Never inject artist engrams into negative prompts!
            if getattr(prompt, "is_negative_prompt", False):
                return orig_get_cond(prompt)

            raw_texts = list(prompt)
            cleaned_texts: list[str] = []
            resolved_per_item: list[list[ResolvedEngram]] = []

            for txt in raw_texts:
                cleaned, inline_res = table.index.tokenize_prompt_inline(
                    str(txt),
                    fuzzy_threshold=float(fuzzy_threshold),
                    match_by=bool(match_by),
                    match_at=bool(match_at),
                    match_bare=bool(match_bare),
                    strip_matched=bool(strip_triggers),
                )
                merged: list[ResolvedEngram] = []
                seen: set[int] = set()
                for r in (*inline_res, *box_res):
                    if r.index not in seen:
                        seen.add(r.index)
                        merged.append(r)
                cleaned_texts.append(cleaned if cleaned.strip() else " ")
                resolved_per_item.append(merged)

            new_prompt = SdConditioning(
                cleaned_texts,
                is_negative_prompt=False,
                width=getattr(prompt, "width", None),
                height=getattr(prompt, "height", None),
                copy_from=prompt,
            )
            zs = orig_get_cond(new_prompt)
            if not any(resolved_per_item):
                return zs

            out_zs: list[torch.Tensor] = []
            for idx_i, z in enumerate(zs):
                res_i = resolved_per_item[idx_i] if idx_i < len(resolved_per_item) else resolved_per_item[-1]
                if not res_i:
                    out_zs.append(z)
                    continue
                eff_mode = mix_mode
                if eff_mode == "auto":
                    has_frac_w = len(res_i) > 1 and any(abs(r.weight - 1.0) > 1e-4 for r in res_i)
                    eff_mode = "blend" if has_frac_w else "concat"
                prefix_cpu, _ = build_engram_prefix(
                    table,
                    res_i,
                    mode=eff_mode,
                    strength=float(strength),
                    scale_vectors_by_weight=True,
                )
                if prefix_cpu is None or prefix_cpu.shape[0] == 0:
                    out_zs.append(z)
                    continue
                if z.ndim == 2:
                    pref = prefix_cpu.to(device=z.device, dtype=z.dtype)
                    out_zs.append(torch.cat([pref, z], dim=0))
                elif z.ndim == 3:
                    pref = prefix_cpu.to(device=z.device, dtype=z.dtype).unsqueeze(0).expand(z.shape[0], -1, -1)
                    out_zs.append(torch.cat([pref, z], dim=1))
                else:
                    out_zs.append(z)

            summary = _format_summary(resolved_per_item[0])
            if summary:
                p.extra_generation_params["MOSS-TARD"] = f"{summary} (mode={mix_mode}, str={strength:.2f})"
                log.info("[MOSS-TARD Forge] Applied: %s", summary)
            return out_zs

        sd_model.get_learned_conditioning = _wrapped_get_learned_conditioning

    def postprocess(self, p, processed, *args):
        self._uninstall()
