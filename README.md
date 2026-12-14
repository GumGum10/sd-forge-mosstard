# sd-forge-mosstard

Native **SD WebUI Forge Neo** extension for **[MOSS-TARD v1.0](https://huggingface.co/lylogummy/MOSS-TARD-v1)** (*Transformative Artist Retrieval Diffusion*) — auto-activating **5,002 Danbooru artist engrams** (`Direct K=4`, pure exact-BF16) embedded directly inside a single `BF16` or native `INT8 ConvRot` checkpoint.

- **Weights & Full Showcase:** [huggingface.co/lylogummy/MOSS-TARD-v1](https://huggingface.co/lylogummy/MOSS-TARD-v1)
- **ComfyUI Custom Node:** [github.com/GumGum10/ComfyUI-MossTard](https://github.com/GumGum10/ComfyUI-MossTard)

![MOSS-TARD 5,002 Artist Engrams Showcase](assets/github_sfw_styles.jpg)
![Trigger Syntax Parity](assets/hero_trigger_syntax_parity.jpg)

## Install
**Via Forge Neo WebUI:** **Extensions → Install from URL** → `https://github.com/GumGum10/sd-forge-mosstard.git` → Install & Restart.

Or manually:
```bash
cd sd-webui-forge-neo/extensions
git clone https://github.com/GumGum10/sd-forge-mosstard.git
```

Requires **SD WebUI Forge Neo** (`neo` branch, `comfy-kitchen >= 0.2.43` for INT8 ConvRot), `qwen3.5_9b` TE (`models/text_encoder/`), and `flux2-vae.safetensors` (`models/VAE/`). Download `MossTard_v1_bf16.safetensors` and/or `MossTard_v1_int8_convrot.safetensors` from **[lylogummy/MOSS-TARD-v1](https://huggingface.co/lylogummy/MOSS-TARD-v1)** into `models/Stable-diffusion/`.

## Usage
1. Select `MossTard_v1_bf16.safetensors` or `MossTard_v1_int8_convrot.safetensors` — **auto-activates immediately** even with the accordion collapsed!
2. Type any artist trigger right in your positive prompt:
   - `by chen bin`, `(by mika pikazo:0.75)`
   - `@wlop`, `(@terada tera:0.8)`
   - `chen bin`, `torino aqua`, `askzy`, `tianling douhe fangdoye`
   - Mix multiple styles freely (`by mika pikazo, by wlop` or `(by chen bin:0.65), (@terada tera:0.65)`)
3. Expand **MOSS-TARD (5,002 Artist Engrams)** anytime for live 5,002-artist fuzzy search, strength, and mix mode (`auto` / `concat` / `blend`). Resolved artists are logged in PNG infotext.

## Credits & License
Built for **`MossYume_v02`** / **MOSS-Image**; engram architecture inspired by **Lodestone Rock**. Code is MIT-licensed.
