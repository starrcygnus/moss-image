import re
import copy
import json
import os
import random
import uuid
import requests
import threading
import subprocess
import urllib.parse
import csv
import time
import shutil
import hashlib
import struct
from flask import Flask, Response, jsonify, request

COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
HERE = os.path.dirname(os.path.abspath(__file__))
COMFY_DIR = os.environ.get("COMFY_DIR", "/content/ComfyUI")
WD_DIR = os.environ.get("WD_TAGGER_DIR", "/content/wd_tagger")
CLIENT_ID = uuid.uuid4().hex

JOB_PARAMS = {}
DRIVE_CONFIG_PATH = os.path.join(HERE, "drive_config.json")
DRIVE_RUNTIME_OVERRIDE = {"save_outputs": None}

def _normalize_drive_models_dir(path):
    if not path:
        return ""
    path = os.path.normpath(path)
    if os.path.isdir(os.path.join(path, "models")) and not any(
        os.path.isdir(os.path.join(path, sub))
        for sub in ("loras", "unet", "diffusion_models", "vae", "clip", "text_encoders")
    ):
        return os.path.join(path, "models")
    return path

def get_drive_config():
    cfg = {}
    if os.path.isfile(DRIVE_CONFIG_PATH):
        try:
            with open(DRIVE_CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f) or {}
        except Exception:
            cfg = {}

    use_gdrive = cfg.get("use_gdrive", False)
    models_dir = os.environ.get("GDRIVE_MODELS_DIR") or cfg.get("models_dir", "")
    output_dir = os.environ.get("GDRIVE_OUTPUT_DIR") or cfg.get("output_dir", "")

    if os.environ.get("GDRIVE_MODELS_DIR"):
        use_gdrive = True

    models_dir = _normalize_drive_models_dir(models_dir) if models_dir else ""
    if not output_dir and models_dir:
        base_comfy = os.path.dirname(models_dir.rstrip("/\\"))
        output_dir = os.path.join(base_comfy, "output")

    drive_mounted = os.path.isdir("/content/drive/MyDrive") or (bool(models_dir) and os.path.isdir(models_dir))
    connected = bool(use_gdrive and drive_mounted and models_dir and os.path.isdir(models_dir))

    env_save = os.environ.get("SAVE_OUTPUTS_TO_DRIVE")
    if DRIVE_RUNTIME_OVERRIDE["save_outputs"] is not None:
        save_outputs = bool(DRIVE_RUNTIME_OVERRIDE["save_outputs"])
    elif env_save is not None:
        save_outputs = env_save.lower() in ("1", "true", "yes")
    else:
        save_outputs = bool(cfg.get("save_outputs", True))

    return {
        "connected": connected,
        "models_dir": models_dir if connected else "",
        "output_dir": output_dir if connected else "",
        "save_outputs": save_outputs if connected else False,
    }

def save_output_to_drive(local_path, seed):
    cfg = get_drive_config()
    if not (cfg["connected"] and cfg["save_outputs"] and cfg["output_dir"] and os.path.isfile(local_path)):
        return None
    try:
        date_dir = os.path.join(cfg["output_dir"], time.strftime("%Y-%m-%d"))
        os.makedirs(date_dir, exist_ok=True)
        stem, ext = os.path.splitext(os.path.basename(local_path))
        candidate = os.path.join(date_dir, f"{stem}_seed{seed}{ext}")
        counter = 1
        while os.path.exists(candidate):
            candidate = os.path.join(date_dir, f"{stem}_seed{seed}_{counter}{ext}")
            counter += 1
        shutil.copy2(local_path, candidate)
        return candidate
    except Exception as e:
        print(f"Google Drive output backup note: {e}")
        return None

# ---------------------------------------------------------------------------
# LoRA Trigger Word Helpers (Sidecar .civitai.info / .json / .txt + Civitai)
# ---------------------------------------------------------------------------
LORA_TRIGGER_CACHE_FILE = os.path.join(HERE, "lora_triggers_cache.json")

def _normalize_trigger_list(raw):
    items = []
    if isinstance(raw, str):
        parts = [p.strip() for p in re.split(r"[,\n]+", raw) if p.strip()]
        items.extend(parts)
    elif isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, str) and entry.strip():
                # Keep multi-word phrases intact, split comma-joined strings
                for p in entry.split(","):
                    p = p.strip()
                    if p and p not in items:
                        items.append(p)
    return items

def _extract_triggers_from_json(data):
    if not isinstance(data, dict):
        return []
    for key in ("trainedWords", "activation text", "activation_text", "trigger_words", "triggers"):
        if key in data and data[key]:
            res = _normalize_trigger_list(data[key])
            if res:
                return res
    civitai_sub = data.get("civitai")
    if isinstance(civitai_sub, dict):
        res = _normalize_trigger_list(civitai_sub.get("trainedWords"))
        if res:
            return res
    return []

def _read_safetensors_explicit_triggers(path):
    try:
        with open(path, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return []
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len <= 0 or header_len > 10 * 1024 * 1024:
                return []
            header = json.loads(f.read(header_len).decode("utf-8", errors="ignore"))
        meta = header.get("__metadata__", {})
        if not isinstance(meta, dict):
            return []
        for k in ("modelspec.trigger_phrase", "ss_activation_tags", "ss_trigger_word", "trigger_phrase"):
            val = meta.get(k)
            if val:
                res = _normalize_trigger_list(val)
                if res:
                    return res
    except Exception:
        pass
    return []

def _find_lora_file_path(rel_name):
    rel_clean = (rel_name or "").replace("\\", "/").lstrip("/")
    if not rel_clean or rel_clean == "None" or ".." in rel_clean.split("/"):
        return None
    candidates = [os.path.join(COMFY_DIR, "models", "loras", rel_clean)]
    cfg = get_drive_config()
    if cfg["connected"]:
        candidates.append(os.path.join(cfg["models_dir"], "loras", rel_clean))
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return None

def _load_trigger_cache():
    if os.path.isfile(LORA_TRIGGER_CACHE_FILE):
        try:
            with open(LORA_TRIGGER_CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f) or {}
        except Exception:
            pass
    return {}

def _save_trigger_cache(cache_data):
    try:
        with open(LORA_TRIGGER_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, indent=2)
    except Exception:
        pass

def _strip_html_to_text(raw_html):
    if not raw_html or not isinstance(raw_html, str):
        return ""
    import html as _html
    s = re.sub(r"(?is)<(script|style).*?>.*?</\1>", "", raw_html)
    s = re.sub(r"(?i)<br\s*/?>", "\n", s)
    s = re.sub(r"(?i)</(p|div|li|h[1-6]|tr)>", "\n", s)
    s = re.sub(r"(?i)<li[^>]*>", "• ", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = _html.unescape(s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def _extract_civitai_images(vdata, limit=6):
    imgs = []
    for item in (vdata.get("images") or []):
        if not isinstance(item, dict):
            continue
        url = (item.get("url") or "").strip()
        if not url:
            continue
        itype = (item.get("type") or "image").lower()
        if itype == "video" or url.lower().endswith((".mp4", ".webm", ".mov")):
            continue
        meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        imgs.append({
            "url": url,
            "prompt": (meta.get("prompt") or "").strip(),
            "negative": (meta.get("negativePrompt") or "").strip(),
        })
        if len(imgs) >= limit:
            break
    return imgs

def save_civitai_sidecar(model_path, vdata, mdata=None, download_preview=True):
    if not model_path or not isinstance(vdata, dict):
        return
    try:
        stem = os.path.splitext(model_path)[0]
        sidecar = stem + ".civitai.info"
        model_id = vdata.get("modelId") or (mdata.get("id") if isinstance(mdata, dict) else None)
        ver_id = vdata.get("id")
        model_obj = vdata.get("model") if isinstance(vdata.get("model"), dict) else {}
        model_name = (mdata.get("name") if isinstance(mdata, dict) else None) or model_obj.get("name") or ""
        model_desc = (mdata.get("description") if isinstance(mdata, dict) else None) or ""
        ver_desc = vdata.get("description") or ""
        images = _extract_civitai_images(vdata, limit=6)
        civitai_url = f"https://civitai.com/models/{model_id}?modelVersionId={ver_id}" if (model_id and ver_id) else (
            f"https://civitai.com/models/{model_id}" if model_id else ""
        )

        payload = {
            "id": ver_id,
            "modelId": model_id,
            "name": vdata.get("name"),
            "modelName": model_name,
            "trainedWords": vdata.get("trainedWords") or [],
            "baseModel": vdata.get("baseModel"),
            "description": ver_desc,
            "modelDescription": model_desc,
            "civitaiUrl": civitai_url,
            "images": images,
        }
        with open(sidecar, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        if download_preview and images:
            preview_path = stem + ".preview.jpg"
            img_url = images[0]["url"]
            if "image.civitai.com" in img_url:
                img_url = re.sub(r"/width=\d+", "/width=450", img_url)
            try:
                r_img = requests.get(img_url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
                if r_img.status_code == 200 and len(r_img.content) > 1000:
                    with open(preview_path, "wb") as pf:
                        pf.write(r_img.content)
            except Exception as pe:
                print(f"Preview thumbnail download note: {pe}")
    except Exception as e:
        print(f"Sidecar metadata note: {e}")

def _find_asset_path(kind, rel_name):
    rel_clean = (rel_name or "").replace("\\", "/").lstrip("/")
    if not rel_clean or rel_clean == "None" or ".." in rel_clean.split("/"):
        return None, ""
    cfg = get_drive_config()
    candidates = []
    if kind == "checkpoint":
        candidates.append((os.path.join(COMFY_DIR, "models", "diffusion_models", rel_clean), "Colab local"))
        candidates.append((os.path.join(COMFY_DIR, "models", "unet", rel_clean), "Colab local"))
        if cfg["connected"]:
            candidates.append((os.path.join(cfg["models_dir"], "unet", rel_clean), "Google Drive"))
            candidates.append((os.path.join(cfg["models_dir"], "diffusion_models", rel_clean), "Google Drive"))
    else:
        candidates.append((os.path.join(COMFY_DIR, "models", "loras", rel_clean), "Colab local"))
        if cfg["connected"]:
            candidates.append((os.path.join(cfg["models_dir"], "loras", rel_clean), "Google Drive"))
    for cand, loc in candidates:
        if os.path.isfile(cand):
            return cand, loc
    return None, ""

def _find_preview_file(asset_path):
    if not asset_path:
        return None
    stem = os.path.splitext(asset_path)[0]
    for ext in (".preview.jpg", ".preview.jpeg", ".preview.png", ".preview.webp", ".png", ".jpg", ".jpeg", ".webp"):
        p = stem + ext
        if os.path.isfile(p):
            return p
    return None

def _read_asset_info(kind, rel_name):
    asset_path, location = _find_asset_path(kind, rel_name)
    size_mb = 0
    if asset_path:
        try:
            size_mb = round(os.path.getsize(asset_path) / (1024 * 1024), 1)
        except OSError:
            pass

    item = {
        "kind": kind,
        "name": rel_name,
        "title": os.path.splitext(os.path.basename(rel_name))[0],
        "version": "",
        "base_model": "",
        "location": location or "Unknown",
        "size_mb": size_mb,
        "has_info": False,
        "has_preview": False,
        "preview_url": "",
        "triggers": [],
        "description": "",
        "images": [],
        "civitai_url": "",
    }
    if not asset_path:
        return item

    preview_file = _find_preview_file(asset_path)
    if preview_file:
        item["has_preview"] = True
        item["preview_url"] = f"/api/library/preview?kind={urllib.parse.quote(kind)}&name={urllib.parse.quote(rel_name)}&t={int(os.path.getmtime(preview_file))}"

    stem = os.path.splitext(asset_path)[0]
    info_data = None
    for ext in (".civitai.info", ".metadata.json", ".json"):
        p = stem + ext
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                if isinstance(d, dict):
                    info_data = d
                    break
            except Exception:
                pass

    if info_data:
        item["has_info"] = True
        civitai_sub = info_data.get("civitai") if isinstance(info_data.get("civitai"), dict) else {}
        model_obj = info_data.get("model") if isinstance(info_data.get("model"), dict) else {}
        title = info_data.get("modelName") or model_obj.get("name") or civitai_sub.get("model", {}).get("name") or info_data.get("name")
        if title:
            item["title"] = str(title)
        item["version"] = str(info_data.get("name") or civitai_sub.get("name") or "")
        item["base_model"] = str(info_data.get("baseModel") or civitai_sub.get("baseModel") or "")
        item["triggers"] = _extract_triggers_from_json(info_data)
        ver_desc = _strip_html_to_text(info_data.get("description") or civitai_sub.get("description") or "")
        mod_desc = _strip_html_to_text(info_data.get("modelDescription") or "")
        if mod_desc and ver_desc and ver_desc not in mod_desc:
            item["description"] = f"{ver_desc}\n\n---\n\n{mod_desc}"
        else:
            item["description"] = mod_desc or ver_desc

        mid = info_data.get("modelId") or info_data.get("model_id") or model_obj.get("id") or civitai_sub.get("modelId")
        vid = info_data.get("id") or info_data.get("versionId") or civitai_sub.get("id")
        raw_url = info_data.get("civitaiUrl") or info_data.get("civitai_url") or (
            info_data.get("url") if isinstance(info_data.get("url"), str) and "civitai.com" in info_data.get("url") else ""
        )
        item["civitai_url"] = raw_url or (
            f"https://civitai.com/models/{mid}?modelVersionId={vid}" if (mid and vid) else (
                f"https://civitai.com/models/{mid}" if mid else ""
            )
        )
        raw_imgs = info_data.get("images") or civitai_sub.get("images") or []
        if isinstance(raw_imgs, list):
            cleaned_imgs = []
            for img in raw_imgs[:6]:
                if isinstance(img, dict) and img.get("url"):
                    cleaned_imgs.append({
                        "url": img["url"],
                        "prompt": img.get("prompt") or ((img.get("meta") or {}).get("prompt") if isinstance(img.get("meta"), dict) else "") or "",
                        "negative": img.get("negative") or ((img.get("meta") or {}).get("negativePrompt") if isinstance(img.get("meta"), dict) else "") or "",
                    })
            item["images"] = cleaned_imgs
            if not item["has_preview"] and cleaned_imgs:
                item["preview_url"] = cleaned_imgs[0]["url"]

    # Also check .txt triggers if none in JSON
    if not item["triggers"]:
        txt_path = stem + ".txt"
        if os.path.isfile(txt_path):
            try:
                with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
                    lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
                item["triggers"] = _normalize_trigger_list(",".join(lines))
            except Exception:
                pass
    return item

def _compute_autov1_hash(path):
    # Fast Civitai AutoV1 hash: reads only 64KB at offset 1MB (~1000x faster for 5GB+ checkpoints)
    try:
        fsize = os.path.getsize(path)
        if fsize < 0x110000:
            return None
        with open(path, "rb") as f:
            f.seek(0x100000)
            chunk = f.read(0x10000)
        if len(chunk) == 0x10000:
            return hashlib.sha256(chunk).hexdigest()[:8].upper()
    except Exception:
        pass
    return None

def _autov1_matches_filesize(vdata, local_bytes):
    files = vdata.get("files") or []
    if not files or not local_bytes:
        return True
    local_kb = local_bytes / 1024.0
    for f in files:
        fkb = f.get("sizeKB")
        if fkb and abs(float(fkb) - local_kb) / max(local_kb, 1.0) < 0.02:
            return True
    return False

def _lookup_civitai_by_file_fast(asset_path, headers):
    # Tries 64KB AutoV1 hash first (instant on Drive), falls back to full SHA256 only if needed
    local_size = os.path.getsize(asset_path)
    av1 = _compute_autov1_hash(asset_path)
    if av1:
        try:
            r = requests.get(f"https://civitai.com/api/v1/model-versions/by-hash/{av1}", headers=headers, timeout=20)
            if r.status_code == 200:
                cand = r.json()
                if _autov1_matches_filesize(cand, local_size):
                    return cand, av1, None
        except Exception:
            pass

    # Fallback: full streaming SHA256
    h = hashlib.sha256()
    with open(asset_path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    sha = h.hexdigest().upper()
    r = requests.get(f"https://civitai.com/api/v1/model-versions/by-hash/{sha}", headers=headers, timeout=25)
    if r.status_code == 200:
        return r.json(), sha, None
    elif r.status_code == 404:
        return None, sha, "Not found on Civitai by hash. Paste the Civitai URL below to link it manually."
    return None, sha, f"Civitai API returned HTTP {r.status_code}"

def fetch_civitai_info_for_asset(kind, rel_name, civitai_url="", civitai_key=""):
    asset_path, location = _find_asset_path(kind, rel_name)
    if not asset_path:
        return None, "Model file not found on disk."

    headers = {"User-Agent": "Mozilla/5.0"}
    if civitai_key:
        headers["Authorization"] = f"Bearer {civitai_key}"

    vdata = None
    mdata = None
    civitai_url = (civitai_url or "").strip()

    if civitai_url:
        parsed = urllib.parse.urlparse(civitai_url)
        qs = urllib.parse.parse_qs(parsed.query)
        m_page = re.search(r"/models/(\d+)", parsed.path)
        m_dl = re.search(r"/api/download/models/(\d+)", parsed.path)
        vid = m_dl.group(1) if m_dl else (qs.get("modelVersionId", [None])[0])
        mid = m_page.group(1) if m_page else None
        if not vid and mid:
            r = requests.get(f"https://civitai.com/api/v1/models/{mid}", headers=headers, timeout=20)
            if r.status_code == 200:
                mdata = r.json()
                vers = mdata.get("modelVersions") or []
                if vers:
                    vid = str(vers[0]["id"])
        if vid:
            r_ver = requests.get(f"https://civitai.com/api/v1/model-versions/{vid}", headers=headers, timeout=20)
            if r_ver.status_code == 200:
                vdata = r_ver.json()
    else:
        vdata, _, err = _lookup_civitai_by_file_fast(asset_path, headers)
        if err:
            return None, err

    if not vdata:
        return None, "Could not fetch version info from Civitai."

    if not mdata and vdata.get("modelId"):
        try:
            r_mod = requests.get(f"https://civitai.com/api/v1/models/{vdata['modelId']}", headers=headers, timeout=20)
            if r_mod.status_code == 200:
                mdata = r_mod.json()
        except Exception:
            pass

    save_civitai_sidecar(asset_path, vdata, mdata=mdata, download_preview=True)
    return _read_asset_info(kind, rel_name), None

def get_lora_triggers_data(rel_name, fetch_civitai=False):
    lora_path = _find_lora_file_path(rel_name)
    if not lora_path:
        return {"name": rel_name, "triggers": [], "source": "not_found"}

    stem = os.path.splitext(lora_path)[0]
    # 1) Check sidecar JSON files (.civitai.info, .metadata.json, .json)
    for ext, src_name in ((".civitai.info", "civitai.info"), (".metadata.json", "metadata.json"), (".json", "json")):
        p = stem + ext
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    triggers = _extract_triggers_from_json(json.load(f))
                if triggers:
                    return {"name": rel_name, "triggers": triggers, "source": src_name}
            except Exception:
                pass

    # 2) Check plain .txt sidecar (one per line or comma-separated)
    txt_path = stem + ".txt"
    if os.path.isfile(txt_path):
        try:
            with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
            triggers = _normalize_trigger_list(",".join(lines))
            if triggers:
                return {"name": rel_name, "triggers": triggers, "source": "txt"}
        except Exception:
            pass

    # 3) Check local cache
    cache = _load_trigger_cache()
    if rel_name in cache and cache[rel_name].get("triggers"):
        return {"name": rel_name, "triggers": cache[rel_name]["triggers"], "source": cache[rel_name].get("source", "cache")}

    # 4) Explicit trigger fields inside .safetensors header
    st_triggers = _read_safetensors_explicit_triggers(lora_path)
    if st_triggers:
        return {"name": rel_name, "triggers": st_triggers, "source": "safetensors"}

    # 5) On-demand Civitai fast AutoV1 -> SHA256 hash lookup
    if fetch_civitai:
        try:
            vdata, used_hash, err = _lookup_civitai_by_file_fast(lora_path, {"User-Agent": "Mozilla/5.0"})
            if vdata:
                triggers = _normalize_trigger_list(vdata.get("trainedWords") or [])
                save_civitai_sidecar(lora_path, vdata)
                cache[rel_name] = {"triggers": triggers, "source": "civitai_hash", "hash": used_hash}
                _save_trigger_cache(cache)
                return {"name": rel_name, "triggers": triggers, "source": "civitai_hash"}
            return {"name": rel_name, "triggers": [], "source": "civitai_not_found"}
        except Exception as e:
            return {"name": rel_name, "triggers": [], "source": "error", "error": str(e)}

    return {"name": rel_name, "triggers": [], "source": "none"}

# ---------------------------------------------------------------------------
# PNG Metadata Embedder (A1111 + ComfyUI workflow)
# ---------------------------------------------------------------------------
def embed_png_metadata(img_path, meta_info, final_caption=""):
    if not os.path.isfile(img_path):
        return
    try:
        from PIL import Image, PngImagePlugin
        with Image.open(img_path) as im:
            w, h = im.size
            im_copy = im.copy()
            existing_info = dict(getattr(im, "info", {}))
            existing_exif = im.getexif()

        p = meta_info.get("params", {})
        seed = meta_info.get("seed", "")
        wf = meta_info.get("workflow", {})
        raw_prompt = p.get("prompt", "").strip()
        negative = p.get("negative", "").strip()
        prompt_text = final_caption.strip() if final_caption and final_caption.strip() else raw_prompt

        lines = [prompt_text]
        if negative:
            lines.append(f"Negative prompt: {negative}")

        param_parts = [
            f"Steps: {p.get('steps', 35)}",
            f"Sampler: {p.get('sampler', 'euler')}",
            f"Schedule type: {p.get('scheduler', 'normal')}",
            f"CFG scale: {p.get('cfg', 4.5)}",
            f"Seed: {seed}",
            f"Size: {w}x{h}",
            f"Model: {p.get('checkpoint', 'anima-base-v1.0.safetensors')}",
        ]

        for i in range(1, 9):
            l_name = p.get(f"lora{i}")
            if l_name and l_name != "None" and p.get(f"lora{i}_enabled", True):
                param_parts.append(f"LoRA {i}: {l_name} ({p.get(f'lora{i}_strength', 1.0)})")

        if p.get("input_image"):
            param_parts.append(f"Mode: img2img")
            param_parts.append(f"Denoise: {p.get('denoise', 0.65)}")

        lines.append(", ".join(param_parts))
        a1111_params = "\n".join(lines)

        def clean_latin1(text):
            if not text:
                return ""
            replacements = {
                '\u201c': '"', '\u201d': '"', '\u2018': "'", '\u2019': "'",
                '\u2014': '-', '\u2013': '-', '\u2026': '...', '\u00a0': ' ',
            }
            for orig, rep in replacements.items():
                text = text.replace(orig, rep)
            return text.encode('latin-1', 'replace').decode('latin-1')

        pnginfo = PngImagePlugin.PngInfo()
        for k, v in existing_info.items():
            if k not in ["parameters", "workflow", "prompt", "caption", "Description", "Comment"]:
                if isinstance(v, str):
                    pnginfo.add_text(k, clean_latin1(v))

        pnginfo.add_text("parameters", clean_latin1(a1111_params))
        pnginfo.add_text("caption", clean_latin1(prompt_text))
        pnginfo.add_text("Description", clean_latin1(prompt_text))
        pnginfo.add_text("Comment", clean_latin1(prompt_text))

        if wf:
            pnginfo.add_text("workflow", json.dumps(wf))

        im_copy.save(img_path, format="PNG", pnginfo=pnginfo, exif=existing_exif)
    except Exception as e:
        print(f"Metadata embedding note: {e}")

def _parse_a1111_parameters(raw_text):
    res = {
        "prompt": "", "negative": "", "loras": [],
        "steps": None, "cfg": None, "sampler": None, "scheduler": None, "seed": None, "checkpoint": None
    }
    if not raw_text or not isinstance(raw_text, str):
        return res
    text = raw_text.strip()
    neg_idx = text.find("Negative prompt:")
    steps_m = re.search(r"(?:^|\n)\s*Steps:\s*\d+", text)
    steps_idx = steps_m.start() if steps_m else -1

    if neg_idx != -1:
        res["prompt"] = text[:neg_idx].strip()
        neg_start = neg_idx + len("Negative prompt:")
        if steps_idx != -1 and steps_idx > neg_start:
            res["negative"] = text[neg_start:steps_idx].strip()
        else:
            res["negative"] = text[neg_start:].strip()
    elif steps_idx != -1:
        res["prompt"] = text[:steps_idx].strip()
    else:
        res["prompt"] = text

    # Extract inline <lora:name:strength> tags from prompt
    lora_seen = set()
    def _add_lora(name, strength=1.0):
        name = (name or "").strip()
        if not name or name.lower() == "none":
            return
        try:
            st = float(strength)
        except (TypeError, ValueError):
            st = 1.0
        key = name.lower()
        if key not in lora_seen:
            lora_seen.add(key)
            res["loras"].append({"name": name, "strength": st})

    for m in re.finditer(r"<lora:([^:>]+):([-\d.]+)(?::[-\d.]+)?>", res["prompt"], re.I):
        _add_lora(m.group(1), m.group(2))
    # Strip <lora:...> tags from clean prompt text so Anima doesn't treat them as literal tokens
    if res["loras"]:
        res["prompt"] = re.sub(r"\s*<lora:[^>]+>\s*", " ", res["prompt"]).strip(" ,\n")

    if steps_idx != -1:
        tail = text[steps_idx:].strip()
        # Extract Anima-style "LoRA N: name (strength)" entries
        for m in re.finditer(r"LoRA\s*\d+\s*:\s*([^,\(\n]+?)\s*\(([-\d.]+)\)", tail, re.I):
            _add_lora(m.group(1), m.group(2))
        # Extract A1111 "Lora hashes: \"name: hash, ...\""
        m_lh = re.search(r'Lora hashes:\s*"([^"]+)"', tail, re.I)
        if m_lh:
            for item in m_lh.group(1).split(","):
                if ":" in item:
                    lname = item.split(":", 1)[0].strip()
                    _add_lora(lname, 1.0)

        def _grab(pattern):
            m = re.search(pattern, tail, re.I)
            return m.group(1).strip() if m else None

        s_val = _grab(r"Steps:\s*(\d+)")
        if s_val: res["steps"] = int(s_val)
        c_val = _grab(r"CFG scale:\s*([-\d.]+)")
        if c_val: res["cfg"] = float(c_val)
        sd_val = _grab(r"Seed:\s*(-?\d+)")
        if sd_val: res["seed"] = int(sd_val)
        res["sampler"] = _grab(r"Sampler:\s*([^,\n]+)")
        res["scheduler"] = _grab(r"Schedule type:\s*([^,\n]+)")
        res["checkpoint"] = _grab(r"Model:\s*([^,\n]+)")

    return res

def _parse_comfy_api_graph(graph):
    res = {
        "prompt": "", "negative": "", "loras": [],
        "steps": None, "cfg": None, "sampler": None, "scheduler": None, "seed": None, "checkpoint": None
    }
    if not isinstance(graph, dict):
        return res

    def _trace_text(link, depth=0):
        if depth > 12 or not isinstance(link, list) or not link:
            return ""
        nid = str(link[0])
        node = graph.get(nid)
        if not isinstance(node, dict):
            return ""
        inp = node.get("inputs") or {}
        for k in ("text", "text_g", "text_l", "prompt", "positive", "string"):
            v = inp.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
            if isinstance(v, list):
                t = _trace_text(v, depth + 1)
                if t:
                    return t
        for k in ("conditioning", "conditioning_1", "cond"):
            if isinstance(inp.get(k), list):
                t = _trace_text(inp[k], depth + 1)
                if t:
                    return t
        return ""

    def _trace_loras(link, acc, depth=0):
        if depth > 20 or not isinstance(link, list) or not link:
            return
        nid = str(link[0])
        node = graph.get(nid)
        if not isinstance(node, dict):
            return
        ctype = (node.get("class_type") or "").lower()
        inp = node.get("inputs") or {}
        if "model" in inp and isinstance(inp["model"], list):
            _trace_loras(inp["model"], acc, depth + 1)
        if "lora" in ctype:
            if isinstance(inp.get("lora_name"), str) and inp["lora_name"] != "None":
                acc.append({"name": inp["lora_name"], "strength": float(inp.get("strength_model", 1.0))})
            for k, v in inp.items():
                if isinstance(v, dict) and v.get("on") and v.get("lora") and v["lora"] != "None":
                    acc.append({"name": v["lora"], "strength": float(v.get("strength", 1.0))})
        if "unetloader" in ctype or "checkpointloader" in ctype:
            ckpt = inp.get("unet_name") or inp.get("ckpt_name")
            if isinstance(ckpt, str):
                res["checkpoint"] = ckpt

    samplers = [n for n in graph.values() if isinstance(n, dict) and "sampler" in (n.get("class_type") or "").lower()]
    if samplers:
        ks = samplers[0].get("inputs") or {}
        res["steps"] = ks.get("steps") if isinstance(ks.get("steps"), int) else None
        res["cfg"] = float(ks["cfg"]) if isinstance(ks.get("cfg"), (int, float)) else None
        res["sampler"] = ks.get("sampler_name") if isinstance(ks.get("sampler_name"), str) else None
        res["scheduler"] = ks.get("scheduler") if isinstance(ks.get("scheduler"), str) else None
        res["seed"] = ks.get("seed") if isinstance(ks.get("seed"), int) else None
        res["prompt"] = _trace_text(ks.get("positive"))
        res["negative"] = _trace_text(ks.get("negative"))
        _trace_loras(ks.get("model"), res["loras"])

    # Fallback if graph uses non-standard nodes or UI-less LoRA nodes
    if not res["loras"]:
        for node in graph.values():
            if not isinstance(node, dict):
                continue
            ctype = (node.get("class_type") or "").lower()
            inp = node.get("inputs") or {}
            if "lora" in ctype:
                if isinstance(inp.get("lora_name"), str) and inp["lora_name"] != "None":
                    res["loras"].append({"name": inp["lora_name"], "strength": float(inp.get("strength_model", 1.0))})
                for k, v in inp.items():
                    if isinstance(v, dict) and v.get("on") and v.get("lora") and v["lora"] != "None":
                        res["loras"].append({"name": v["lora"], "strength": float(v.get("strength", 1.0))})
    return res

def extract_image_prompt_metadata(img_path):
    empty = {
        "found": False, "source": "", "prompt": "", "negative": "", "loras": [],
        "steps": None, "cfg": None, "sampler": None, "scheduler": None, "seed": None, "checkpoint": None, "raw": ""
    }
    if not img_path or not os.path.isfile(img_path):
        return empty
    try:
        from PIL import Image
        with Image.open(img_path) as im:
            info = dict(getattr(im, "info", {}) or {})
            exif_comment = ""
            try:
                exif = im.getexif()
                if exif:
                    exif_ifd = exif.get_ifd(0x8769) or {}
                    uc = exif_ifd.get(0x9286) or exif.get(0x9286) or exif.get(0x010E)
                    if isinstance(uc, bytes):
                        if uc.startswith(b"UNICODE\x00"):
                            raw_b = uc[8:]
                            # Try UTF-16BE then UTF-16LE
                            try:
                                exif_comment = raw_b.decode("utf-16-be")
                            except Exception:
                                exif_comment = raw_b.decode("utf-16-le", errors="ignore")
                        elif uc.startswith(b"ASCII\x00\x00\x00"):
                            exif_comment = uc[8:].decode("utf-8", errors="ignore")
                        else:
                            exif_comment = uc.decode("utf-8", errors="ignore")
                    elif isinstance(uc, str):
                        exif_comment = uc
            except Exception:
                pass

        # 1) A1111 / Forge / Anima PNG "parameters" or EXIF UserComment
        param_text = info.get("parameters") or (exif_comment if "Steps:" in exif_comment or "Negative prompt:" in exif_comment else "")
        if isinstance(param_text, str) and param_text.strip():
            parsed = _parse_a1111_parameters(param_text)
            if parsed["prompt"] or parsed["loras"]:
                parsed["found"] = True
                parsed["source"] = "PNG parameters" if info.get("parameters") else "EXIF parameters"
                parsed["raw"] = param_text
                # Merge LoRAs from API workflow JSON if parameters didn't list them
                if not parsed["loras"]:
                    for jkey in ("prompt", "workflow"):
                        jval = info.get(jkey)
                        if isinstance(jval, str) and jval.strip().startswith("{"):
                            try:
                                g = json.loads(jval)
                                if "nodes" not in g:
                                    gp = _parse_comfy_api_graph(g)
                                    if gp["loras"]:
                                        parsed["loras"] = gp["loras"]
                                        break
                            except Exception:
                                pass
                return parsed

        # 2) ComfyUI API JSON ("prompt" or API-style "workflow")
        for jkey in ("prompt", "workflow"):
            jval = info.get(jkey)
            if isinstance(jval, str) and jval.strip().startswith("{"):
                try:
                    g = json.loads(jval)
                    if isinstance(g, dict) and "nodes" not in g:
                        parsed = _parse_comfy_api_graph(g)
                        if parsed["prompt"] or parsed["loras"]:
                            parsed["found"] = True
                            parsed["source"] = f"ComfyUI {jkey}"
                            parsed["raw"] = jval[:2000]
                            return parsed
                except Exception:
                    pass

        # 3) NovelAI JSON Comment + Description
        comment = info.get("Comment")
        if isinstance(comment, str) and comment.strip().startswith("{"):
            try:
                cdata = json.loads(comment)
                if isinstance(cdata, dict) and ("prompt" in cdata or "uc" in cdata):
                    res = dict(empty)
                    res["found"] = True
                    res["source"] = "NovelAI"
                    res["prompt"] = (cdata.get("prompt") or info.get("Description") or "").strip()
                    res["negative"] = (cdata.get("uc") or "").strip()
                    res["steps"] = cdata.get("steps")
                    res["cfg"] = cdata.get("scale")
                    res["seed"] = cdata.get("seed")
                    res["sampler"] = cdata.get("sampler")
                    res["raw"] = comment
                    return res
            except Exception:
                pass

        # 4) Generic text tags fallback (caption / Description / Comment / EXIF)
        for k in ("caption", "Description", "Comment"):
            val = info.get(k)
            if isinstance(val, str) and val.strip():
                res = dict(empty)
                res["found"] = True
                res["source"] = k
                res["prompt"] = val.strip()
                res["raw"] = val.strip()
                return res
        if exif_comment.strip():
            res = dict(empty)
            res["found"] = True
            res["source"] = "EXIF"
            res["prompt"] = exif_comment.strip()
            res["raw"] = exif_comment.strip()
            return res
    except Exception as e:
        print(f"Read metadata note: {e}")
    return empty

# ---------------------------------------------------------------------------
# Load Template Workflow
# ---------------------------------------------------------------------------
wf_path = os.path.join(HERE, "workflow_anima_api.json")
if not os.path.exists(wf_path):
    # Fallback to local default if file not yet present
    WORKFLOW = {
        "1": {"inputs": {"unet_name": "anima-base-v1.0.safetensors", "weight_dtype": "default"}, "class_type": "UNETLoader"},
        "2": {"inputs": {"clip_name": "qwen_3_06b_base.safetensors", "type": "qwen_image"}, "class_type": "CLIPLoader"},
        "3": {"inputs": {"vae_name": "qwen_image_vae.safetensors"}, "class_type": "VAELoader"},
        "4": {"inputs": {"text": "", "clip": ["2", 0]}, "class_type": "CLIPTextEncode"},
        "5": {"inputs": {"text": "worst quality, low quality, bad anatomy, bad hands, missing fingers, extra digits, signature, watermark", "clip": ["2", 0]}, "class_type": "CLIPTextEncode"},
        "6": {"inputs": {"width": 1024, "height": 1024, "batch_size": 1}, "class_type": "EmptyLatentImage"},
        "7": {"inputs": {"seed": 0, "steps": 35, "cfg": 4.5, "sampler_name": "er_sde", "scheduler": "normal", "denoise": 1.0, "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]}, "class_type": "KSampler"},
        "8": {"inputs": {"samples": ["7", 0], "vae": ["3", 0]}, "class_type": "VAEDecode"},
        "9": {"inputs": {"filename_prefix": "Anima", "images": ["8", 0]}, "class_type": "SaveImage"}
    }
else:
    with open(wf_path, encoding="utf-8") as f:
        WORKFLOW = json.load(f)

DEFAULTS = {
    "prompt": "",
    "negative": "worst quality, low quality, bad anatomy, bad hands, missing fingers, extra digits, signature, watermark",
    "steps": 35,
    "cfg": 4.5,
    "sampler": "er_sde",
    "scheduler": "normal",
    "aspect_ratio": "1:1",
    "width": 1024,
    "height": 1024,
    "checkpoint": "anima-base-v1.0.safetensors",
    "weight_dtype": "default",
}

def clamp(val, low, high, typ=int, default=0):
    try:
        v = typ(val)
        return max(low, min(high, v))
    except (TypeError, ValueError):
        return default

# Resolution Presets
RESOLUTIONS = {
    "1:1": (1024, 1024),
    "3:4": (896, 1152),
    "2:3": (832, 1216),
    "9:16": (768, 1344),
    "4:3": (1152, 896),
    "3:2": (1216, 832),
    "16:9": (1344, 768),
    "custom": (1024, 1024)
}

# ---------------------------------------------------------------------------
# Workflow Builder
# ---------------------------------------------------------------------------
def resolve_comfy_asset(node_type, input_key, preferred, keywords):
    try:
        info = comfy_get(f"/object_info/{node_type}")
        choices = info.get(node_type, {}).get("input", {}).get("required", {}).get(input_key, [[]])[0]
        if isinstance(choices, list) and choices:
            if preferred in choices:
                return preferred
            pref_base = os.path.basename(preferred).lower()
            for c in choices:
                if os.path.basename(c).lower() == pref_base:
                    return c
            for kw in keywords:
                for c in choices:
                    if kw in c.lower():
                        return c
    except Exception:
        pass
    return preferred

def build_workflow(p):
    wf = copy.deepcopy(WORKFLOW)
    seed = clamp(p.get("seed", -1), -1, 2**50, int, -1)
    if seed < 0:
        seed = random.randint(0, 2**50)

    # Positive & Negative Prompts
    wf["4"]["inputs"]["text"] = (p.get("prompt") or "").strip()
    wf["5"]["inputs"]["text"] = (p.get("negative") or "").strip()

    # KSampler Settings
    ks = wf["7"]["inputs"]
    ks["seed"] = seed
    ks["steps"] = clamp(p.get("steps"), 1, 150, int, DEFAULTS["steps"])
    ks["cfg"] = clamp(p.get("cfg"), 0.0, 30.0, float, DEFAULTS["cfg"])
    ks["sampler_name"] = p.get("sampler") or DEFAULTS["sampler"]
    ks["scheduler"] = p.get("scheduler") or DEFAULTS["scheduler"]

    # Resolution
    ar = p.get("aspect_ratio", "1:1")
    if ar in RESOLUTIONS and ar != "custom":
        w, h = RESOLUTIONS[ar]
    else:
        w = clamp(p.get("width", 1024), 256, 2048, int, 1024)
        h = clamp(p.get("height", 1024), 256, 2048, int, 1024)
        # Snap to multiple of 16
        w = (w // 16) * 16
        h = (h // 16) * 16

    wf["6"]["inputs"]["width"] = w
    wf["6"]["inputs"]["height"] = h

    # Checkpoint & Precision (+ Drive/subfolder-safe CLIP & VAE resolution)
    wf["1"]["inputs"]["unet_name"] = p.get("checkpoint") or DEFAULTS["checkpoint"]
    wf["1"]["inputs"]["weight_dtype"] = p.get("weight_dtype") or DEFAULTS.get("weight_dtype", "default")
    wf["2"]["inputs"]["clip_name"] = resolve_comfy_asset(
        "CLIPLoader", "clip_name", wf["2"]["inputs"]["clip_name"], ["qwen_3_06b", "qwen3", "qwen"]
    )
    wf["3"]["inputs"]["vae_name"] = resolve_comfy_asset(
        "VAELoader", "vae_name", wf["3"]["inputs"]["vae_name"], ["qwen_image_vae", "qwen", "wan"]
    )

    # Chain up to 8 LoRAs dynamically
    curr_model = ["1", 0]
    curr_clip = ["2", 0]

    for i in range(1, 9):
        l_name = p.get(f"lora{i}", "None")
        l_enabled = p.get(f"lora{i}_enabled", True)
        if isinstance(l_enabled, str):
            l_enabled = l_enabled.lower() in ("true", "1", "yes")
        try:
            l_str = float(p.get(f"lora{i}_strength", 1.0))
        except (ValueError, TypeError):
            l_str = 1.0
        # Allow wide range from -10.0 to 10.0 for extreme LoRA styling
        l_str = max(-10.0, min(10.0, l_str))

        if l_name and l_name != "None" and l_enabled and l_str != 0:
            node_id = f"lora_{i}"
            wf[node_id] = {
                "inputs": {
                    "lora_name": l_name,
                    "strength_model": l_str,
                    "strength_clip": l_str,
                    "model": curr_model,
                    "clip": curr_clip
                },
                "class_type": "LoraLoader",
                "_meta": {"title": f"LoRA {i} ({l_name})"}
            }
            curr_model = [node_id, 0]
            curr_clip = [node_id, 1]

    # Connect model to KSampler
    ks["model"] = curr_model

    # Connect clip to TextEncoders
    wf["4"]["inputs"]["clip"] = curr_clip
    wf["5"]["inputs"]["clip"] = curr_clip

    # Tab routing: Text-to-Image vs Img2Img
    active_tab = p.get("tab", "gen")
    input_img = (p.get("input_image") or "").strip()

    if active_tab == "img2img" and input_img:
        # Guarantee input image exists in ComfyUI/input folder
        in_dir = os.path.join(COMFY_DIR, "input")
        os.makedirs(in_dir, exist_ok=True)
        in_path = os.path.join(in_dir, input_img)
        if not os.path.isfile(in_path):
            out_dir = os.path.join(COMFY_DIR, "output")
            if os.path.isdir(out_dir):
                for root, _, files in os.walk(out_dir):
                    if input_img in files:
                        import shutil
                        shutil.copy2(os.path.join(root, input_img), in_path)
                        break

        resize_mode = p.get("img2img_resize", "crop")

        # Determine target dimensions & crop behavior
        tw, th = w, h
        crop_method = "center"

        if resize_mode == "original" and os.path.isfile(in_path):
            try:
                from PIL import Image
                with Image.open(in_path) as im:
                    ow, oh = im.size
                scale = min(1.0, 1024.0 / max(ow, oh))
                tw = max(256, (int(ow * scale) // 16) * 16)
                th = max(256, (int(oh * scale) // 16) * 16)
                crop_method = "disabled"
            except Exception:
                tw, th = w, h
                crop_method = "center"
        elif resize_mode == "stretch":
            tw, th = w, h
            crop_method = "disabled"
        else: # "crop" (default): follow selected aspect ratio with center crop
            tw, th = w, h
            crop_method = "center"

        denoise_val = clamp(p.get("denoise", 0.65), 0.05, 1.0, float, 0.65)
        wf["input_load"] = {
            "inputs": {"image": input_img},
            "class_type": "LoadImage",
            "_meta": {"title": "Load Input Image"}
        }
        wf["input_scale"] = {
            "inputs": {
                "image": ["input_load", 0],
                "upscale_method": "bicubic",
                "width": tw,
                "height": th,
                "crop": crop_method
            },
            "class_type": "ImageScale",
            "_meta": {"title": "Scale Input Image"}
        }
        wf["input_encode"] = {
            "inputs": {
                "pixels": ["input_scale", 0],
                "vae": ["3", 0]
            },
            "class_type": "VAEEncode",
            "_meta": {"title": "VAE Encode"}
        }
        ks["latent_image"] = ["input_encode", 0]
        ks["denoise"] = denoise_val
    else:
        ks["latent_image"] = ["6", 0]
        ks["denoise"] = 1.0

    return wf, seed

def explain_validation(resp):
    try:
        data = resp.json()
    except Exception:
        return f"Backend rejected the request ({resp.status_code})."
    parts = []
    err = data.get("error")
    if isinstance(err, dict):
        parts.append(err.get("message", "Invalid workflow"))
        if err.get("details"):
            parts.append(str(err["details"]))
    for nid, info in (data.get("node_errors") or {}).items():
        for e in info.get("errors", []):
            parts.append(f'{info.get("class_type", nid)}: {e.get("message", "")} {e.get("details", "")}'.strip())
    return " | ".join(parts) or "Backend rejected the workflow."

# ---------------------------------------------------------------------------
# SmilingWolf/wd-eva02-large-tagger-v3 Implementation
# ---------------------------------------------------------------------------
_wd_session = None
_wd_tags_info = None
_wd_lock = threading.Lock()

def get_wd_tagger():
    global _wd_session, _wd_tags_info
    with _wd_lock:
        if _wd_session is None:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            os.makedirs(WD_DIR, exist_ok=True)
            model_file = os.path.join(WD_DIR, "model.onnx")
            tags_file = os.path.join(WD_DIR, "selected_tags.csv")

            if not os.path.exists(model_file):
                print("Downloading SmilingWolf/wd-eva02-large-tagger-v3 (model.onnx)...")
                hf_hub_download(
                    repo_id="SmilingWolf/wd-eva02-large-tagger-v3",
                    filename="model.onnx",
                    local_dir=WD_DIR
                )
            if not os.path.exists(tags_file):
                print("Downloading SmilingWolf/wd-eva02-large-tagger-v3 (selected_tags.csv)...")
                hf_hub_download(
                    repo_id="SmilingWolf/wd-eva02-large-tagger-v3",
                    filename="selected_tags.csv",
                    local_dir=WD_DIR
                )

            # Load tag list
            tags_list = []
            with open(tags_file, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                for row in reader:
                    if len(row) >= 3:
                        tag_name = row[1].replace("_", " ")
                        cat = int(row[2])
                        tags_list.append((tag_name, cat))
            _wd_tags_info = tags_list

            # ONNX Session
            providers = ["CPUExecutionProvider"]
            print(f"Loading WD-EVA02 ONNX session on CPU to preserve 100% GPU VRAM for Anima...")
            _wd_session = ort.InferenceSession(model_file, providers=providers)
            print("✓ WD-EVA02 Tagger loaded successfully.")
    return _wd_session, _wd_tags_info

def run_wd_tagger(image_path, general_threshold=0.35, character_threshold=0.75):
    from PIL import Image
    import numpy as np

    session, tags_info = get_wd_tagger()
    input_name = session.get_inputs()[0].name

    with Image.open(image_path) as raw_img:
        if raw_img.mode in ("RGBA", "LA") or (raw_img.mode == "P" and "transparency" in raw_img.info):
            canvas = Image.new("RGBA", raw_img.size, (255, 255, 255))
            canvas.alpha_composite(raw_img.convert("RGBA"))
            img = canvas.convert("RGB")
        else:
            img = raw_img.convert("RGB")

    # Pad to square with white background
    w, h = img.size
    max_dim = max(w, h)
    pad_left = (max_dim - w) // 2
    pad_top = (max_dim - h) // 2
    padded = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
    padded.paste(img, (pad_left, pad_top))

    # Resize to 448x448
    target_size = 448
    if max_dim != target_size:
        padded = padded.resize((target_size, target_size), Image.Resampling.BICUBIC)

    # Convert to float32 BGR [1, 448, 448, 3] unnormalized (0-255)
    arr = np.array(padded, dtype=np.float32)
    arr = arr[:, :, ::-1]  # RGB to BGR
    arr = np.expand_dims(arr, axis=0)

    # Run inference
    outputs = session.run(None, {input_name: arr})
    scores = outputs[0][0]

    characters = []
    artists = []
    general = []
    ratings = {}

    for (tag_name, cat), score in zip(tags_info, scores):
        s = float(score)
        if cat == 9:
            ratings[tag_name] = round(s, 3)
        elif cat == 4:
            if s >= character_threshold:
                characters.append((tag_name, round(s, 3)))
        elif cat == 1:
            if s >= character_threshold:
                artists.append((f"@{tag_name}", round(s, 3)))
        elif cat == 0:
            if s >= general_threshold:
                general.append((tag_name, round(s, 3)))

    characters.sort(key=lambda x: x[1], reverse=True)
    artists.sort(key=lambda x: x[1], reverse=True)
    general.sort(key=lambda x: x[1], reverse=True)

    # Anima preferred prompt structure: Characters, Artists (@name), General tags
    tokens = [c[0] for c in characters] + [a[0] for a in artists] + [g[0] for g in general]
    caption = ", ".join(tokens)

    return {
        "caption": caption,
        "characters": characters,
        "artists": artists,
        "general": general,
        "ratings": ratings
    }

# ---------------------------------------------------------------------------
# Booru Tag Autocomplete Engine
# ---------------------------------------------------------------------------
_booru_tags = None

def load_booru_tags():
    global _booru_tags
    if _booru_tags is not None:
        return _booru_tags

    tags = []
    danbooru_file = os.path.join(WD_DIR, "danbooru.csv")
    selected_file = os.path.join(WD_DIR, "selected_tags.csv")

    if os.path.exists(danbooru_file):
        try:
            with open(danbooru_file, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) >= 3:
                        try:
                            t_name = row[0].replace("_", " ")
                            t_cat = int(row[1])
                            t_count = int(row[2])
                            tags.append((t_name, t_cat, t_count))
                        except ValueError:
                            pass
        except Exception as e:
            print(f"Error reading danbooru.csv: {e}")

    if not tags and os.path.exists(selected_file):
        try:
            with open(selected_file, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                for row in reader:
                    if len(row) >= 4:
                        try:
                            t_name = row[1].replace("_", " ")
                            t_cat = int(row[2])
                            t_count = int(row[3]) if row[3].isdigit() else 0
                            tags.append((t_name, t_cat, t_count))
                        except ValueError:
                            pass
        except Exception as e:
            print(f"Error reading selected_tags.csv: {e}")

    if not tags:
        # High-frequency Danbooru starter tags for immediate autocomplete fallback
        starter = [
            ("1girl", 0, 5200000), ("solo", 0, 4800000), ("long hair", 0, 2400000),
            ("looking at viewer", 0, 2300000), ("smile", 0, 2100000), ("short hair", 0, 1900000),
            ("breasts", 0, 1800000), ("blush", 0, 1700000), ("blue eyes", 0, 1500000),
            ("open mouth", 0, 1400000), ("simple background", 0, 1300000), ("white background", 0, 1200000),
            ("black hair", 0, 1100000), ("large breasts", 0, 1050000), ("brown hair", 0, 1000000),
            ("twintails", 0, 850000), ("ponytail", 0, 800000), ("skirt", 0, 950000),
            ("school uniform", 0, 900000), ("thighhighs", 0, 850000), ("dress", 0, 820000),
            ("gloves", 0, 800000), ("hair ornament", 0, 780000), ("collarbone", 0, 750000),
            ("cleavage", 0, 720000), ("navel", 0, 700000), ("bare shoulders", 0, 680000),
            ("ribbon", 0, 650000), ("bow", 0, 640000), ("jacket", 0, 620000),
            ("shirt", 0, 600000), ("underwear", 0, 580000), ("panties", 0, 550000),
            ("bra", 0, 520000), ("lingerie", 0, 490000), ("garter belt", 0, 420000),
            ("sitting", 0, 610000), ("standing", 0, 590000), ("lying", 0, 390000),
            ("masterpiece", 0, 2900000), ("best quality", 0, 2800000), ("score 9", 0, 1500000),
            ("sensitive", 0, 1200000), ("newest", 0, 900000),
            ("hatsune miku", 4, 150000), ("ouro kronii", 4, 45000), ("gawr gura", 4, 60000),
            ("frieren", 4, 55000), ("rem (re:zero)", 4, 85000), ("asuka langley soryu", 4, 90000),
            ("kamado nezuko", 4, 70000), ("makima (chainsaw man)", 4, 48000), ("2b (nier:automata)", 4, 65000),
            ("tifa lockhart", 4, 58000),
            ("taiyang yu", 1, 10000), ("bboky0", 1, 8000), ("tony taka", 1, 15000),
            ("kantoku", 1, 18000), ("citemori", 1, 5000), ("sho (sho_lwlw)", 1, 7000),
            ("hiten", 1, 12000), ("anmi", 1, 14000), ("tiv", 1, 11000), ("wlop", 1, 20000)
        ]
        tags = starter

    _booru_tags = tags
    return _booru_tags

# ---------------------------------------------------------------------------
# Robust Background Model & LoRA Downloader (Civitai, HuggingFace, GDrive)
# ---------------------------------------------------------------------------
VALID_EXTS = (".safetensors", ".pt", ".bin", ".ckpt")

def ensure_valid_ext(fname, default_ext=".safetensors"):
    fname = re.sub(r'[<>:"/\\|?*]', "_", fname.strip())
    if not fname.lower().endswith(VALID_EXTS):
        fname += default_ext
    return fname

GENERIC_MODEL_STEMS = {
    "lora", "model", "checkpoint", "weights", "pytorch_lora_weights",
    "adapter_model", "download", "file", "view", "diffusion_pytorch_model", "unet"
}

def _is_generic_model_name(name):
    if not name:
        return True
    stem = os.path.splitext(os.path.basename(name.strip()))[0].lower().strip(" _-")
    return not stem or stem in GENERIC_MODEL_STEMS or stem.isdigit()

def _extract_cd_filename(cd_str):
    if not cd_str:
        return None
    m = re.search(r"filename\*\s*=\s*UTF-8''([^;]+)", cd_str, re.I)
    if m:
        return urllib.parse.unquote(m.group(1)).strip().strip('"').strip("'")
    m = re.search(r'filename\s*=\s*"([^"]+)"', cd_str, re.I)
    if m:
        return urllib.parse.unquote(m.group(1)).strip().strip('"').strip("'")
    m = re.search(r"filename\s*=\s*([^;\s]+)", cd_str, re.I)
    if m:
        return urllib.parse.unquote(m.group(1)).strip().strip('"').strip("'")
    return None

def filename_from_headers(headers, final_url=""):
    if headers:
        cd = headers.get("Content-Disposition") or headers.get("content-disposition") or ""
        fn = _extract_cd_filename(cd)
        if fn:
            return fn
    if final_url:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(final_url).query)
        for qk in ("response-content-disposition", "filename"):
            qv = qs.get(qk, [""])[0]
            if qv:
                fn = _extract_cd_filename(urllib.parse.unquote(qv)) if qk != "filename" else urllib.parse.unquote(qv).strip().strip('"')
                if fn:
                    return fn
    return None

def _probe_url_filename(url):
    fn = filename_from_headers({}, url)
    if fn and not _is_generic_model_name(fn):
        return fn
    try:
        r = requests.head(url, allow_redirects=True, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        fn_h = filename_from_headers(r.headers, r.url)
        if fn_h and not _is_generic_model_name(fn_h):
            return fn_h
        if r.url and r.url != url:
            tail = urllib.parse.unquote(r.url.split("?")[0].rstrip("/").split("/")[-1])
            if tail and not _is_generic_model_name(tail):
                return tail
    except Exception:
        pass
    return fn

DOWNLOAD_STATE = {
    "active": False,
    "status": "idle",
    "percent": 0,
    "msg": "",
    "error": None,
    "filename": "",
    "target_type": ""
}
DOWNLOAD_LOCK = threading.Lock()

def download_file_robust(final_url, dest_dir, fname, headers=None):
    global DOWNLOAD_STATE
    UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    
    # Check if final_url is an AWS S3 / Cloudflare R2 presigned URL
    is_presigned = any(k in final_url for k in ["X-Amz-Signature", "X-Amz-Algorithm", "r2.cloudflarestorage.com", "amazonaws.com"])
    send_auth = bool(headers and headers.get("Authorization") and not is_presigned)

    cmd = [
        "aria2c", "-x", "16", "-s", "16", "-k", "1M", "-c", "--file-allocation=none",
        "--console-log-level=warn", "--summary-interval=1",
        f"--user-agent={UA}",
        "--check-certificate=false",
        "-d", dest_dir, "-o", fname, final_url
    ]
    if not is_presigned:
        cmd.append("--header=Referer: https://civitai.com/")
    if send_auth:
        cmd.extend(["--header", f"Authorization: {headers['Authorization']}"])

    err_lines = []
    aria_ok = False
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            line_str = line.strip()
            if any(k in line_str for k in ["ERROR", "errorCode", "Exception", "failed"]):
                err_lines.append(line_str)
            m_pct = re.search(r'\((\d+)%\)', line_str)
            if m_pct:
                DOWNLOAD_STATE["percent"] = int(m_pct.group(1))
            m_prog = re.search(r'(\d+(?:\.\d+)?[A-Za-z]+/\d+(?:\.\d+)?[A-Za-z]+\(\d+%\))', line_str)
            m_spd = re.search(r'DL:([^\s]+)', line_str)
            if m_prog:
                DOWNLOAD_STATE["msg"] = f"Downloading: {m_prog.group(1)}" + (f" • {m_spd.group(1)}/s" if m_spd else "")
            elif line_str:
                DOWNLOAD_STATE["msg"] = line_str[:100]
        proc.wait()
        if proc.returncode == 0:
            aria_ok = True
        else:
            print(f"aria2c returned code {proc.returncode}, fallback to direct streaming: {err_lines}")
    except Exception as e:
        print(f"aria2c execution error ({e}), fallback to direct streaming...")

    if not aria_ok:
        out_path = os.path.join(dest_dir, fname)
        DOWNLOAD_STATE["msg"] = f"Streaming {fname} via direct connection..."
        req_headers = {"User-Agent": UA}
        if not is_presigned:
            req_headers["Referer"] = "https://civitai.com/"
        if send_auth:
            req_headers["Authorization"] = headers["Authorization"]

        with requests.get(final_url, headers=req_headers, stream=True, timeout=120) as r:
            r.raise_for_status()
            total_len = int(r.headers.get("content-length", 0))
            dl_bytes = 0
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        dl_bytes += len(chunk)
                        if total_len > 0:
                            pct = int(dl_bytes / total_len * 100)
                            DOWNLOAD_STATE["percent"] = pct
                            DOWNLOAD_STATE["msg"] = f"Downloading: {dl_bytes // (1024*1024)}MB / {total_len // (1024*1024)}MB ({pct}%)"
                        else:
                            DOWNLOAD_STATE["msg"] = f"Downloading: {dl_bytes // (1024*1024)}MB"

def run_download_task(raw_entry, target_type, civitai_key, custom_name_override="", save_to_drive=False):
    global DOWNLOAD_STATE
    try:
        url = raw_entry.strip()
        custom_name = custom_name_override.strip() if custom_name_override else None
        if "|" in url and not url.startswith(("http://", "https://", "urn:")):
            custom_name, url = [p.strip() for p in url.split("|", 1)]

        m_air = re.match(r"urn:air:(?P<eco>[^:]+):(?P<type>[^:]+):(?P<src>[^:]+):(?P<model_id>\d+)(?:@(?P<version_id>\d+))?(?:\+(?P<file_id>\d+))?", url)
        if m_air:
            air_type = m_air.group("type").lower()
            if "checkpoint" in air_type or "model" in air_type or "diffusion" in air_type:
                target_type = "checkpoint"
            elif "lora" in air_type:
                target_type = "lora"

            vid = m_air.group("version_id")
            fid = m_air.group("file_id")
            mid = m_air.group("model_id")

            if vid:
                url = f"https://civitai.com/api/download/models/{vid}"
                if fid:
                    url += f"?fileId={fid}"
            else:
                url = f"https://civitai.com/models/{mid}"

        domain = urllib.parse.urlparse(url).netloc.lower()
        is_presigned = any(k in url for k in ["X-Amz-Signature", "X-Amz-Algorithm", "r2.cloudflarestorage.com", "amazonaws.com"])

        if target_type == "auto":
            if is_presigned:
                test_str = (url + " " + (custom_name or "")).lower()
                if any(k in test_str for k in ["checkpoint", "diffusion_models", "diffusion_model"]):
                    target_type = "checkpoint"
                else:
                    target_type = "lora"
            elif "civitai" in domain:
                parsed = urllib.parse.urlparse(url)
                m_page = re.search(r"/models/(\d+)", parsed.path)
                m_dl = re.search(r"/api/download/models/(\d+)", parsed.path)
                qs = urllib.parse.parse_qs(parsed.query)
                headers = {"User-Agent": "Mozilla/5.0"}
                if civitai_key:
                    headers["Authorization"] = f"Bearer {civitai_key}"
                try:
                    if m_page:
                        mid = m_page.group(1)
                        r = requests.get(f"https://civitai.com/api/v1/models/{mid}", headers=headers, timeout=15)
                        if r.status_code == 200:
                            m_type = r.json().get("type", "").lower()
                            target_type = "checkpoint" if "checkpoint" in m_type else "lora"
                    elif m_dl or "modelVersionId" in qs:
                        vid = m_dl.group(1) if m_dl else qs["modelVersionId"][0]
                        r = requests.get(f"https://civitai.com/api/v1/model-versions/{vid}", headers=headers, timeout=15)
                        if r.status_code == 200:
                            m_type = r.json().get("model", {}).get("type", "").lower()
                            target_type = "checkpoint" if "checkpoint" in m_type else "lora"
                except Exception:
                    pass
            if target_type == "auto":
                if any(k in url.lower() for k in ["checkpoint", "diffusion_models", "diffusion"]):
                    target_type = "checkpoint"
                else:
                    target_type = "lora"

        drive_cfg = get_drive_config()
        if save_to_drive and drive_cfg["connected"]:
            if target_type == "checkpoint":
                unet_d = os.path.join(drive_cfg["models_dir"], "unet")
                diff_d = os.path.join(drive_cfg["models_dir"], "diffusion_models")
                dest_dir = unet_d if os.path.isdir(unet_d) or not os.path.isdir(diff_d) else diff_d
            else:
                dest_dir = os.path.join(drive_cfg["models_dir"], "loras")
            dest_label = "Google Drive"
        else:
            dest_dir = os.path.join(COMFY_DIR, "models", "diffusion_models" if target_type == "checkpoint" else "loras")
            dest_label = "Colab local"
        os.makedirs(dest_dir, exist_ok=True)
        label = "Diffusion Model" if target_type == "checkpoint" else "LoRA"

        DOWNLOAD_STATE["target_type"] = target_type
        DOWNLOAD_STATE["msg"] = f"Resolving download link for {label} ({dest_label})..."
        DOWNLOAD_STATE["percent"] = 5

        if "drive.google.com" in domain or "docs.google.com" in domain:
            DOWNLOAD_STATE["msg"] = f"Downloading {label} from Google Drive..."
            try:
                import gdown
            except ImportError:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "gdown"], check=True)
                import gdown

            if "/folders/" in url:
                gdown.download_folder(url=url, output=dest_dir, quiet=False, remaining_ok=True)
                fname = "Google Drive Folder"
            else:
                out_target = os.path.join(dest_dir, ensure_valid_ext(custom_name)) if custom_name else (dest_dir + "/")
                out_path = gdown.download(url=url, output=out_target, quiet=False, fuzzy=True)
                if not out_path or not os.path.exists(out_path):
                    raise RuntimeError("Google Drive download failed. Ensure sharing is set to 'Anyone with the link'.")
                if not out_path.lower().endswith(VALID_EXTS):
                    new_path = out_path + ".safetensors"
                    os.replace(out_path, new_path)
                    out_path = new_path
                fname = os.path.basename(out_path)

        elif is_presigned:
            DOWNLOAD_STATE["msg"] = f"Downloading {label} from direct storage link..."
            fname = custom_name or _probe_url_filename(url) or urllib.parse.unquote(url.split("?")[0].rstrip("/").split("/")[-1])
            fname = ensure_valid_ext(fname)
            DOWNLOAD_STATE["filename"] = fname
            download_file_robust(url, dest_dir, fname, headers=None)

        elif "civitai" in domain:
            DOWNLOAD_STATE["msg"] = "Connecting to Civitai API..."
            parsed = urllib.parse.urlparse(url)
            qs = urllib.parse.parse_qs(parsed.query)
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
            if civitai_key:
                headers["Authorization"] = f"Bearer {civitai_key}"

            version_id = None
            dl_url = url
            fname = custom_name
            api_fname = None

            m_page = re.search(r"/models/(\d+)", parsed.path)
            m_dl = re.search(r"/api/download/models/(\d+)", parsed.path)

            if m_dl:
                version_id = m_dl.group(1)
            elif m_page:
                if "modelVersionId" in qs:
                    version_id = qs["modelVersionId"][0]
                else:
                    mid = m_page.group(1)
                    r = requests.get(f"https://civitai.com/api/v1/models/{mid}", headers=headers, timeout=30)
                    r.raise_for_status()
                    versions = r.json().get("modelVersions") or []
                    if not versions:
                        raise RuntimeError(f"No model versions found on Civitai for model {mid}")
                    version_id = str(versions[0]["id"])
                dl_url = f"https://civitai.com/api/download/models/{version_id}"

            civitai_vdata = None
            if version_id:
                try:
                    r_ver = requests.get(f"https://civitai.com/api/v1/model-versions/{version_id}", headers=headers, timeout=30)
                    if r_ver.status_code == 200:
                        civitai_vdata = r_ver.json()
                        files = civitai_vdata.get("files") or []
                        chosen = next((f for f in files if f.get("primary")), files[0] if files else None)
                        if chosen:
                            api_fname = chosen.get("name")
                            if not fname and chosen.get("downloadUrl"):
                                dl_url = chosen["downloadUrl"]
                except Exception:
                    pass

            if civitai_key and "token=" not in dl_url:
                sep = "&" if "?" in dl_url else "?"
                dl_url = f"{dl_url}{sep}token={urllib.parse.quote(civitai_key)}"

            resp = requests.get(dl_url, headers=headers, allow_redirects=False, timeout=30)
            if resp.status_code in (301, 302, 303, 307, 308) and "Location" in resp.headers:
                final_url = resp.headers["Location"]
                if "civitai.com/login" in final_url:
                    raise RuntimeError("Civitai requires an API Key for this model. Please enter your Civitai API Key.")
                hdr_fname = filename_from_headers(resp.headers, final_url)
            elif resp.status_code in (401, 403):
                raise RuntimeError(f"Civitai returned HTTP {resp.status_code}. Please provide a valid Civitai API Key.")
            else:
                resp.raise_for_status()
                final_url = dl_url
                hdr_fname = filename_from_headers(resp.headers, final_url)

            if not fname:
                # Prefer browser Content-Disposition filename, then API filename, then descriptive model+version name
                if hdr_fname and not _is_generic_model_name(hdr_fname):
                    fname = hdr_fname
                elif api_fname and not _is_generic_model_name(api_fname):
                    fname = api_fname
                elif civitai_vdata:
                    m_name = ((civitai_vdata.get("model") or {}).get("name") or "").strip()
                    v_name = (civitai_vdata.get("name") or "").strip()
                    combo = f"{m_name}_{v_name}".strip("_ ") if m_name else v_name
                    combo = re.sub(r"[^\w\-. ]+", "_", combo).strip(" _.")
                    fname = combo if combo else (hdr_fname or api_fname)
                else:
                    fname = hdr_fname or api_fname

            if not fname:
                fname = f"civitai_{label.lower().replace(' ', '_')}_{version_id or 'custom'}.safetensors"
            fname = ensure_valid_ext(fname)

            DOWNLOAD_STATE["filename"] = fname
            DOWNLOAD_STATE["msg"] = f"Downloading {fname}..."
            download_file_robust(final_url, dest_dir, fname, headers=None)
            if civitai_vdata:
                civitai_mdata = None
                if civitai_vdata.get("modelId"):
                    try:
                        r_mod = requests.get(f"https://civitai.com/api/v1/models/{civitai_vdata['modelId']}", headers=headers, timeout=15)
                        if r_mod.status_code == 200:
                            civitai_mdata = r_mod.json()
                    except Exception:
                        pass
                save_civitai_sidecar(os.path.join(dest_dir, fname), civitai_vdata, mdata=civitai_mdata, download_preview=True)

        else:
            if "huggingface.co" in domain and "/blob/" in url:
                url = url.replace("/blob/", "/resolve/", 1)
            fname = custom_name or _probe_url_filename(url) or urllib.parse.unquote(url.split("?")[0].rstrip("/").split("/")[-1])
            fname = ensure_valid_ext(fname)
            DOWNLOAD_STATE["filename"] = fname
            DOWNLOAD_STATE["msg"] = f"Downloading {fname}..."
            download_file_robust(url, dest_dir, fname)

        DOWNLOAD_STATE["percent"] = 100
        DOWNLOAD_STATE["msg"] = f"Successfully downloaded {DOWNLOAD_STATE.get('filename')}!"
        DOWNLOAD_STATE["status"] = "done"

    except Exception as e:
        import traceback
        traceback.print_exc()
        DOWNLOAD_STATE["status"] = "error"
        DOWNLOAD_STATE["error"] = str(e)
        DOWNLOAD_STATE["msg"] = f"Download failed: {str(e)}"
    finally:
        DOWNLOAD_STATE["active"] = False

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
PROGRESS_STATE = {"value": 0, "max": 0, "percent": 0, "node": ""}

def init_comfy_ws_listener():
    def listener():
        global PROGRESS_STATE
        try:
            import websocket
        except ImportError:
            try:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "websocket-client"], check=False)
                import websocket
            except Exception:
                return

        ws_host = COMFY.replace("http://", "").replace("https://", "").rstrip("/")
        ws_url = f"ws://{ws_host}/ws?clientId={CLIENT_ID}"

        while True:
            try:
                ws = websocket.create_connection(ws_url, timeout=10)
                while True:
                    msg = ws.recv()
                    if not msg:
                        break
                    if isinstance(msg, str):
                        try:
                            data = json.loads(msg)
                            m_type = data.get("type")
                            if m_type == "progress":
                                p_data = data.get("data", {})
                                val = p_data.get("value", 0)
                                m = p_data.get("max", 0)
                                pct = int(val / m * 100) if m > 0 else 0
                                PROGRESS_STATE["value"] = val
                                PROGRESS_STATE["max"] = m
                                PROGRESS_STATE["percent"] = pct
                            elif m_type == "executing":
                                node = data.get("data", {}).get("node")
                                PROGRESS_STATE["node"] = node or ""
                                if not node:
                                    PROGRESS_STATE["percent"] = 100
                        except Exception:
                            pass
            except Exception:
                time.sleep(2)

    t = threading.Thread(target=listener, daemon=True)
    t.start()

init_comfy_ws_listener()

app = Flask(__name__)

def comfy_get(path):
    r = requests.get(f"{COMFY}{path}", timeout=10)
    r.raise_for_status()
    return r.json()

def _walk_model_files(base_dir, exts):
    found = []
    if not base_dir or not os.path.isdir(base_dir):
        return found
    for root, _, files in os.walk(base_dir):
        for fn in files:
            if fn.lower().endswith(exts):
                rel = os.path.relpath(os.path.join(root, fn), base_dir).replace("\\", "/")
                found.append(rel)
    return found

@app.get("/api/models")
def get_models():
    diff_dir = os.path.join(COMFY_DIR, "models", "diffusion_models")
    unet_dir = os.path.join(COMFY_DIR, "models", "unet")
    lora_dir = os.path.join(COMFY_DIR, "models", "loras")
    drive_cfg = get_drive_config()

    diff_exts = (".safetensors", ".ckpt", ".pt", ".bin")
    lora_exts = (".safetensors", ".pt")

    model_set = []
    def add_model(m):
        if m and m not in model_set:
            model_set.append(m)

    lora_set = []
    def add_lora(l):
        if l and l != "None" and l not in lora_set:
            lora_set.append(l)

    # 1) Query ComfyUI's live indexed lists (includes extra_model_paths.yaml / Google Drive)
    try:
        u_info = comfy_get("/object_info/UNETLoader")
        for m in u_info.get("UNETLoader", {}).get("input", {}).get("required", {}).get("unet_name", [[]])[0]:
            add_model(m.replace("\\", "/"))
    except Exception:
        pass
    try:
        l_info = comfy_get("/object_info/LoraLoader")
        for l in l_info.get("LoraLoader", {}).get("input", {}).get("required", {}).get("lora_name", [[]])[0]:
            add_lora(l.replace("\\", "/"))
    except Exception:
        pass

    # 2) Also walk local & Drive folders directly so newly downloaded files appear immediately
    for d in [diff_dir, unet_dir]:
        for m in sorted(_walk_model_files(d, diff_exts)):
            add_model(m)
    for m in sorted(_walk_model_files(lora_dir, lora_exts)):
        add_lora(m)

    if drive_cfg["connected"]:
        for sub in ("unet", "diffusion_models"):
            for m in sorted(_walk_model_files(os.path.join(drive_cfg["models_dir"], sub), diff_exts)):
                add_model(m)
        for m in sorted(_walk_model_files(os.path.join(drive_cfg["models_dir"], "loras"), lora_exts)):
            add_lora(m)

    models = sorted(model_set, key=lambda s: (0 if "anima" in s.lower() else 1, s.lower()))
    if not models:
        models = ["anima-base-v1.0.safetensors"]

    loras = ["None"] + sorted(lora_set, key=lambda s: s.lower())

    samplers = ["er_sde", "euler", "euler_ancestral", "dpmpp_2m", "dpmpp_sde", "dpmpp_2m_sde", "dpmpp_3m_sde", "dpmpp_sde_gpu", "ddim", "uni_pc", "heun", "lms"]
    schedulers = ["normal", "simple", "karras", "sgm_uniform", "exponential"]
    try:
        k_info = comfy_get("/object_info/KSampler")
        req_inputs = k_info.get("KSampler", {}).get("input", {}).get("required", {})
        avail_samplers = req_inputs.get("sampler_name", [[]])[0]
        if avail_samplers:
            s_list = []
            if "er_sde" in avail_samplers:
                s_list.append("er_sde")
            for s in avail_samplers:
                if s not in s_list:
                    s_list.append(s)
            samplers = s_list
        avail_sched = req_inputs.get("scheduler", [[]])[0]
        if avail_sched:
            schedulers = avail_sched
    except Exception:
        pass

    return jsonify(
        models=models,
        loras=loras,
        samplers=samplers,
        schedulers=schedulers,
        resolutions=RESOLUTIONS,
        gdrive=drive_cfg
    )

@app.get("/api/lora_triggers")
def api_lora_triggers():
    name = (request.args.get("name") or "").strip()
    fetch_civitai = (request.args.get("fetch_civitai") or "").lower() in ("1", "true", "yes")
    if not name or name == "None":
        return jsonify(name=name, triggers=[], source="none")
    return jsonify(get_lora_triggers_data(name, fetch_civitai=fetch_civitai))

def _get_lora_sets_path():
    cfg = get_drive_config()
    if cfg["connected"] and cfg["models_dir"]:
        base_dir = os.path.dirname(cfg["models_dir"].rstrip("/\\"))
        if os.path.isdir(base_dir):
            return os.path.join(base_dir, "lora_sets.json"), "Google Drive"
    return os.path.join(HERE, "lora_sets.json"), "Colab local"

def _read_lora_sets():
    path, storage = _get_lora_sets_path()
    sets = {}
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    sets = data
        except Exception:
            sets = {}
    return sets, path, storage

def _write_lora_sets(sets, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sets, f, indent=2, ensure_ascii=False)

@app.get("/api/lora_sets")
def api_get_lora_sets():
    sets, _, storage = _read_lora_sets()
    return jsonify(sets=sets, storage=storage)

@app.post("/api/lora_sets")
def api_save_lora_set():
    p = request.get_json(force=True, silent=True) or {}
    sets, path, storage = _read_lora_sets()
    if isinstance(p.get("import_sets"), dict):
        for k, v in p["import_sets"].items():
            if isinstance(k, str) and k.strip() and isinstance(v, list):
                sets[k.strip()] = v[:8]
        _write_lora_sets(sets, path)
        return jsonify(sets=sets, storage=storage)
    name = (p.get("name") or "").strip()
    loras = p.get("loras") or []
    if not name:
        return jsonify(error="Please enter a name for the LoRA set."), 400
    cleaned = []
    for item in loras[:8]:
        if isinstance(item, dict) and item.get("name") and item["name"] != "None":
            try:
                st = float(item.get("strength", 1.0))
            except (TypeError, ValueError):
                st = 1.0
            cleaned.append({
                "name": str(item["name"]),
                "strength": st,
                "enabled": bool(item.get("enabled", True))
            })
    if not cleaned:
        return jsonify(error="Select at least one LoRA before saving a set."), 400
    sets[name] = cleaned
    _write_lora_sets(sets, path)
    return jsonify(sets=sets, storage=storage)

@app.post("/api/lora_sets/delete")
def api_delete_lora_set():
    p = request.get_json(force=True, silent=True) or {}
    name = (p.get("name") or "").strip()
    sets, path, storage = _read_lora_sets()
    if name in sets:
        del sets[name]
        _write_lora_sets(sets, path)
    return jsonify(sets=sets, storage=storage)

def _list_all_assets():
    diff_dir = os.path.join(COMFY_DIR, "models", "diffusion_models")
    unet_dir = os.path.join(COMFY_DIR, "models", "unet")
    lora_dir = os.path.join(COMFY_DIR, "models", "loras")
    drive_cfg = get_drive_config()
    diff_exts = (".safetensors", ".ckpt", ".pt", ".bin")
    lora_exts = (".safetensors", ".pt")

    ckpts, loras = [], []
    def add_u(arr, val):
        if val and val != "None" and val not in arr:
            arr.append(val)

    for d in (diff_dir, unet_dir):
        for m in sorted(_walk_model_files(d, diff_exts)):
            add_u(ckpts, m)
    for l in sorted(_walk_model_files(lora_dir, lora_exts)):
        add_u(loras, l)

    if drive_cfg["connected"]:
        for sub in ("unet", "diffusion_models"):
            for m in sorted(_walk_model_files(os.path.join(drive_cfg["models_dir"], sub), diff_exts)):
                add_u(ckpts, m)
        for l in sorted(_walk_model_files(os.path.join(drive_cfg["models_dir"], "loras"), lora_exts)):
            add_u(loras, l)

    ckpts.sort(key=lambda s: (0 if "anima" in s.lower() else 1, s.lower()))
    loras.sort(key=lambda s: s.lower())
    return ckpts, loras, drive_cfg

@app.get("/api/library")
def api_library():
    ckpts, loras, drive_cfg = _list_all_assets()
    return jsonify(
        checkpoints=[_read_asset_info("checkpoint", m) for m in ckpts],
        loras=[_read_asset_info("lora", l) for l in loras],
        gdrive_connected=drive_cfg["connected"],
    )

@app.get("/api/library/preview")
def api_library_preview():
    kind = (request.args.get("kind") or "lora").strip().lower()
    name = (request.args.get("name") or "").strip()
    asset_path, _ = _find_asset_path(kind, name)
    pfile = _find_preview_file(asset_path)
    if not pfile or not os.path.isfile(pfile):
        return ("Not found", 404)
    ext = os.path.splitext(pfile)[1].lower()
    mimes = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
    return Response(open(pfile, "rb").read(), mimetype=mimes.get(ext, "image/jpeg"))

@app.post("/api/library/fetch")
def api_library_fetch():
    p = request.get_json(force=True, silent=True) or {}
    kind = (p.get("kind") or "lora").strip().lower()
    name = (p.get("name") or "").strip()
    civitai_url = (p.get("civitai_url") or "").strip()
    civitai_key = (p.get("civitai_key") or "").strip()
    if not name:
        return jsonify(error="No model name provided"), 400
    item, err = fetch_civitai_info_for_asset(kind, name, civitai_url=civitai_url, civitai_key=civitai_key)
    if err:
        return jsonify(error=err), 404
    return jsonify(item=item)

@app.get("/api/tags")
def search_tags():
    q = (request.args.get("q") or "").strip().lower().replace("_", " ")
    tags = load_booru_tags()
    if not q:
        return jsonify(tags=[{"name": t[0], "cat": t[1], "count": t[2]} for t in tags[:20]])

    is_artist_q = q.startswith("@")
    clean_q = q[1:] if is_artist_q else q

    matches = []
    # 1) Prefix match
    for name, cat, count in tags:
        comp_name = f"@{name}" if cat == 1 else name
        if comp_name.lower().startswith(q) or name.lower().startswith(clean_q):
            matches.append({"name": comp_name, "cat": cat, "count": count})
            if len(matches) >= 15:
                break

    # 2) Substring match if less than 15
    if len(matches) < 15:
        for name, cat, count in tags:
            comp_name = f"@{name}" if cat == 1 else name
            if clean_q in name.lower() and not any(m["name"] == comp_name for m in matches):
                matches.append({"name": comp_name, "cat": cat, "count": count})
                if len(matches) >= 15:
                    break

    return jsonify(tags=matches)

@app.post("/api/generate")
def generate():
    try:
        p = request.get_json(force=True, silent=True) or {}
        if not (p.get("prompt") or "").strip():
            return jsonify(error="Please enter a prompt."), 400
        wf, seed = build_workflow(p)
    except Exception as e:
        return jsonify(error=f"Workflow build error: {str(e)}"), 500

    try:
        # Soft empty cache to prevent VRAM memory leaks between runs
        try:
            requests.post(f"{COMFY}/free", json={"unload_models": False, "free_memory": True}, timeout=2)
        except Exception:
            pass

        r = requests.post(
            f"{COMFY}/prompt",
            json={
                "prompt": wf,
                "client_id": CLIENT_ID,
                "extra_data": {"extra_pnginfo": {"workflow": wf}}
            },
            timeout=30
        )
    except requests.RequestException as e:
        return jsonify(error=f"ComfyUI backend not reachable: {e}"), 502

    if r.status_code != 200:
        return jsonify(error=explain_validation(r)), 400

    resp_data = r.json()
    prompt_id = resp_data.get("prompt_id")
    JOB_PARAMS[prompt_id] = {"params": p, "seed": seed, "workflow": wf}
    return jsonify(prompt_id=prompt_id, seed=seed)

@app.post("/api/cancel")
def cancel_generation():
    global PROGRESS_STATE
    try:
        requests.post(f"{COMFY}/interrupt", timeout=5)
        PROGRESS_STATE = {"value": 0, "max": 0, "percent": 0, "node": ""}
        return jsonify(status="interrupted")
    except Exception as e:
        return jsonify(error=str(e)), 500

@app.get("/api/status/<pid>")
def check_status(pid):
    try:
        hist = comfy_get(f"/history/{pid}")
    except Exception as e:
        return jsonify(state="error", error=f"Backend query failed: {e}")

    if pid in hist:
        entry = hist[pid]
        outputs = entry.get("outputs", {})
        images = []
        for nid, out in outputs.items():
            for img in out.get("images", []):
                images.append({
                    "filename": img.get("filename"),
                    "subfolder": img.get("subfolder", ""),
                    "type": img.get("type", "output")
                })
        if images:
            meta_info = JOB_PARAMS.setdefault(pid, {})
            seed = meta_info.get("seed", "")
            final_img = images[-1]
            out_fn = final_img["filename"]
            local_path = os.path.join(COMFY_DIR, "output", final_img.get("subfolder", ""), out_fn)
            if not meta_info.get("finalized"):
                embed_png_metadata(local_path, meta_info)
                meta_info["drive_path"] = save_output_to_drive(local_path, seed)
                meta_info["finalized"] = True
            return jsonify(
                state="done",
                images=images,
                seed=seed,
                saved_to_drive=meta_info.get("drive_path"),
                download_name=f"{os.path.splitext(out_fn)[0]}_seed{seed}.png"
            )
        err = entry.get("status", {}).get("messages", [])
        return jsonify(state="error", error=f"Completed with no image: {err}")

    try:
        q = comfy_get("/queue")
        running = [item[1] for item in q.get("queue_running", [])]
        pending = [item[1] for item in q.get("queue_pending", [])]
        if pid in running:
            return jsonify(state="running", progress=PROGRESS_STATE)
        if pid in pending:
            return jsonify(state="queued", position=pending.index(pid) + 1, progress=PROGRESS_STATE)
    except Exception:
        pass
    return jsonify(state="queued", progress=PROGRESS_STATE)

@app.get("/api/view")
def view_image():
    fn = request.args.get("filename")
    sub = request.args.get("subfolder", "")
    t = request.args.get("type", "output")
    folder = os.path.join(COMFY_DIR, t, sub)
    full_path = os.path.normpath(os.path.join(folder, fn))
    if not full_path.startswith(folder) or not os.path.isfile(full_path):
        return ("Not found", 404)
    ext = os.path.splitext(fn)[1].lower()
    mimes = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
    return Response(open(full_path, "rb").read(), mimetype=mimes.get(ext, "image/png"))

@app.post("/api/copy_to_input")
def copy_to_input():
    p = request.get_json(force=True, silent=True) or {}
    fn = p.get("filename", "").strip()
    if not fn:
        return jsonify(error="No filename provided"), 400

    in_dir = os.path.join(COMFY_DIR, "input")
    os.makedirs(in_dir, exist_ok=True)
    dest_path = os.path.join(in_dir, fn)

    if os.path.isfile(dest_path):
        return jsonify(filename=fn)

    out_dir = os.path.join(COMFY_DIR, "output")
    if os.path.isdir(out_dir):
        for root, _, files in os.walk(out_dir):
            if fn in files:
                import shutil
                shutil.copy2(os.path.join(root, fn), dest_path)
                return jsonify(filename=fn)

    return jsonify(filename=fn)

@app.post("/api/upload")
def upload_file():
    if "file" not in request.files:
        return jsonify(error="No file uploaded"), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify(error="Empty filename"), 400
    dest_dir = os.path.join(COMFY_DIR, "input")
    os.makedirs(dest_dir, exist_ok=True)
    ext = os.path.splitext(f.filename)[1].lower() or ".png"
    safe_name = f"upload_{uuid.uuid4().hex[:8]}{ext}"
    out_path = os.path.join(dest_dir, safe_name)
    f.save(out_path)
    return jsonify(filename=safe_name)

@app.post("/api/read_image_prompt")
def read_image_prompt_endpoint():
    p = request.get_json(force=True, silent=True) or {}
    fn = os.path.basename((p.get("filename") or "").strip())
    if not fn:
        return jsonify(error="No image specified"), 400
    candidates = [
        os.path.join(COMFY_DIR, "input", fn),
        os.path.join(COMFY_DIR, "output", fn),
    ]
    img_path = next((c for c in candidates if os.path.isfile(c)), None)
    if not img_path:
        for base in (os.path.join(COMFY_DIR, "input"), os.path.join(COMFY_DIR, "output")):
            if os.path.isdir(base):
                for root, _, files in os.walk(base):
                    if fn in files:
                        img_path = os.path.join(root, fn)
                        break
            if img_path:
                break
    if not img_path:
        return jsonify(error="Image file not found on server"), 404
    return jsonify(extract_image_prompt_metadata(img_path))

@app.post("/api/tag_image")
def tag_image_endpoint():
    p = request.get_json(force=True, silent=True) or {}
    fn = p.get("filename", "").strip()
    if not fn:
        return jsonify(error="No image specified"), 400
    img_path = os.path.join(COMFY_DIR, "input", fn)
    if not os.path.isfile(img_path):
        return jsonify(error="Image file not found on server"), 404

    gen_th = clamp(p.get("general_threshold", 0.35), 0.05, 0.95, float, 0.35)
    char_th = clamp(p.get("character_threshold", 0.75), 0.10, 0.99, float, 0.75)

    try:
        result = run_wd_tagger(img_path, general_threshold=gen_th, character_threshold=char_th)
        return jsonify(result)
    except Exception as e:
        return jsonify(error=f"WD-EVA02 error: {str(e)}"), 500

@app.post("/api/drive_settings")
def update_drive_settings():
    p = request.get_json(force=True, silent=True) or {}
    if "save_outputs" in p:
        DRIVE_RUNTIME_OVERRIDE["save_outputs"] = bool(p["save_outputs"])
    return jsonify(gdrive=get_drive_config())

@app.post("/api/download")
def download_model():
    global DOWNLOAD_STATE
    p = request.get_json(force=True, silent=True) or {}
    url = (p.get("url") or "").strip()
    target_type = (p.get("type") or p.get("folder") or "auto").strip().lower()
    civitai_key = (p.get("api_key") or p.get("civitai_key") or "").strip()
    custom_name = (p.get("filename") or "").strip()
    save_to_drive = bool(p.get("save_to_drive", False))

    if not url:
        return jsonify(error="Please enter a valid URL or Civitai AIR identifier."), 400

    with DOWNLOAD_LOCK:
        if DOWNLOAD_STATE.get("active"):
            return jsonify(error="Another download is already in progress. Please wait for it to finish."), 409
        DOWNLOAD_STATE = {
            "active": True,
            "status": "downloading",
            "percent": 0,
            "msg": "Starting download...",
            "error": None,
            "filename": "",
            "target_type": target_type,
            "save_to_drive": save_to_drive
        }

    t = threading.Thread(target=run_download_task, args=(url, target_type, civitai_key, custom_name, save_to_drive), daemon=True)
    t.start()
    return jsonify(status="started")

@app.get("/api/download_status")
@app.get("/api/download_status/<tid>")
def download_status(tid=None):
    return jsonify(DOWNLOAD_STATE)

@app.post("/api/clear_cache")
def clear_cache():
    try:
        requests.post(f"{COMFY}/free", json={"unload_models": True, "free_memory": True}, timeout=5)
        return jsonify(status="ok")
    except Exception as e:
        return jsonify(error=str(e)), 500

# ---------------------------------------------------------------------------
# Frontend Single-Page App (Small Compact Anime UI)
# ---------------------------------------------------------------------------
INDEX_HTML = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>✨ ANIMA WebUI • Zero-Scroll Anime Generation</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #090c10;
      --bg-panel: #0d1117;
      --bg-card: #161b22;
      --bg-hover: #1f242c;
      --border: #30363d;
      --accent: #a855f7;
      --accent-glow: rgba(168, 85, 247, 0.25);
      --accent-2: #ec4899;
      --accent-cyan: #06b6d4;
      --text: #f0f6fc;
      --text-muted: #8b949e;
      --danger: #f43f5e;
      --success: #10b981;
      --radius: 8px;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Plus Jakarta Sans', sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    header {
      height: 48px;
      background: var(--bg-panel);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 16px;
      flex-shrink: 0;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 15px;
      font-weight: 700;
      letter-spacing: -0.3px;
    }
    .brand-badge {
      font-size: 10px;
      padding: 2px 7px;
      border-radius: 999px;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      color: #fff;
      font-weight: 600;
    }
    .header-controls {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .preset-pill {
      display: flex;
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 2px;
      font-size: 11px;
    }
    .preset-pill button {
      background: transparent;
      border: none;
      color: var(--text-muted);
      padding: 4px 10px;
      border-radius: 16px;
      cursor: pointer;
      font-weight: 600;
      transition: all 0.15s;
    }
    .preset-pill button.active {
      background: var(--accent);
      color: #fff;
    }
    .app-body {
      display: flex;
      flex: 1;
      height: calc(100vh - 48px);
      overflow: hidden;
    }
    .controls-pane {
      width: 44%;
      max-width: 620px;
      min-width: 380px;
      background: var(--bg-panel);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .tabs-bar {
      display: flex;
      border-bottom: 1px solid var(--border);
      background: var(--bg-card);
    }
    .tab-btn {
      flex: 1;
      background: transparent;
      border: none;
      color: var(--text-muted);
      font-size: 12px;
      font-weight: 600;
      padding: 10px 4px;
      cursor: pointer;
      border-bottom: 2px solid transparent;
      transition: all 0.15s;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 5px;
    }
    .tab-btn.active {
      color: #fff;
      border-bottom-color: var(--accent);
      background: rgba(168, 85, 247, 0.08);
    }
    .controls-scroll {
      flex: 1;
      min-height: 0;
      overflow-y: auto;
      padding: 14px 16px 32px 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .controls-scroll > * {
      flex-shrink: 0;
    }
    .prompt-box {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .box-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 11px;
      font-weight: 600;
      color: var(--text-muted);
    }
    textarea {
      width: 100%;
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      color: var(--text);
      font-family: inherit;
      font-size: 12.5px;
      padding: 8px 10px;
      resize: vertical;
      min-height: 64px;
      outline: none;
      transition: border 0.15s;
    }
    textarea:focus { border-color: var(--accent); box-shadow: 0 0 0 2px var(--accent-glow); }
    .row { display: flex; gap: 8px; align-items: center; }
    .col { flex: 1; display: flex; flex-direction: column; gap: 3px; }
    label { font-size: 11px; font-weight: 600; color: var(--text-muted); }
    select, input[type="text"], input[type="number"] {
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      color: var(--text);
      font-size: 12px;
      padding: 6px 8px;
      outline: none;
      font-family: inherit;
    }
    select:focus, input:focus { border-color: var(--accent); }
    input[type="range"] {
      accent-color: var(--accent);
      height: 4px;
      cursor: pointer;
    }
    .accordion {
      border: 1px solid var(--border);
      border-radius: var(--radius);
      background: var(--bg-card);
      overflow: hidden;
      flex-shrink: 0;
    }
    .accordion-header {
      padding: 8px 10px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      display: flex;
      justify-content: space-between;
      align-items: center;
      user-select: none;
      background: rgba(255,255,255,0.02);
    }
    .accordion-body {
      padding: 10px;
      border-top: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .lora-slot {
      background: var(--bg-panel);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 8px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .lora-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 11px;
    }
    .dropzone {
      border: 2px dashed var(--border);
      border-radius: var(--radius);
      padding: 16px;
      text-align: center;
      background: rgba(255,255,255,0.01);
      cursor: pointer;
      transition: all 0.2s;
    }
    .dropzone.dragover { border-color: var(--accent); background: var(--accent-glow); }
    .btn-main {
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      color: #fff;
      border: none;
      border-radius: var(--radius);
      font-weight: 700;
      font-size: 13px;
      padding: 10px 16px;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      box-shadow: 0 4px 12px var(--accent-glow);
      transition: opacity 0.15s, transform 0.1s;
    }
    .btn-main:hover { opacity: 0.95; transform: translateY(-1px); }
    .btn-main:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }
    .btn-sub {
      background: var(--bg-card);
      border: 1px solid var(--border);
      color: var(--text);
      font-size: 11px;
      padding: 5px 9px;
      border-radius: 6px;
      cursor: pointer;
      font-weight: 500;
    }
    .btn-sub:hover { background: var(--bg-hover); border-color: var(--accent); }
    .btn-tag {
      background: rgba(6, 182, 212, 0.15);
      border: 1px solid rgba(6, 182, 212, 0.35);
      color: var(--accent-cyan);
      font-size: 11px;
      padding: 6px 12px;
      border-radius: 6px;
      cursor: pointer;
      font-weight: 600;
    }
    .btn-tag:hover { background: rgba(6, 182, 212, 0.25); }
    .tag-chip {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      background: rgba(255,255,255,0.06);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 2px 6px;
      font-size: 11px;
      cursor: pointer;
      user-select: none;
    }
    .tag-chip.character { border-color: var(--accent-2); color: #f472b6; }
    .tag-chip.artist { border-color: var(--accent); color: #c084fc; }
    .tag-chip:hover { background: var(--accent-glow); }
    .viewer-pane {
      flex: 1;
      display: flex;
      flex-direction: column;
      background: #05070a;
      overflow: hidden;
      position: relative;
    }
    .canvas-container {
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      position: relative;
      overflow: hidden;
      padding: 16px;
    }
    .canvas-container img {
      max-width: 100%;
      max-height: 100%;
      object-fit: contain;
      border-radius: 6px;
      box-shadow: 0 8px 30px rgba(0,0,0,0.7);
    }
    .canvas-empty {
      color: var(--text-muted);
      font-size: 13px;
      text-align: center;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 8px;
    }
    .viewer-bar {
      height: 48px;
      background: var(--bg-panel);
      border-top: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 16px;
      font-size: 12px;
    }
    .gallery-strip {
      height: 64px;
      background: var(--bg-card);
      border-top: 1px solid var(--border);
      display: flex;
      gap: 8px;
      padding: 6px 12px;
      overflow-x: auto;
      align-items: center;
    }
    .gallery-item {
      height: 52px;
      width: 52px;
      border-radius: 4px;
      overflow: hidden;
      cursor: pointer;
      border: 2px solid transparent;
      flex-shrink: 0;
    }
    .gallery-item.active { border-color: var(--accent); }
    .gallery-item img { width: 100%; height: 100%; object-fit: cover; }
    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 11px;
      color: var(--text-muted);
    }
    .spinner {
      width: 12px;
      height: 12px;
      border: 2px solid rgba(255,255,255,0.2);
      border-top-color: var(--accent);
      border-radius: 50%;
      animation: spin 0.7s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    .tag-autocomplete-menu {
      position: absolute;
      top: 100%;
      left: 0;
      right: 0;
      z-index: 9999;
      background: #11141a;
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: 0 10px 30px rgba(0,0,0,0.8);
      max-height: 220px;
      overflow-y: auto;
      display: none;
    }
    .tag-ac-item {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 6px 10px;
      font-size: 11.5px;
      cursor: pointer;
      border-bottom: 1px solid rgba(255,255,255,0.03);
    }
    .tag-ac-item:hover, .tag-ac-item.active {
      background: var(--accent-glow);
      color: #fff;
    }
    .tag-ac-badge {
      font-size: 9.5px;
      padding: 1px 5px;
      border-radius: 3px;
      font-weight: 600;
    }
    .tag-ac-badge.general { background: rgba(255,255,255,0.08); color: var(--text-muted); }
    .tag-ac-badge.character { background: rgba(236,72,153,0.25); color: #f472b6; border: 1px solid rgba(236,72,153,0.4); }
    .tag-ac-badge.artist { background: rgba(168,85,247,0.25); color: #c084fc; border: 1px solid rgba(168,85,247,0.4); }
    .tag-ac-badge.copyright { background: rgba(6,182,212,0.25); color: #22d3ee; border: 1px solid rgba(6,182,212,0.4); }
    .tag-ac-count { font-size: 10px; color: var(--text-muted); margin-left: 6px; }
    .toast-container {
      position: fixed;
      bottom: 24px;
      right: 24px;
      z-index: 999999;
      display: flex;
      flex-direction: column;
      gap: 10px;
      pointer-events: none;
    }
    .toast {
      background: #161b22;
      color: #f0f6fc;
      border: 1px solid var(--border);
      border-left: 4px solid var(--accent);
      padding: 10px 16px;
      border-radius: var(--radius);
      font-size: 12.5px;
      font-weight: 500;
      box-shadow: 0 10px 30px rgba(0,0,0,0.7);
      opacity: 0;
      transform: translateY(12px) scale(0.98);
      transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
      display: flex;
      align-items: center;
      gap: 10px;
      max-width: 420px;
      pointer-events: auto;
    }
    .toast.show {
      opacity: 1;
      transform: translateY(0) scale(1);
    }
    .toast.success { border-left-color: var(--success); }
    .toast.error { border-left-color: var(--danger); }
    .toast.info { border-left-color: var(--accent); }

    /* Model & LoRA Library Modal */
    .lib-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.72);
      z-index: 99990;
      display: none;
      align-items: center;
      justify-content: center;
      padding: 16px;
    }
    .lib-backdrop.open { display: flex; }
    .lib-modal {
      width: min(1260px, 95vw);
      height: min(88vh, 860px);
      background: var(--bg-panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      box-shadow: 0 20px 60px rgba(0, 0, 0, 0.85);
    }
    .lib-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 10px 14px;
      background: var(--bg-card);
      border-bottom: 1px solid var(--border);
      flex-wrap: wrap;
    }
    .lib-tabs {
      display: flex;
      gap: 4px;
      background: var(--bg-panel);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 2px;
    }
    .lib-tab-btn {
      background: transparent;
      border: none;
      color: var(--text-muted);
      font-size: 12px;
      font-weight: 600;
      padding: 5px 12px;
      border-radius: 5px;
      cursor: pointer;
    }
    .lib-tab-btn.active {
      background: var(--accent);
      color: #fff;
    }
    .lib-body {
      flex: 1;
      min-height: 0;
      display: flex;
      overflow: hidden;
    }
    .lib-grid-pane {
      flex: 1;
      min-width: 0;
      overflow-y: auto;
      padding: 12px;
    }
    .lib-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(156px, 1fr));
      gap: 10px;
    }
    .lib-card {
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 7px;
      overflow: hidden;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      transition: border-color 0.12s;
    }
    .lib-card:hover { border-color: var(--accent); }
    .lib-card.selected { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
    .lib-card.in-use { border-color: var(--success); }
    .lib-thumb {
      width: 100%;
      aspect-ratio: 3 / 4;
      background: #0a0d12;
      position: relative;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--text-muted);
      font-size: 11px;
    }
    .lib-thumb img {
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }
    .lib-card-meta {
      padding: 7px 8px;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .lib-card-title {
      font-size: 11.5px;
      font-weight: 600;
      color: var(--text);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .lib-card-sub {
      font-size: 10px;
      color: var(--text-muted);
      display: flex;
      justify-content: space-between;
      gap: 4px;
      font-variant-numeric: tabular-nums;
    }
    .lib-badge {
      position: absolute;
      top: 5px;
      left: 5px;
      background: rgba(13, 17, 23, 0.88);
      border: 1px solid var(--border);
      color: var(--text);
      font-size: 9.5px;
      font-weight: 600;
      padding: 1px 5px;
      border-radius: 4px;
    }
    .lib-badge.active-tag {
      left: auto;
      right: 5px;
      background: #065f46;
      border-color: var(--success);
      color: #d1fae5;
    }
    .lib-detail-pane {
      width: 390px;
      max-width: 44%;
      min-width: 320px;
      min-height: 0;
      border-left: 1px solid var(--border);
      background: var(--bg-panel);
      overflow-y: auto;
      padding: 14px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .lib-detail-pane > * {
      flex-shrink: 0;
    }
    .lib-detail-hero {
      width: 100%;
      height: 280px;
      flex-shrink: 0;
      background: #05070a;
      border: 1px solid var(--border);
      border-radius: 7px;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .lib-detail-hero img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }
    .lib-ex-strip {
      display: flex;
      gap: 6px;
      overflow-x: auto;
      padding-bottom: 4px;
      min-height: 68px;
      flex-shrink: 0;
    }
    .lib-ex-thumb {
      width: 48px;
      height: 60px;
      border-radius: 4px;
      border: 1px solid var(--border);
      object-fit: cover;
      cursor: pointer;
      flex-shrink: 0;
    }
    .lib-ex-thumb.active { border-color: var(--accent); }
    .lib-desc {
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 8px 10px;
      font-size: 11.5px;
      line-height: 1.45;
      color: var(--text-muted);
      white-space: pre-wrap;
      word-break: break-word;
      max-height: 220px;
      overflow-y: auto;
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span>✨ ANIMA WebUI</span>
      <span class="brand-badge">Qwen-3 DiT</span>
    </div>
    <div class="header-controls">
      <div class="preset-pill">
        <button type="button" id="btn-mode-turbo" onclick="setPreset('turbo')">⚡ Turbo (8 Steps)</button>
        <button type="button" id="btn-mode-base" class="active" onclick="setPreset('base')">🎨 Base (35 Steps)</button>
      </div>
      <button class="btn-sub" onclick="openLibraryModal()" title="Browse Checkpoints & LoRAs with Civitai Info & Previews">📚 Library</button>
      <button class="btn-sub" id="btn-drive-outputs" style="display:none;" onclick="toggleDriveOutputs()" title="Toggle saving generated images to Google Drive">☁️ Drive: ON</button>
      <button class="btn-sub" onclick="clearCache()" title="Clear GPU memory">🧹 VRAM</button>
    </div>
  </header>

  <div class="app-body">
    <!-- Controls (40%) -->
    <div class="controls-pane">
      <div class="tabs-bar">
        <button class="tab-btn active" onclick="switchTab('gen')">🎨 Txt2Img</button>
        <button class="tab-btn" onclick="switchTab('img2img')">🖼️ Img2Img</button>
        <button class="tab-btn" onclick="switchTab('tagger')">🏷️ Auto-Tagger</button>
        <button class="tab-btn" onclick="switchTab('down')">📥 Downloader</button>
      </div>

      <div class="controls-scroll">
        <!-- Common Prompt Section with Booru Autocomplete -->
        <div class="prompt-box" style="position:relative;">
          <div class="box-header">
            <span>Positive Prompt (Danbooru Autocomplete Active)</span>
            <button class="btn-sub" style="padding:1px 5px;" onclick="$('#prompt').value=''">✕</button>
          </div>
          <textarea id="prompt" rows="3" placeholder="Type anime tags (e.g. 1girl, @artist, hatsune miku)..." autocomplete="off" spellcheck="false"></textarea>
          <div id="tag-autocomplete" class="tag-autocomplete-menu"></div>
        </div>

        <!-- Top Action Row (Generate + Cancel) -->
        <div class="row" style="margin:2px 0 4px 0; gap:8px;">
          <button class="btn-main btn-generate-action" onclick="startGenerate()" style="flex:1; font-size:13.5px; padding:11px; font-weight:700;">
            <span>✨ Generate Image</span>
          </button>
          <button class="btn-cancel-action" onclick="cancelGenerate()" style="display:none; padding:11px 16px; background:#dc2626; color:#fff; border:none; border-radius:var(--radius); font-size:12.5px; font-weight:700; cursor:pointer;" title="Cancel running generation">
            <span>🛑 Cancel</span>
          </button>
        </div>

        <!-- Real-time Progress Bar -->
        <div id="gen-progress-wrap" style="display:none; margin:2px 0 6px 0; background:var(--bg-card); border:1px solid var(--border); border-radius:var(--radius); padding:8px 10px;">
          <div style="display:flex; justify-content:space-between; font-size:11px; font-weight:600; margin-bottom:4px;">
            <span id="gen-progress-step" style="color:var(--text);">Sampling...</span>
            <span id="gen-progress-pct" style="color:var(--accent); font-weight:700;">0%</span>
          </div>
          <div style="width:100%; height:7px; background:rgba(255,255,255,0.06); border-radius:4px; overflow:hidden;">
            <div id="gen-progress-fill" style="width:0%; height:100%; background:linear-gradient(90deg, var(--accent), var(--accent-2)); transition:width 0.25s ease; border-radius:4px;"></div>
          </div>
        </div>

        <div class="accordion">
          <div class="accordion-header" onclick="toggleAcc(this)">
            <span>Negative Prompt</span>
            <span>▾</span>
          </div>
          <div class="accordion-body" style="display:flex;">
            <textarea id="negative" rows="2">worst quality, low quality, bad anatomy, bad hands, missing fingers, extra digits, signature, watermark</textarea>
          </div>
        </div>

        <!-- Tab 1: Txt2Img -->
        <div id="tab-gen" class="tab-content">
          <div class="row" style="margin-bottom:8px;">
            <div class="col">
              <label>Aspect Ratio</label>
              <select id="aspect_ratio" onchange="updateAspect()">
                <option value="1:1">1:1 Square (1024×1024)</option>
                <option value="3:4">3:4 Portrait (896×1152)</option>
                <option value="2:3">2:3 Anime Poster (832×1216)</option>
                <option value="9:16">9:16 Tall Mobile (768×1344)</option>
                <option value="4:3">4:3 Landscape (1152×896)</option>
                <option value="3:2">3:2 Anime Wide (1216×832)</option>
                <option value="16:9">16:9 Cinema (1344×768)</option>
              </select>
            </div>
            <div class="col">
              <label>Model Checkpoint</label>
              <select id="checkpoint"></select>
            </div>
          </div>

          <div class="row" style="margin-bottom:8px;">
            <div class="col">
              <label>Steps: <span id="val-steps">35</span></label>
              <input type="range" id="steps" min="4" max="60" value="35" oninput="$('#val-steps').innerText=this.value">
            </div>
            <div class="col">
              <label>CFG: <span id="val-cfg">4.5</span></label>
              <input type="range" id="cfg" min="1.0" max="10.0" step="0.5" value="4.5" oninput="$('#val-cfg').innerText=this.value">
            </div>
          </div>

          <div class="row" style="margin-bottom:8px;">
            <div class="col">
              <label>Sampler</label>
              <select id="sampler">
                <option value="er_sde" selected>er_sde</option>
                <option value="euler">euler</option>
                <option value="euler_ancestral">euler_ancestral</option>
                <option value="dpmpp_2m">dpmpp_2m</option>
                <option value="dpmpp_sde">dpmpp_sde</option>
                <option value="dpmpp_2m_sde">dpmpp_2m_sde</option>
              </select>
            </div>
            <div class="col">
              <label>Scheduler</label>
              <select id="scheduler">
                <option value="normal" selected>normal</option>
                <option value="simple">simple</option>
                <option value="karras">karras</option>
                <option value="sgm_uniform">sgm_uniform</option>
              </select>
            </div>
          </div>

          <div class="row" style="margin-bottom:8px;">
            <div class="col">
              <label>Seed (-1 = Random)</label>
              <div class="row" style="gap:4px;">
                <input type="number" id="seed" value="-1" style="flex:1; min-width:0;">
                <button type="button" class="btn-sub" onclick="$('#seed').value='-1'; showToast('Seed reset to Random (-1)', 'info', 1500);" title="Reset seed to Random (-1)" style="padding:5px 8px; font-size:13px;">🎲</button>
                <button type="button" class="btn-sub" onclick="reuseLastSeed()" title="Reuse seed from current / last generated image" style="padding:5px 8px; font-size:13px;">♻️</button>
              </div>
            </div>
            <div class="col">
              <label>Batch Count</label>
              <input type="number" id="batch" min="1" max="8" value="1">
            </div>
          </div>
          <div class="row" style="margin-top:4px;">
            <button type="button" class="btn-sub" id="btn-gen-to-i2i" onclick="sendToImg2Img()" style="flex:1; padding:7px 10px; display:flex; align-items:center; justify-content:center; gap:6px;" title="Send the currently displayed image to the Img2Img tab">
              <span>🖼️ Send Displayed Image to Img2Img ➡️</span>
            </button>
          </div>
        </div>

        <!-- Tab 2: Img2Img -->
        <div id="tab-img2img" class="tab-content" style="display:none;">
          <div class="dropzone" id="i2i-dropzone" onclick="$('#i2i-file').click()">
            <input type="file" id="i2i-file" accept="image/*" style="display:none" onchange="handleFileSelect(this.files[0])">
            <div id="i2i-placeholder">📁 Drop reference image or click to browse</div>
            <img id="i2i-preview" style="max-height:140px; display:none; margin:0 auto; border-radius:4px;">
          </div>
          <div class="row" style="margin-top:8px;">
            <button class="btn-tag" onclick="tagCurrentImage()" style="flex:1;">🏷️ Auto-Tag Reference</button>
            <button class="btn-sub" onclick="inspectImagePrompt(gState.inputImage, 'i2i', true)" title="Read embedded prompt & LoRAs from image">📄 Read Prompt</button>
            <button class="btn-sub" onclick="clearI2I()">✕ Clear</button>
          </div>
          <div id="i2i-meta-box" style="display:none; margin-top:8px; background:var(--bg-card); border:1px solid var(--border); border-radius:6px; padding:8px; font-size:11px;"></div>
          <div class="row" style="margin-top:8px;">
            <div class="col">
              <label>Denoise Strength: <span id="val-denoise">0.65</span></label>
              <input type="range" id="denoise" min="0.10" max="1.0" step="0.05" value="0.65" oninput="$('#val-denoise').innerText=this.value">
            </div>
          </div>
          <div class="row" style="margin-top:8px;">
            <div class="col">
              <label for="img2img_resize">Resize & Aspect Ratio</label>
              <select id="img2img_resize">
                <option value="crop" selected>📐 Crop & Fit to Selected Aspect Ratio</option>
                <option value="original">🖼️ Keep Source Aspect Ratio (Safe 1024px Max)</option>
                <option value="stretch">↔️ Stretch to Selected Aspect Ratio</option>
              </select>
            </div>
          </div>
        </div>

        <!-- Tab 3: WD-EVA02 Auto-Tagger -->
        <div id="tab-tagger" class="tab-content" style="display:none;">
          <div class="dropzone" id="tagger-dropzone" onclick="$('#tagger-file').click()">
            <input type="file" id="tagger-file" accept="image/*" style="display:none" onchange="handleTaggerUpload(this.files[0])">
            <div id="tagger-placeholder">🏷️ Drop anime image to extract Danbooru tags</div>
            <img id="tagger-preview" style="max-height:140px; display:none; margin:0 auto; border-radius:4px;">
          </div>
          <div id="tagger-meta-box" style="display:none; margin-top:8px; background:var(--bg-card); border:1px solid var(--border); border-radius:6px; padding:8px; font-size:11px;"></div>
          <div class="row" style="margin-top:8px;">
            <div class="col">
              <label>General Threshold: <span id="val-gth">0.35</span></label>
              <input type="range" id="tagger-gth" min="0.10" max="0.90" step="0.05" value="0.35" oninput="$('#val-gth').innerText=this.value">
            </div>
            <div class="col">
              <label>Character Threshold: <span id="val-cth">0.75</span></label>
              <input type="range" id="tagger-cth" min="0.20" max="0.95" step="0.05" value="0.75" oninput="$('#val-cth').innerText=this.value">
            </div>
          </div>
          <div class="row" style="margin-top:8px;">
            <button class="btn-main" id="btn-run-tagger" onclick="runStandaloneTagger()" style="flex:1;">⚡ Extract Tags with WD-EVA02</button>
            <button class="btn-sub" onclick="inspectImagePrompt(gState.taggerImage, 'tagger', true)" title="Read embedded prompt & LoRAs from image">📄 Read Prompt</button>
          </div>
          <div id="tagger-results" style="margin-top:10px; display:none;">
            <div class="box-header" style="margin-bottom:6px;">
              <span>Extracted Tags:</span>
              <div class="row">
                <button class="btn-sub" onclick="copyExtractedTags()">📋 Copy</button>
                <button class="btn-sub" onclick="applyTagsToPrompt(false)">✨ Replace</button>
                <button class="btn-sub" onclick="applyTagsToPrompt(true)">➕ Append</button>
              </div>
            </div>
            <div id="tag-chips-container" style="display:flex; flex-wrap:wrap; gap:4px; max-height:160px; overflow-y:auto;"></div>
          </div>
        </div>

        <!-- Tab 4: Downloader -->
        <div id="tab-down" class="tab-content" style="display:none;">
          <div class="col" style="gap:8px;">
            <div style="font-weight:700; font-size:12.5px; color:var(--text);">📥 Download Models & LoRAs</div>
            <div style="font-size:11px; color:var(--text-muted);">Download diffusion models or LoRAs directly from Civitai, Hugging Face, or Google Drive into ComfyUI.</div>

            <label>Model / LoRA URL or Civitai AIR</label>
            <input type="text" id="down-url" placeholder="https://civitai.com/... or urn:air:... or huggingface.co/... or GDrive">

            <div class="row">
              <div class="col">
                <label>Save as</label>
                <select id="down-type">
                  <option value="auto">Auto-Detect</option>
                  <option value="lora">LoRA (models/loras)</option>
                  <option value="checkpoint">Diffusion Model (models/diffusion_models)</option>
                </select>
              </div>
              <div class="col">
                <label>Civitai Key (optional)</label>
                <input type="password" id="down-key" placeholder="API key if restricted">
              </div>
            </div>

            <div class="col">
              <label>Custom Filename (optional)</label>
              <input type="text" id="down-name" placeholder="custom_name.safetensors">
            </div>

            <label id="down-gdrive-wrap" style="display:flex; align-items:center; gap:6px; font-size:11.5px; color:var(--text-muted); cursor:pointer; user-select:none; margin-top:2px;">
              <input type="checkbox" id="down-gdrive" style="accent-color:var(--accent); cursor:pointer;">
              <span>☁️ Save download to Google Drive <small id="down-gdrive-hint">(off = Colab local only)</small></span>
            </label>

            <button class="btn-main" id="btn-start-down" onclick="startDownload()" style="margin-top:4px;">⬇️ Download to WebUI</button>
            <div id="down-status" style="font-size:11px; color:var(--text-muted); margin-top:4px; word-break:break-all; min-height:20px;"></div>

            <div style="margin-top:6px; background:rgba(255,255,255,0.02); border:1px solid var(--border); border-radius:6px; padding:8px; font-size:11px; color:var(--text-muted); line-height:1.5;">
              <b style="color:var(--text);">💡 Supported formats:</b>
              <ul style="margin:4px 0 0; padding-left:16px;">
                <li><b>Civitai:</b> Model page URL (e.g. <code>civitai.com/models/...</code>) or AIR <code>urn:air:...</code></li>
                <li><b>Hugging Face:</b> Direct links (auto-converts <code>/blob/</code> to <code>/resolve/</code>)</li>
                <li><b>Google Drive:</b> Public shared file or folder links</li>
              </ul>
            </div>
          </div>
        </div>

        <!-- 8-Slot LoRA Rack -->
        <div class="accordion" style="margin-top:4px;">
          <div class="accordion-header" onclick="toggleAcc(this)">
            <span>🎛️ LoRA Rack (8 Slots)</span>
            <div class="row" style="gap:6px; align-items:center;" onclick="event.stopPropagation()">
              <button type="button" class="btn-sub" style="padding:1px 6px; font-size:10px;" onclick="clearAllLoras()" title="Reset all 8 LoRA slots to None">🧹 Clear</button>
              <label style="display:flex; align-items:center; gap:4px; font-size:10.5px; color:var(--text-muted); cursor:pointer;" title="Automatically insert/remove trigger words when selecting a LoRA">
                <input type="checkbox" id="lora-auto-triggers" checked style="accent-color:var(--accent); cursor:pointer;"> Auto-triggers
              </label>
              <span id="lora-active-badge" style="font-size:10px; color:var(--accent);">0 active</span>
            </div>
          </div>
          <div class="accordion-body" id="lora-rack-body" style="display:flex; flex-direction:column; gap:8px; padding:8px;">
            <!-- LoRA Sets (Saved Combinations) -->
            <div style="background:var(--bg-panel); border:1px solid var(--border); border-radius:6px; padding:6px 8px; display:flex; flex-direction:column; gap:5px;">
              <div class="row" style="gap:4px;">
                <select id="lora-set-select" style="flex:1; min-width:0; font-size:11px; padding:4px 6px;" onchange="applyLoraSet(this.value)">
                  <option value="">-- Select Saved LoRA Set --</option>
                </select>
                <button type="button" class="btn-sub" style="padding:4px 7px; font-size:11px;" onclick="deleteLoraSet()" title="Delete selected LoRA set">🗑️</button>
                <button type="button" class="btn-sub" style="padding:4px 7px; font-size:11px;" onclick="exportLoraSets()" title="Export all LoRA sets to JSON">📤</button>
                <button type="button" class="btn-sub" style="padding:4px 7px; font-size:11px;" onclick="$('#lora-sets-import').click()" title="Import LoRA sets from JSON">📥</button>
                <input type="file" id="lora-sets-import" accept=".json,application/json" style="display:none" onchange="importLoraSets(this.files[0]); this.value='';">
              </div>
              <div class="row" style="gap:4px;">
                <input type="text" id="lora-set-name" placeholder="Set name (e.g. Style + Turbo)" style="flex:1; min-width:0; font-size:11px; padding:4px 7px;">
                <button type="button" class="btn-sub" style="padding:4px 9px; font-size:11px; border-color:var(--accent);" onclick="saveLoraSet()" title="Save current active LoRAs + weights as a set">💾 Save Set</button>
              </div>
            </div>
            <div class="lora-slot" id="slot-card-1">
              <div class="lora-header">
                <label><input type="checkbox" id="lora-1-on" checked onchange="onLoraSlotChanged(1)"> Slot 1</label>
                <div class="row" style="gap:4px; align-items:center;">
                  <span style="font-size:10px; color:var(--text-muted);">Weight:</span>
                  <input type="number" id="lora-1-num" step="0.05" min="-5.0" max="10.0" value="1.0"
                    style="width:68px; padding:2px 4px; font-size:11px; font-weight:600; text-align:center; background:var(--bg-card); border:1px solid var(--border); border-radius:4px; color:var(--text);"
                    oninput="syncLoraWeight(1, 'num')">
                  <button type="button" class="btn-sub" style="padding:1px 5px; font-size:10px;" onclick="resetLoraSlot(1)" title="Reset to 1.0">↺</button>
                </div>
              </div>
              <div class="row" style="margin-top:2px;">
                <select id="lora-1-name" style="flex:1;" onchange="onLoraSlotChanged(1)">
                  <option value="None">None</option>
                </select>
                <input type="range" id="lora-1-str" min="-2.0" max="5.0" step="0.05" value="1.0" style="width:130px;"
                  oninput="syncLoraWeight(1, 'range')">
              </div>
              <div id="lora-1-triggers" style="display:none; flex-wrap:wrap; gap:4px; margin-top:4px; align-items:center;"></div>
            </div>
            <div class="lora-slot" id="slot-card-2">
              <div class="lora-header">
                <label><input type="checkbox" id="lora-2-on" checked onchange="onLoraSlotChanged(2)"> Slot 2</label>
                <div class="row" style="gap:4px; align-items:center;">
                  <span style="font-size:10px; color:var(--text-muted);">Weight:</span>
                  <input type="number" id="lora-2-num" step="0.05" min="-5.0" max="10.0" value="1.0"
                    style="width:68px; padding:2px 4px; font-size:11px; font-weight:600; text-align:center; background:var(--bg-card); border:1px solid var(--border); border-radius:4px; color:var(--text);"
                    oninput="syncLoraWeight(2, 'num')">
                  <button type="button" class="btn-sub" style="padding:1px 5px; font-size:10px;" onclick="resetLoraSlot(2)" title="Reset to 1.0">↺</button>
                </div>
              </div>
              <div class="row" style="margin-top:2px;">
                <select id="lora-2-name" style="flex:1;" onchange="onLoraSlotChanged(2)">
                  <option value="None">None</option>
                </select>
                <input type="range" id="lora-2-str" min="-2.0" max="5.0" step="0.05" value="1.0" style="width:130px;"
                  oninput="syncLoraWeight(2, 'range')">
              </div>
              <div id="lora-2-triggers" style="display:none; flex-wrap:wrap; gap:4px; margin-top:4px; align-items:center;"></div>
            </div>
            <div class="lora-slot" id="slot-card-3">
              <div class="lora-header">
                <label><input type="checkbox" id="lora-3-on" checked onchange="onLoraSlotChanged(3)"> Slot 3</label>
                <div class="row" style="gap:4px; align-items:center;">
                  <span style="font-size:10px; color:var(--text-muted);">Weight:</span>
                  <input type="number" id="lora-3-num" step="0.05" min="-5.0" max="10.0" value="1.0"
                    style="width:68px; padding:2px 4px; font-size:11px; font-weight:600; text-align:center; background:var(--bg-card); border:1px solid var(--border); border-radius:4px; color:var(--text);"
                    oninput="syncLoraWeight(3, 'num')">
                  <button type="button" class="btn-sub" style="padding:1px 5px; font-size:10px;" onclick="resetLoraSlot(3)" title="Reset to 1.0">↺</button>
                </div>
              </div>
              <div class="row" style="margin-top:2px;">
                <select id="lora-3-name" style="flex:1;" onchange="onLoraSlotChanged(3)">
                  <option value="None">None</option>
                </select>
                <input type="range" id="lora-3-str" min="-2.0" max="5.0" step="0.05" value="1.0" style="width:130px;"
                  oninput="syncLoraWeight(3, 'range')">
              </div>
              <div id="lora-3-triggers" style="display:none; flex-wrap:wrap; gap:4px; margin-top:4px; align-items:center;"></div>
            </div>
            <div class="lora-slot" id="slot-card-4">
              <div class="lora-header">
                <label><input type="checkbox" id="lora-4-on" checked onchange="onLoraSlotChanged(4)"> Slot 4</label>
                <div class="row" style="gap:4px; align-items:center;">
                  <span style="font-size:10px; color:var(--text-muted);">Weight:</span>
                  <input type="number" id="lora-4-num" step="0.05" min="-5.0" max="10.0" value="1.0"
                    style="width:68px; padding:2px 4px; font-size:11px; font-weight:600; text-align:center; background:var(--bg-card); border:1px solid var(--border); border-radius:4px; color:var(--text);"
                    oninput="syncLoraWeight(4, 'num')">
                  <button type="button" class="btn-sub" style="padding:1px 5px; font-size:10px;" onclick="resetLoraSlot(4)" title="Reset to 1.0">↺</button>
                </div>
              </div>
              <div class="row" style="margin-top:2px;">
                <select id="lora-4-name" style="flex:1;" onchange="onLoraSlotChanged(4)">
                  <option value="None">None</option>
                </select>
                <input type="range" id="lora-4-str" min="-2.0" max="5.0" step="0.05" value="1.0" style="width:130px;"
                  oninput="syncLoraWeight(4, 'range')">
              </div>
              <div id="lora-4-triggers" style="display:none; flex-wrap:wrap; gap:4px; margin-top:4px; align-items:center;"></div>
            </div>
            <div class="lora-slot" id="slot-card-5">
              <div class="lora-header">
                <label><input type="checkbox" id="lora-5-on" checked onchange="onLoraSlotChanged(5)"> Slot 5</label>
                <div class="row" style="gap:4px; align-items:center;">
                  <span style="font-size:10px; color:var(--text-muted);">Weight:</span>
                  <input type="number" id="lora-5-num" step="0.05" min="-5.0" max="10.0" value="1.0"
                    style="width:68px; padding:2px 4px; font-size:11px; font-weight:600; text-align:center; background:var(--bg-card); border:1px solid var(--border); border-radius:4px; color:var(--text);"
                    oninput="syncLoraWeight(5, 'num')">
                  <button type="button" class="btn-sub" style="padding:1px 5px; font-size:10px;" onclick="resetLoraSlot(5)" title="Reset to 1.0">↺</button>
                </div>
              </div>
              <div class="row" style="margin-top:2px;">
                <select id="lora-5-name" style="flex:1;" onchange="onLoraSlotChanged(5)">
                  <option value="None">None</option>
                </select>
                <input type="range" id="lora-5-str" min="-2.0" max="5.0" step="0.05" value="1.0" style="width:130px;"
                  oninput="syncLoraWeight(5, 'range')">
              </div>
              <div id="lora-5-triggers" style="display:none; flex-wrap:wrap; gap:4px; margin-top:4px; align-items:center;"></div>
            </div>
            <div class="lora-slot" id="slot-card-6">
              <div class="lora-header">
                <label><input type="checkbox" id="lora-6-on" checked onchange="onLoraSlotChanged(6)"> Slot 6</label>
                <div class="row" style="gap:4px; align-items:center;">
                  <span style="font-size:10px; color:var(--text-muted);">Weight:</span>
                  <input type="number" id="lora-6-num" step="0.05" min="-5.0" max="10.0" value="1.0"
                    style="width:68px; padding:2px 4px; font-size:11px; font-weight:600; text-align:center; background:var(--bg-card); border:1px solid var(--border); border-radius:4px; color:var(--text);"
                    oninput="syncLoraWeight(6, 'num')">
                  <button type="button" class="btn-sub" style="padding:1px 5px; font-size:10px;" onclick="resetLoraSlot(6)" title="Reset to 1.0">↺</button>
                </div>
              </div>
              <div class="row" style="margin-top:2px;">
                <select id="lora-6-name" style="flex:1;" onchange="onLoraSlotChanged(6)">
                  <option value="None">None</option>
                </select>
                <input type="range" id="lora-6-str" min="-2.0" max="5.0" step="0.05" value="1.0" style="width:130px;"
                  oninput="syncLoraWeight(6, 'range')">
              </div>
              <div id="lora-6-triggers" style="display:none; flex-wrap:wrap; gap:4px; margin-top:4px; align-items:center;"></div>
            </div>
            <div class="lora-slot" id="slot-card-7">
              <div class="lora-header">
                <label><input type="checkbox" id="lora-7-on" checked onchange="onLoraSlotChanged(7)"> Slot 7</label>
                <div class="row" style="gap:4px; align-items:center;">
                  <span style="font-size:10px; color:var(--text-muted);">Weight:</span>
                  <input type="number" id="lora-7-num" step="0.05" min="-5.0" max="10.0" value="1.0"
                    style="width:68px; padding:2px 4px; font-size:11px; font-weight:600; text-align:center; background:var(--bg-card); border:1px solid var(--border); border-radius:4px; color:var(--text);"
                    oninput="syncLoraWeight(7, 'num')">
                  <button type="button" class="btn-sub" style="padding:1px 5px; font-size:10px;" onclick="resetLoraSlot(7)" title="Reset to 1.0">↺</button>
                </div>
              </div>
              <div class="row" style="margin-top:2px;">
                <select id="lora-7-name" style="flex:1;" onchange="onLoraSlotChanged(7)">
                  <option value="None">None</option>
                </select>
                <input type="range" id="lora-7-str" min="-2.0" max="5.0" step="0.05" value="1.0" style="width:130px;"
                  oninput="syncLoraWeight(7, 'range')">
              </div>
              <div id="lora-7-triggers" style="display:none; flex-wrap:wrap; gap:4px; margin-top:4px; align-items:center;"></div>
            </div>
            <div class="lora-slot" id="slot-card-8">
              <div class="lora-header">
                <label><input type="checkbox" id="lora-8-on" checked onchange="onLoraSlotChanged(8)"> Slot 8</label>
                <div class="row" style="gap:4px; align-items:center;">
                  <span style="font-size:10px; color:var(--text-muted);">Weight:</span>
                  <input type="number" id="lora-8-num" step="0.05" min="-5.0" max="10.0" value="1.0"
                    style="width:68px; padding:2px 4px; font-size:11px; font-weight:600; text-align:center; background:var(--bg-card); border:1px solid var(--border); border-radius:4px; color:var(--text);"
                    oninput="syncLoraWeight(8, 'num')">
                  <button type="button" class="btn-sub" style="padding:1px 5px; font-size:10px;" onclick="resetLoraSlot(8)" title="Reset to 1.0">↺</button>
                </div>
              </div>
              <div class="row" style="margin-top:2px;">
                <select id="lora-8-name" style="flex:1;" onchange="onLoraSlotChanged(8)">
                  <option value="None">None</option>
                </select>
                <input type="range" id="lora-8-str" min="-2.0" max="5.0" step="0.05" value="1.0" style="width:130px;"
                  oninput="syncLoraWeight(8, 'range')">
              </div>
              <div id="lora-8-triggers" style="display:none; flex-wrap:wrap; gap:4px; margin-top:4px; align-items:center;"></div>
            </div>
          </div>
        </div>

        <!-- Chime Alert Toggle -->
        <div style="display:flex; justify-content:space-between; align-items:center; margin-top:10px; margin-bottom:4px; padding:0 2px;">
          <label style="display:flex; align-items:center; gap:6px; font-size:12px; cursor:pointer; user-select:none; color:var(--text-muted);">
            <input type="checkbox" id="notif" checked style="accent-color:var(--accent); cursor:pointer;">
            <span>🔔 Chime alert <a href="#" id="test-sound" style="color:var(--accent); text-decoration:underline; margin-left:4px;">(test)</a></span>
          </label>
        </div>

        <!-- Bottom Action Row (Generate + Cancel) -->
        <div class="row" style="margin-top:8px; gap:8px;">
          <button class="btn-main btn-generate-action" id="btn-generate" onclick="startGenerate()" style="flex:1; font-size:13.5px; padding:11px; font-weight:700;">
            <span>✨ Generate Image</span>
          </button>
          <button class="btn-cancel-action" onclick="cancelGenerate()" style="display:none; padding:11px 16px; background:#dc2626; color:#fff; border:none; border-radius:var(--radius); font-size:12.5px; font-weight:700; cursor:pointer;" title="Cancel running generation">
            <span>🛑 Cancel</span>
          </button>
        </div>
      </div>
    </div>

    <!-- Viewer (60%) -->
    <div class="viewer-pane">
      <div class="canvas-container">
        <div id="canvas-empty" class="canvas-empty">
          <div style="font-size:36px;">🌸</div>
          <div>Ready to create with Anima</div>
          <div style="font-size:11px; opacity:0.6;">Press Ctrl+Enter or click Generate</div>
        </div>
        <img id="main-canvas" style="display:none;" alt="Generated Artwork">
      </div>

      <div class="viewer-bar">
        <div class="status-pill" id="gen-status">
          <span id="status-text">Idle</span>
        </div>
        <div class="row">
          <button class="btn-sub" id="btn-dl" style="display:none;" onclick="downloadCurrentImage()">💾 Save PNG</button>
          <button class="btn-sub" id="btn-copy-seed" style="display:none;" onclick="copySeed()">🌱 Seed</button>
          <button class="btn-sub" id="btn-to-i2i" style="display:none;" onclick="sendToImg2Img()">➡️ Send to Img2Img</button>
        </div>
      </div>

      <div class="gallery-strip" id="gallery-strip"></div>
    </div>
  </div>

  <!-- Wide Model & LoRA Library Modal -->
  <div id="library-modal" class="lib-backdrop" onclick="if(event.target===this) closeLibraryModal()">
    <div class="lib-modal" role="dialog" aria-modal="true" aria-label="Model and LoRA Library">
      <div class="lib-top">
        <div class="row" style="gap:10px;">
          <span style="font-weight:700; font-size:13.5px;">📚 Model & LoRA Library</span>
          <div class="lib-tabs">
            <button type="button" class="lib-tab-btn" id="lib-tab-ckpt" onclick="switchLibraryTab('checkpoint')">🎨 Checkpoints (<span id="lib-cnt-ckpt">0</span>)</button>
            <button type="button" class="lib-tab-btn active" id="lib-tab-lora" onclick="switchLibraryTab('lora')">🎛️ LoRAs (<span id="lib-cnt-lora">0</span>)</button>
          </div>
        </div>
        <div class="row" style="gap:6px; flex:1; justify-content:flex-end; min-width:260px;">
          <input type="text" id="lib-search" placeholder="Filter by name, trigger, or base model..." oninput="renderLibraryGrid()" style="width:230px; max-width:100%; font-size:11.5px; padding:5px 8px;">
          <button type="button" class="btn-sub" id="lib-fetch-all-btn" onclick="fetchAllMissingLibraryItems()" title="Hash items without info and save .civitai.info + previews to Drive/local">🔄 Fetch Missing</button>
          <button type="button" class="btn-sub" onclick="loadLibraryData(true)" title="Reload list from disk/Drive">↻</button>
          <button type="button" class="btn-sub" onclick="closeLibraryModal()" title="Close (Esc)">✕</button>
        </div>
      </div>
      <div class="lib-body">
        <div class="lib-grid-pane">
          <div id="lib-grid" class="lib-grid"></div>
        </div>
        <div id="lib-detail" class="lib-detail-pane">
          <div style="color:var(--text-muted); font-size:12px; text-align:center; margin-top:40px;">Select a Checkpoint or LoRA card to view Civitai details, example gallery, and triggers.</div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const $ = s => document.querySelector(s);
    const $$ = s => document.querySelectorAll(s);

    let gState = {
      models: [], loras: [], activeTab: 'gen',
      inputImage: null, taggerImage: null,
      currentPromptId: null, currentSeed: null,
      currentFilename: null, history: [],
      gdrive: { connected: false, save_outputs: false }
    };

    function updateDriveUI() {
      const gd = gState.gdrive || {};
      const btn = $('#btn-drive-outputs');
      if (btn) {
        if (gd.connected) {
          btn.style.display = 'inline-block';
          btn.innerText = gd.save_outputs ? '☁️ Drive Save: ON' : '☁️ Drive Save: OFF';
          btn.style.borderColor = gd.save_outputs ? 'var(--success)' : 'var(--border)';
          btn.style.color = gd.save_outputs ? 'var(--success)' : 'var(--text-muted)';
        } else {
          btn.style.display = 'none';
        }
      }
      const dlChk = $('#down-gdrive');
      const dlHint = $('#down-gdrive-hint');
      if (dlChk) {
        dlChk.disabled = !gd.connected;
        if (!gd.connected) {
          dlChk.checked = false;
          if (dlHint) dlHint.innerText = '(Drive not connected — saving locally)';
        } else {
          if (dlHint) dlHint.innerText = '(off = Colab local only)';
        }
      }
    }

    async function toggleDriveOutputs() {
      const nextState = !(gState.gdrive && gState.gdrive.save_outputs);
      try {
        const res = await fetch('/api/drive_settings', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ save_outputs: nextState })
        });
        const data = await res.json();
        if (data.gdrive) {
          gState.gdrive = data.gdrive;
          updateDriveUI();
          showToast(
            data.gdrive.save_outputs
              ? `Saving new images to Google Drive (${data.gdrive.output_dir})`
              : 'Paused saving new images to Google Drive',
            'info'
          );
        }
      } catch (e) {
        showToast('Failed to update Drive output setting', 'error');
      }
    }

    function toggleAcc(el) {
      const body = el.nextElementSibling;
      body.display = (body.style.display === 'none') ? 'flex' : 'none';
      body.style.display = body.display;
    }

    function switchTab(t) {
      gState.activeTab = t;
      $$('.tab-btn').forEach(b => b.classList.remove('active'));
      $$('.tab-content').forEach(c => c.style.display = 'none');
      if (t === 'gen') {
        $$('.tab-btn')[0].classList.add('active');
        $('#tab-gen').style.display = 'block';
      } else if (t === 'img2img') {
        $$('.tab-btn')[1].classList.add('active');
        $('#tab-img2img').style.display = 'block';
      } else if (t === 'tagger') {
        $$('.tab-btn')[2].classList.add('active');
        $('#tab-tagger').style.display = 'block';
      } else if (t === 'down') {
        $$('.tab-btn')[3].classList.add('active');
        $('#tab-down').style.display = 'block';
      }
    }

    function setPreset(mode) {
      if (mode === 'turbo') {
        $('#btn-mode-turbo').classList.add('active');
        $('#btn-mode-base').classList.remove('active');
        $('#steps').value = 8;
        $('#val-steps').innerText = 8;
        $('#cfg').value = 1.0;
        $('#val-cfg').innerText = 1.0;
        // Auto select turbo lora if available
        const turboLora = gState.loras.find(l => l.toLowerCase().includes('turbo'));
        if (turboLora) {
          $('#lora-1-name').value = turboLora;
          $('#lora-1-on').checked = true;
          if ($('#lora-1-num')) $('#lora-1-num').value = 1.0;
          if ($('#lora-1-str')) $('#lora-1-str').value = 1.0;
          updateLoraBadge();
        }
      } else {
        $('#btn-mode-base').classList.add('active');
        $('#btn-mode-turbo').classList.remove('active');
        $('#steps').value = 35;
        $('#val-steps').innerText = 35;
        $('#cfg').value = 4.5;
        $('#val-cfg').innerText = 4.5;
      }
    }

    async function loadModels() {
      try {
        const res = await fetch('/api/models');
        const data = await res.json();
        gState.models = data.models || [];
        gState.loras = data.loras || [];
        gState.gdrive = data.gdrive || { connected: false, save_outputs: false };
        updateDriveUI();

        // Checkpoint dropdown
        const cp = $('#checkpoint');
        const curCp = cp.value;
        cp.innerHTML = gState.models.map(m => `<option value="${m}">${m}</option>`).join('');
        if (gState.models.includes(curCp)) cp.value = curCp;

        // Sampler & Scheduler (er_sde preferred for Anima)
        const sm = $('#sampler');
        let samplers = data.samplers || [];
        if (samplers.includes('er_sde')) {
          samplers = ['er_sde', ...samplers.filter(s => s !== 'er_sde')];
        }
        const curSm = sm.value;
        sm.innerHTML = samplers.map(s => `<option value="${s}">${s}</option>`).join('');
        if (curSm && curSm !== 'euler' && samplers.includes(curSm)) {
          sm.value = curSm;
        } else if (samplers.includes('er_sde')) {
          sm.value = 'er_sde';
        }

        $('#scheduler').innerHTML = data.schedulers.map(s => `<option value="${s}">${s}</option>`).join('');

        // Populate all 6 LoRA select dropdowns
        populateLoraSlots();
      } catch (e) {
        console.error("Failed loading models", e);
      }
    }

    function populateLoraSlots() {
      for (let i = 1; i <= 8; i++) {
        const sel = $(`#lora-${i}-name`);
        if (sel) {
          const curL = sel.value;
          sel.innerHTML = gState.loras.map(l => `<option value="${l}">${l}</option>`).join('');
          if (curL && gState.loras.includes(curL)) {
            sel.value = curL;
          } else if (i === 1) {
            const turbo = gState.loras.find(l => l.toLowerCase().includes('turbo'));
            if (turbo) sel.value = turbo;
          }
        }
      }
      updateLoraBadge();
    }

    function syncLoraWeight(i, source) {
      const numEl = $(`#lora-${i}-num`);
      const rangeEl = $(`#lora-${i}-str`);
      if (source === 'range') {
        numEl.value = rangeEl.value;
      } else {
        const val = parseFloat(numEl.value);
        if (!isNaN(val)) {
          rangeEl.value = Math.max(-2.0, Math.min(5.0, val));
        }
      }
    }

    function resetLoraSlot(i) {
      const numEl = $(`#lora-${i}-num`);
      const rangeEl = $(`#lora-${i}-str`);
      numEl.value = 1.0;
      rangeEl.value = 1.0;
    }

    function updateLoraBadge() {
      let count = 0;
      for (let i = 1; i <= 8; i++) {
        const sel = $(`#lora-${i}-name`);
        const chk = $(`#lora-${i}-on`);
        if (sel && sel.value !== 'None' && chk && chk.checked) count++;
      }
      $('#lora-active-badge').innerText = `${count} active`;
    }

    gState.slotTriggers = { 1: [], 2: [], 3: [], 4: [], 5: [], 6: [], 7: [], 8: [] };
    gState.loraSets = {};

    function clearAllLoras(silent = false) {
      const autoOn = $('#lora-auto-triggers') ? $('#lora-auto-triggers').checked : true;
      for (let i = 1; i <= 8; i++) {
        const sel = $(`#lora-${i}-name`);
        const chk = $(`#lora-${i}-on`);
        const num = $(`#lora-${i}-num`);
        const rng = $(`#lora-${i}-str`);
        if (sel) sel.value = 'None';
        if (chk) chk.checked = true;
        if (num) num.value = 1.0;
        if (rng) rng.value = 1.0;
        if (autoOn) _syncSlotTriggersToPrompt(i, []);
        else gState.slotTriggers[i] = [];
        renderSlotTriggerChips(i, 'None', null);
      }
      if ($('#lora-set-select')) $('#lora-set-select').value = '';
      updateLoraBadge();
      if (!silent) showToast('Cleared all 8 LoRA slots.', 'info', 1800);
    }

    async function loadLoraSets() {
      try {
        const res = await fetch('/api/lora_sets');
        const data = await res.json();
        gState.loraSets = data.sets || {};
        renderLoraSetDropdown();
      } catch (e) {
        console.warn('LoRA sets load note:', e);
      }
    }

    function renderLoraSetDropdown(selectedName = '') {
      const sel = $('#lora-set-select');
      if (!sel) return;
      const cur = selectedName || sel.value;
      const names = Object.keys(gState.loraSets || {}).sort((a, b) => a.localeCompare(b));
      sel.innerHTML = `<option value="">-- Select Saved LoRA Set (${names.length}) --</option>` +
        names.map(n => `<option value="${_escHtml(n)}">${_escHtml(n)} (${(gState.loraSets[n] || []).length})</option>`).join('');
      if (cur && names.includes(cur)) sel.value = cur;
    }

    async function applyLoraSet(setName) {
      if (!setName || !gState.loraSets[setName]) return;
      const items = gState.loraSets[setName] || [];
      clearAllLoras(true);
      if ($('#lora-set-select')) $('#lora-set-select').value = setName;
      if ($('#lora-set-name')) $('#lora-set-name').value = setName;

      const missing = [];
      let slot = 1;
      for (const item of items) {
        if (slot > 8) break;
        const matched = matchInstalledLora(item.name);
        if (matched) {
          const curSlot = slot;
          $(`#lora-${curSlot}-name`).value = matched;
          $(`#lora-${curSlot}-on`).checked = (item.enabled !== false);
          const st = isNaN(parseFloat(item.strength)) ? 1.0 : parseFloat(item.strength);
          $(`#lora-${curSlot}-num`).value = st;
          $(`#lora-${curSlot}-str`).value = Math.max(-2.0, Math.min(5.0, st));
          await onLoraSlotChanged(curSlot);
          slot++;
        } else {
          missing.push(item.name);
        }
      }
      updateLoraBadge();
      if (missing.length) {
        showToast(`Loaded "${setName}" (missing: ${missing.join(', ')})`, 'info', 4000);
      } else {
        showToast(`Loaded LoRA Set "${setName}" (${slot - 1} LoRAs)!`, 'success', 2200);
      }
    }

    async function saveLoraSet() {
      const nameEl = $('#lora-set-name');
      const name = (nameEl ? nameEl.value : '').trim();
      if (!name) return showToast('Enter a name for the LoRA set first.', 'error', 2500);
      const loras = [];
      for (let i = 1; i <= 8; i++) {
        const sel = $(`#lora-${i}-name`);
        const chk = $(`#lora-${i}-on`);
        const num = $(`#lora-${i}-num`);
        if (sel && sel.value && sel.value !== 'None') {
          loras.push({
            name: sel.value,
            strength: num ? (parseFloat(num.value) || 1.0) : 1.0,
            enabled: chk ? chk.checked : true
          });
        }
      }
      if (!loras.length) return showToast('Select at least one LoRA before saving.', 'error', 2500);
      try {
        const res = await fetch('/api/lora_sets', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ name, loras })
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);
        gState.loraSets = data.sets || {};
        renderLoraSetDropdown(name);
        showToast(`Saved LoRA Set "${name}" (${data.storage || 'local'})!`, 'success', 2500);
      } catch (e) {
        showToast('Save failed: ' + e.message, 'error', 3500);
      }
    }

    async function deleteLoraSet() {
      const sel = $('#lora-set-select');
      const name = sel ? sel.value : '';
      if (!name) return showToast('Select a LoRA set to delete first.', 'info', 2000);
      try {
        const res = await fetch('/api/lora_sets/delete', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ name })
        });
        const data = await res.json();
        gState.loraSets = data.sets || {};
        renderLoraSetDropdown('');
        if ($('#lora-set-name') && $('#lora-set-name').value === name) $('#lora-set-name').value = '';
        showToast(`Deleted LoRA Set "${name}".`, 'info', 2000);
      } catch (e) {
        showToast('Delete failed: ' + e.message, 'error');
      }
    }

    function exportLoraSets() {
      const blob = new Blob([JSON.stringify(gState.loraSets || {}, null, 2)], { type: 'application/json' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'anima_lora_sets.json';
      a.click();
      showToast('Exported LoRA sets JSON!', 'success', 2000);
    }

    async function importLoraSets(file) {
      if (!file) return;
      try {
        const text = await file.text();
        const parsed = JSON.parse(text);
        const res = await fetch('/api/lora_sets', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ import_sets: parsed })
        });
        const data = await res.json();
        gState.loraSets = data.sets || {};
        renderLoraSetDropdown();
        showToast(`Imported LoRA sets (${Object.keys(gState.loraSets).length} total)!`, 'success', 2500);
      } catch (e) {
        showToast('Invalid JSON file: ' + e.message, 'error', 3500);
      }
    }

    function _cleanTagNorm(t) {
      return (t || '').trim().replace(/^\(+/, '').replace(/(?::[\d.]+)?\)+$/, '').trim().toLowerCase();
    }

    function _syncSlotTriggersToPrompt(slotIdx, newTriggers) {
      const p = $('#prompt');
      if (!p) return;
      const oldTriggers = gState.slotTriggers[slotIdx] || [];
      gState.slotTriggers[slotIdx] = newTriggers ? [...newTriggers] : [];

      const activeElsewhere = new Set();
      for (let i = 1; i <= 8; i++) {
        if (i !== slotIdx) {
          (gState.slotTriggers[i] || []).forEach(t => activeElsewhere.add(_cleanTagNorm(t)));
        }
      }
      const removeSet = new Set(
        oldTriggers.map(_cleanTagNorm).filter(nt => nt && !activeElsewhere.has(nt))
      );

      let tokens = p.value.split(',').map(s => s.trim()).filter(Boolean);
      if (removeSet.size > 0) {
        tokens = tokens.filter(tok => !removeSet.has(_cleanTagNorm(tok)));
      }

      const existingNorms = new Set(tokens.map(_cleanTagNorm));
      const added = [];
      (newTriggers || []).forEach(t => {
        const clean = _cleanTagNorm(t);
        if (clean && !existingNorms.has(clean)) {
          tokens.push(t.trim());
          existingNorms.add(clean);
          added.push(t.trim());
        }
      });

      p.value = tokens.join(', ');
      return added;
    }

    function insertTriggerWord(t) {
      const p = $('#prompt');
      if (!p || !t) return;
      let tokens = p.value.split(',').map(s => s.trim()).filter(Boolean);
      const norm = _cleanTagNorm(t);
      if (tokens.some(tok => _cleanTagNorm(tok) === norm)) {
        tokens = tokens.filter(tok => _cleanTagNorm(tok) !== norm);
        p.value = tokens.join(', ');
      } else {
        tokens.push(t.trim());
        p.value = tokens.join(', ');
      }
    }

    function renderSlotTriggerChips(slotIdx, loraName, data) {
      const box = $(`#lora-${slotIdx}-triggers`);
      if (!box) return;
      if (!loraName || loraName === 'None') {
        box.style.display = 'none';
        box.innerHTML = '';
        return;
      }
      const triggers = (data && data.triggers) || [];
      box.style.display = 'flex';
      if (triggers.length > 0) {
        let html = `<span style="font-size:10px; color:var(--text-muted);">Triggers:</span>`;
        triggers.forEach(t => {
          const safeAttr = t.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');
          html += `<button type="button" class="btn-sub" style="padding:1px 6px; font-size:10px; border-color:rgba(168,85,247,0.45);" onclick="insertTriggerWord(this.dataset.tag)" data-tag="${safeAttr}" title="Click to add/remove in prompt">+ ${safeAttr}</button>`;
        });
        box.innerHTML = html;
      } else {
        box.innerHTML = `<button type="button" class="btn-sub" style="padding:1px 6px; font-size:10px; color:var(--text-muted);" onclick="lookupCivitaiTriggers(${slotIdx})" title="Hash LoRA & fetch trainedWords from Civitai API">🔍 Fetch Civitai Triggers</button>`;
      }
    }

    async function lookupCivitaiTriggers(slotIdx) {
      const box = $(`#lora-${slotIdx}-triggers`);
      if (box) box.innerHTML = `<span style="font-size:10px; color:var(--accent);">⏳ Checking Civitai by hash...</span>`;
      await onLoraSlotChanged(slotIdx, true);
    }

    async function onLoraSlotChanged(slotIdx, fetchCivitai = false) {
      updateLoraBadge();
      const sel = $(`#lora-${slotIdx}-name`);
      const chk = $(`#lora-${slotIdx}-on`);
      const loraName = sel ? sel.value : 'None';
      const enabled = chk ? chk.checked : false;
      const autoOn = $('#lora-auto-triggers') ? $('#lora-auto-triggers').checked : true;

      if (!enabled || !loraName || loraName === 'None') {
        if (autoOn) _syncSlotTriggersToPrompt(slotIdx, []);
        else gState.slotTriggers[slotIdx] = [];
        renderSlotTriggerChips(slotIdx, enabled ? loraName : 'None', null);
        return;
      }

      try {
        const res = await fetch(`/api/lora_triggers?name=${encodeURIComponent(loraName)}&fetch_civitai=${fetchCivitai ? '1' : '0'}`);
        const data = await res.json();
        // Verify slot didn't change mid-flight
        if ($(`#lora-${slotIdx}-name`).value !== loraName) return;

        renderSlotTriggerChips(slotIdx, loraName, data);
        const triggers = data.triggers || [];
        if (autoOn) {
          const added = _syncSlotTriggersToPrompt(slotIdx, triggers);
          if (added && added.length > 0) {
            showToast(`Added triggers: ${added.join(', ')}`, 'info', 2500);
          } else if (fetchCivitai && triggers.length === 0) {
            showToast('No trigger words found on Civitai for this LoRA.', 'info', 2500);
          }
        }
      } catch (e) {
        console.warn('Trigger lookup note:', e);
      }
    }

    gState.extractedMeta = { i2i: null, tagger: null };

    function _escHtml(s) {
      return (s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    }

    function matchInstalledLora(rawName) {
      if (!rawName) return null;
      const avail = (gState.loras || []).filter(l => l && l !== 'None');
      if (avail.includes(rawName)) return rawName;
      const cleanRaw = rawName.replace(/\\/g, '/').split('/').pop().replace(/\.(safetensors|pt|ckpt)$/i, '').toLowerCase();
      for (const l of avail) {
        const base = l.replace(/\\/g, '/').split('/').pop().replace(/\.(safetensors|pt|ckpt)$/i, '').toLowerCase();
        if (base === cleanRaw) return l;
      }
      const norm = s => s.replace(/[\s_-]+/g, '');
      for (const l of avail) {
        const base = l.replace(/\\/g, '/').split('/').pop().replace(/\.(safetensors|pt|ckpt)$/i, '').toLowerCase();
        if (norm(base) === norm(cleanRaw)) return l;
      }
      return null;
    }

    async function inspectImagePrompt(filename, prefix, showMissingToast = true) {
      if (!filename) {
        if (showMissingToast) showToast('Please upload an image first.', 'error');
        return;
      }
      try {
        const res = await fetch('/api/read_image_prompt', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ filename })
        });
        const data = await res.json();
        if (!res.ok || data.error) throw new Error(data.error || 'Read failed');
        gState.extractedMeta[prefix] = data;
        renderImageMetaBox(prefix, data);
        if (!data.found && showMissingToast) {
          showToast('No embedded prompt or LoRA metadata found in this image.', 'info', 3000);
        } else if (data.found && showMissingToast) {
          showToast(`Found embedded metadata (${data.source || 'PNG'})!`, 'success', 2000);
        }
      } catch (e) {
        if (showMissingToast) showToast('Metadata read error: ' + e.message, 'error');
      }
    }

    function matchInstalledModel(rawName) {
      if (!rawName) return null;
      const avail = (gState.models || []).filter(Boolean);
      if (avail.includes(rawName)) return rawName;
      const cleanRaw = rawName.replace(/\\/g, '/').split('/').pop().replace(/\.(safetensors|pt|ckpt|bin)$/i, '').toLowerCase();
      for (const m of avail) {
        const base = m.replace(/\\/g, '/').split('/').pop().replace(/\.(safetensors|pt|ckpt|bin)$/i, '').toLowerCase();
        if (base === cleanRaw) return m;
      }
      const norm = s => s.replace(/[\s_-]+/g, '');
      for (const m of avail) {
        const base = m.replace(/\\/g, '/').split('/').pop().replace(/\.(safetensors|pt|ckpt|bin)$/i, '').toLowerCase();
        if (norm(base) === norm(cleanRaw)) return m;
      }
      return null;
    }

    function renderImageMetaBox(prefix, meta) {
      const box = $(`#${prefix}-meta-box`);
      if (!box) return;
      if (!meta || !meta.found) {
        box.style.display = 'none';
        box.innerHTML = '';
        return;
      }
      let modelHtml = '';
      if (meta.checkpoint) {
        const matchedModel = matchInstalledModel(meta.checkpoint);
        const mColor = matchedModel ? 'var(--success)' : 'var(--text-muted)';
        const mLabel = matchedModel ? `✓ ${matchedModel}` : `? ${meta.checkpoint}`;
        modelHtml = `<div style="margin-top:5px; display:flex; flex-wrap:wrap; gap:4px; align-items:center;"><span style="color:var(--text-muted); font-size:10px;">Model:</span> <span style="padding:1px 6px; border-radius:4px; border:1px solid ${mColor}; color:${mColor}; font-size:10px;">${_escHtml(mLabel)}</span></div>`;
      }

      const loras = meta.loras || [];
      let loraHtml = '';
      if (loras.length > 0) {
        const badges = loras.map(l => {
          const matched = matchInstalledLora(l.name);
          const color = matched ? 'var(--success)' : 'var(--text-muted)';
          const label = matched ? `✓ ${matched}` : `? ${l.name}`;
          return `<span style="padding:1px 6px; border-radius:4px; border:1px solid ${color}; color:${color}; font-size:10px;">${_escHtml(label)} (${l.strength})</span>`;
        }).join(' ');
        loraHtml = `<div style="margin-top:5px; display:flex; flex-wrap:wrap; gap:4px; align-items:center;"><span style="color:var(--text-muted); font-size:10px;">LoRAs:</span> ${badges}</div>`;
      }

      const paramBits = [];
      if (meta.steps) paramBits.push(`Steps: ${meta.steps}`);
      if (meta.cfg) paramBits.push(`CFG: ${meta.cfg}`);
      if (meta.sampler) paramBits.push(`${meta.sampler}`);
      if (meta.seed !== null && meta.seed !== undefined) paramBits.push(`Seed: ${meta.seed}`);
      const paramHtml = paramBits.length ? `<div style="margin-top:4px; color:var(--text-muted); font-size:10px;">${_escHtml(paramBits.join(' • '))}</div>` : '';

      const promptPreview = _escHtml((meta.prompt || '').slice(0, 220)) + ((meta.prompt || '').length > 220 ? '…' : '');
      const negPreview = meta.negative ? `<div style="margin-top:3px; color:var(--text-muted); font-size:10px;"><b>Neg:</b> ${_escHtml(meta.negative.slice(0, 120))}${meta.negative.length > 120 ? '…' : ''}</div>` : '';

      box.style.display = 'block';
      box.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
          <span style="font-weight:700; color:var(--accent); font-size:11px;">📄 Embedded Info (${_escHtml(meta.source || 'Metadata')})</span>
          <button type="button" class="btn-sub" style="padding:1px 5px; font-size:10px;" onclick="$('#${prefix}-meta-box').style.display='none'">✕</button>
        </div>
        <div style="color:var(--text); line-height:1.35; word-break:break-word; max-height:72px; overflow-y:auto;">${promptPreview || '<i>(No positive prompt text)</i>'}</div>
        ${negPreview}
        ${modelHtml}
        ${loraHtml}
        ${paramHtml}
        <div class="row" style="margin-top:6px; flex-wrap:wrap; gap:4px;">
          <button type="button" class="btn-sub" onclick="copyImagePrompt('${prefix}')">📋 Copy Prompt</button>
          <button type="button" class="btn-sub" style="border-color:var(--accent);" onclick="applyImageMeta('${prefix}', 'prompt')">✨ Use Prompt</button>
          ${loras.length ? `<button type="button" class="btn-sub" style="border-color:var(--success);" onclick="applyImageMeta('${prefix}', 'loras')">🎛️ + LoRAs</button>` : ''}
          <button type="button" class="btn-sub" onclick="applyImageMeta('${prefix}', 'all')">⚙️ Apply All</button>
        </div>
      `;
    }

    function copyImagePrompt(prefix) {
      const meta = gState.extractedMeta[prefix];
      if (!meta || !meta.prompt) return showToast('No prompt text to copy.', 'error');
      navigator.clipboard.writeText(meta.prompt);
      showToast('Copied embedded prompt to clipboard!', 'success');
    }

    async function applyImageMeta(prefix, mode) {
      const meta = gState.extractedMeta[prefix];
      if (!meta || !meta.found) return;

      if (meta.prompt) $('#prompt').value = meta.prompt;
      if (meta.negative) $('#negative').value = meta.negative;

      if (mode === 'loras' || mode === 'all') {
        const loras = meta.loras || [];
        const missing = [];
        let slot = 1;
        for (let i = 1; i <= 8; i++) {
          gState.slotTriggers[i] = [];
          const sel = $(`#lora-${i}-name`);
          const chk = $(`#lora-${i}-on`);
          const num = $(`#lora-${i}-num`);
          const rng = $(`#lora-${i}-str`);
          if (sel) sel.value = 'None';
          if (chk) chk.checked = true;
          if (num) num.value = 1.0;
          if (rng) rng.value = 1.0;
          renderSlotTriggerChips(i, 'None', null);
        }
        for (const l of loras) {
          if (slot > 8) break;
          const matched = matchInstalledLora(l.name);
          if (matched) {
            const curSlot = slot;
            $(`#lora-${curSlot}-name`).value = matched;
            $(`#lora-${curSlot}-on`).checked = true;
            const st = isNaN(parseFloat(l.strength)) ? 1.0 : parseFloat(l.strength);
            $(`#lora-${curSlot}-num`).value = st;
            $(`#lora-${curSlot}-str`).value = Math.max(-2.0, Math.min(5.0, st));
            // Silently fetch trigger chips without altering the applied prompt
            fetch(`/api/lora_triggers?name=${encodeURIComponent(matched)}`)
              .then(r => r.json()).then(d => renderSlotTriggerChips(curSlot, matched, d)).catch(() => {});
            slot++;
          } else {
            missing.push(l.name);
          }
        }
        updateLoraBadge();
        if (missing.length) {
          showToast(`LoRA not found locally: ${missing.join(', ')}`, 'info', 4000);
        }
      }

      if (mode === 'all') {
        if (meta.checkpoint) {
          const matchedCkpt = matchInstalledModel(meta.checkpoint);
          if (matchedCkpt) {
            $('#checkpoint').value = matchedCkpt;
          } else {
            showToast(`Checkpoint not installed locally: ${meta.checkpoint}`, 'info', 3500);
          }
        }
        if (meta.steps) {
          const stp = Math.max(4, Math.min(60, parseInt(meta.steps)));
          $('#steps').value = stp;
          $('#val-steps').innerText = stp;
        }
        if (meta.cfg) {
          const cfg = Math.max(1.0, Math.min(10.0, parseFloat(meta.cfg)));
          $('#cfg').value = cfg;
          $('#val-cfg').innerText = cfg;
        }
        if (meta.sampler && [...$('#sampler').options].some(o => o.value === meta.sampler)) {
          $('#sampler').value = meta.sampler;
        }
        if (meta.scheduler && [...$('#scheduler').options].some(o => o.value === meta.scheduler)) {
          $('#scheduler').value = meta.scheduler;
        }
        if (meta.seed !== null && meta.seed !== undefined) {
          $('#seed').value = meta.seed;
        }
      }

      showToast(
        mode === 'all' ? 'Applied prompt, model, LoRAs & settings!' :
        mode === 'loras' ? 'Applied prompt & matched LoRAs!' :
        'Applied prompt from image!',
        'success'
      );
    }

    // Reference Image Upload
    async function handleFileSelect(file) {
      if (!file) return;
      const form = new FormData();
      form.append('file', file);
      const res = await fetch('/api/upload', { method: 'POST', body: form });
      const data = await res.json();
      if (data.filename) {
        gState.inputImage = data.filename;
        $('#i2i-placeholder').style.display = 'none';
        $('#i2i-preview').src = `/api/view?filename=${data.filename}&type=input`;
        $('#i2i-preview').style.display = 'block';
        inspectImagePrompt(data.filename, 'i2i', false);
      }
    }

    function clearI2I() {
      gState.inputImage = null;
      gState.extractedMeta.i2i = null;
      renderImageMetaBox('i2i', null);
      $('#i2i-preview').style.display = 'none';
      $('#i2i-placeholder').style.display = 'block';
      $('#i2i-file').value = '';
    }

    // Auto-Tagger handler
    async function handleTaggerUpload(file) {
      if (!file) return;
      const form = new FormData();
      form.append('file', file);
      const res = await fetch('/api/upload', { method: 'POST', body: form });
      const data = await res.json();
      if (data.filename) {
        gState.taggerImage = data.filename;
        $('#tagger-placeholder').style.display = 'none';
        $('#tagger-preview').src = `/api/view?filename=${data.filename}&type=input`;
        $('#tagger-preview').style.display = 'block';
        inspectImagePrompt(data.filename, 'tagger', false);
      }
    }

    async function tagCurrentImage() {
      if (!gState.inputImage) return showToast("Please upload a reference image first.", "error");
      runTagger(gState.inputImage, true);
    }

    async function runStandaloneTagger() {
      if (!gState.taggerImage) return showToast("Please upload an image to tag.", "error");
      runTagger(gState.taggerImage, false);
    }

    async function runTagger(fn, autoInsert) {
      const btn = $('#btn-run-tagger');
      btn.disabled = true;
      btn.innerText = '⏳ Analyzing with WD-EVA02...';
      try {
        const res = await fetch('/api/tag_image', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            filename: fn,
            general_threshold: parseFloat($('#tagger-gth').value),
            character_threshold: parseFloat($('#tagger-cth').value)
          })
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);

        window._lastExtractedCaption = data.caption;
        if (autoInsert) {
          const p = $('#prompt');
          p.value = p.value ? `${p.value}, ${data.caption}` : data.caption;
          showToast("Extracted Danbooru tags added to Prompt!", "success");
        } else {
          $('#tagger-results').style.display = 'block';
          const container = $('#tag-chips-container');
          let chips = '';
          (data.characters || []).forEach(c => { chips += `<span class="tag-chip character" onclick="toggleTag('${c[0]}')">👤 ${c[0]} (${c[1]})</span>`; });
          (data.artists || []).forEach(a => { chips += `<span class="tag-chip artist" onclick="toggleTag('${a[0]}')">🎨 ${a[0]} (${a[1]})</span>`; });
          (data.general || []).forEach(g => { chips += `<span class="tag-chip" onclick="toggleTag('${g[0]}')">${g[0]} (${g[1]})</span>`; });
          container.innerHTML = chips;
        }
      } catch (e) {
        showToast("Tagging error: " + e.message, "error", 4500);
      } finally {
        btn.disabled = false;
        btn.innerText = '⚡ Extract Tags with WD-EVA02';
      }
    }

    function toggleTag(t) {
      const p = $('#prompt');
      const val = p.value.trim();
      if (val.includes(t)) {
        p.value = val.replace(t, '').replace(/,\s*,/g, ',').replace(/^,\s*|,\s*$/g, '');
      } else {
        p.value = val ? `${val}, ${t}` : t;
      }
    }

    function copyExtractedTags() {
      if (window._lastExtractedCaption) {
        navigator.clipboard.writeText(window._lastExtractedCaption);
        showToast("Copied tags to clipboard!", "success");
      }
    }

    function applyTagsToPrompt(append) {
      if (!window._lastExtractedCaption) return;
      const p = $('#prompt');
      p.value = append && p.value ? `${p.value}, ${window._lastExtractedCaption}` : window._lastExtractedCaption;
    }

    // Generate Pipeline with Real-time Progress & Cancellation
    let pollTimer = null;
    let isGenerating = false;

    function setGeneratingState(generating, stepText, pct) {
      isGenerating = generating;
      $$('.btn-generate-action').forEach(b => {
        b.disabled = generating;
        if (generating) {
          const statusText = pct !== undefined ? `Generating (${pct}%)...` : 'Generating...';
          b.innerHTML = `<span class="spinner"></span> <span>${statusText}</span>`;
        } else {
          b.innerHTML = '<span>✨ Generate Image</span>';
        }
      });

      $$('.btn-cancel-action').forEach(b => {
        b.style.display = generating ? 'block' : 'none';
      });

      const progWrap = $('#gen-progress-wrap');
      if (progWrap) {
        progWrap.style.display = generating ? 'block' : 'none';
        if (pct !== undefined) {
          $('#gen-progress-fill').style.width = pct + '%';
          $('#gen-progress-pct').innerText = pct + '%';
        }
        if (stepText) {
          $('#gen-progress-step').innerText = stepText;
        }
      }

      $('#gen-status').innerHTML = generating ? '<span class="spinner"></span> <span>Generating...</span>' : '<span>Ready</span>';
    }

    async function cancelGenerate() {
      clearTimeout(pollTimer);
      showToast("Canceling generation...", "info", 1500);
      try {
        await fetch('/api/cancel', { method: 'POST' });
        showToast("Generation canceled.", "info");
      } catch (e) {
        console.error("Cancel error", e);
      }
      setGeneratingState(false);
      $('#gen-status').innerHTML = '<span>Canceled</span>';
    }

    async function startGenerate() {
      const prompt = $('#prompt').value.trim();
      if (!prompt) return showToast("Please enter a prompt.", "error");

      const payload = {
        prompt: prompt,
        negative: $('#negative').value.trim(),
        steps: parseInt($('#steps').value),
        cfg: parseFloat($('#cfg').value),
        sampler: $('#sampler').value,
        scheduler: $('#scheduler').value,
        aspect_ratio: $('#aspect_ratio').value,
        checkpoint: $('#checkpoint').value,
        seed: parseInt($('#seed').value),
        tab: gState.activeTab,
        input_image: gState.inputImage,
        denoise: parseFloat($('#denoise').value),
        img2img_resize: $('#img2img_resize') ? $('#img2img_resize').value : 'crop'
      };

      for (let i = 1; i <= 8; i++) {
        payload[`lora${i}`] = $(`#lora-${i}-name`) ? $(`#lora-${i}-name`).value : 'None';
        const numVal = $(`#lora-${i}-num`) ? parseFloat($(`#lora-${i}-num`).value) : 1.0;
        payload[`lora${i}_strength`] = isNaN(numVal) ? 1.0 : numVal;
        payload[`lora${i}_enabled`] = $(`#lora-${i}-on`) ? $(`#lora-${i}-on`).checked : false;
      }

      setGeneratingState(true, 'Initializing...', 0);

      try {
        const res = await fetch('/api/generate', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);

        gState.currentPromptId = data.prompt_id;
        gState.currentSeed = data.seed;
        pollStatus(data.prompt_id);
      } catch (e) {
        showToast("Generation failed: " + e.message, "error", 6000);
        setGeneratingState(false);
      }
    }

    async function pollStatus(pid) {
      if (!isGenerating) return;
      try {
        const res = await fetch(`/api/status/${pid}`);
        const data = await res.json();
        if (data.state === 'done') {
          setGeneratingState(false);
          $('#gen-status').innerHTML = data.saved_to_drive
            ? '<span>✓ Done (Saved to Drive)</span>'
            : '<span>✓ Done</span>';
          const img = data.images[0];
          gState.currentFilename = img.filename;
          gState.currentSeed = data.seed;
          showImage(img.filename, data.seed);
          showToast(
            data.saved_to_drive
              ? "Image complete & saved to Google Drive!"
              : "Image generation complete!",
            "success"
          );

          const notifEl = $('#notif');
          if (!notifEl || notifEl.checked) {
            playFinishSound();
            sendFinishNotification($('#prompt').value, data.seed);
            flashDocTitle("✨ Done! | ANIMA");
          }
        } else if (data.state === 'error') {
          throw new Error(data.error || 'Generation failed');
        } else {
          if (data.progress && data.progress.max > 0) {
            const val = data.progress.value;
            const max = data.progress.max;
            const pct = data.progress.percent;
            setGeneratingState(true, `Step ${val}/${max}`, pct);
          } else if (data.position) {
            setGeneratingState(true, `Queue position: ${data.position}`, 0);
          }
          pollTimer = setTimeout(() => pollStatus(pid), 400);
        }
      } catch (e) {
        showToast("Status error: " + e.message, "error", 4500);
        setGeneratingState(false);
      }
    }

    function showImage(filename, seed) {
      const url = `/api/view?filename=${filename}`;
      $('#canvas-empty').style.display = 'none';
      const mc = $('#main-canvas');
      mc.src = url;
      mc.style.display = 'block';

      $('#btn-dl').style.display = 'inline-block';
      $('#btn-copy-seed').style.display = 'inline-block';
      $('#btn-to-i2i').style.display = 'inline-block';
      if ($('#btn-gen-to-i2i')) $('#btn-gen-to-i2i').style.borderColor = 'var(--accent)';

      // Add to gallery
      const strip = $('#gallery-strip');
      const item = document.createElement('div');
      item.className = 'gallery-item active';
      item.innerHTML = `<img src="${url}">`;
      item.onclick = () => {
        $$('.gallery-item').forEach(g => g.classList.remove('active'));
        item.classList.add('active');
        mc.src = url;
        gState.currentFilename = filename;
        gState.currentSeed = seed;
      };
      $$('.gallery-item').forEach(g => g.classList.remove('active'));
      strip.prepend(item);
    }

    function downloadCurrentImage() {
      if (!gState.currentFilename) return;
      const a = document.createElement('a');
      a.href = `/api/view?filename=${gState.currentFilename}`;
      a.download = `Anima_${gState.currentFilename.replace('.png', '')}_seed${gState.currentSeed}.png`;
      a.click();
    }

    function copySeed() {
      if (gState.currentSeed !== null) {
        navigator.clipboard.writeText(String(gState.currentSeed));
        showToast(`Seed ${gState.currentSeed} copied!`, "success");
      }
    }

    function reuseLastSeed() {
      if (gState.currentSeed !== null && gState.currentSeed !== undefined && gState.currentSeed !== '') {
        $('#seed').value = gState.currentSeed;
        showToast(`Reused seed: ${gState.currentSeed}`, "success", 1800);
      } else {
        showToast("No generated image seed yet.", "info", 1800);
      }
    }

    async function sendToImg2Img() {
      if (!gState.currentFilename) {
        return showToast("No displayed image to send yet.", "info", 2000);
      }
      try {
        const res = await fetch('/api/copy_to_input', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ filename: gState.currentFilename })
        });
        const data = await res.json();
        gState.inputImage = data.filename || gState.currentFilename;
      } catch (e) {
        gState.inputImage = gState.currentFilename;
      }
      switchTab('img2img');
      $('#i2i-placeholder').style.display = 'none';
      $('#i2i-preview').src = `/api/view?filename=${gState.inputImage}&type=input`;
      $('#i2i-preview').style.display = 'block';
      inspectImagePrompt(gState.inputImage, 'i2i', false);
      showToast("Sent displayed image to Img2Img!", "success", 2000);
    }

    async function clearCache() {
      await fetch('/api/clear_cache', { method: 'POST' });
      showToast("GPU VRAM cleared.", "info");
    }

    let audioCtx = null;
    function getAudioContext() {
      try {
        if (!audioCtx) {
          const AC = window.AudioContext || window.webkitAudioContext;
          if (AC) audioCtx = new AC();
        }
        if (audioCtx && audioCtx.state === "suspended") {
          audioCtx.resume();
        }
        return audioCtx;
      } catch(e) { return null; }
    }

    function playFinishSound() {
      try {
        const ctx = getAudioContext();
        if (!ctx) return;
        const now = ctx.currentTime;
        const playTone = (freq, start, duration, vol) => {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          osc.type = "sine";
          osc.frequency.setValueAtTime(freq, start);
          gain.gain.setValueAtTime(vol, start);
          gain.gain.exponentialRampToValueAtTime(0.0001, start + duration);
          osc.connect(gain);
          gain.connect(ctx.destination);
          osc.start(start);
          osc.stop(start + duration);
        };
        // Harmonic 3-tone chime: D5 (587Hz) -> A5 (880Hz) -> D6 (1175Hz)
        playTone(587.33, now, 0.35, 0.25);
        playTone(880.00, now + 0.12, 0.55, 0.30);
        playTone(1174.66, now + 0.24, 0.70, 0.20);
      } catch(e) { console.warn("Audio error:", e); }
    }

    function playSuccessChime() {
      playFinishSound();
    }

    function sendFinishNotification(caption, seed) {
      if ("Notification" in window) {
        if (Notification.permission === "granted") {
          try {
            new Notification("ANIMA WebUI: Generation Done! 🎨", {
              body: (caption || "Your image is ready!").slice(0, 100) + (seed ? " (Seed: " + seed + ")" : ""),
              icon: "/favicon.ico"
            });
          } catch(e){}
        }
      }
    }

    let origDocTitle = document.title || "ANIMA WebUI";
    let titleFlashTimer = null;
    function flashDocTitle(msg) {
      if (titleFlashTimer) clearInterval(titleFlashTimer);
      let flag = false, count = 0;
      titleFlashTimer = setInterval(() => {
        document.title = (flag = !flag) ? msg : origDocTitle;
        if (++count > 20) {
          clearInterval(titleFlashTimer);
          titleFlashTimer = null;
          document.title = origDocTitle;
        }
      }, 1000);
    }
    window.addEventListener("focus", () => {
      if (titleFlashTimer) {
        clearInterval(titleFlashTimer);
        titleFlashTimer = null;
        document.title = origDocTitle;
      }
    });

    // Downloader
    let dlPollTimer = null;
    async function startDownload() {
      const url = $('#down-url').value.trim();
      if (!url) return showToast("Please enter a URL or Civitai AIR identifier.", "error");
      const btn = $('#btn-start-down');
      const statusEl = $('#down-status');
      btn.disabled = true;
      statusEl.style.color = "var(--accent)";
      statusEl.innerText = "Initiating download...";

      try {
        const res = await fetch('/api/download', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            url: url,
            type: $('#down-type').value,
            api_key: $('#down-key').value.trim(),
            filename: $('#down-name').value.trim(),
            save_to_drive: $('#down-gdrive') ? $('#down-gdrive').checked : false
          })
        });
        const data = await res.json();
        if (data.error) {
          btn.disabled = false;
          statusEl.style.color = "var(--danger)";
          statusEl.innerText = "✗ " + data.error;
          showToast(data.error, "error", 4500);
        } else {
          pollDownload();
        }
      } catch (err) {
        btn.disabled = false;
        statusEl.style.color = "var(--danger)";
        statusEl.innerText = "Failed to start download: " + err;
      }
    }

    async function pollDownload() {
      const btn = $('#btn-start-down');
      const statusEl = $('#down-status');
      try {
        const res = await fetch('/api/download_status');
        const st = await res.json();
        if (!st) return;

        if (st.status === 'downloading') {
          btn.disabled = true;
          statusEl.style.color = "var(--accent)";
          statusEl.innerText = `⏳ [${st.percent || 0}%] ${st.msg || 'Downloading...'}`;
          dlPollTimer = setTimeout(pollDownload, 1000);
        } else if (st.status === 'done') {
          btn.disabled = false;
          statusEl.style.color = "var(--success)";
          statusEl.innerText = st.msg;
          playSuccessChime();

          // Refresh models and select newly downloaded item
          await loadModels();
          if (st.target_type === 'checkpoint' && st.filename) {
            $('#checkpoint').value = st.filename;
          } else if (st.target_type === 'lora' && st.filename) {
            let targetSlot = 1;
            for (let i = 1; i <= 8; i++) {
              const s = $(`#lora-${i}-name`);
              if (s && s.value === 'None') {
                targetSlot = i;
                break;
              }
            }
            $(`#lora-${targetSlot}-name`).value = st.filename;
            $(`#lora-${targetSlot}-on`).checked = true;
            await onLoraSlotChanged(targetSlot);
          }
          showToast(st.msg, "success", 4500);
        } else if (st.status === 'error') {
          btn.disabled = false;
          statusEl.style.color = "var(--danger)";
          statusEl.innerText = "✗ " + (st.error || 'Download failed');
        } else {
          btn.disabled = false;
        }
      } catch (e) {
        btn.disabled = false;
        statusEl.innerText = "Download tracking error: " + e;
      }
    }

    // Hotkey: Ctrl+Enter to generate
    document.addEventListener('keydown', e => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        startGenerate();
      }
    });


    // ---------------------------------------------------------------------------

    // ---------------------------------------------------------------------------
    // A1111-style Prompt Weight Adjustment (Ctrl+Shift+Up / Ctrl+Shift+Down)
    // ---------------------------------------------------------------------------
    function adjustPromptWeight(textarea, delta) {
      if (!textarea) return;
      let start = textarea.selectionStart;
      let end = textarea.selectionEnd;
      const val = textarea.value;

      // 1. If no text selected, auto-expand to surrounding token or parenthesized group
      if (start === end) {
        let openParen = -1;
        let closeParen = -1;
        for (let i = start - 1; i >= 0; i--) {
          if (val[i] === ')') break;
          if (val[i] === '(') { openParen = i; break; }
        }
        if (openParen !== -1) {
          for (let i = start; i < val.length; i++) {
            if (val[i] === '(') break;
            if (val[i] === ')') { closeParen = i + 1; break; }
          }
        }

        if (openParen !== -1 && closeParen !== -1) {
          start = openParen;
          end = closeParen;
        } else {
          let tokenStart = start;
          while (tokenStart > 0 && val[tokenStart - 1] !== ',' && val[tokenStart - 1] !== '\n') {
            tokenStart--;
          }
          let tokenEnd = end;
          while (tokenEnd < val.length && val[tokenEnd] !== ',' && val[tokenEnd] !== '\n') {
            tokenEnd++;
          }
          const raw = val.slice(tokenStart, tokenEnd);
          const leadingSpaces = (raw.match(/^\s*/) || [''])[0].length;
          const trailingSpaces = (raw.match(/\s*$/) || [''])[0].length;
          start = tokenStart + leadingSpaces;
          end = tokenEnd - trailingSpaces;
        }
      }

      if (start >= end) return;

      const selectedText = val.slice(start, end).trim();
      if (!selectedText) return;

      let text = selectedText;
      let currentWeight = 1.0;

      // Match (tag:weight)
      const matchWeight = selectedText.match(/^\((.+):(-?\d*(?:\.\d+)?)\)$/);
      // Match (tag)
      const matchParen = selectedText.match(/^\((.+)\)$/);

      if (matchWeight) {
        text = matchWeight[1].trim();
        currentWeight = parseFloat(matchWeight[2]);
        if (isNaN(currentWeight)) currentWeight = 1.0;
      } else if (matchParen) {
        text = matchParen[1].trim();
        currentWeight = 1.1;
      }

      let newWeight = Math.round((currentWeight + delta) * 100) / 100;
      let replacement = '';
      if (Math.abs(newWeight - 1.0) < 0.001) {
        replacement = text;
      } else {
        const weightStr = (Math.round(newWeight * 100) / 100).toString();
        replacement = `(${text}:${weightStr})`;
      }

      const before = val.slice(0, start);
      const after = val.slice(end);
      textarea.value = before + replacement + after;

      // Keep replacement selected so user can press shortcut repeatedly
      textarea.selectionStart = start;
      textarea.selectionEnd = start + replacement.length;
      textarea.focus();
    }

    // Booru Tag Autocomplete Controller
    // ---------------------------------------------------------------------------
    const promptEl = $('#prompt');
    const acMenu = $('#tag-autocomplete');
    let acItems = [];
    let acActiveIdx = -1;
    let acDebounce = null;

    function getActiveTokenInfo() {
      const val = promptEl.value;
      const pos = promptEl.selectionStart;
      const beforeCursor = val.slice(0, pos);
      const lastDelim = Math.max(beforeCursor.lastIndexOf(','), beforeCursor.lastIndexOf('\n'));
      const tokenStart = lastDelim === -1 ? 0 : lastDelim + 1;
      const token = beforeCursor.slice(tokenStart).trim();
      return { token, tokenStart, pos };
    }

    if (promptEl) {
      promptEl.addEventListener('input', () => {
        clearTimeout(acDebounce);
        acDebounce = setTimeout(async () => {
          const { token } = getActiveTokenInfo();
          if (!token || token.length < 2) {
            hideAutocomplete();
            return;
          }
          try {
            const res = await fetch('/api/tags?q=' + encodeURIComponent(token));
            const data = await res.json();
            renderAutocomplete(data.tags || []);
          } catch (e) {
            hideAutocomplete();
          }
        }, 120);
      });

      promptEl.addEventListener('keydown', e => {
        // Ctrl+Up / Ctrl+Down (or Ctrl+Shift+Up / Ctrl+Shift+Down) to adjust tag weights (like A1111)
        if (e.ctrlKey && (e.key === 'ArrowUp' || e.key === 'ArrowDown')) {
          e.preventDefault();
          adjustPromptWeight(promptEl, e.key === 'ArrowUp' ? 0.1 : -0.1);
          return;
        }
        if (e.ctrlKey && e.key === 'Enter') {
          e.preventDefault();
          startGenerate();
          return;
        }

        if (acMenu.style.display !== 'block') return;
        if (e.key === 'ArrowDown') {
          e.preventDefault();
          acActiveIdx = (acActiveIdx + 1) % acItems.length;
          updateActiveAcItem();
        } else if (e.key === 'ArrowUp') {
          e.preventDefault();
          acActiveIdx = (acActiveIdx - 1 + acItems.length) % acItems.length;
          updateActiveAcItem();
        } else if (e.key === 'Enter' || e.key === 'Tab') {
          if (acActiveIdx >= 0 && acActiveIdx < acItems.length) {
            e.preventDefault();
            selectAcTag(acItems[acActiveIdx].name);
          }
        } else if (e.key === 'Escape') {
          hideAutocomplete();
        }
      });
    }


      const negEl = $('#negative');
      if (negEl) {
        negEl.addEventListener('keydown', e => {
          if (e.ctrlKey && (e.key === 'ArrowUp' || e.key === 'ArrowDown')) {
            e.preventDefault();
            adjustPromptWeight(negEl, e.key === 'ArrowUp' ? 0.1 : -0.1);
          } else if (e.ctrlKey && e.key === 'Enter') {
            e.preventDefault();
            startGenerate();
          }
        });
      }

    function renderAutocomplete(tags) {
      if (!tags.length) {
        hideAutocomplete();
        return;
      }
      acItems = tags;
      acActiveIdx = 0;
      let html = '';
      tags.forEach((t, idx) => {
        const catClass = t.cat === 4 ? 'character' : (t.cat === 1 ? 'artist' : (t.cat === 3 ? 'copyright' : 'general'));
        const catLabel = t.cat === 4 ? 'char' : (t.cat === 1 ? 'artist' : (t.cat === 3 ? 'series' : 'tag'));
        const countFmt = t.count > 1000000 ? `${(t.count/1000000).toFixed(1)}M` : (t.count > 1000 ? `${(t.count/1000).toFixed(0)}k` : t.count);
        html += `
          <div class="tag-ac-item ${idx === 0 ? 'active' : ''}" onclick="selectAcTag('${t.name}')">
            <span><b>${t.name}</b> <span class="tag-ac-count">${countFmt}</span></span>
            <span class="tag-ac-badge ${catClass}">${catLabel}</span>
          </div>
        `;
      });
      acMenu.innerHTML = html;
      acMenu.style.display = 'block';
    }

    function updateActiveAcItem() {
      const items = acMenu.querySelectorAll('.tag-ac-item');
      items.forEach((item, idx) => {
        item.classList.toggle('active', idx === acActiveIdx);
        if (idx === acActiveIdx) item.scrollIntoView({ block: 'nearest' });
      });
    }

    function selectAcTag(tag) {
      const { tokenStart, pos } = getActiveTokenInfo();
      const val = promptEl.value;
      const before = val.slice(0, tokenStart);
      const after = val.slice(pos);
      const prefix = (before && !before.endsWith(' ') && !before.endsWith('\n')) ? ' ' : '';
      promptEl.value = before + prefix + tag + ', ' + after.replace(/^[\s,]+/, '');
      hideAutocomplete();
      promptEl.focus();
      const newCursor = (before + prefix + tag + ', ').length;
      promptEl.setSelectionRange(newCursor, newCursor);
    }

    function hideAutocomplete() {
      if (acMenu) {
        acMenu.style.display = 'none';
        acItems = [];
        acActiveIdx = -1;
      }
    }

    document.addEventListener('click', e => {
      if (acMenu && !acMenu.contains(e.target) && e.target !== promptEl) {
        hideAutocomplete();
      }
    });


    // ---------------------------------------------------------------------------
    // Non-blocking Toast Notification System (replaces native alert popups)
    // ---------------------------------------------------------------------------
    function showToast(msg, type = 'info', duration = 3000) {
      const container = $('#toast-container');
      if (!container) return;
      const toast = document.createElement('div');
      toast.className = `toast ${type}`;
      const icon = type === 'success' ? '✓' : (type === 'error' ? '✕' : 'ℹ');
      toast.innerHTML = `<span style="font-weight:700;">${icon}</span> <span>${msg}</span>`;
      container.appendChild(toast);
      setTimeout(() => toast.classList.add('show'), 10);
      setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => toast.remove(), 250);
      }, duration);
    }

    // ---------------------------------------------------------------------------
    // Drag-and-Drop & Clipboard Paste Controller
    // ---------------------------------------------------------------------------
    function initDragAndDrop() {
      // 1. Prevent default browser drag/drop navigation everywhere (stops new tab open)
      ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(name => {
        window.addEventListener(name, e => {
          e.preventDefault();
          e.stopPropagation();
        }, false);
        document.addEventListener(name, e => {
          e.preventDefault();
          e.stopPropagation();
        }, false);
      });

      function bindDropzone(dzSelector, inpSelector, handler) {
        const dz = $(dzSelector);
        if (!dz) return;

        ['dragenter', 'dragover'].forEach(name => {
          dz.addEventListener(name, e => {
            e.preventDefault();
            e.stopPropagation();
            dz.classList.add('dragover');
          }, false);
        });

        ['dragleave', 'dragend'].forEach(name => {
          dz.addEventListener(name, e => {
            e.preventDefault();
            e.stopPropagation();
            dz.classList.remove('dragover');
          }, false);
        });

        dz.addEventListener('drop', e => {
          e.preventDefault();
          e.stopPropagation();
          dz.classList.remove('dragover');
          const dt = e.dataTransfer;
          if (dt && dt.files && dt.files.length > 0) {
            handler(dt.files[0]);
          }
        }, false);
      }

      bindDropzone('#i2i-dropzone', '#i2i-file', handleFileSelect);
      bindDropzone('#tagger-dropzone', '#tagger-file', handleTaggerUpload);

      // 2. Support Ctrl+V paste from clipboard directly into active tab
      window.addEventListener('paste', e => {
        const items = (e.clipboardData || e.originalEvent?.clipboardData)?.items;
        if (!items) return;
        for (const item of items) {
          if (item.kind === 'file' && item.type.startsWith('image/')) {
            const file = item.getAsFile();
            if (gState.activeTab === 'tagger') {
              handleTaggerUpload(file);
              showToast("Pasted image into Auto-Tagger!", "success");
            } else {
              switchTab('img2img');
              handleFileSelect(file);
              showToast("Pasted image into Img2Img!", "success");
            }
            break;
          }
        }
      });
    }

    // ---------------------------------------------------------------------------
    // Model & LoRA Library Modal (Checkpoints & LoRAs Tabs + Civitai Info)
    // ---------------------------------------------------------------------------
    const libState = {
      tab: 'lora',
      checkpoints: [],
      loras: [],
      selected: null,
      exampleIdx: 0,
      fetchingAll: false,
      stopFetch: false
    };

    function openLibraryModal(defaultTab) {
      if (defaultTab) libState.tab = defaultTab;
      $('#library-modal').classList.add('open');
      switchLibraryTab(libState.tab, false);
      loadLibraryData(false);
    }

    function closeLibraryModal() {
      libState.stopFetch = true;
      $('#library-modal').classList.remove('open');
    }

    document.addEventListener('keydown', e => {
      if (e.key === 'Escape' && $('#library-modal')?.classList.contains('open')) {
        closeLibraryModal();
      }
    });

    function switchLibraryTab(tab, keepSelection = false) {
      libState.tab = tab;
      $('#lib-tab-ckpt').classList.toggle('active', tab === 'checkpoint');
      $('#lib-tab-lora').classList.toggle('active', tab === 'lora');
      if (!keepSelection) {
        libState.selected = null;
        libState.exampleIdx = 0;
      }
      renderLibraryGrid();
      const list = tab === 'checkpoint' ? libState.checkpoints : libState.loras;
      if (!libState.selected && list.length > 0) {
        selectLibraryItem(tab, list[0].name);
      } else {
        renderLibraryDetail();
      }
    }

    async function loadLibraryData(showToastOnDone = false) {
      const grid = $('#lib-grid');
      if (grid && !libState.checkpoints.length && !libState.loras.length) {
        grid.innerHTML = '<div style="color:var(--text-muted); font-size:12px; padding:20px;">Loading models & LoRAs...</div>';
      }
      try {
        const res = await fetch('/api/library');
        const data = await res.json();
        libState.checkpoints = data.checkpoints || [];
        libState.loras = data.loras || [];
        $('#lib-cnt-ckpt').innerText = libState.checkpoints.length;
        $('#lib-cnt-lora').innerText = libState.loras.length;
        renderLibraryGrid();
        const list = libState.tab === 'checkpoint' ? libState.checkpoints : libState.loras;
        if (libState.selected) {
          const updated = list.find(x => x.name === libState.selected.name);
          libState.selected = updated || (list[0] || null);
        } else if (list.length > 0) {
          libState.selected = list[0];
        }
        renderLibraryDetail();
        if (showToastOnDone) showToast('Library refreshed!', 'info', 1600);
      } catch (e) {
        showToast('Failed to load library: ' + e.message, 'error');
      }
    }

    function _getActiveLoraNames() {
      const s = new Set();
      for (let i = 1; i <= 8; i++) {
        const sel = $(`#lora-${i}-name`);
        const chk = $(`#lora-${i}-on`);
        if (sel && sel.value && sel.value !== 'None' && chk && chk.checked) s.add(sel.value);
      }
      return s;
    }

    function renderLibraryGrid() {
      const grid = $('#lib-grid');
      if (!grid) return;
      const q = ($('#lib-search')?.value || '').trim().toLowerCase();
      const list = libState.tab === 'checkpoint' ? libState.checkpoints : libState.loras;
      const activeCkpt = $('#checkpoint')?.value || '';
      const activeLoras = _getActiveLoraNames();

      const filtered = list.filter(item => {
        if (!q) return true;
        const hay = `${item.name} ${item.title} ${item.base_model} ${(item.triggers || []).join(' ')}`.toLowerCase();
        return hay.includes(q);
      });

      if (!filtered.length) {
        grid.innerHTML = '<div style="color:var(--text-muted); font-size:12px; padding:20px;">No items match your filter.</div>';
        return;
      }

      grid.innerHTML = filtered.map(item => {
        const isSelected = libState.selected && libState.selected.kind === item.kind && libState.selected.name === item.name;
        const inUse = item.kind === 'checkpoint' ? (item.name === activeCkpt) : activeLoras.has(item.name);
        const cls = `lib-card${isSelected ? ' selected' : ''}${inUse ? ' in-use' : ''}`;
        const thumbHtml = item.preview_url
          ? `<img src="${_escHtml(item.preview_url)}" loading="lazy" alt="${_escHtml(item.title)}">`
          : `<div style="text-align:center; padding:8px;"><div style="font-size:22px; margin-bottom:4px;">${item.kind === 'checkpoint' ? '🎨' : '🎛️'}</div><div>No preview</div></div>`;
        const baseBadge = item.base_model ? `<span class="lib-badge">${_escHtml(item.base_model)}</span>` : (item.location === 'Google Drive' ? `<span class="lib-badge">☁️ Drive</span>` : '');
        const useBadge = inUse ? `<span class="lib-badge active-tag">In Use</span>` : '';
        const safeName = _escHtml(item.name).replace(/'/g, '&#39;');
        const sizeStr = item.size_mb >= 1024 ? `${(item.size_mb / 1024).toFixed(2)} GB` : `${item.size_mb} MB`;
        return `
          <div class="${cls}" onclick="selectLibraryItem('${item.kind}', this.dataset.name)" data-name="${_escHtml(item.name)}">
            <div class="lib-thumb">${thumbHtml}${baseBadge}${useBadge}</div>
            <div class="lib-card-meta">
              <div class="lib-card-title" title="${_escHtml(item.title)}">${_escHtml(item.title)}</div>
              <div class="lib-card-sub">
                <span>${item.civitai_url ? `<a href="${_escHtml(item.civitai_url)}" target="_blank" rel="noopener" onclick="event.stopPropagation()" style="color:var(--accent); text-decoration:none;" title="Open Civitai page">Civitai ↗</a>` : (item.has_info ? '✓ Info' : 'No info')}</span>
                <span>${sizeStr}</span>
              </div>
            </div>
          </div>`;
      }).join('');
    }

    function selectLibraryItem(kind, name) {
      const list = kind === 'checkpoint' ? libState.checkpoints : libState.loras;
      libState.selected = list.find(x => x.name === name) || null;
      libState.exampleIdx = 0;
      renderLibraryGrid();
      renderLibraryDetail();
    }

    function selectLibraryExample(idx) {
      libState.exampleIdx = idx;
      renderLibraryDetail();
    }

    function copyLibraryExamplePrompt() {
      const item = libState.selected;
      const ex = (item && item.images && item.images[libState.exampleIdx]) || null;
      if (!ex || !ex.prompt) return showToast('No prompt embedded on this example image.', 'info');
      navigator.clipboard.writeText(ex.prompt);
      showToast('Copied Civitai example prompt!', 'success');
    }

    function useLibraryExamplePrompt() {
      const item = libState.selected;
      const ex = (item && item.images && item.images[libState.exampleIdx]) || null;
      if (!ex || !ex.prompt) return showToast('No prompt embedded on this example image.', 'info');
      $('#prompt').value = ex.prompt;
      if (ex.negative) $('#negative').value = ex.negative;
      showToast('Applied Civitai example prompt!', 'success');
    }

    function renderLibraryDetail() {
      const pane = $('#lib-detail');
      if (!pane) return;
      const item = libState.selected;
      if (!item) {
        pane.innerHTML = '<div style="color:var(--text-muted); font-size:12px; text-align:center; margin-top:40px;">Select a Checkpoint or LoRA card to inspect details.</div>';
        return;
      }

      const imgs = item.images || [];
      const curEx = imgs[libState.exampleIdx] || null;
      const heroUrl = (curEx && curEx.url) || item.preview_url || '';
      const heroHtml = heroUrl
        ? `<div class="lib-detail-hero"><img src="${_escHtml(heroUrl)}" alt="${_escHtml(item.title)}"></div>`
        : `<div class="lib-detail-hero" style="height:140px; color:var(--text-muted); font-size:12px;">No preview image yet — click Fetch Civitai below</div>`;

      let stripHtml = '';
      if (imgs.length > 1) {
        stripHtml = `<div class="lib-ex-strip">` + imgs.map((im, idx) =>
          `<img class="lib-ex-thumb${idx === libState.exampleIdx ? ' active' : ''}" src="${_escHtml(im.url)}" onclick="selectLibraryExample(${idx})" alt="Example ${idx + 1}">`
        ).join('') + `</div>`;
      }

      let exPromptHtml = '';
      if (curEx && curEx.prompt) {
        exPromptHtml = `
          <div class="row" style="gap:6px;">
            <button type="button" class="btn-sub" style="flex:1;" onclick="copyLibraryExamplePrompt()">📋 Copy Example Prompt</button>
            <button type="button" class="btn-sub" style="flex:1; border-color:var(--accent);" onclick="useLibraryExamplePrompt()">✨ Use Example Prompt</button>
          </div>`;
      }

      const sizeStr = item.size_mb >= 1024 ? `${(item.size_mb / 1024).toFixed(2)} GB` : `${item.size_mb} MB`;
      const metaTags = [
        item.location === 'Google Drive' ? '☁️ Google Drive' : '💻 Colab local',
        sizeStr,
        item.base_model ? `Base: ${item.base_model}` : '',
        item.version ? `Ver: ${item.version}` : ''
      ].filter(Boolean).join(' • ');

      const primaryBtn = item.kind === 'checkpoint'
        ? `<button type="button" class="btn-main" style="flex:1; padding:8px 12px; font-size:12px;" onclick="useLibraryItem()">✓ Use Checkpoint</button>`
        : `<button type="button" class="btn-main" style="flex:1; padding:8px 12px; font-size:12px;" onclick="useLibraryItem()">➕ Add to Free LoRA Slot</button>`;

      const triggersHtml = (item.triggers && item.triggers.length)
        ? `<div>
            <div style="font-size:11px; font-weight:600; color:var(--text-muted); margin-bottom:4px;">Trigger Words (click to add/remove):</div>
            <div style="display:flex; flex-wrap:wrap; gap:4px;">
              ${item.triggers.map(t => `<button type="button" class="btn-sub" style="padding:2px 7px; font-size:10.5px; border-color:rgba(168,85,247,0.5);" data-tag="${_escHtml(t)}" onclick="insertTriggerWord(this.dataset.tag); showToast('Toggled trigger: ' + this.dataset.tag, 'info', 1400);">+ ${_escHtml(t)}</button>`).join('')}
            </div>
          </div>`
        : '';

      const descHtml = item.description
        ? `<div>
            <div style="font-size:11px; font-weight:600; color:var(--text-muted); margin-bottom:4px;">Civitai Description & Notes:</div>
            <div class="lib-desc">${_escHtml(item.description)}</div>
          </div>`
        : '';

      const civLink = item.civitai_url
        ? `<a href="${_escHtml(item.civitai_url)}" target="_blank" rel="noopener" class="btn-sub" style="text-decoration:none; display:inline-flex; align-items:center; border-color:var(--accent); color:var(--text);">🌐 Civitai ↗</a>`
        : `<a href="https://civitai.com/search/models?query=${encodeURIComponent(item.title)}" target="_blank" rel="noopener" class="btn-sub" style="text-decoration:none; display:inline-flex; align-items:center;">🔎 Search Civitai ↗</a>`;

      const civUrlRow = item.civitai_url
        ? `<div style="margin-top:4px; font-size:10.5px;"><a href="${_escHtml(item.civitai_url)}" target="_blank" rel="noopener" style="color:var(--accent); text-decoration:underline; word-break:break-all;">${_escHtml(item.civitai_url)} ↗</a></div>`
        : '';

      pane.innerHTML = `
        ${heroHtml}
        ${stripHtml}
        ${exPromptHtml}
        <div>
          <div style="font-size:14px; font-weight:700; color:var(--text); word-break:break-word;">${_escHtml(item.title)}</div>
          <div style="font-size:10.5px; color:var(--text-muted); font-family:'JetBrains Mono', monospace; word-break:break-all; margin-top:2px;">${_escHtml(item.name)}</div>
          <div style="font-size:10.5px; color:var(--text-muted); margin-top:4px; font-variant-numeric:tabular-nums;">${_escHtml(metaTags)}</div>
          ${civUrlRow}
        </div>
        <div class="row" style="gap:6px;">
          ${primaryBtn}
          <button type="button" class="btn-sub" id="lib-btn-fetch-one" onclick="fetchSingleLibraryItem()" title="Fetch info & preview thumbnail from Civitai and save next to file">🔍 Fetch Civitai</button>
          ${civLink}
        </div>
        <div class="row" style="gap:4px;">
          <input type="text" id="lib-manual-url" placeholder="Optional: paste Civitai URL if hash not found..." style="flex:1; min-width:0; font-size:10.5px; padding:4px 7px;">
          <button type="button" class="btn-sub" style="padding:4px 8px; font-size:10.5px;" onclick="fetchSingleLibraryItem(true)">🔗 Link</button>
        </div>
        ${triggersHtml}
        ${descHtml}
      `;
    }

    async function useLibraryItem() {
      const item = libState.selected;
      if (!item) return;
      if (item.kind === 'checkpoint') {
        const matched = matchInstalledModel(item.name) || item.name;
        if ($('#checkpoint')) $('#checkpoint').value = matched;
        showToast(`Selected Checkpoint: ${matched}`, 'success', 2000);
        renderLibraryGrid();
      } else {
        const matched = matchInstalledLora(item.name) || item.name;
        for (let i = 1; i <= 8; i++) {
          const s = $(`#lora-${i}-name`);
          if (s && s.value === matched && $(`#lora-${i}-on`).checked) {
            showToast(`"${matched}" is already active in Slot ${i}.`, 'info', 2000);
            return;
          }
        }
        let targetSlot = 1;
        for (let i = 1; i <= 8; i++) {
          const s = $(`#lora-${i}-name`);
          if (s && s.value === 'None') {
            targetSlot = i;
            break;
          }
        }
        $(`#lora-${targetSlot}-name`).value = matched;
        $(`#lora-${targetSlot}-on`).checked = true;
        await onLoraSlotChanged(targetSlot);
        showToast(`Loaded "${item.title}" into Slot ${targetSlot}!`, 'success', 2200);
        renderLibraryGrid();
      }
    }

    async function fetchSingleLibraryItem(useManualUrl = false) {
      const item = libState.selected;
      if (!item) return;
      const manualUrl = useManualUrl ? ($('#lib-manual-url')?.value || '').trim() : '';
      if (useManualUrl && !manualUrl) return showToast('Paste a Civitai model URL first.', 'error');
      const btn = $('#lib-btn-fetch-one');
      if (btn) { btn.disabled = true; btn.innerText = '⏳ Fetching...'; }
      try {
        const res = await fetch('/api/library/fetch', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            kind: item.kind,
            name: item.name,
            civitai_url: manualUrl,
            civitai_key: ($('#down-key')?.value || '').trim()
          })
        });
        const data = await res.json();
        if (!res.ok || data.error) throw new Error(data.error || 'Fetch failed');
        const arr = item.kind === 'checkpoint' ? libState.checkpoints : libState.loras;
        const idx = arr.findIndex(x => x.name === item.name);
        if (idx !== -1) arr[idx] = data.item;
        libState.selected = data.item;
        libState.exampleIdx = 0;
        renderLibraryGrid();
        renderLibraryDetail();
        showToast(`Saved Civitai info & preview for ${data.item.title}!`, 'success', 2500);
      } catch (e) {
        showToast(e.message, 'error', 4000);
        if (btn) { btn.disabled = false; btn.innerText = '🔍 Fetch Civitai'; }
      }
    }

    async function fetchAllMissingLibraryItems() {
      const btn = $('#lib-fetch-all-btn');
      if (libState.fetchingAll) {
        libState.stopFetch = true;
        if (btn) btn.innerText = 'Stopping...';
        return;
      }
      const arr = libState.tab === 'checkpoint' ? libState.checkpoints : libState.loras;
      const missing = arr.filter(x => !x.has_info || !x.has_preview);
      if (!missing.length) return showToast('All items in this tab already have Civitai info & previews!', 'info', 2500);

      libState.fetchingAll = true;
      libState.stopFetch = false;
      let okCount = 0;
      for (let i = 0; i < missing.length; i++) {
        if (libState.stopFetch) break;
        const target = missing[i];
        if (btn) btn.innerText = `🛑 Stop (${i + 1}/${missing.length})`;
        try {
          const res = await fetch('/api/library/fetch', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
              kind: target.kind,
              name: target.name,
              civitai_key: ($('#down-key')?.value || '').trim()
            })
          });
          const data = await res.json();
          if (res.ok && data.item) {
            const idx = arr.findIndex(x => x.name === target.name);
            if (idx !== -1) arr[idx] = data.item;
            if (libState.selected && libState.selected.name === target.name) {
              libState.selected = data.item;
              renderLibraryDetail();
            }
            okCount++;
            renderLibraryGrid();
          }
        } catch (e) {}
      }
      libState.fetchingAll = false;
      libState.stopFetch = false;
      if (btn) btn.innerText = '🔄 Fetch Missing';
      showToast(`Finished fetching Civitai info (${okCount}/${missing.length} matched & saved).`, 'success', 3500);
    }

    window.onload = () => { loadModels(); loadLoraSets(); initDragAndDrop();
    // Chime Notification setup
    const notifBox = $('#notif');
    if (notifBox) {
      const saved = localStorage.getItem("anima_notif");
      if (saved !== null) notifBox.checked = (saved === "1");
      notifBox.addEventListener("change", () => {
        localStorage.setItem("anima_notif", notifBox.checked ? "1" : "0");
        if (notifBox.checked) getAudioContext();
      });
    }

    const testSndBtn = $('#test-sound');
    if (testSndBtn) {
      testSndBtn.addEventListener("click", e => {
        e.preventDefault();
        e.stopPropagation();
        getAudioContext();
        playFinishSound();
        if ("Notification" in window) {
          if (Notification.permission === "default") {
            Notification.requestPermission().then(p => {
              if (p === "granted") new Notification("ANIMA WebUI 🎨", { body: "Sound & desktop notifications active!" });
            });
          } else if (Notification.permission === "granted") {
            new Notification("ANIMA WebUI 🎨", { body: "Sound & desktop notifications active!" });
          }
        }
        showToast("🔔 Chime alert played!", "info");
      });
    }
 };
  </script>
  <div id="toast-container" class="toast-container"></div>
</body>
</html>
'''

@app.get("/")
def index():
    return INDEX_HTML

if __name__ == "__main__":
    port = int(os.environ.get("APP_PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)
