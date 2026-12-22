# ==============================================================================
# MONKEY-PATCH GLOBAL : CUBLAS 12, NATIVE CUDA CONV, TORCH.LOAD & HF HUB
# ==============================================================================
import os
# Optimisation majeure VRAM : élimine la fragmentation CUDA et optimise la mémoire KVCache
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["FISH_MAX_SEQ_LEN"] = os.environ.get("FISH_MAX_SEQ_LEN", "4096")
import sys
import re
import types
import ctypes
from collections import namedtuple
import torch
import torch.serialization
import torchaudio

# Ajout des dossiers locaux chatterbox/src, omnivoice et fish_speech à sys.path
_current_dir = os.path.dirname(os.path.abspath(__file__))
_chatterbox_src = os.path.join(_current_dir, "chatterbox", "src")
if os.path.exists(_chatterbox_src) and _chatterbox_src not in sys.path:
    sys.path.insert(0, _chatterbox_src)

_omnivoice_src = os.path.join(_current_dir, "omnivoice")
if os.path.exists(_omnivoice_src) and _omnivoice_src not in sys.path:
    sys.path.insert(0, _omnivoice_src)

for _f_dir in [os.path.join(_current_dir, "fish_speech"), os.path.join(_current_dir, "fish_speech_repo"), "/content/SoniTranslate/fish_speech_repo"]:
    if os.path.exists(_f_dir) and _f_dir not in sys.path:
        sys.path.insert(0, _f_dir)



# 1. Évite le conflit cuDNN en forçant PyTorch à utiliser les cœurs CUDA natifs stables
torch.backends.cudnn.enabled = False

# 2. Pré-chargement et symlinks ciblés cuBLAS & cuFFT (résout libcufft.so.11 manquant sous CUDA 12 pour ONNXRuntime)
for lib_base in ["cublas", "cufft", "cudnn"]:
    nvidia_lib_dir = f"/content/SoniTranslate/.venv/lib/python3.10/site-packages/nvidia/{lib_base}/lib"
    if os.path.exists(nvidia_lib_dir):
        for f in os.listdir(nvidia_lib_dir):
            if (".so" in f):
                try:
                    ctypes.CDLL(os.path.join(nvidia_lib_dir, f), mode=ctypes.RTLD_GLOBAL)
                except Exception:
                    pass

try:
    import glob
    candidates_cufft = (
        glob.glob("/content/SoniTranslate/.venv/lib/python*/site-packages/nvidia/cufft/lib/libcufft.so*")
        + glob.glob("/usr/local/cuda*/lib64/libcufft.so*")
        + glob.glob("/usr/lib/*-linux-gnu*/libcufft.so*")
    )
    for c_path in candidates_cufft:
        if os.path.isfile(c_path) and not os.path.islink(c_path):
            for t_dir in ["/usr/lib", "/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"]:
                if os.path.exists(t_dir):
                    t_link = os.path.join(t_dir, "libcufft.so.11")
                    if not os.path.exists(t_link):
                        try:
                            os.symlink(c_path, t_link)
                        except Exception:
                            pass
                    break
            break
except Exception:
    pass

# 3. Correctif PyTorch 2.6+ : autorise le chargement des modèles Pyannote (OmegaConf)
_orig_torch_load = torch.load
def _force_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _orig_torch_load(*args, **kwargs)

_orig_ser_load = torch.serialization.load
def _force_ser_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _orig_ser_load(*args, **kwargs)

torch.load = _force_load
torch.serialization.load = _force_ser_load

# 4. Déblocage d'OmegaConf dans la liste blanche PyTorch
try:
    import omegaconf.listconfig
    import omegaconf.dictconfig
    import omegaconf.base
    if hasattr(torch.serialization, 'add_safe_globals'):
        torch.serialization.add_safe_globals([
            omegaconf.listconfig.ListConfig,
            omegaconf.dictconfig.DictConfig,
            omegaconf.base.Container,
            omegaconf.base.Node,
            omegaconf.base.ContainerMetadata
        ])
except Exception:
    pass

# 5. Patch direct de Lightning Fabric (utilisé par Pyannote)
try:
    import lightning_fabric.utilities.cloud_io
    _orig_pl_load = lightning_fabric.utilities.cloud_io._load
    def _force_pl_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _orig_pl_load(*args, **kwargs)
    lightning_fabric.utilities.cloud_io._load = _force_pl_load
    lightning_fabric.utilities.cloud_io.pl_load = _force_pl_load
except Exception:
    pass

# 6. Faux module 'torchaudio.backend.common' pour tromper Pyannote
if not hasattr(torchaudio, 'backend'):
    backend_mod = types.ModuleType('torchaudio.backend')
    backend_common_mod = types.ModuleType('torchaudio.backend.common')
    AudioMetaData = namedtuple('AudioMetaData', ['sample_rate', 'num_frames', 'num_channels', 'bits_per_sample', 'encoding'], defaults=(0, 0, 0, 0, ""))
    backend_common_mod.AudioMetaData = AudioMetaData
    backend_mod.common = backend_common_mod
    torchaudio.backend = backend_mod
    sys.modules['torchaudio.backend'] = backend_mod
    sys.modules['torchaudio.backend.common'] = backend_common_mod

if not hasattr(torchaudio, 'set_audio_backend'):
    torchaudio.set_audio_backend = lambda *args, **kwargs: None

if not hasattr(torchaudio, 'get_audio_backend'):
    torchaudio.get_audio_backend = lambda: "soundfile"

# 7. Correctif HuggingFace use_auth_token -> token
import huggingface_hub
import huggingface_hub.file_download

_original_hf_download = huggingface_hub.hf_hub_download
def robust_hf_download(*args, **kwargs):
    if 'use_auth_token' in kwargs:
        kwargs['token'] = kwargs.pop('use_auth_token')
    return _original_hf_download(*args, **kwargs)

_original_fd_hf_download = huggingface_hub.file_download.hf_hub_download
def robust_fd_hf_download(*args, **kwargs):
    if 'use_auth_token' in kwargs:
        kwargs['token'] = kwargs.pop('use_auth_token')
    return _original_fd_hf_download(*args, **kwargs)

huggingface_hub.hf_hub_download = robust_hf_download
huggingface_hub.file_download.hf_hub_download = robust_fd_hf_download

# 8. Correctif de compatibilité NumPy 2.0 pour pyannote et whisperx
import numpy as np
if "NaN" not in np.__dict__:
    np.NaN = np.nan
if "NAN" not in np.__dict__:
    np.NAN = np.nan
if "float" not in np.__dict__:
    np.float = float
if "int" not in np.__dict__:
    np.int = int

# 9. Auto-vérification et installation transparente des modules d'exécution
import subprocess
import sys

_REQUIRED_PACKAGES = {
    "soxr": "soxr",
    "srt": "srt",
    "rarfile": "rarfile",
    "ffmpeg": "ffmpeg-python",
    "faiss": "faiss-cpu",
    "parselmouth": "praat-parselmouth",
    "pyworld": "pyworld",
    "torchcrepe": "torchcrepe",
    "onnx": "onnx",
    "omegaconf": "omegaconf"
}

for mod, pkg in _REQUIRED_PACKAGES.items():
    try:
        __import__(mod)
    except ImportError:
        print(f"[Auto-Fix] Installation automatique du module manquant : {pkg}...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
        except Exception as e:
            print(f"[Auto-Fix] Avertissement: Impossible d'installer {pkg}: {e}")
# ==============================================================================
import gradio as gr
from soni_translate.logging_setup import (
    logger,
    set_logging_level,
    configure_logging_libs,
); configure_logging_libs() # noqa
import whisperx
import torch
import os
from soni_translate.audio_segments import create_translated_audio
from soni_translate.text_to_speech import (
    audio_segmentation_to_voice,
    edge_tts_voices_list,
    coqui_xtts_voices_list,
    piper_tts_voices_list,
    create_wav_file_vc,
    accelerate_segments,
)
from soni_translate.translate_segments import (
    translate_text,
    TRANSLATION_PROCESS_OPTIONS,
    DOCS_TRANSLATION_PROCESS_OPTIONS
)
from soni_translate.preprocessor import (
    audio_video_preprocessor,
    audio_preprocessor,
)
from soni_translate.postprocessor import (
    OUTPUT_TYPE_OPTIONS,
    DOCS_OUTPUT_TYPE_OPTIONS,
    sound_separate,
    get_no_ext_filename,
    media_out,
    get_subtitle_speaker,
)
from soni_translate.language_configuration import (
    LANGUAGES,
    UNIDIRECTIONAL_L_LIST,
    LANGUAGES_LIST,
    BARK_VOICES_LIST,
    VITS_VOICES_LIST,
    OPENAI_TTS_MODELS,
)
from soni_translate.utils import (
    remove_files,
    download_list,
    upload_model_list,
    download_manager,
    run_command,
    is_audio_file,
    is_subtitle_file,
    copy_files,
    get_valid_files,
    get_link_list,
    remove_directory_contents,
)
from soni_translate.mdx_net import (
    UVR_MODELS,
    MDX_DOWNLOAD_LINK,
    mdxnet_models_dir,
)
from soni_translate.speech_segmentation import (
    ASR_MODEL_OPTIONS,
    COMPUTE_TYPE_GPU,
    COMPUTE_TYPE_CPU,
    find_whisper_models,
    transcribe_speech,
    align_speech,
    diarize_speech,
    diarization_models,
    reencode_speakers,
)
from soni_translate.text_multiformat_processor import (
    BORDER_COLORS,
    srt_file_to_segments,
    document_preprocessor,
    determine_chunk_size,
    plain_text_to_segments,
    segments_to_plain_text,
    process_subtitles,
    linguistic_level_segments,
    break_aling_segments,
    doc_to_txtximg_pages,
    page_data_to_segments,
    update_page_data,
    fix_timestamps_docs,
    create_video_from_images,
    merge_video_and_audio,
)
# no update
from soni_translate.languages_gui import language_data, news
import copy
import logging
import json
from pydub import AudioSegment
from voice_main import ClassVoices
import argparse
import time
import hashlib
import sys
import os
# ==============================================================================
# MONKEY-PATCH : SYSTÈME DE ROUTAGE MODULAIRE TTS (KOKORO / GEMINI / ELEVENLABS / CLONES)
# ==============================================================================
import soni_translate.text_to_speech
import os
import torch
import numpy as np
import soundfile as sf
import logging
import hashlib
import shutil
import requests
from kokoro import KPipeline
from google import genai
from google.genai import types

# Cache de session pour ne pas recharger les modèles Kokoro en boucle
if 'KOKORO_PIPELINES_CACHE' not in globals():
    KOKORO_PIPELINES_CACHE = {}

# Sauvegarde de la fonction originale
original_audio_segmentation_to_voice = soni_translate.text_to_speech.audio_segmentation_to_voice

def get_kokoro_lang_code(target_lang):
    """Mappe la langue de SoniTranslate vers le code phonétique de Kokoro"""
    lang = target_lang.lower()
    if "french" in lang or "fr" in lang: return 'f'
    elif "spanish" in lang or "es" in lang: return 'e'
    elif "japanese" in lang or "ja" in lang: return 'j'
    elif "chinese" in lang or "zh" in lang: return 'z'
    elif "italian" in lang or "it" in lang: return 'i'
    elif "portuguese" in lang or "pt" in lang: return 'p'
    elif "hindi" in lang or "hi" in lang: return 'h'
    elif "british" in lang or "english (uk)" in lang: return 'b'
    else: return 'a'

def patched_audio_segmentation_to_voice(result_diarize, TRANSLATE_AUDIO_TO, is_gui, *args, **kwargs):
    global KOKORO_PIPELINES_CACHE
    tts_voices = list(args[:12])
    logger = logging.getLogger("soni_translate")
    
    def is_custom_ai_voice(v):
        if not isinstance(v, str):
            return False
        v_low = v.lower()
        return (
            v_low.startswith("kokoro/") or 
            v_low.startswith("gemini/") or 
            v_low.startswith("elevenlabs/") or 
            v_low.startswith("custom/") or
            v_low.startswith("chatterbox/") or
            v_low.startswith("omnivoice/") or
            v_low.startswith("fishaudio/") or
            v_low.startswith("fish_audio/") or
            v_low.startswith("fish/") or
            "fish" in v_low
        )

    def sanitize_tts_text(t, is_fish=False):
        if not t:
            return ""
        import re

        fish_placeholders = {}
        tag_regex = r'\[\s*(?:whisper|laughing|angry|excited|sad|surprised|sigh|crying|pause|calm)\s*\]'
        if is_fish:
            def save_tag(m):
                idx = len(fish_placeholders)
                key = f"__FISHTAG_{idx}__"
                fish_placeholders[key] = m.group(0).lower().replace(" ", "")
                return f" {key} "
            t = re.sub(tag_regex, save_tag, t, flags=re.IGNORECASE)
        else:
            # Pour toute autre voix que Fish Audio, on élimine la balise pour ne pas la lire à voix haute
            t = re.sub(tag_regex, ' ', t, flags=re.IGNORECASE)

        # 1. Ne supprimer que les bruitages / indications sceniques explicites
        noise_pattern = r'\[\s*(?:musique|music|rires|laughter|applause|applaudissements|silence|inaudible|bruit|noise)\s*\]'
        t = re.sub(noise_pattern, ' ', t, flags=re.IGNORECASE)
        t = re.sub(r'\(\s*(?:musique|music|rires|laughter|applause|applaudissements|silence|inaudible|bruit|noise)\s*\)', ' ', t, flags=re.IGNORECASE)
        t = re.sub(r'\*\s*(?:musique|music|rires|laughter|applause|applaudissements|silence|inaudible|bruit|noise)\s*\*', ' ', t, flags=re.IGNORECASE)
        
        # 2. Conserver les mots entre parentheses ou crochets en retirant uniquement les delimiteurs
        for char in '[](){}*':
            t = t.replace(char, ' ')
            
        # 3. Supprimer les guillemets et symboles parasites qui desalignent le tokenizer
        for q in ['"', '“', '”', '«', '»', '`']:
            t = t.replace(q, ' ')
        # 4. Supprimer les tirets / puces orphelines en debut de ligne
        t = re.sub(r'^\s*[-–—•~]+\s*', '', t)
        # 5. Normaliser les espaces multiples
        t = re.sub(r'\s+', ' ', t).strip()
        # Si le texte ne contient aucun caractere alphanumerique, renvoyer vide
        if not any(c.isalnum() for c in t):
            return ""
        # 6. Forcer la ponctuation finale (indispensable pour stopper les modeles autoregressifs)
        if t and t[-1] not in ('.', '!', '?', ':', ';', '…'):
            t += '.'

        # Restauration des balises d'émotions Fish Audio
        if is_fish and fish_placeholders:
            for key, orig_tag in fish_placeholders.items():
                t = t.replace(key, orig_tag)
            t = re.sub(r'\s+', ' ', t).strip()

        return t

    # Nettoyage systématique des balises d'émotions et métadonnées parasites pour toutes les voix de base (Edge-TTS)
    import copy
    clean_diarize = copy.deepcopy(result_diarize)
    for s_clean in clean_diarize.get("segments", []):
        s_clean["text"] = re.sub(r'\[[^\]]+\]|\([^\)]+\)', '', str(s_clean.get("text", ""))).strip()

    # On regarde si au moins une voix "externe/custom" est demandee
    has_custom_tts = any(is_custom_ai_voice(v) for v in tts_voices)
    
    if not has_custom_tts:
        # Fallback classique immediat si aucune voix IA n'est demandee (avec diarize assaini pour Edge-TTS)
        return original_audio_segmentation_to_voice(clean_diarize, TRANSLATE_AUDIO_TO, is_gui, *args, **kwargs)
    
    # --------------------------------------------------------------------------
    # ETAPE 1 : ON LANCE D'ABORD LA GENERATION ORIGINALE EN UN SEUL BLOC
    # Cela va vider le dossier 'audio' et generer proprement toutes les voix EdgeTTS de base.
    # --------------------------------------------------------------------------
    logger.info("Running baseline SoniTranslate TTS generation...")
    original_audio_segmentation_to_voice(clean_diarize, TRANSLATE_AUDIO_TO, is_gui, *args, **kwargs)
    
    # --------------------------------------------------------------------------
    # ETAPE 2 : NOTRE BOUCLE PASSE PAR-DESSUS ET ECRASE AVEC LES VOIX IA CUSTOM
    # Comme on ne vide pas le dossier 'audio' ici, les voix de l'Etape 1 restent intactes !
    # --------------------------------------------------------------------------
    os.makedirs("audio", exist_ok=True)
    persistent_cache_dir = "persistent_cache"
    os.makedirs(persistent_cache_dir, exist_ok=True)
    
    # Dictionnaire de locuteurs
    speakers_edge = {}
    for segment in result_diarize["segments"]:
        speaker = segment.get("speaker", "SPEAKER_00")
        speaker_idx = int(speaker[-2:]) if speaker.startswith("SPEAKER_") else 0
        if speaker_idx < len(tts_voices):
            speakers_edge[speaker] = tts_voices[speaker_idx]
        elif len(tts_voices) > 0:
            speakers_edge[speaker] = tts_voices[0]

    for segment in result_diarize["segments"]:
        speaker = segment.get("speaker", "SPEAKER_00")
        speaker_idx = int(speaker[-2:]) if speaker.startswith("SPEAKER_") else 0
        voice = tts_voices[speaker_idx] if speaker_idx < len(tts_voices) else (tts_voices[0] if len(tts_voices) > 0 else "")
        
        # On ignore les voix qui ne sont pas des voix d'IA personnalisees (elles ont deja ete generees a l'Etape 1)
        if not is_custom_ai_voice(voice):
            continue
            
        raw_text = segment.get("text", "").strip()
        v_low = voice.lower()
        is_fish = any(k in v_low for k in ["fish", "fishaudio"]) or (
            voice.startswith("Custom/") and "fish" in os.getenv("CUSTOM_CLONING_ENGINE", "").lower()
        )
        text = sanitize_tts_text(raw_text, is_fish=is_fish)
        start = segment["start"]
        end = segment.get("end", start + 2.0)
        seg_duration = max(0.4, float(end) - float(start))
        output_file = f"audio/{start}.ogg"
        
        # Si le texte est vide ou purement compose de bruits / musique, generer directement un micro-silence propre
        if not text:
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            silence_arr = np.zeros(int(seg_duration * 44100), dtype=np.float32)
            sf.write(output_file, silence_arr, 44100)
            continue
        
        # --- ETAPE A : VERIFICATION DU CACHE PERSISTANT (MD5 HASH) ---
        fish_emo_flag = os.getenv("FISH_AUTO_EMOTION", "False")
        unique_string = f"{text}_{voice}_{TRANSLATE_AUDIO_TO}_speed1.0_{fish_emo_flag}"
        segment_hash = hashlib.md5(unique_string.encode("utf-8")).hexdigest()
        cache_file_path = os.path.join(persistent_cache_dir, f"{segment_hash}.ogg")
        
        if os.path.exists(cache_file_path) and os.path.getsize(cache_file_path) > 100:
            is_valid_cached = False
            try:
                chk_data, _ = sf.read(cache_file_path)
                if np.max(np.abs(chk_data)) > 0.005:
                    is_valid_cached = True
            except Exception:
                pass
            if is_valid_cached:
                logger.info(f"Persistent Cache HIT (Segment {start}): Reusing generated audio...")
                shutil.copy(cache_file_path, output_file)
                continue
            else:
                try:
                    os.remove(cache_file_path)
                except Exception:
                    pass
        
        generated_successfully = False
        
        # LOGIQUE KOKORO
        if voice.startswith("Kokoro/"):
            kokoro_voice = voice.split("/")[-1]
            try:
                lang_code = get_kokoro_lang_code(TRANSLATE_AUDIO_TO)
                if lang_code not in KOKORO_PIPELINES_CACHE:
                    KOKORO_PIPELINES_CACHE[lang_code] = KPipeline(lang_code=lang_code)
                
                pipeline = KOKORO_PIPELINES_CACHE[lang_code]
                generator = pipeline(text, voice=kokoro_voice, speed=1.0)
                audio_pieces = []
                for _, _, audio in generator:
                    if isinstance(audio, torch.Tensor): audio_pieces.append(audio.cpu())
                    elif isinstance(audio, np.ndarray): audio_pieces.append(torch.from_numpy(audio))
                    else: audio_pieces.append(torch.tensor(audio))
                
                if audio_pieces:
                    combined_audio = torch.cat(audio_pieces).numpy()
                    sf.write(output_file, combined_audio, 24000)
                    generated_successfully = True
            except Exception as e:
                logger.error(f"Kokoro Error: {str(e)}")
                
        # LOGIQUE GEMINI
        elif voice.startswith("Gemini/") or voice.startswith("gemini/"):
            try:
                from soni_translate.tts_providers.gemini_tts import GeminiTTSProvider
                gemini_prov = GeminiTTSProvider()
                generated_successfully = bool(gemini_prov.generate(
                    text=text,
                    voice=voice,
                    target_lang=TRANSLATE_AUDIO_TO,
                    output_file=output_file
                ))
            except Exception as e:
                logger.error(f"Gemini Error via Provider: {str(e)}")
                # Repli de secours direct blindé
                try:
                    api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("google_api_key") or os.getenv("GEMINI_API_KEY") or "").split(',')[0].strip()
                    gemini_model = os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")
                    client = genai.Client(api_key=api_key)
                    clean_v = voice.split("/")[-1].strip()
                    if clean_v.lower() == "fawkes":
                        clean_v = "Charon"
                    config = types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config={"voice_config": {"prebuilt_voice_config": {"voice_name": clean_v}}}
                    )
                    response = client.models.generate_content(model=gemini_model, contents=text, config=config)
                    pcm_bytes = None
                    for c in getattr(response, "candidates", []):
                        for p in getattr(getattr(c, "content", None), "parts", []):
                            if getattr(p, "inline_data", None) and p.inline_data.data:
                                pcm_bytes = p.inline_data.data
                                break
                        if pcm_bytes:
                            break
                    if pcm_bytes:
                        if pcm_bytes.startswith(b"RIFF"):
                            with open(output_file, "wb") as f:
                                f.write(pcm_bytes)
                        else:
                            if len(pcm_bytes) % 2 != 0:
                                pcm_bytes = pcm_bytes[:-1]
                            raw_arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                            m_val = np.max(np.abs(raw_arr))
                            if m_val > 0.001:
                                raw_arr = raw_arr * (0.96 / m_val)
                            sf.write(output_file, raw_arr, 24000)
                        generated_successfully = True
                except Exception as e_sec:
                    logger.error(f"Gemini Direct Fallback Error: {str(e_sec)}")
                
        # LOGIQUE ELEVENLABS
        elif voice.startswith("ElevenLabs/"):
            eleven_voice = voice.split("/")[-1]
            try:
                eleven_key = os.getenv("ELEVEN_API_KEY") or os.getenv("eleven_api_key")
                voice_id_map = {"rachel": "21m00Tcm4TlvDq8ikWAM", "adam": "pNInz6obpgq9S3JmS12g", "antoni": "ErXwobaYiN019PkySvjV"}
                voice_id = voice_id_map.get(eleven_voice.lower(), eleven_voice)
                url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
                data = {"text": text, "model_id": "eleven_multilingual_v2"}
                response = requests.post(url, json=data, headers={"xi-api-key": eleven_key})
                if response.status_code == 200:
                    with open(output_file, "wb") as f: f.write(response.content)
                    generated_successfully = True
            except Exception as e:
                logger.error(f"ElevenLabs Error: {str(e)}")
                
        # LOGIQUE DE TA BIBLIOTHÈQUE DE VOIX (F5-TTS, ChatterBox, OmniVoice, Fish Audio S2-Pro)
        elif voice.startswith("Custom/") or voice.startswith("ChatterBox/") or voice.startswith("Chatterbox/") or voice.startswith("OmniVoice/") or voice.startswith("Omnivoice/") or voice.startswith("FishAudio/") or voice.startswith("fishaudio/") or voice.startswith("Fish_Audio/"):
            voice_name = voice.split("/")[-1]
            try:
                # Localisation dynamique du dossier voice_library (local, soni_translate, ou Colab)
                base_dir = os.path.dirname(os.path.abspath(__file__))
                voice_lib_dirs = [
                    os.path.join(base_dir, "voice_library"),
                    os.path.join(base_dir, "soni_translate", "voice_library"),
                    "voice_library",
                    os.path.join("soni_translate", "voice_library"),
                    "/content/SoniTranslate/voice_library",
                ]
                
                ref_audio = None
                ref_txt_path = None

                names_to_try = [voice_name]
                v_low = voice_name.lower()
                if v_low in ["cosy", "f5-tts_cosy"]:
                    names_to_try = ["cosy", "f5-tts_cosy"]
                elif v_low in ["ref_homme_fr", "ref_homme", "homme"]:
                    names_to_try = ["ref_homme_fr", "ref_homme", "homme"]
                elif v_low in ["ref_femme_fr", "ref_femme", "femme"]:
                    names_to_try = ["ref_femme_fr", "ref_femme", "femme"]

                for vname in names_to_try:
                    for vdir in voice_lib_dirs:
                        if not os.path.exists(vdir):
                            continue
                        for ext in [".wav", ".mp3", ".flac"]:
                            cand = os.path.join(vdir, f"{vname}{ext}")
                            if os.path.exists(cand):
                                ref_audio = cand
                                cand_txt = os.path.join(vdir, f"{vname}.txt")
                                if os.path.exists(cand_txt):
                                    ref_txt_path = cand_txt
                                break
                        if ref_audio:
                            break
                    if ref_audio:
                        break

                if not ref_audio:
                    # Fallback sur une voix par défaut du projet si introuvable
                    for fallback_name in ["ref_homme_fr", "ref_femme_fr", "cosy", "f5-tts_cosy"]:
                        for vdir in voice_lib_dirs:
                            cand = os.path.join(vdir, f"{fallback_name}.wav")
                            if os.path.exists(cand):
                                ref_audio = cand
                                break
                        if ref_audio:
                            break

                if ref_txt_path and os.path.exists(ref_txt_path):
                    with open(ref_txt_path, "r", encoding="utf-8") as f:
                        ref_text = f.read().strip()
                else:
                    ref_text = None  # None permet à OmniVoice et Fish Audio de transcrire fidèlement avec Whisper
                
                # Détermination du moteur de clonage
                if voice.startswith("OmniVoice/") or voice.startswith("Omnivoice/"):
                    cloning_engine = "OmniVoice"
                elif voice.startswith("FishAudio/") or voice.startswith("fishaudio/") or voice.startswith("Fish_Audio/"):
                    cloning_engine = "Fish Audio S2-Pro"
                elif voice.startswith("ChatterBox/") or voice.startswith("Chatterbox/"):
                    cloning_engine = "ChatterBox Multilingual"
                else:
                    cloning_engine = os.getenv("CUSTOM_CLONING_ENGINE", "OmniVoice")
                
                # Déterminisme et stabilité du timbre (Seed fixe anti-dérive)
                torch.manual_seed(42)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(42)
                np.random.seed(42)

                if cloning_engine == "F5-TTS":
                    from f5_tts.api import F5TTS
                    f5_engine = F5TTS()
                    f5_engine.generate(text=text, ref_audio=ref_audio, ref_text=ref_text, file_outfile=output_file)
                    generated_successfully = True
                elif cloning_engine == "ChatterBox Multilingual":
                    from soni_translate.tts_providers.chatterbox import ChatterBoxProvider
                    chatter_provider = ChatterBoxProvider()
                    chatter_provider.generate(text=text, voice=voice, target_lang=TRANSLATE_AUDIO_TO, output_file=output_file, seg_duration=seg_duration)
                    generated_successfully = True
                elif cloning_engine == "OmniVoice":
                    from soni_translate.tts_providers.omnivoice import OmniVoiceProvider
                    omni_provider = OmniVoiceProvider()
                    omni_provider.generate(text=text, voice=voice, target_lang=TRANSLATE_AUDIO_TO, output_file=output_file, seed=42, seg_duration=seg_duration)
                    generated_successfully = True
                elif cloning_engine in ["Fish Audio S2-Pro (FP16)", "Fish Audio S2-Pro", "FishAudio", "Fish Audio"]:
                    from soni_translate.tts_providers.fish_audio import FishAudioProvider
                    fish_provider = FishAudioProvider()
                    generated_successfully = bool(fish_provider.generate(text=text, voice=voice, target_lang=TRANSLATE_AUDIO_TO, output_file=output_file, seed=42, seg_duration=seg_duration))
            except Exception as e:
                logger.error(f"Custom Cloning Error ({voice_name}) with {cloning_engine}: {str(e)}")

        # --- Filet de sécurité absolue anti-crash ---
        # Si aucun fichier n'a été produit (erreur sur ce segment précis), on génère un silence
        if not os.path.exists(output_file) or os.path.getsize(output_file) == 0:
            try:
                os.makedirs(os.path.dirname(output_file), exist_ok=True)
                seg_dur = max(0.5, float(segment.get("end", start + 1.0)) - float(start))
                silence_arr = np.zeros(int(seg_dur * 44100), dtype=np.float32)
                sf.write(output_file, silence_arr, 44100)
                logger.warning(f"Audio de secours (silence de {seg_dur:.2f}s) créé pour {output_file}")
            except Exception as err_sil:
                logger.error(f"Impossible de créer le silence de secours: {err_sil}")
            
        # --- ÉTAPE B : ENREGISTREMENT DANS LE CACHE PERSISTANT APRÈS GÉNÉRATION ---
        # On ne met en cache que si la génération a RÉELLEMENT produit de la voix non-silencieuse
        if generated_successfully and os.path.exists(output_file) and os.path.getsize(output_file) > 1000:
            try:
                chk_data, _ = sf.read(output_file)
                if np.max(np.abs(chk_data)) > 0.005:
                    shutil.copy(output_file, cache_file_path)
            except Exception:
                pass

    # On retourne le tuple de 6 attendu (Edge, Bark, Vits, Coqui, Onnx, OpenAI)
    return (speakers_edge, {}, {}, {}, {}, {})

# Patch
soni_translate.text_to_speech.audio_segmentation_to_voice = patched_audio_segmentation_to_voice
audio_segmentation_to_voice = patched_audio_segmentation_to_voice
# ==============================================================================


directories = [
    "downloads",
    "logs",
    "weights",
    "clean_song_output",
    "_XTTS_",
    f"audio2{os.sep}audio",
    "audio",
    "outputs",
]
[
    os.makedirs(directory)
    for directory in directories
    if not os.path.exists(directory)
]


class TTS_Info:
    def __init__(self, piper_enabled, xtts_enabled):
        self.list_edge = edge_tts_voices_list()
        self.list_bark = list(BARK_VOICES_LIST.keys())
        self.list_vits = list(VITS_VOICES_LIST.keys())
        self.list_openai_tts = OPENAI_TTS_MODELS
        self.piper_enabled = piper_enabled
        self.list_vits_onnx = (
            piper_tts_voices_list() if self.piper_enabled else []
        )
        self.xtts_enabled = xtts_enabled

    def tts_list(self):
        self.list_coqui_xtts = (
            coqui_xtts_voices_list() if self.xtts_enabled else []
        )
        
        # Scan dynamique automatique de ton dossier 'voice_library' !
        list_custom_library = [
            "OmniVoice/ref_homme_fr",
            "OmniVoice/ref_femme_fr",
            "OmniVoice/cosy",
            "FishAudio/ref_homme_fr",
            "FishAudio/ref_femme_fr",
            "FishAudio/cosy",
            "Custom/ref_homme_fr",
            "Custom/ref_femme_fr",
            "Custom/cosy",
            "ChatterBox/ref_homme_fr",
            "ChatterBox/ref_femme_fr",
            "ChatterBox/cosy",
        ]
        for vlib_dir in ["voice_library", os.path.join("soni_translate", "voice_library")]:
            if os.path.exists(vlib_dir):
                for file in os.listdir(vlib_dir):
                    if file.lower().endswith(('.wav', '.mp3', '.flac')):
                        clean_name = file.rsplit('.', 1)[0]
                        for prefix in ["OmniVoice", "FishAudio", "Custom", "ChatterBox"]:
                            v_id = f"{prefix}/{clean_name}"
                            if v_id not in list_custom_library:
                                list_custom_library.append(v_id)
                        if clean_name == "f5-tts_cosy":
                            for prefix in ["OmniVoice", "FishAudio", "Custom", "ChatterBox"]:
                                v_id = f"{prefix}/cosy"
                                if v_id not in list_custom_library:
                                    list_custom_library.append(v_id)
        
        # Liste étendue des meilleures voix internationales
        list_custom_voices = [
            # --- KOKORO FRANÇAIS ---
            "Kokoro/ff_siwis",   # Seule voix française officielle (Femme)
            
            # --- KOKORO ESPAGNOL ---
            "Kokoro/ef_dora",    # Femme (ES)
            "Kokoro/em_alex",    # Homme (ES)
            "Kokoro/em_santa",   # Homme (ES)
            
            # --- KOKORO ITALIEN ---
            "Kokoro/if_sara",    # Femme (IT)
            "Kokoro/im_nicola",  # Homme (IT)
            
            # --- KOKORO PORTUGAIS ---
            "Kokoro/pf_dora",    # Femme (PT)
            "Kokoro/pm_alex",    # Homme (PT)
            "Kokoro/pm_santa",   # Homme (PT)
            
            # --- KOKORO ANGLAIS (US) ---
            "Kokoro/af_sarah",   # Femme (US)
            "Kokoro/af_nicole",  # Femme (US)
            "Kokoro/af_sky",     # Femme (US)
            "Kokoro/am_adam",    # Homme (US)
            "Kokoro/am_michael", # Homme (US)
            
            # --- KOKORO ANGLAIS (UK) ---
            "Kokoro/bf_emma",    # Femme (UK)
            "Kokoro/bm_george",  # Homme (UK)
            
            # --- KOKORO JAPONAIS ---
            "Kokoro/jf_alpha",   # Femme (JP)
            "Kokoro/jm_beta",    # Homme (JP)
            
            # --- KOKORO CHINOIS ---
            "Kokoro/zf_xiaobei", # Femme (ZH)
            "Kokoro/zm_yunjian", # Homme (ZH)
            
            # --- GEMINI TTS (Cloud Google Ultra-Naturel) ---
            "Gemini/Puck",       # Homme (Dynamique & Expressif)
            "Gemini/Charon",     # Homme (Grave & Posé)
            "Gemini/Fenrir",     # Homme (Énergique & Puissant)
            "Gemini/Orus",       # Homme (Confiant & Direct)
            "Gemini/Aoede",      # Femme (Chaleureuse & Naturelle)
            "Gemini/Kore",       # Femme (Douce & Calme)
            "Gemini/Leda",       # Femme (Claire & Articulée)
            "Gemini/Zephyr",     # Neutre / Expressif
            
            # --- ELEVENLABS ---
            "ElevenLabs/Rachel",
            "ElevenLabs/Adam",
            "ElevenLabs/Antoni"
        ]
        
        list_tts = self.list_coqui_xtts + list_custom_library + list_custom_voices + sorted(
            self.list_edge
            + (self.list_bark if os.environ.get("ZERO_GPU") != "TRUE" else [])
            + self.list_vits
            + self.list_openai_tts
            + self.list_vits_onnx
        )
        return list_tts




def prog_disp(msg, percent, is_gui, progress=None):
    logger.info(msg)
    if is_gui:
        progress(percent, desc=msg)


def warn_disp(wrn_lang, is_gui):
    logger.warning(wrn_lang)
    if is_gui:
        gr.Warning(wrn_lang)


class SoniTrCache:
    def __init__(self):
        self.cache = {
            'media': [[]],
            'refine_vocals': [],
            'transcript_align': [],
            'break_align': [],
            'diarize': [],
            'translate': [],
            'subs_and_edit': [],
            'tts': [],
            'acc_and_vc': [],
            'mix_aud': [],
            'output': []
        }

        self.cache_data = {
            'media': [],
            'refine_vocals': [],
            'transcript_align': [],
            'break_align': [],
            'diarize': [],
            'translate': [],
            'subs_and_edit': [],
            'tts': [],
            'acc_and_vc': [],
            'mix_aud': [],
            'output': []
        }

        self.cache_keys = list(self.cache.keys())
        self.first_task = self.cache_keys[0]
        self.last_task = self.cache_keys[-1]

        self.pre_step = None
        self.pre_params = []

    def set_variable(self, variable_name, value):
        setattr(self, variable_name, value)

    def task_in_cache(self, step: str, params: list, previous_step_data: dict):

        self.pre_step_cache = None

        if step == self.first_task:
            self.pre_step = None

        if self.pre_step:
            self.cache[self.pre_step] = self.pre_params

            # Fill data in cache
            self.cache_data[self.pre_step] = copy.deepcopy(previous_step_data)

        self.pre_params = params
        # logger.debug(f"Step: {str(step)}, Cache params: {str(self.cache)}")
        if params == self.cache[step]:
            logger.debug(f"In cache: {str(step)}")

            # Set the var needed for next step
            # Recovery from cache_data the current step
            for key, value in self.cache_data[step].items():
                self.set_variable(key, copy.deepcopy(value))
                logger.debug(
                    f"Chache load: {str(key)}"
                )

            self.pre_step = step
            return True

        else:
            logger.debug(f"Flush next and caching {str(step)}")
            selected_index = self.cache_keys.index(step)

            for idx, key in enumerate(self.cache.keys()):
                if idx >= selected_index:
                    self.cache[key] = []
                    self.cache_data[key] = {}

            # The last is now previous
            self.pre_step = step
            return False

    def clear_cache(self, media, force=False):

        self.cache["media"] = (
            self.cache["media"] if len(self.cache["media"]) else [[]]
        )

        if media != self.cache["media"][0] or force:

            # Clear cache
            self.cache = {key: [] for key in self.cache}
            self.cache["media"] = [[]]

            logger.info("Cache flushed")


def get_hash(filepath):
    with open(filepath, 'rb') as f:
        file_hash = hashlib.blake2b()
        while chunk := f.read(8192):
            file_hash.update(chunk)

    return file_hash.hexdigest()[:18]


def check_openai_api_key():
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError(
            "To use GPT for translation, please set up your OpenAI API key "
            "as an environment variable in Linux as follows: "
            "export OPENAI_API_KEY='your-api-key-here'. Or change the "
            "translation process in Advanced settings."
        )


class SoniTranslate(SoniTrCache):
    def __init__(self, cpu_mode=False):
        super().__init__()
        if cpu_mode:
            os.environ["SONITR_DEVICE"] = "cpu"
        else:
            os.environ["SONITR_DEVICE"] = (
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        self.device = os.environ.get("SONITR_DEVICE")
        self.result_diarize = None
        self.align_language = None
        self.result_source_lang = None
        self.edit_subs_complete = False
        self.voiceless_id = None
        self.burn_subs_id = None

        self.vci = ClassVoices(only_cpu=cpu_mode)

        self.tts_voices = self.get_tts_voice_list()

        logger.info(f"Working in: {self.device}")

    def get_tts_voice_list(self):
        try:
            from piper import PiperVoice  # noqa

            piper_enabled = True
            logger.info("PIPER TTS enabled")
        except Exception as error:
            logger.debug(str(error))
            piper_enabled = False
            logger.info("PIPER TTS disabled")
        try:
            from TTS.api import TTS  # noqa

            xtts_enabled = True
            logger.info("Coqui XTTS enabled")
            logger.info(
                "In this app, by using Coqui TTS (text-to-speech), you "
                "acknowledge and agree to the license.\n"
                "You confirm that you have read, understood, and agreed "
                "to the Terms and Conditions specified at the following "
                "link:\nhttps://coqui.ai/cpml.txt."
            )
            os.environ["COQUI_TOS_AGREED"] = "1"
        except Exception as error:
            logger.debug(str(error))
            xtts_enabled = False
            logger.info("Coqui XTTS disabled")

        self.tts_info = TTS_Info(piper_enabled, xtts_enabled)

        return self.tts_info.tts_list()

    def batch_multilingual_media_conversion(self, *kwargs):
        # logger.debug(str(kwargs))

        media_file_arg = kwargs[0] if kwargs[0] is not None else []

        # SÉCURITÉ : Si l'utilisateur laisse le lien vide (None), on le remplace par ""
        link_media_arg = kwargs[1] if kwargs[1] is not None else ""
        link_media_arg = [x.strip() for x in link_media_arg.split(',') if x.strip()]
        link_media_arg = get_link_list(link_media_arg)

        # SÉCURITÉ : Même chose pour le chemin de fichier local
        path_arg = kwargs[2] if kwargs[2] is not None else ""
        path_arg = [x.strip() for x in path_arg.split(',') if x.strip()]
        path_arg = get_valid_files(path_arg)

        edit_text_arg = kwargs[31]
        get_text_arg = kwargs[32]

        is_gui_arg = kwargs[-1]

        kwargs = kwargs[3:]

        media_batch = media_file_arg + link_media_arg + path_arg
        media_batch = list(filter(lambda x: x != "", media_batch))
        media_batch = media_batch if media_batch else [None]
        logger.debug(str(media_batch))

        remove_directory_contents("outputs")

        if edit_text_arg or get_text_arg:
            return self.multilingual_media_conversion(
                media_batch[0], "", "", *kwargs
            )

        if "SET_LIMIT" == os.getenv("DEMO"):
            media_batch = [media_batch[0]]

        result = []
        for media in media_batch:
            # Call the nested function with the parameters
            output_file = self.multilingual_media_conversion(
                media, "", "", *kwargs
            )

            if isinstance(output_file, str):
                output_file = [output_file]
            result.extend(output_file)

            if is_gui_arg and len(media_batch) > 1:
                gr.Info(f"Done: {os.path.basename(output_file[0])}")

        return result

    def multilingual_media_conversion(
        self,
        media_file=None,
        link_media="",
        directory_input="",
        YOUR_HF_TOKEN="",
        preview=False,
        transcriber_model="large-v3",
        batch_size=4,
        compute_type="auto",
        origin_language="Automatic detection",
        target_language="English (en)",
        min_speakers=1,
        max_speakers=1,
        tts_voice00="en-US-EmmaMultilingualNeural-Female",
        tts_voice01="en-US-AndrewMultilingualNeural-Male",
        tts_voice02="en-US-AvaMultilingualNeural-Female",
        tts_voice03="en-US-BrianMultilingualNeural-Male",
        tts_voice04="de-DE-SeraphinaMultilingualNeural-Female",
        tts_voice05="de-DE-FlorianMultilingualNeural-Male",
        tts_voice06="fr-FR-VivienneMultilingualNeural-Female",
        tts_voice07="fr-FR-RemyMultilingualNeural-Male",
        tts_voice08="en-US-EmmaMultilingualNeural-Female",
        tts_voice09="en-US-AndrewMultilingualNeural-Male",
        tts_voice10="en-US-EmmaMultilingualNeural-Female",
        tts_voice11="en-US-AndrewMultilingualNeural-Male",
        video_output_name="",
        mix_method_audio="Adjusting volumes and mixing audio",
        max_accelerate_audio=1.20,
        acceleration_rate_regulation=True,
        volume_original_audio=0.25,
        volume_translated_audio=1.80,
        output_format_subtitle="srt",
        get_translated_text=False,
        get_video_from_text_json=False,
        text_json="{}",
        avoid_overlap=True,
        vocal_refinement=False,
        literalize_numbers=True,
        segment_duration_limit=15,
        diarization_model="pyannote_3.1",
        translate_process="google_translator_batch",
        subtitle_file=None,
        output_type="video (mp4)",
        voiceless_track=False,
        voice_imitation=False,
        voice_imitation_max_segments=3,
        voice_imitation_vocals_dereverb=False,
        voice_imitation_remove_previous=True,
        voice_imitation_method="freevc",
        dereverb_automatic_xtts=True,
        text_segmentation_scale="sentence",
        divide_text_segments_by="",
        soft_subtitles_to_video=True,
        burn_subtitles_to_video=False,
        enable_cache=True,
        custom_voices=False,
        custom_voices_workers=1,
        auto_detect_gender=False, # <--- DOIT ÊTRE ICI
        auto_emotion_fish=False,
        default_male_voice="fr-FR-HenriNeural-Male",     # <--- AJOUTE CETTE LIGNE
        default_female_voice="fr-FR-DeniseNeural-Female", # <--- AJOUTE CETTE LIGNE
        gemini_tts_model="gemini-2.5-flash-preview-tts", # <--- AJOUTÉ
        custom_cloning_engine="OmniVoice",
        is_gui=False,             # <--- DOIT ÊTRE ICI
        progress=gr.Progress(),   # <--- DOIT RESTER TOUT À LA FIN
    ):
        # ======================================================================
        # CONFIGURATIONS DES VARIABLES D'ENVIRONNEMENT (INJECTÉES ICI !)
        # ======================================================================
        os.environ["GEMINI_TTS_MODEL"] = gemini_tts_model
        os.environ["CUSTOM_CLONING_ENGINE"] = custom_cloning_engine
        os.environ["MAX_SPEAKERS"] = str(max_speakers)
        os.environ["FISH_AUTO_EMOTION"] = "True" if auto_emotion_fish else "False"
        if auto_emotion_fish:
            logger.info("Auto-Emotion Fish Audio: ACTIVÉ pour la traduction et la synthèse.")
        # Configuration des locuteurs : forcer min_speakers = max_speakers quand l'utilisateur demande 2+ locuteurs
        # afin que le clustering Pyannote ne s'arrête pas prématurément à 1 seul locuteur
        if max_speakers is not None and max_speakers > 1:
            min_speakers = max_speakers
            logger.info(f"Auto-Sync Speakers: min_speakers forcé à {min_speakers} (sur max_speakers={max_speakers})")
        else:
            min_speakers = 1
        logger.info(f"Paramètres Diarisation : min_speakers={min_speakers}, max_speakers={max_speakers}")
        
        if not YOUR_HF_TOKEN:
            YOUR_HF_TOKEN = os.getenv("YOUR_HF_TOKEN")
            if diarization_model == "disable" or max_speakers == 1 or transcriber_model == "Gemini 3.5 Transcribe":
                if YOUR_HF_TOKEN is None:
                    YOUR_HF_TOKEN = ""
            elif not YOUR_HF_TOKEN:
                raise ValueError("No valid Hugging Face token")
            else:
                os.environ["YOUR_HF_TOKEN"] = YOUR_HF_TOKEN

        if (
            "gpt" in translate_process
            or transcriber_model == "OpenAI_API_Whisper"
            or "OpenAI-TTS" in tts_voice00
        ):
            check_openai_api_key()
            
        # --- AJOUT POUR GEMINI ET GROQ ---
        has_gemini_key = bool(os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or os.environ.get("google_api_key") or os.environ.get("gemini_api_key"))
        if ("gemini" in translate_process.lower() or transcriber_model == "Gemini 3.5 Transcribe") and not has_gemini_key:
            raise ValueError("Erreur : La clé API Google (Gemini) est manquante. Assurez-vous de définir GOOGLE_API_KEY ou GEMINI_API_KEY.")
            
        if "groq" in translate_process.lower() and not os.environ.get("GROQ_API_KEY"):
            raise ValueError("Erreur : La clé API Groq est manquante. Assurez-vous de définir la variable d'environnement GROQ_API_KEY.")
        # ---------------------------------

        if media_file is None:
            media_file = (
                directory_input
                if os.path.exists(directory_input)
                else link_media
            )
        media_file = (
            media_file if isinstance(media_file, str) else media_file.name
        )

        if is_subtitle_file(media_file):
            subtitle_file = media_file
            media_file = ""

        if media_file is None:
            media_file = ""

        if not origin_language:
            origin_language = "Automatic detection"

        if origin_language in UNIDIRECTIONAL_L_LIST and not subtitle_file:
            raise ValueError(
                f"The language '{origin_language}' "
                "is not supported for transcription (ASR)."
            )

        if get_translated_text:
            self.edit_subs_complete = False
        if get_video_from_text_json:
            if not self.edit_subs_complete:
                raise ValueError("Generate the transcription first.")

        if (
            ("sound" in output_type or output_type == "raw media")
            and (get_translated_text or get_video_from_text_json)
        ):
            raise ValueError(
                "Please disable 'edit generate subtitles' "
                f"first to acquire the {output_type}."
            )

        TRANSLATE_AUDIO_TO = LANGUAGES[target_language]
        SOURCE_LANGUAGE = LANGUAGES[origin_language]

        if (
            transcriber_model == "OpenAI_API_Whisper"
            and SOURCE_LANGUAGE == "zh-TW"
        ):
            logger.warning(
                "OpenAI API Whisper only supports Chinese (Simplified)."
            )
            SOURCE_LANGUAGE = "zh"

        if (
            text_segmentation_scale in ["word", "character"]
            and "subtitle" not in output_type
        ):
            wrn_lang = (
                "Text segmentation by words or characters is typically"
                " used for generating subtitles. If subtitles are not the"
                " intended output, consider selecting 'sentence' "
                "segmentation method to ensure optimal results."

            )
            warn_disp(wrn_lang, is_gui)

        if tts_voice00[:2].lower() != TRANSLATE_AUDIO_TO[:2].lower():
            wrn_lang = (
                "Make sure to select a 'TTS Speaker' suitable for"
                " the translation language to avoid errors with the TTS."
            )
            warn_disp(wrn_lang, is_gui)

        if "_XTTS_" in tts_voice00 and voice_imitation:
            wrn_lang = (
                "When you select XTTS, it is advisable "
                "to disable Voice Imitation."
            )
            warn_disp(wrn_lang, is_gui)

        if custom_voices and voice_imitation:
            wrn_lang = (
                "When you use R.V.C. models, it is advisable"
                " to disable Voice Imitation."
            )
            warn_disp(wrn_lang, is_gui)

        if not media_file and not subtitle_file:
            raise ValueError(
                "Specifify a media or SRT file in advanced settings"
            )

        if subtitle_file:
            subtitle_file = (
                subtitle_file
                if isinstance(subtitle_file, str)
                else subtitle_file.name
            )

        if subtitle_file and SOURCE_LANGUAGE == "Automatic detection":
            raise Exception(
                "To use an SRT file, you need to specify its "
                "original language (Source language)"
            )

        if not media_file and subtitle_file:
            diarization_model = "disable"
            media_file = "audio_support.wav"
            if not get_video_from_text_json:
                remove_files(media_file)
                srt_data = srt_file_to_segments(subtitle_file)
                total_duration = srt_data["segments"][-1]["end"] + 30.
                support_audio = AudioSegment.silent(
                    duration=int(total_duration * 1000)
                )
                support_audio.export(
                    media_file, format="wav"
                )
                logger.info("Supporting audio for the SRT file, created.")

        if "SET_LIMIT" == os.getenv("DEMO"):
            preview = True
            mix_method_audio = "Adjusting volumes and mixing audio"
            transcriber_model = "medium"
            logger.info(
                "DEMO; set preview=True; Generation is limited to "
                "10 seconds to prevent CPU errors. No limitations with GPU.\n"
                "DEMO; set Adjusting volumes and mixing audio\n"
                "DEMO; set whisper model to medium"
            )

        # Check GPU
        if self.device == "cpu" and compute_type not in COMPUTE_TYPE_CPU:
            logger.info("Compute type changed to float32")
            compute_type = "float32"

        base_video_file = "Video.mp4"
        base_audio_wav = "audio.wav"
        dub_audio_file = "audio_dub_solo.ogg"
        vocals_audio_file = "audio_Vocals_DeReverb.wav"
        voiceless_audio_file = "audio_Voiceless.wav"
        mix_audio_file = "audio_mix.mp3"
        vid_subs = "video_subs_file.mp4"
        video_output_file = "video_dub.mp4"

        if os.path.exists(media_file):
            media_base_hash = get_hash(media_file)
        else:
            media_base_hash = media_file
        self.clear_cache(media_base_hash, force=(not enable_cache))

        if not get_video_from_text_json:
            self.result_diarize = (
                self.align_language
            ) = self.result_source_lang = None
            if not self.task_in_cache("media", [media_base_hash, preview], {}):
                if is_audio_file(media_file):
                    prog_disp(
                        "Processing audio...", 0.15, is_gui, progress=progress
                    )
                    audio_preprocessor(preview, media_file, base_audio_wav)
                else:
                    prog_disp(
                        "Processing video...", 0.15, is_gui, progress=progress
                    )
                    audio_video_preprocessor(
                        preview, media_file, base_video_file, base_audio_wav
                    )
                logger.debug("Set file complete.")

            if "sound" in output_type:
                prog_disp(
                    "Separating sounds in the file...",
                    0.50,
                    is_gui,
                    progress=progress
                )
                separate_out = sound_separate(base_audio_wav, output_type)
                final_outputs = []
                for out in separate_out:
                    final_name = media_out(
                        media_file,
                        f"{get_no_ext_filename(out)}",
                        video_output_name,
                        "wav",
                        file_obj=out,
                    )
                    final_outputs.append(final_name)
                logger.info(f"Done: {str(final_outputs)}")
                return final_outputs

            if output_type == "raw media":
                output = media_out(
                    media_file,
                    "raw_media",
                    video_output_name,
                    "wav" if is_audio_file(media_file) else "mp4",
                    file_obj=base_audio_wav if is_audio_file(media_file) else base_video_file,
                )
                logger.info(f"Done: {output}")
                return output

            if not self.task_in_cache("refine_vocals", [vocal_refinement], {}):
                self.vocals = None
                if vocal_refinement:
                    try:
                        from soni_translate.mdx_net import process_uvr_task
                        _, _, _, _, file_vocals = process_uvr_task(
                            orig_song_path=base_audio_wav,
                            main_vocals=False,
                            dereverb=True,
                            remove_files_output_dir=True,
                        )
                        remove_files(vocals_audio_file)
                        copy_files(file_vocals, ".")
                        self.vocals = vocals_audio_file
                    except Exception as error:
                        logger.error(str(error))

            if not self.task_in_cache("transcript_align", [
                subtitle_file,
                SOURCE_LANGUAGE,
                transcriber_model,
                compute_type,
                batch_size,
                literalize_numbers,
                segment_duration_limit,
                max_speakers,
                (
                    "l_unit"
                    if text_segmentation_scale in ["word", "character"]
                    and subtitle_file
                    else "sentence"
                )
            ], {"vocals": self.vocals}):
                if subtitle_file:
                    prog_disp(
                        "From SRT file...", 0.30, is_gui, progress=progress
                    )
                    audio = whisperx.load_audio(
                        base_audio_wav if not self.vocals else self.vocals
                    )
                    self.result = srt_file_to_segments(subtitle_file)
                    self.result["language"] = SOURCE_LANGUAGE
                else:
                    prog_disp(
                        "Transcribing...", 0.30, is_gui, progress=progress
                    )
                    SOURCE_LANGUAGE = (
                        None
                        if SOURCE_LANGUAGE == "Automatic detection"
                        else SOURCE_LANGUAGE
                    )
                    audio, self.result = transcribe_speech(
                        base_audio_wav if not self.vocals else self.vocals,
                        transcriber_model,
                        compute_type,
                        batch_size,
                        SOURCE_LANGUAGE,
                        literalize_numbers,
                        segment_duration_limit,
                        max_speakers=max_speakers,
                    )
                logger.debug(
                    "Transcript complete, "
                    f"segments count {len(self.result['segments'])}"
                )

                self.align_language = self.result["language"]
                if (
                    not subtitle_file
                    or text_segmentation_scale in ["word", "character"]
                ):
                    prog_disp("Aligning (Wav2Vec2 millisecond precision)...", 0.45, is_gui, progress=progress)
                    try:
                        if self.align_language in ["vi"]:
                            logger.info(
                                "Deficient alignment for the "
                                f"{self.align_language} language, skipping the"
                                " process. It is suggested to reduce the "
                                "duration of the segments as an alternative."
                            )
                        else:
                            # Sauvegarder les locuteurs avant alignement phonétique Wav2Vec2
                            backup_segments = copy.deepcopy(self.result.get("segments", []))
                            self.result = align_speech(audio, self.result)
                            # Réinjecter / préserver les locuteurs sur chaque segment aligné
                            aligned_segs = self.result.get("segments", [])
                            for idx, s in enumerate(aligned_segs):
                                if not s.get("speaker"):
                                    if idx < len(backup_segments) and backup_segments[idx].get("speaker"):
                                        s["speaker"] = backup_segments[idx]["speaker"]
                                    else:
                                        # Calage temporel par chevauchement
                                        s_mid = (float(s.get("start", 0)) + float(s.get("end", 0))) / 2.0
                                        matched_spk = "SPEAKER_00"
                                        for orig in backup_segments:
                                            if float(orig.get("start", 0)) <= s_mid <= float(orig.get("end", 0)):
                                                matched_spk = orig.get("speaker", "SPEAKER_00")
                                                break
                                        s["speaker"] = matched_spk
                            logger.info(
                                f"Alignement phonétique Wav2Vec2 réussi : {len(aligned_segs)} segments recalés à la milliseconde."
                            )
                    except Exception as error:
                        logger.warning(f"Alignement phonétique ignoré ({error}), conservation des horodatages directs.")

            if self.result["segments"] == []:
                raise ValueError("No active speech found in audio")

            if not self.task_in_cache("break_align", [
                divide_text_segments_by,
                text_segmentation_scale,
                self.align_language
            ], {
                "result": self.result,
                "align_language": self.align_language
            }):
                if self.align_language in ["ja", "zh", "zh-TW", "zh-CN", "zh-cn", "zh-tw"] and divide_text_segments_by:
                    divide_text_segments_by += "|!|?|...|。|！|？|…"
                if text_segmentation_scale in ["word", "character"]:
                    self.result = linguistic_level_segments(
                        self.result,
                        text_segmentation_scale,
                    )
                elif divide_text_segments_by:
                    try:
                        self.result = break_aling_segments(
                            self.result,
                            break_characters=divide_text_segments_by,
                        )
                    except Exception as error:
                        logger.error(str(error))

            if transcriber_model == "Gemini 3.5 Transcribe":
                detected_spks = set(seg.get("speaker") for seg in self.result.get("segments", []) if seg.get("speaker"))
                if len(detected_spks) > 1 or max_speakers == 1 or diarization_model == "disable" or not YOUR_HF_TOKEN:
                    prog_disp("Diarization complete (Gemini Native)", 0.60, is_gui, progress=progress)
                    self.result_diarize = reencode_speakers(copy.deepcopy(self.result), max_speakers=max_speakers)
                    logger.info(f"Diarisation Pyannote court-circuitée : locuteurs déjà assignés nativement par Gemini ({len(detected_spks)} locuteur(s) : {detected_spks}).")
                else:
                    logger.warning(f"Gemini n'a renvoyé qu'un seul locuteur ({detected_spks}) alors que {max_speakers} étaient attendus. Bascule de sécurité vers la diarisation Pyannote...")
                    prog_disp("Diarizing (Pyannote Fallback)...", 0.60, is_gui, progress=progress)
                    diarize_model_select = diarization_models[diarization_model]
                    self.result_diarize = diarize_speech(
                        base_audio_wav if not self.vocals else self.vocals,
                        self.result,
                        min_speakers,
                        max_speakers,
                        YOUR_HF_TOKEN,
                        diarize_model_select,
                    )
            else:
                if not self.task_in_cache("diarize", [
                    min_speakers,
                    max_speakers,
                    YOUR_HF_TOKEN[:len(YOUR_HF_TOKEN)//2],
                    diarization_model
                ], {
                    "result": self.result
                }):
                    prog_disp("Diarizing...", 0.60, is_gui, progress=progress)
                    diarize_model_select = diarization_models[diarization_model]
                    self.result_diarize = diarize_speech(
                        base_audio_wav if not self.vocals else self.vocals,
                        self.result,
                        min_speakers,
                        max_speakers,
                        YOUR_HF_TOKEN,
                        diarize_model_select,
                    )
                    logger.debug("Diarize complete")
            self.result_source_lang = copy.deepcopy(self.result_diarize)

            if not self.task_in_cache("translate", [
                TRANSLATE_AUDIO_TO,
                translate_process,
                auto_emotion_fish
            ], {
                "result_diarize": self.result_diarize
            }):
                prog_disp("Translating...", 0.70, is_gui, progress=progress)
                lang_source = (
                    self.align_language
                    if self.align_language
                    else SOURCE_LANGUAGE
                )
                self.result_diarize["segments"] = translate_text(
                    self.result_diarize["segments"],
                    TRANSLATE_AUDIO_TO,
                    translate_process,
                    chunk_size=1800,
                    source=lang_source,
                )
                logger.debug("Translation complete")
                logger.debug(self.result_diarize)

        if get_translated_text:

            json_data = []
            for segment in self.result_diarize["segments"]:
                start = segment["start"]
                text = segment["text"]
                speaker = int(segment.get("speaker", "SPEAKER_00")[-2:]) + 1
                json_data.append(
                    {"start": start, "text": text, "speaker": speaker}
                )

            # Convert list of dictionaries to a JSON string with indentation
            json_string = json.dumps(json_data, indent=2)
            logger.info("Done")
            self.edit_subs_complete = True
            return json_string.encode().decode("unicode_escape")

        if get_video_from_text_json:

            if self.result_diarize is None:
                raise ValueError("Generate the transcription first.")
            # with open('text_json.json', 'r') as file:
            text_json_loaded = json.loads(text_json)
            for i, segment in enumerate(self.result_diarize["segments"]):
                segment["text"] = text_json_loaded[i]["text"]
                segment["speaker"] = "SPEAKER_{:02d}".format(
                    int(text_json_loaded[i]["speaker"]) - 1
                )

        # Write subtitle
        if not self.task_in_cache("subs_and_edit", [
            copy.deepcopy(self.result_diarize),
            output_format_subtitle,
            TRANSLATE_AUDIO_TO
        ], {
            "result_diarize": self.result_diarize
        }):
            if output_format_subtitle == "disable":
                self.sub_file = "sub_tra.srt"
            elif output_format_subtitle != "ass":
                self.sub_file = process_subtitles(
                    self.result_source_lang,
                    self.align_language,
                    self.result_diarize,
                    output_format_subtitle,
                    TRANSLATE_AUDIO_TO,
                )

            # Need task
            if output_format_subtitle != "srt":
                _ = process_subtitles(
                    self.result_source_lang,
                    self.align_language,
                    self.result_diarize,
                    "srt",
                    TRANSLATE_AUDIO_TO,
                )

            if output_format_subtitle == "ass":
                convert_ori = "ffmpeg -i sub_ori.srt sub_ori.ass -y"
                convert_tra = "ffmpeg -i sub_tra.srt sub_tra.ass -y"
                self.sub_file = "sub_tra.ass"
                run_command(convert_ori)
                run_command(convert_tra)

        format_sub = (
            output_format_subtitle
            if output_format_subtitle != "disable"
            else "srt"
        )

        if output_type == "subtitle":

            out_subs = []
            tra_subs = media_out(
                media_file,
                TRANSLATE_AUDIO_TO,
                video_output_name,
                format_sub,
                file_obj=self.sub_file,
            )
            out_subs.append(tra_subs)

            ori_subs = media_out(
                media_file,
                self.align_language,
                video_output_name,
                format_sub,
                file_obj=f"sub_ori.{format_sub}",
            )
            out_subs.append(ori_subs)
            logger.info(f"Done: {out_subs}")
            return out_subs

        if output_type == "subtitle [by speaker]":
            output = get_subtitle_speaker(
                media_file,
                result=self.result_diarize,
                language=TRANSLATE_AUDIO_TO,
                extension=format_sub,
                base_name=video_output_name,
            )
            logger.info(f"Done: {str(output)}")
            return output

        if "video [subtitled]" in output_type:
            output = media_out(
                media_file,
                TRANSLATE_AUDIO_TO + "_subtitled",
                video_output_name,
                "wav" if is_audio_file(media_file) else (
                    "mkv" if "mkv" in output_type else "mp4"
                ),
                file_obj=base_audio_wav if is_audio_file(media_file) else base_video_file,
                soft_subtitles=False if is_audio_file(media_file) else True,
                subtitle_files=output_format_subtitle,
            )
            msg_out = output[0] if isinstance(output, list) else output
            logger.info(f"Done: {msg_out}")
            return output

        if not self.task_in_cache("tts", [
            TRANSLATE_AUDIO_TO,
            tts_voice00,
            tts_voice01,
            tts_voice02,
            tts_voice03,
            tts_voice04,
            tts_voice05,
            tts_voice06,
            tts_voice07,
            tts_voice08,
            tts_voice09,
            tts_voice10,
            tts_voice11,
            dereverb_automatic_xtts,
            auto_detect_gender,
            auto_emotion_fish
        ], {
            "sub_file": self.sub_file
        }):
            # ==============================================================
            # INTERCEPTEUR : DÉTECTION DE GENRE AUTOMATIQUE
            # ==============================================================
            if auto_detect_gender:
                try:
                    prog_disp("Analyzing speaker genders automatically...", 0.75, is_gui, progress=progress)
                    from soni_translate.gender_detection import VoiceGenderDetector, auto_assign_voices
                    
                    os.environ["GEMINI_TTS_MODEL"] = gemini_tts_model
                    
                    audio_for_detection = self.vocals if hasattr(self, 'vocals') and self.vocals else base_audio_wav
                    
                    if os.path.exists(audio_for_detection):
                        detector = VoiceGenderDetector()
                        speaker_genders = detector.detect_speaker_genders(audio_for_detection, self.result_diarize)
                        
                        # Calcule l'attribution des voix en respectant les voix configurées par l'utilisateur
                        assigned_voices = auto_assign_voices(
                            speaker_genders, 
                            target_language=TRANSLATE_AUDIO_TO,
                            default_male=default_male_voice,
                            default_female=default_female_voice
                        )
                        
                        tts_voice00 = assigned_voices.get("SPEAKER_00", tts_voice00)
                        tts_voice01 = assigned_voices.get("SPEAKER_01", tts_voice01)
                        tts_voice02 = assigned_voices.get("SPEAKER_02", tts_voice02)
                        tts_voice03 = assigned_voices.get("SPEAKER_03", tts_voice03)
                        tts_voice04 = assigned_voices.get("SPEAKER_04", tts_voice04)
                        tts_voice05 = assigned_voices.get("SPEAKER_05", tts_voice05)
                        tts_voice06 = assigned_voices.get("SPEAKER_06", tts_voice06)
                        tts_voice07 = assigned_voices.get("SPEAKER_07", tts_voice07)
                        tts_voice08 = assigned_voices.get("SPEAKER_08", tts_voice08)
                        tts_voice09 = assigned_voices.get("SPEAKER_09", tts_voice09)
                        tts_voice10 = assigned_voices.get("SPEAKER_10", tts_voice10)
                        tts_voice11 = assigned_voices.get("SPEAKER_11", tts_voice11)
                        
                        logger.info(f"Voices overridden automatically by Gender Detection: SPEAKER_00={tts_voice00}, SPEAKER_01={tts_voice01}")
                    else:
                        logger.warning("Vocal or base audio file not found on disk. Falling back to manual choices.")
                except Exception as e:
                    logger.error(f"Error in voice gender detector: {str(e)}")
            # ==============================================================

            prog_disp("Text to speech...", 0.80, is_gui, progress=progress)
            self.valid_speakers = audio_segmentation_to_voice(
                self.result_diarize,
                TRANSLATE_AUDIO_TO,
                is_gui,
                tts_voice00,
                tts_voice01,
                tts_voice02,
                tts_voice03,
                tts_voice04,
                tts_voice05,
                tts_voice06,
                tts_voice07,
                tts_voice08,
                tts_voice09,
                tts_voice10,
                tts_voice11,
                dereverb_automatic_xtts,
            )

        if not self.task_in_cache("acc_and_vc", [
            max_accelerate_audio,
            acceleration_rate_regulation,
            voice_imitation,
            voice_imitation_max_segments,
            voice_imitation_remove_previous,
            voice_imitation_vocals_dereverb,
            voice_imitation_method,
            custom_voices,
            custom_voices_workers,
            copy.deepcopy(self.vci.model_config),
            avoid_overlap
        ], {
            "valid_speakers": self.valid_speakers
        }):
            audio_files, speakers_list = accelerate_segments(
                    self.result_diarize,
                    max_accelerate_audio,
                    self.valid_speakers,
                    acceleration_rate_regulation,
                )

            # Voice Imitation (Tone color converter)
            if voice_imitation:
                prog_disp(
                    "Voice Imitation...", 0.85, is_gui, progress=progress
                )
                from soni_translate.text_to_speech import toneconverter

                try:
                    toneconverter(
                        copy.deepcopy(self.result_diarize),
                        voice_imitation_max_segments,
                        voice_imitation_remove_previous,
                        voice_imitation_vocals_dereverb,
                        voice_imitation_method,
                    )
                except Exception as error:
                    logger.error(str(error))

            # custom voice
            if custom_voices:
                prog_disp(
                    "Applying customized voices...",
                    0.90,
                    is_gui,
                    progress=progress,
                )

                try:
                    self.vci(
                        audio_files,
                        speakers_list,
                        overwrite=True,
                        parallel_workers=custom_voices_workers,
                    )
                    self.vci.unload_models()
                except Exception as error:
                    logger.error(str(error))

            prog_disp(
                "Creating final translated video...",
                0.95,
                is_gui,
                progress=progress,
            )
            remove_files(dub_audio_file)
            create_translated_audio(
                self.result_diarize,
                audio_files,
                dub_audio_file,
                False,
                avoid_overlap,
            )

        # Voiceless track, change with file
        hash_base_audio_wav = get_hash(base_audio_wav)
        if voiceless_track:
            if self.voiceless_id != hash_base_audio_wav:
                from soni_translate.mdx_net import process_uvr_task

                try:
                    # voiceless_audio_file_dir = "clean_song_output/voiceless"
                    remove_files(voiceless_audio_file)
                    uvr_voiceless_audio_wav, _ = process_uvr_task(
                        orig_song_path=base_audio_wav,
                        song_id="voiceless",
                        only_voiceless=True,
                        remove_files_output_dir=False,
                    )
                    copy_files(uvr_voiceless_audio_wav, ".")
                    base_audio_wav = voiceless_audio_file
                    self.voiceless_id = hash_base_audio_wav

                except Exception as error:
                    logger.error(str(error))
            else:
                base_audio_wav = voiceless_audio_file

        if not self.task_in_cache("mix_aud", [
            mix_method_audio,
            volume_original_audio,
            volume_translated_audio,
            voiceless_track
        ], {}):
            # TYPE MIX AUDIO
            remove_files(mix_audio_file)
            command_volume_mix = f'ffmpeg -y -i {base_audio_wav} -i {dub_audio_file} -filter_complex "[0:0]volume={volume_original_audio}[a];[1:0]volume={volume_translated_audio}[b];[a][b]amix=inputs=2:duration=longest" -c:a libmp3lame {mix_audio_file}'
            command_background_mix = f'ffmpeg -i {base_audio_wav} -i {dub_audio_file} -filter_complex "[1:a]asplit=2[sc][mix];[0:a][sc]sidechaincompress=threshold=0.003:ratio=20[bg]; [bg][mix]amerge[final]" -map [final] {mix_audio_file}'
            if mix_method_audio == "Adjusting volumes and mixing audio":
                # volume mix
                run_command(command_volume_mix)
            else:
                try:
                    # background mix
                    run_command(command_background_mix)
                except Exception as error_mix:
                    # volume mix except
                    logger.error(str(error_mix))
                    run_command(command_volume_mix)

        if "audio" in output_type or is_audio_file(media_file):
            output = media_out(
                media_file,
                TRANSLATE_AUDIO_TO,
                video_output_name,
                "wav" if "wav" in output_type else (
                    "ogg" if "ogg" in output_type else "mp3"
                ),
                file_obj=mix_audio_file,
                subtitle_files=output_format_subtitle,
            )
            msg_out = output[0] if isinstance(output, list) else output
            logger.info(f"Done: {msg_out}")
            return output

        hash_base_video_file = get_hash(base_video_file)

        if burn_subtitles_to_video:
            hashvideo_text = [
                hash_base_video_file,
                [seg["text"] for seg in self.result_diarize["segments"]]
            ]
            if self.burn_subs_id != hashvideo_text:
                try:
                    logger.info("Burn subtitles")
                    remove_files(vid_subs)
                    command = f"ffmpeg -i {base_video_file} -y -vf subtitles=sub_tra.srt -max_muxing_queue_size 9999 {vid_subs}"
                    run_command(command)
                    base_video_file = vid_subs
                    self.burn_subs_id = hashvideo_text
                except Exception as error:
                    logger.error(str(error))
            else:
                base_video_file = vid_subs

        if not self.task_in_cache("output", [
            hash_base_video_file,
            hash_base_audio_wav,
            burn_subtitles_to_video
        ], {}):
            # Merge new audio + video
            remove_files(video_output_file)
            run_command(
                f"ffmpeg -i {base_video_file} -i {mix_audio_file} -c:v copy -c:a copy -map 0:v -map 1:a -shortest {video_output_file}"
            )

        output = media_out(
            media_file,
            TRANSLATE_AUDIO_TO,
            video_output_name,
            "mkv" if "mkv" in output_type else "mp4",
            file_obj=video_output_file,
            soft_subtitles=soft_subtitles_to_video,
            subtitle_files=output_format_subtitle,
        )
        msg_out = output[0] if isinstance(output, list) else output
        logger.info(f"Done: {msg_out}")

        return output

    def hook_beta_processor(
        self,
        document,
        tgt_lang,
        translate_process,
        ori_lang,
        tts,
        name_final_file,
        custom_voices,
        custom_voices_workers,
        output_type,
        chunk_size,
        width,
        height,
        start_page,
        end_page,
        bcolor,
        is_gui,
        progress
    ):
        prog_disp("Processing pages...", 0.10, is_gui, progress=progress)
        doc_data = doc_to_txtximg_pages(document,  width, height, start_page, end_page, bcolor)
        result_diarize = page_data_to_segments(doc_data, 1700)

        prog_disp("Translating...", 0.20, is_gui, progress=progress)
        result_diarize["segments"] = translate_text(
            result_diarize["segments"],
            tgt_lang,
            translate_process,
            chunk_size=0,
            source=ori_lang,
        )
        chunk_size = (
            chunk_size if chunk_size else determine_chunk_size(tts)
        )
        doc_data = update_page_data(result_diarize, doc_data)

        prog_disp("Text to speech...", 0.30, is_gui, progress=progress)
        result_diarize = page_data_to_segments(doc_data, chunk_size)
        valid_speakers = audio_segmentation_to_voice(
            result_diarize,
            tgt_lang,
            is_gui,
            tts,
        )

        # fix format and set folder output
        audio_files, speakers_list = accelerate_segments(
                result_diarize,
                1.0,
                valid_speakers,
            )

        # custom voice
        if custom_voices:
            prog_disp(
                "Applying customized voices...",
                0.60,
                is_gui,
                progress=progress,
            )
            self.vci(
                audio_files,
                speakers_list,
                overwrite=True,
                parallel_workers=custom_voices_workers,
            )
            self.vci.unload_models()

        # Update time segments and not concat
        result_diarize = fix_timestamps_docs(result_diarize, audio_files)
        final_wav_file = "audio_book.wav"
        remove_files(final_wav_file)

        prog_disp("Creating audio file...", 0.70, is_gui, progress=progress)
        create_translated_audio(
            result_diarize, audio_files, final_wav_file, False
        )

        prog_disp("Creating video file...", 0.80, is_gui, progress=progress)
        video_doc = create_video_from_images(
                doc_data,
                result_diarize
        )

        # Merge video and audio
        prog_disp("Merging...", 0.90, is_gui, progress=progress)
        vid_out = merge_video_and_audio(video_doc, final_wav_file)

        # End
        output = media_out(
            document,
            tgt_lang,
            name_final_file,
            "mkv" if "mkv" in output_type else "mp4",
            file_obj=vid_out,
        )
        logger.info(f"Done: {output}")
        return output

    def multilingual_docs_conversion(
        self,
        string_text="",  # string
        document=None,  # doc path gui
        directory_input="",  # doc path
        origin_language="English (en)",
        target_language="English (en)",
        tts_voice00="en-US-EmmaMultilingualNeural-Female",
        name_final_file="",
        translate_process="google_translator",
        output_type="audio",
        chunk_size=None,
        custom_voices=False,
        custom_voices_workers=1,
        start_page=1,
        end_page=99999,
        width=1280,
        height=720,
        bcolor="dynamic",
        is_gui=False,
        progress=gr.Progress(),
    ):
        if "gpt" in translate_process:
            check_openai_api_key()

        SOURCE_LANGUAGE = LANGUAGES[origin_language]
        if translate_process != "disable_translation":
            TRANSLATE_AUDIO_TO = LANGUAGES[target_language]
        else:
            TRANSLATE_AUDIO_TO = SOURCE_LANGUAGE
            logger.info("No translation")
        if tts_voice00[:2].lower() != TRANSLATE_AUDIO_TO[:2].lower():
            logger.debug(
                "Make sure to select a 'TTS Speaker' suitable for the "
                "translation language to avoid errors with the TTS."
            )

        self.clear_cache(string_text, force=True)

        is_string = False
        if document is None:
            if os.path.exists(directory_input):
                document = directory_input
            else:
                document = string_text
                is_string = True
        document = document if isinstance(document, str) else document.name
        if not document:
            raise Exception("No data found")

        if "videobook" in output_type:
            if not document.lower().endswith(".pdf"):
                raise ValueError(
                    "Videobooks are only compatible with PDF files."
                )

            return self.hook_beta_processor(
                document,
                TRANSLATE_AUDIO_TO,
                translate_process,
                SOURCE_LANGUAGE,
                tts_voice00,
                name_final_file,
                custom_voices,
                custom_voices_workers,
                output_type,
                chunk_size,
                width,
                height,
                start_page,
                end_page,
                bcolor,
                is_gui,
                progress
            )

        # audio_wav = "audio.wav"
        final_wav_file = "audio_book.wav"

        prog_disp("Processing text...", 0.15, is_gui, progress=progress)
        result_file_path, result_text = document_preprocessor(
            document, is_string, start_page, end_page
        )

        if (
            output_type == "book (txt)"
            and translate_process == "disable_translation"
        ):
            return result_file_path

        if "SET_LIMIT" == os.getenv("DEMO"):
            result_text = result_text[:50]
            logger.info(
                "DEMO; Generation is limited to 50 characters to prevent "
                "CPU errors. No limitations with GPU.\n"
            )

        if translate_process != "disable_translation":
            # chunks text for translation
            result_diarize = plain_text_to_segments(result_text, 1700)
            prog_disp("Translating...", 0.30, is_gui, progress=progress)
            # not or iterative with 1700 chars
            result_diarize["segments"] = translate_text(
                result_diarize["segments"],
                TRANSLATE_AUDIO_TO,
                translate_process,
                chunk_size=0,
                source=SOURCE_LANGUAGE,
            )

            txt_file_path, result_text = segments_to_plain_text(result_diarize)

            if output_type == "book (txt)":
                return media_out(
                    result_file_path if is_string else document,
                    TRANSLATE_AUDIO_TO,
                    name_final_file,
                    "txt",
                    file_obj=txt_file_path,
                )

        # (TTS limits) plain text to result_diarize
        chunk_size = (
            chunk_size if chunk_size else determine_chunk_size(tts_voice00)
        )
        result_diarize = plain_text_to_segments(result_text, chunk_size)
        logger.debug(result_diarize)

        prog_disp("Text to speech...", 0.45, is_gui, progress=progress)
        valid_speakers = audio_segmentation_to_voice(
            result_diarize,
            TRANSLATE_AUDIO_TO,
            is_gui,
            tts_voice00,
        )

        # fix format and set folder output
        audio_files, speakers_list = accelerate_segments(
                result_diarize,
                1.0,
                valid_speakers,
            )

        # custom voice
        if custom_voices:
            prog_disp(
                "Applying customized voices...",
                0.80,
                is_gui,
                progress=progress,
            )
            self.vci(
                audio_files,
                speakers_list,
                overwrite=True,
                parallel_workers=custom_voices_workers,
            )
            self.vci.unload_models()

        prog_disp(
            "Creating final audio file...", 0.90, is_gui, progress=progress
        )
        remove_files(final_wav_file)
        create_translated_audio(
            result_diarize, audio_files, final_wav_file, True
        )

        output = media_out(
            result_file_path if is_string else document,
            TRANSLATE_AUDIO_TO,
            name_final_file,
            "mp3" if "mp3" in output_type else (
                "ogg" if "ogg" in output_type else "wav"
            ),
            file_obj=final_wav_file,
        )

        logger.info(f"Done: {output}")

        return output


title = "<center><strong><font size='7'>📽️ MKtranslate 🈷️</font></strong></center>"


def create_gui(theme, logs_in_gui=False):
    with gr.Blocks(theme=theme, title="MKtranslate") as app:
        gr.Markdown(title)
        gr.Markdown(lg_conf["description"])

        with gr.Tab(lg_conf["tab_translate"]):
            with gr.Row():
                with gr.Column():
                    input_data_type = gr.Dropdown(
                        ["SUBMIT VIDEO", "URL", "Find Video Path"],
                        value="SUBMIT VIDEO",
                        label=lg_conf["video_source"],
                    )

                    def swap_visibility(data_type):
                        if data_type == "URL":
                            return (
                                gr.update(visible=False, value=None),
                                gr.update(visible=True, value=""),
                                gr.update(visible=False, value=""),
                            )
                        elif data_type == "SUBMIT VIDEO":
                            return (
                                gr.update(visible=True, value=None),
                                gr.update(visible=False, value=""),
                                gr.update(visible=False, value=""),
                            )
                        elif data_type == "Find Video Path":
                            return (
                                gr.update(visible=False, value=None),
                                gr.update(visible=False, value=""),
                                gr.update(visible=True, value=""),
                            )

                    video_input = gr.File(
                        label="VIDEO",
                        file_count="multiple",
                        type="filepath",
                    )
                    blink_input = gr.Textbox(
                        visible=False,
                        label=lg_conf["link_label"],
                        info=lg_conf["link_info"],
                        placeholder=lg_conf["link_ph"],
                    )
                    directory_input = gr.Textbox(
                        visible=False,
                        label=lg_conf["dir_label"],
                        info=lg_conf["dir_info"],
                        placeholder=lg_conf["dir_ph"],
                    )
                    input_data_type.change(
                        fn=swap_visibility,
                        inputs=input_data_type,
                        outputs=[video_input, blink_input, directory_input],
                    )

                    gr.HTML()

                    SOURCE_LANGUAGE = gr.Dropdown(
                        LANGUAGES_LIST,
                        value=LANGUAGES_LIST[0],
                        label=lg_conf["sl_label"],
                        info=lg_conf["sl_info"],
                    )
                    TRANSLATE_AUDIO_TO = gr.Dropdown(
                        LANGUAGES_LIST[1:],
                        value="English (en)",
                        label=lg_conf["tat_label"],
                        info=lg_conf["tat_info"],
                    )

                    gr.HTML("<hr></h2>")

                    gr.Markdown(lg_conf["num_speakers"])
                    MAX_TTS = 12
                    min_speakers = gr.Slider(
                        1,
                        MAX_TTS,
                        value=1,
                        label=lg_conf["min_sk"],
                        step=1,
                        visible=False,
                    )
                    max_speakers = gr.Slider(
                        1,
                        MAX_TTS,
                        value=2,
                        step=1,
                        label=lg_conf["max_sk"],
                    )
                    gr.Markdown(lg_conf["tts_select"])

                    def submit(value):
                        visibility_dict = {
                            f"tts_voice{i:02d}": gr.update(visible=i < value)
                            for i in range(MAX_TTS)
                        }
                        return [value for value in visibility_dict.values()]

                    shared_tts_voice_list = SoniTr.tts_info.tts_list()
                    default_required_voices = [
                        "en-US-EmmaMultilingualNeural-Female",
                        "en-US-AndrewMultilingualNeural-Male",
                        "en-US-AvaMultilingualNeural-Female",
                        "en-US-BrianMultilingualNeural-Male",
                        "de-DE-SeraphinaMultilingualNeural-Female",
                        "de-DE-FlorianMultilingualNeural-Male",
                        "fr-FR-VivienneMultilingualNeural-Female",
                        "fr-FR-RemyMultilingualNeural-Male",
                        "fr-FR-HenriNeural-Male",
                        "fr-FR-DeniseNeural-Female",
                    ]
                    for rv in default_required_voices:
                        if rv not in shared_tts_voice_list:
                            shared_tts_voice_list.append(rv)

                    tts_voice00 = gr.Dropdown(
                        shared_tts_voice_list,
                        value="en-US-EmmaMultilingualNeural-Female",
                        label=lg_conf["sk1"],
                        visible=True,
                        interactive=True,
                    )
                    tts_voice01 = gr.Dropdown(
                        shared_tts_voice_list,
                        value="en-US-AndrewMultilingualNeural-Male",
                        label=lg_conf["sk2"],
                        visible=True,
                        interactive=True,
                    )
                    tts_voice02 = gr.Dropdown(
                        shared_tts_voice_list,
                        value="en-US-AvaMultilingualNeural-Female",
                        label=lg_conf["sk3"],
                        visible=False,
                        interactive=True,
                    )
                    tts_voice03 = gr.Dropdown(
                        shared_tts_voice_list,
                        value="en-US-BrianMultilingualNeural-Male",
                        label=lg_conf["sk4"],
                        visible=False,
                        interactive=True,
                    )
                    tts_voice04 = gr.Dropdown(
                        shared_tts_voice_list,
                        value="de-DE-SeraphinaMultilingualNeural-Female",
                        label=lg_conf["sk4"],
                        visible=False,
                        interactive=True,
                    )
                    tts_voice05 = gr.Dropdown(
                        shared_tts_voice_list,
                        value="de-DE-FlorianMultilingualNeural-Male",
                        label=lg_conf["sk6"],
                        visible=False,
                        interactive=True,
                    )
                    tts_voice06 = gr.Dropdown(
                        shared_tts_voice_list,
                        value="fr-FR-VivienneMultilingualNeural-Female",
                        label=lg_conf["sk7"],
                        visible=False,
                        interactive=True,
                    )
                    tts_voice07 = gr.Dropdown(
                        shared_tts_voice_list,
                        value="fr-FR-RemyMultilingualNeural-Male",
                        label=lg_conf["sk8"],
                        visible=False,
                        interactive=True,
                    )
                    tts_voice08 = gr.Dropdown(
                        shared_tts_voice_list,
                        value="en-US-EmmaMultilingualNeural-Female",
                        label=lg_conf["sk9"],
                        visible=False,
                        interactive=True,
                    )
                    tts_voice09 = gr.Dropdown(
                        shared_tts_voice_list,
                        value="en-US-AndrewMultilingualNeural-Male",
                        label=lg_conf["sk10"],
                        visible=False,
                        interactive=True,
                    )
                    tts_voice10 = gr.Dropdown(
                        shared_tts_voice_list,
                        value="en-US-EmmaMultilingualNeural-Female",
                        label=lg_conf["sk11"],
                        visible=False,
                        interactive=True,
                    )
                    tts_voice11 = gr.Dropdown(
                        shared_tts_voice_list,
                        value="en-US-AndrewMultilingualNeural-Male",
                        label=lg_conf["sk12"],
                        visible=False,
                        interactive=True,
                    )
                    max_speakers.change(
                        submit,
                        max_speakers,
                        [
                            tts_voice00,
                            tts_voice01,
                            tts_voice02,
                            tts_voice03,
                            tts_voice04,
                            tts_voice05,
                            tts_voice06,
                            tts_voice07,
                            tts_voice08,
                            tts_voice09,
                            tts_voice10,
                            tts_voice11,
                        ],
                    )

                    with gr.Column():
                        with gr.Accordion(
                            lg_conf["vc_title"],
                            open=False,
                        ):
                            gr.Markdown(lg_conf["vc_subtitle"])
                            voice_imitation_gui = gr.Checkbox(
                                False,
                                label=lg_conf["vc_active_label"],
                                info=lg_conf["vc_active_info"],
                            )
                            openvoice_models = ["openvoice", "openvoice_v2"]
                            voice_imitation_method_options = (
                                ["freevc"] + openvoice_models
                                if SoniTr.tts_info.xtts_enabled
                                else openvoice_models
                            )
                            voice_imitation_method_gui = gr.Dropdown(
                                voice_imitation_method_options,
                                value=voice_imitation_method_options[0],
                                label=lg_conf["vc_method_label"],
                                info=lg_conf["vc_method_info"],
                            )
                            voice_imitation_max_segments_gui = gr.Slider(
                                label=lg_conf["vc_segments_label"],
                                info=lg_conf["vc_segments_info"],
                                value=3,
                                step=1,
                                minimum=1,
                                maximum=10,
                                visible=True,
                                interactive=True,
                            )
                            voice_imitation_vocals_dereverb_gui = gr.Checkbox(
                                False,
                                label=lg_conf["vc_dereverb_label"],
                                info=lg_conf["vc_dereverb_info"],
                            )
                            voice_imitation_remove_previous_gui = gr.Checkbox(
                                True,
                                label=lg_conf["vc_remove_label"],
                                info=lg_conf["vc_remove_info"],
                            )

                    if SoniTr.tts_info.xtts_enabled:
                        with gr.Column():
                            with gr.Accordion(
                                lg_conf["xtts_title"],
                                open=False,
                            ):
                                gr.Markdown(lg_conf["xtts_subtitle"])
                                wav_speaker_file = gr.File(
                                    label=lg_conf["xtts_file_label"]
                                )
                                wav_speaker_name = gr.Textbox(
                                    label=lg_conf["xtts_name_label"],
                                    value="",
                                    info=lg_conf["xtts_name_info"],
                                    placeholder="default_name",
                                    lines=1,
                                )
                                wav_speaker_start = gr.Number(
                                    label="Time audio start",
                                    value=0,
                                    visible=False,
                                )
                                wav_speaker_end = gr.Number(
                                    label="Time audio end",
                                    value=0,
                                    visible=False,
                                )
                                wav_speaker_dir = gr.Textbox(
                                    label="Directory save",
                                    value="_XTTS_",
                                    visible=False,
                                )
                                wav_speaker_dereverb = gr.Checkbox(
                                    True,
                                    label=lg_conf["xtts_dereverb_label"],
                                    info=lg_conf["xtts_dereverb_info"]
                                )
                                wav_speaker_output = gr.HTML()
                                create_xtts_wav = gr.Button(
                                    lg_conf["xtts_button"]
                                )
                                gr.Markdown(lg_conf["xtts_footer"])
                    else:
                        wav_speaker_dereverb = gr.Checkbox(
                            False,
                            label=lg_conf["xtts_dereverb_label"],
                            info=lg_conf["xtts_dereverb_info"],
                            visible=False
                        )

                    with gr.Column():
                        with gr.Accordion(
                            lg_conf["extra_setting"], open=False
                        ):
                            audio_accelerate = gr.Slider(
                                label=lg_conf["acc_max_label"],
                                value=1.2,
                                step=0.05,
                                minimum=1.0,
                                maximum=1.5,
                                visible=True,
                                interactive=True,
                                info=lg_conf["acc_max_info"],
                            )
                            acceleration_rate_regulation_gui = gr.Checkbox(
                                True,
                                label=lg_conf["acc_rate_label"],
                                info=lg_conf["acc_rate_info"],
                            )
                            avoid_overlap_gui = gr.Checkbox(
                                True,
                                label=lg_conf["or_label"],
                                info=lg_conf["or_info"],
                            )

                            gr.HTML("<hr></h2>")

                            audio_mix_options = [
                                "Mixing audio with sidechain compression",
                                "Adjusting volumes and mixing audio",
                            ]
                            AUDIO_MIX = gr.Dropdown(
                                audio_mix_options,
                                value=audio_mix_options[1],
                                label=lg_conf["aud_mix_label"],
                                info=lg_conf["aud_mix_info"],
                            )
                            volume_original_mix = gr.Slider(
                                label=lg_conf["vol_ori"],
                                info="for Adjusting volumes and mixing audio",
                                value=0.25,
                                step=0.05,
                                minimum=0.0,
                                maximum=2.50,
                                visible=True,
                                interactive=True,
                            )
                            volume_translated_mix = gr.Slider(
                                label=lg_conf["vol_tra"],
                                info="for Adjusting volumes and mixing audio",
                                value=1.80,
                                step=0.05,
                                minimum=0.0,
                                maximum=2.50,
                                visible=True,
                                interactive=True,
                            )
                            main_voiceless_track = gr.Checkbox(
                                label=lg_conf["voiceless_tk_label"],
                                info=lg_conf["voiceless_tk_info"],
                            )

                            gr.HTML("<hr></h2>")
                            sub_type_options = [
                                "disable",
                                "srt",
                                "vtt",
                                "ass",
                                "txt",
                                "tsv",
                                "json",
                                "aud",
                            ]

                            sub_type_output = gr.Dropdown(
                                sub_type_options,
                                value=sub_type_options[1],
                                label=lg_conf["sub_type"],
                            )
                            soft_subtitles_to_video_gui = gr.Checkbox(
                                label=lg_conf["soft_subs_label"],
                                info=lg_conf["soft_subs_info"],
                            )
                            burn_subtitles_to_video_gui = gr.Checkbox(
                                label=lg_conf["burn_subs_label"],
                                info=lg_conf["burn_subs_info"],
                            )

                            gr.HTML("<hr></h2>")
                            gr.Markdown(lg_conf["whisper_title"])
                            literalize_numbers_gui = gr.Checkbox(
                                True,
                                label=lg_conf["lnum_label"],
                                info=lg_conf["lnum_info"],
                            )
                            vocal_refinement_gui = gr.Checkbox(
                                False,
                                label=lg_conf["scle_label"],
                                info=lg_conf["scle_info"],
                            )
                            segment_duration_limit_gui = gr.Slider(
                                label=lg_conf["sd_limit_label"],
                                info=lg_conf["sd_limit_info"],
                                value=15,
                                step=1,
                                minimum=1,
                                maximum=30,
                            )
                            whisper_model_default = (
                                "large-v3"
                                if SoniTr.device == "cuda"
                                else "medium"
                            )

                            WHISPER_MODEL_SIZE = gr.Dropdown(
                                ASR_MODEL_OPTIONS + find_whisper_models(),
                                value=whisper_model_default,
                                label="Transcription & ASR Model",
                                info="Sélectionnez 'Gemini 3.5 Transcribe' (Cloud Google avec diarisation native intégrée) ou un modèle Whisper local.",
                                allow_custom_value=True,
                            )
                            com_t_opt, com_t_default = (
                                [COMPUTE_TYPE_GPU, "float16"]
                                if SoniTr.device == "cuda"
                                else [COMPUTE_TYPE_CPU, "float32"]
                            )
                            compute_type = gr.Dropdown(
                                com_t_opt,
                                value=com_t_default,
                                label=lg_conf["ctype_label"],
                                info=lg_conf["ctype_info"],
                            )
                            batch_size = gr.Slider(
                                minimum=1,
                                maximum=32,
                                value=8,
                                label=lg_conf["batchz_label"],
                                info=lg_conf["batchz_info"],
                                step=1,
                            )
                            input_srt = gr.File(
                                label=lg_conf["srt_file_label"],
                                file_types=[".srt", ".ass", ".vtt"],
                                height=130,
                            )

                            gr.HTML("<hr></h2>")
                            text_segmentation_options = [
                                "sentence",
                                "word",
                                "character"
                            ]
                            text_segmentation_scale_gui = gr.Dropdown(
                                text_segmentation_options,
                                value=text_segmentation_options[0],
                                label=lg_conf["tsscale_label"],
                                info=lg_conf["tsscale_info"],
                            )
                            divide_text_segments_by_gui = gr.Textbox(
                                label=lg_conf["divide_text_label"],
                                value="",
                                info=lg_conf["divide_text_info"],
                            )

                            gr.HTML("<hr></h2>")
                            pyannote_models_list = list(
                                diarization_models.keys()
                            )
                            diarization_process_dropdown = gr.Dropdown(
                                pyannote_models_list,
                                value="pyannote_3.1" if "pyannote_3.1" in pyannote_models_list else pyannote_models_list[0],
                                label=lg_conf["diarization_label"],
                            )
                            translate_process_dropdown = gr.Dropdown(
                                TRANSLATION_PROCESS_OPTIONS,
                                value=TRANSLATION_PROCESS_OPTIONS[0],
                                label=lg_conf["tr_process_label"],
                            )

                            gr.HTML("<hr></h2>")
                            main_output_type = gr.Dropdown(
                                OUTPUT_TYPE_OPTIONS,
                                value=OUTPUT_TYPE_OPTIONS[0],
                                label=lg_conf["out_type_label"],
                            )
                            VIDEO_OUTPUT_NAME = gr.Textbox(
                                label=lg_conf["out_name_label"],
                                value="",
                                info=lg_conf["out_name_info"],
                            )
                            play_sound_gui = gr.Checkbox(
                                True,
                                label=lg_conf["task_sound_label"],
                                info=lg_conf["task_sound_info"],
                            )
                            enable_cache_gui = gr.Checkbox(
                                True,
                                label=lg_conf["cache_label"],
                                info=lg_conf["cache_info"],
                            )
                            enable_cache_gui = gr.Checkbox(
                                True,
                                label=lg_conf["cache_label"],
                                info=lg_conf["cache_info"],
                            )
                            auto_detect_gender_gui = gr.Checkbox(
                                False,
                                label="Auto-Detect Voice Gender",
                                info="Détecte automatiquement le genre de chaque voix et lui attribue la voix par défaut sélectionnée ci-dessous."
                            )
                            auto_emotion_fish_gui = gr.Checkbox(
                                False,
                                label="Auto-Emotion (Fish Audio)",
                                info="Insère automatiquement des balises d'émotions expressives ([laughing], [whisper], [angry], etc.) lors de la traduction pour Fish Audio."
                            )
                            default_male_voice_gui = gr.Dropdown(
                                choices=shared_tts_voice_list,
                                value="fr-FR-HenriNeural-Male",
                                label="Default Male Voice (Auto-Detect)",
                                info="Voix masculine par défaut à utiliser lors de la détection automatique.",
                                interactive=True
                            )
                            default_female_voice_gui = gr.Dropdown(
                                choices=shared_tts_voice_list,
                                value="fr-FR-DeniseNeural-Female",
                                label="Default Female Voice (Auto-Detect)",
                                info="Voix féminine par défaut à utiliser lors de la détection automatique.",
                                interactive=True
                            )
                            gemini_tts_model_gui = gr.Dropdown(
                                choices=["gemini-2.5-flash-preview-tts", "gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts", "gemini-2.5-pro-preview-tts"],
                                value="gemini-2.5-flash-preview-tts",
                                label="Gemini TTS Model Variant",
                                info="Variante du modèle Google Gemini TTS (2.5 Flash Preview recommandé pour Free Tier).",
                                interactive=True
                            )
                            custom_cloning_engine_gui = gr.Dropdown(
                                choices=["OmniVoice", "Fish Audio S2-Pro (FP16)", "ChatterBox Multilingual", "F5-TTS"],
                                value="OmniVoice",
                                label="Custom Cloning Engine",
                                info="Moteur de clonage pour 'Custom/'. Avec une clé FISH_API_KEY, Fish Audio utilise automatiquement S3-Pro Free API sinon S2-Pro local.",
                                interactive=True
                            )
                            
                            PREVIEW = gr.Checkbox(
                                label="Preview", info=lg_conf["preview_info"]
                            )
                            is_gui_dummy_check = gr.Checkbox(
                                True, visible=False
                            )


                with gr.Column(variant="compact"):
                    edit_sub_check = gr.Checkbox(
                        label=lg_conf["edit_sub_label"],
                        info=lg_conf["edit_sub_info"],
                    )
                    dummy_false_check = gr.Checkbox(
                        False,
                        visible=False,
                    )

                    def visible_component_subs(input_bool):
                        if input_bool:
                            return gr.update(visible=True), gr.update(
                                visible=True
                            )
                        else:
                            return gr.update(visible=False), gr.update(
                                visible=False
                            )

                    subs_button = gr.Button(
                        lg_conf["button_subs"],
                        variant="primary",
                        visible=False,
                    )
                    subs_edit_space = gr.Textbox(
                        visible=False,
                        lines=10,
                        label=lg_conf["editor_sub_label"],
                        info=lg_conf["editor_sub_info"],
                        placeholder=lg_conf["editor_sub_ph"],
                    )
                    edit_sub_check.change(
                        visible_component_subs,
                        [edit_sub_check],
                        [subs_button, subs_edit_space],
                    )

                    with gr.Row():
                        video_button = gr.Button(
                            lg_conf["button_translate"],
                            variant="primary",
                        )
                    with gr.Row():
                        video_output = gr.File(
                            label=lg_conf["output_result_label"],
                            file_count="multiple",
                            interactive=False,

                        )  # gr.Video()

                    gr.HTML("<hr></h2>")

                    if (
                        os.getenv("YOUR_HF_TOKEN") is None
                        or os.getenv("YOUR_HF_TOKEN") == ""
                    ):
                        HFKEY = gr.Textbox(
                            visible=True,
                            label="HF Token",
                            info=lg_conf["ht_token_info"],
                            placeholder=lg_conf["ht_token_ph"],
                        )
                    else:
                        HFKEY = gr.Textbox(
                            visible=False,
                            label="HF Token",
                            info=lg_conf["ht_token_info"],
                            placeholder=lg_conf["ht_token_ph"],
                        )

                    if os.path.exists("./assets/Video_main.mp4"):
                        gr.Examples(
                            examples=[
                                [
                                    ["./assets/Video_main.mp4"],
                                    "",
                                    "",
                                    "",
                                    False,
                                    whisper_model_default,
                                    4,
                                    com_t_default,
                                    "Spanish (es)",
                                    "English (en)",
                                    1,
                                    2,
                                    "en-CA-ClaraNeural-Female",
                                    "en-AU-WilliamNeural-Male",
                                ],
                            ],  # no update
                            fn=SoniTr.batch_multilingual_media_conversion,
                            inputs=[
                                video_input,
                                blink_input,
                                directory_input,
                                HFKEY,
                                PREVIEW,
                                WHISPER_MODEL_SIZE,
                                batch_size,
                                compute_type,
                                SOURCE_LANGUAGE,
                                TRANSLATE_AUDIO_TO,
                                min_speakers,
                                max_speakers,
                                tts_voice00,
                                tts_voice01,
                            ],
                            outputs=[video_output],
                            cache_examples=False,
                        )

        # ==============================================================================
        # ⚡ ONGLET FASTDUB (STUDIO DE DOUBLAGE RYTHMIQUE FLASH)
        # ==============================================================================
        with gr.Tab("⚡ FastDub"):
            gr.Markdown(
                """
                ### ⚡ FastDub — Studio de Doublage Flash & Rythmique
                *Doublez vos vidéos YouTube, pranks et dialogues en 3 étapes ultra-rapides, avec synchronisation parfaite et gestion expressive des émotions.*
                """
            )
            with gr.Row():
                with gr.Column(scale=1):
                    fastdub_media_input = gr.File(label="1. Fichier Vidéo ou Audio Source (MP4, MKV, MP3, WAV...)", type="filepath")
                with gr.Column(scale=1):
                    with gr.Row():
                        fastdub_asr_model = gr.Dropdown(
                            ["large-v3", "large-v2", "medium", "small", "base", "Gemini 3.5 Transcribe"],
                            value="large-v3",
                            label="Moteur de transcription (Whisper)"
                        )
                        fastdub_src_lang = gr.Dropdown(
                            ["English (en)", "French (fr)", "Spanish (es)", "Chinese (zh)", "Auto"],
                            value="English (en)",
                            label="Langue d'origine"
                        )
                    with gr.Row():
                        btn_fastdub_all_in_one = gr.Button("🚀 Doublage Automatique Complet (1-Clic)", variant="primary", scale=2)
                        btn_fastdub_transcribe = gr.Button("⚡ 1. Extraire les dialogues uniquement", variant="secondary", scale=1)
                    fastdub_status_asr = gr.Markdown("")

            gr.HTML("<hr style='margin: 15px 0;'>")

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("#### 📝 1. Transcription brute (SRT)")
                    fastdub_srt_box = gr.Textbox(
                        label="Script original horodaté (Anglais / extrait vidéo)",
                        placeholder="1\n00:00:00,249 --> 00:00:01,171\nDamn, you look amazing.\n\n2\n00:00:01,732 --> 00:00:02,394\nWhat's your name?",
                        lines=14,
                        max_lines=25
                    )
                    with gr.Row():
                        btn_fastdub_adapt_gemini = gr.Button("⚡ 2. Adapter en Français ➡️", variant="primary")
                        fastdub_gemini_model = gr.Dropdown(
                            ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-3.5-flash-lite"],
                            value="gemini-2.5-flash",
                            label="Modèle d'adaptation"
                        )

                with gr.Column(scale=1):
                    gr.Markdown("#### 🇫🇷 2. Script Français de Référence (Éditable)")
                    fastdub_fr_script_box = gr.Textbox(
                        label="Script français adapté (Édite et retouche facilement ici)",
                        placeholder="1\n00:00:00,249 --> 00:00:01,171\nSpeaker 1: [charmeur] Waouh, t'es magnifique.\n\n2\n00:00:01,732 --> 00:00:02,394\nSpeaker 2: [froide] Qu'est-ce que tu me veux ?",
                        lines=14,
                        max_lines=25
                    )
                    with gr.Row():
                        fastdub_target_lang = gr.Dropdown(
                            [
                                "Français (fr)",
                                "Espagnol (es)",
                                "Anglais (en)",
                                "Portugais (pt)",
                                "Italien (it)",
                                "Allemand (de)",
                                "Russe (ru)",
                                "Arabe (ar)",
                                "Japonais (ja)"
                            ],
                            value="Français (fr)",
                            label="Langue cible du doublage"
                        )
                        btn_fastdub_translate_target = gr.Button("🌍 3. Valider / Traduire ➡️", variant="secondary")

                with gr.Column(scale=1):
                    gr.Markdown("#### 🌐 3. Script Doublage Final (TTS)")
                    fastdub_final_script_box = gr.Textbox(
                        label="Script doublage avec voix & émotions (Speaker 1/2)",
                        placeholder="Le script final pour la synthèse vocale s'affichera ici (avec Speaker 1/2 et balises d'émotion).",
                        lines=14,
                        max_lines=25
                    )

                with gr.Column(scale=1):
                    gr.Markdown("#### 📄 4. Sous-titres YouTube (SRT Propre)")
                    fastdub_clean_srt_box = gr.Textbox(
                        label="SRT officiel pour YouTube (Numérotation + Horodatage + Texte pur)",
                        placeholder="1\n00:00:00,249 --> 00:00:01,171\nWaouh, t'es magnifique.\n\n2\n00:00:01,732 --> 00:00:02,394\nQu'est-ce que tu me veux ?",
                        lines=14,
                        max_lines=25
                    )
                    with gr.Row():
                        btn_fastdub_clean_srt = gr.Button("🪄 4. Extraire SRT Propre ➡️", variant="secondary")
                        file_fastdub_clean_srt = gr.File(label="Télécharger le fichier .SRT", visible=False)

            gr.HTML("<hr style='margin: 15px 0;'>")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### 🎙️ Attribution des voix & Réglages")
                    from soni_translate.fastdub import get_fastdub_voices
                    fastdub_voices_list = get_fastdub_voices()
                    default_v1 = "fr-FR-HenriNeural (Edge-TTS Homme)" if "fr-FR-HenriNeural (Edge-TTS Homme)" in fastdub_voices_list else ("ref_homme_fr" if "ref_homme_fr" in fastdub_voices_list else fastdub_voices_list[0])
                    default_v2 = "fr-FR-DeniseNeural (Edge-TTS Femme)" if "fr-FR-DeniseNeural (Edge-TTS Femme)" in fastdub_voices_list else ("ref_femme_fr" if "ref_femme_fr" in fastdub_voices_list else (fastdub_voices_list[1] if len(fastdub_voices_list) > 1 else fastdub_voices_list[0]))

                    with gr.Row():
                        fastdub_spk1_voice = gr.Dropdown(fastdub_voices_list, value=default_v1, label="Speaker 1 (Homme)")
                        fastdub_spk2_voice = gr.Dropdown(fastdub_voices_list, value=default_v2, label="Speaker 2 (Femme)")
                    
                    with gr.Row():
                        fastdub_tts_engine = gr.Dropdown(
                            ["fish_audio", "omnivoice", "gemini", "chatterbox", "edge_tts"],
                            value="fish_audio",
                            label="Moteur TTS",
                            info="OmniVoice & Chatterbox tournent en local sur T4. Gemini TTS regroupe par lots Multi-Speaker pour préserver le quota gratuit."
                        )
                        fastdub_voiceless_track = gr.Checkbox(
                            value=True,
                            label="Piste sans voix (IA UVR)",
                            info="Supprime 100% des voix originales (UVR-MDX-Net) et préserve les musiques et bruitages de fond."
                        )
                        fastdub_voice_volume = gr.Slider(
                            minimum=0.5,
                            maximum=2.5,
                            step=0.05,
                            value=1.35,
                            label="Volume des voix doublées",
                            info="Multiplicateur de volume des voix IA (OmniVoice / Fish Audio / Chatterbox / Gemini) pour ressortir au-dessus de la musique."
                        )

                    with gr.Row():
                        fastdub_gemini_keys = gr.Textbox(
                            label="🔑 Clés API Gemini (Multi-clés séparées par virgule — optionnel)",
                            placeholder="AIzaSy..., AIzaSy... (vide = clés Colab)",
                            value="",
                            lines=1,
                            info="Plusieurs clés Google AI Studio séparées par virgules pour rotation automatique."
                        )
                        fastdub_fish_api_key = gr.Textbox(
                            label="🐟 Clé API Fish Audio (Active S3-Pro Free API — optionnel)",
                            placeholder="Collez votre clé Fish Audio (vide = S2-Pro local)",
                            value="",
                            lines=1,
                            info="Si renseignée : utilise directement Fish Audio S3-Pro Free via API. Si vide : utilise S2-Pro en local."
                        )

                    btn_fastdub_render = gr.Button("🎬 4. Générer le Doublage & le Média Final 🚀", variant="primary")
                    fastdub_status_render = gr.Markdown("")

                with gr.Column():
                    fastdub_video_output = gr.Video(label="Vidéo finale FastDub")
                    fastdub_audio_output = gr.Audio(label="Audio final FastDub (si source audio)", type="filepath")
                    fastdub_srt_output = gr.File(label="Sous-titres YouTube (.srt officiel)", visible=False)

            # Connexion des callbacks FastDub
            def _apply_fastdub_gemini_keys(keys_input):
                """Injecte et fusionne les clés Gemini saisies dans l'interface (multi-clés séparées par virgule)."""
                raw = (keys_input or "").strip()
                if not raw:
                    return
                ui_keys = [k.strip() for k in re.split(r'[,;\s]+', raw) if k.strip()]
                if not ui_keys:
                    return
                existing_raw = os.environ.get("GOOGLE_API_KEY", "") or os.environ.get("GEMINI_API_KEY", "")
                existing_keys = [k.strip() for k in re.split(r'[,;\s]+', existing_raw) if k.strip()]
                merged = []
                for k in ui_keys + existing_keys:
                    if k and k not in merged:
                        merged.append(k)
                os.environ["GOOGLE_API_KEY"] = ",".join(merged)
                try:
                    import soni_translate.tts_providers.gemini_tts as _gtts_mod
                    for k in ui_keys:
                        _gtts_mod._DAILY_EXHAUSTED = {c for c in _gtts_mod._DAILY_EXHAUSTED if c[0] != k}
                        _gtts_mod._COOLDOWN_UNTIL = {c: v for c, v in _gtts_mod._COOLDOWN_UNTIL.items() if c[0] != k}
                except Exception:
                    pass
                logger.info(f"FastDub Gemini Multi-Clés : {len(merged)} clé(s) API active(s) en rotation.")

            def _apply_fastdub_fish_key(fish_key_input):
                """Injecte dynamiquement la clé API Fish Audio (active S3-Pro Free API)."""
                raw = (fish_key_input or "").strip()
                if not raw:
                    return
                ui_keys = [k.strip() for k in re.split(r'[,;\s]+', raw) if k.strip()]
                if not ui_keys:
                    return
                os.environ["FISH_API_KEY"] = ",".join(ui_keys)
                try:
                    import soni_translate.tts_providers.fish_audio as _fa_mod
                    _fa_mod._FISH_DEAD_CLOUD_COMBOS = {c for c in _fa_mod._FISH_DEAD_CLOUD_COMBOS if c[0] not in ui_keys}
                except Exception:
                    pass
                logger.info(f"FastDub Fish Audio : Clé API active ({len(ui_keys)} clé(s)) -> Passage sur S3-Pro Free API !")

            def run_fastdub_transcribe(media_path, asr_model, src_lang, gemini_keys="", progress=gr.Progress()):
                _apply_fastdub_gemini_keys(gemini_keys)
                if not media_path:
                    raise gr.Error("Veuillez d'abord fournir une vidéo ou un fichier audio.")
                if isinstance(media_path, list):
                    media_path = media_path[0]
                vpath = media_path if isinstance(media_path, str) else getattr(media_path, "name", str(media_path))
                from soni_translate.fastdub import transcribe_media_to_srt
                clean_lang = "en"
                sl = str(src_lang).lower()
                if "fr" in sl: clean_lang = "fr"
                elif "es" in sl: clean_lang = "es"
                elif "zh" in sl or "chin" in sl: clean_lang = "zh"
                elif "auto" in sl: clean_lang = "auto"
                
                progress(0.1, desc="Extraction audio et transcription Whisper...")
                srt_res = transcribe_media_to_srt(vpath, asr_model=asr_model, source_lang=clean_lang)
                nb_seg = len(re.findall(r'\d{1,2}:\d{2}:\d{2}', srt_res))
                logger.info(f"FastDub ASR : ✅ Étape 1/3 terminée avec succès ({nb_seg} dialogues extraits) !")
                logger.info("FastDub ASR : 👉 Le texte brut a été copié dans la boîte '1. Transcription brute (SRT)'.")
                logger.info("FastDub ASR : 👉 Étape suivante : Cliquez maintenant sur le bouton '⚡ 2. Adapter en Français ➡️' !")
                return srt_res, f"✅ **Étape 1 terminée avec succès ({nb_seg} dialogues extraits) !**\n\n👉 **Cliquez maintenant sur '⚡ 2. Adapter en Français ➡️'** juste ci-dessous pour adapter les dialogues."

            def run_fastdub_all_in_one(
                media_path, asr_model, src_lang, gemini_model, target_lang,
                spk1_voice, spk2_voice, tts_engine, voiceless_track, voice_volume=1.35,
                gemini_keys="", fish_api_key_ui="", progress=gr.Progress()
            ):
                _apply_fastdub_gemini_keys(gemini_keys)
                _apply_fastdub_fish_key(fish_api_key_ui)
                if not media_path:
                    raise gr.Error("Veuillez d'abord fournir une vidéo ou un fichier audio.")
                if isinstance(media_path, list):
                    media_path = media_path[0]
                vpath = media_path if isinstance(media_path, str) else getattr(media_path, "name", str(media_path))

                from soni_translate.fastdub import (
                    transcribe_media_to_srt,
                    adapt_script_gemini,
                    translate_dubbing_script,
                    render_fastdub_video,
                    clean_script_to_pure_srt
                )

                # Étape 1 : Transcription Whisper
                progress(0.05, desc="[1/3] Extraction audio et transcription Whisper...")
                clean_lang = "en"
                sl = str(src_lang).lower()
                if "fr" in sl: clean_lang = "fr"
                elif "es" in sl: clean_lang = "es"
                elif "zh" in sl or "chin" in sl: clean_lang = "zh"
                elif "auto" in sl: clean_lang = "auto"
                srt_text = transcribe_media_to_srt(vpath, asr_model=asr_model, source_lang=clean_lang)
                if not srt_text or not srt_text.strip():
                    raise gr.Error("La transcription n'a produit aucun texte.")

                # Étape 2 : Adaptation Gemini
                progress(0.35, desc="[2/3] Adaptation intelligente des dialogues en français...")
                adapted_fr = adapt_script_gemini(srt_text, model_name=gemini_model)
                final_script = adapted_fr
                if "fr" not in str(target_lang).lower() and "français" not in str(target_lang).lower():
                    progress(0.45, desc=f"[2/3] Traduction vers {target_lang}...")
                    final_script = translate_dubbing_script(adapted_fr, target_lang=target_lang, model_name=gemini_model)

                # Étape 3 : Synthèse vocale & rendu média final
                progress(0.50, desc="[3/3] Rendu du doublage et mixage audio/vidéo...")
                out_media = render_fastdub_video(
                    media_path=vpath,
                    script_text=final_script,
                    speaker1_voice=spk1_voice,
                    speaker2_voice=spk2_voice,
                    tts_engine=tts_engine,
                    target_lang=target_lang,
                    voiceless_track=bool(voiceless_track),
                    voice_volume=float(voice_volume) if voice_volume else 1.35,
                    progress=progress
                )

                is_vid = str(out_media).lower().endswith((".mp4", ".mkv", ".mov", ".avi", ".webm"))
                base_name = os.path.splitext(os.path.basename(vpath))[0]
                clean_srt_content = clean_script_to_pure_srt(final_script)
                out_dir = "outputs"
                os.makedirs(out_dir, exist_ok=True)
                final_srt_path = os.path.join(out_dir, f"{base_name}_youtube_subtitles.srt")
                with open(final_srt_path, "w", encoding="utf-8") as f:
                    f.write(clean_srt_content)

                stat = "🎉 **Doublage Automatique Complet terminé avec succès !** Média final disponible ci-dessous."
                return (
                    srt_text,
                    adapted_fr,
                    final_script,
                    out_media if is_vid else None,
                    out_media if not is_vid else None,
                    gr.update(value=final_srt_path, visible=True),
                    stat
                )

            def run_fastdub_adapt(srt_text, model_name, target_lang, gemini_keys="", progress=gr.Progress()):
                _apply_fastdub_gemini_keys(gemini_keys)
                if not srt_text or not srt_text.strip():
                    raise gr.Error("Le script SRT est vide. Veuillez transcrire une vidéo ou coller un script SRT.")
                from soni_translate.fastdub import adapt_script_gemini
                progress(0.2, desc="Adaptation Gemini en français...")
                adapted_fr = adapt_script_gemini(srt_text, model_name=model_name)
                
                # Si la langue cible choisie est le français, on copie directement vers la boîte 3 sans appel API supplémentaire
                if "fr" in str(target_lang).lower() or "français" in str(target_lang).lower():
                    return adapted_fr, adapted_fr
                return adapted_fr, ""

            def run_extract_clean_srt(final_script, fr_script, clean_box):
                source = (final_script or "").strip()
                if not source:
                    source = (clean_box or "").strip()
                if not source:
                    source = (fr_script or "").strip()
                if not source:
                    raise gr.Error("Aucun texte à convertir. Collez ou générez un script d'abord.")
                from soni_translate.fastdub import clean_script_to_pure_srt
                cleaned_srt = clean_script_to_pure_srt(source)
                out_dir = "outputs"
                os.makedirs(out_dir, exist_ok=True)
                srt_path = os.path.join(out_dir, "sous_titres_youtube.srt")
                with open(srt_path, "w", encoding="utf-8") as f:
                    f.write(cleaned_srt)
                return cleaned_srt, gr.update(value=srt_path, visible=True)

            def run_fastdub_translate(fr_script, target_lang, model_name, gemini_keys="", progress=gr.Progress()):
                _apply_fastdub_gemini_keys(gemini_keys)
                if not fr_script or not fr_script.strip():
                    raise gr.Error("Le script français de référence est vide. Cliquez d'abord sur 'Adapter en Français' ou saisissez votre texte.")
                from soni_translate.fastdub import translate_dubbing_script, clean_script_to_pure_srt
                progress(0.3, desc=f"Traduction & adaptation locale vers {target_lang}...")
                translated = translate_dubbing_script(fr_script, target_lang=target_lang, model_name=model_name)
                cleaned_srt = clean_script_to_pure_srt(translated)
                out_dir = "outputs"
                os.makedirs(out_dir, exist_ok=True)
                srt_path = os.path.join(out_dir, "sous_titres_youtube.srt")
                with open(srt_path, "w", encoding="utf-8") as f:
                    f.write(cleaned_srt)
                return translated, cleaned_srt, gr.update(value=srt_path, visible=True)

            def run_fastdub_render(media_path, script_text, fr_script_text, clean_script_text, raw_srt_text, spk1_voice, spk2_voice, tts_engine, target_lang, voiceless_track, voice_volume=1.35, gemini_keys="", fish_api_key_ui="", progress=gr.Progress()):
                _apply_fastdub_gemini_keys(gemini_keys)
                _apply_fastdub_fish_key(fish_api_key_ui)
                if not media_path:
                    raise gr.Error("Fichier vidéo ou audio source manquant.")
                active_script = (script_text or "").strip()
                if not active_script:
                    active_script = (clean_script_text or "").strip()
                if not active_script:
                    active_script = (fr_script_text or "").strip()
                if not active_script:
                    active_script = (raw_srt_text or "").strip()
                if not active_script:
                    raise gr.Error("Le script de doublage est vide. Veuillez coller votre script dans une des boîtes avant de lancer le rendu.")
                script_text = active_script
                if isinstance(media_path, list):
                    media_path = media_path[0]
                vpath = media_path if isinstance(media_path, str) else getattr(media_path, "name", str(media_path))
                from soni_translate.fastdub import render_fastdub_video, clean_script_to_pure_srt
                out_media = render_fastdub_video(
                    media_path=vpath,
                    script_text=script_text,
                    speaker1_voice=spk1_voice,
                    speaker2_voice=spk2_voice,
                    tts_engine=tts_engine,
                    target_lang=target_lang,
                    voiceless_track=bool(voiceless_track),
                    voice_volume=float(voice_volume) if voice_volume else 1.35,
                    progress=progress
                )
                is_vid = str(out_media).lower().endswith((".mp4", ".mkv", ".mov", ".avi", ".webm"))
                
                base_name = os.path.splitext(os.path.basename(vpath))[0]
                clean_srt_content = clean_script_to_pure_srt(script_text)
                out_dir = "outputs"
                os.makedirs(out_dir, exist_ok=True)
                final_srt_path = os.path.join(out_dir, f"{base_name}_youtube_subtitles.srt")
                with open(final_srt_path, "w", encoding="utf-8") as f:
                    f.write(clean_srt_content)

                return (out_media if is_vid else None), (out_media if not is_vid else None), gr.update(value=final_srt_path, visible=True), "🎉 **Doublage FastDub terminé avec succès !**"

            btn_fastdub_all_in_one.click(
                fn=run_fastdub_all_in_one,
                inputs=[
                    fastdub_media_input,
                    fastdub_asr_model,
                    fastdub_src_lang,
                    fastdub_gemini_model,
                    fastdub_target_lang,
                    fastdub_spk1_voice,
                    fastdub_spk2_voice,
                    fastdub_tts_engine,
                    fastdub_voiceless_track,
                    fastdub_voice_volume,
                    fastdub_gemini_keys,
                    fastdub_fish_api_key
                ],
                outputs=[
                    fastdub_srt_box,
                    fastdub_fr_script_box,
                    fastdub_final_script_box,
                    fastdub_video_output,
                    fastdub_audio_output,
                    fastdub_srt_output,
                    fastdub_status_render
                ]
            )

            btn_fastdub_transcribe.click(
                fn=run_fastdub_transcribe,
                inputs=[fastdub_media_input, fastdub_asr_model, fastdub_src_lang, fastdub_gemini_keys],
                outputs=[fastdub_srt_box, fastdub_status_asr]
            )

            btn_fastdub_adapt_gemini.click(
                fn=run_fastdub_adapt,
                inputs=[fastdub_srt_box, fastdub_gemini_model, fastdub_target_lang, fastdub_gemini_keys],
                outputs=[fastdub_fr_script_box, fastdub_final_script_box]
            )

            btn_fastdub_translate_target.click(
                fn=run_fastdub_translate,
                inputs=[fastdub_fr_script_box, fastdub_target_lang, fastdub_gemini_model, fastdub_gemini_keys],
                outputs=[fastdub_final_script_box, fastdub_clean_srt_box, file_fastdub_clean_srt]
            )

            btn_fastdub_clean_srt.click(
                fn=run_extract_clean_srt,
                inputs=[fastdub_final_script_box, fastdub_fr_script_box, fastdub_clean_srt_box],
                outputs=[fastdub_clean_srt_box, file_fastdub_clean_srt]
            )

            btn_fastdub_render.click(
                fn=run_fastdub_render,
                inputs=[
                    fastdub_media_input,
                    fastdub_final_script_box,
                    fastdub_fr_script_box,
                    fastdub_clean_srt_box,
                    fastdub_srt_box,
                    fastdub_spk1_voice,
                    fastdub_spk2_voice,
                    fastdub_tts_engine,
                    fastdub_target_lang,
                    fastdub_voiceless_track,
                    fastdub_voice_volume,
                    fastdub_gemini_keys,
                    fastdub_fish_api_key
                ],
                outputs=[fastdub_video_output, fastdub_audio_output, fastdub_srt_output, fastdub_status_render]
            )

        with gr.Tab(lg_conf["tab_docs"]):
            with gr.Column():
                with gr.Accordion("Docs", open=True):
                    with gr.Column(variant="compact"):
                        with gr.Column():
                            input_doc_type = gr.Dropdown(
                                [
                                    "WRITE TEXT",
                                    "SUBMIT DOCUMENT",
                                    "Find Document Path",
                                ],
                                value="SUBMIT DOCUMENT",
                                label=lg_conf["docs_input_label"],
                                info=lg_conf["docs_input_info"],
                            )

                            def swap_visibility(data_type):
                                if data_type == "WRITE TEXT":
                                    return (
                                        gr.update(visible=True, value=""),
                                        gr.update(visible=False, value=None),
                                        gr.update(visible=False, value=""),
                                    )
                                elif data_type == "SUBMIT DOCUMENT":
                                    return (
                                        gr.update(visible=False, value=""),
                                        gr.update(visible=True, value=None),
                                        gr.update(visible=False, value=""),
                                    )
                                elif data_type == "Find Document Path":
                                    return (
                                        gr.update(visible=False, value=""),
                                        gr.update(visible=False, value=None),
                                        gr.update(visible=True, value=""),
                                    )

                            text_docs = gr.Textbox(
                                label="Text",
                                value="This is an example",
                                info="Write a text",
                                placeholder="...",
                                lines=5,
                                visible=False,
                            )
                            input_docs = gr.File(
                                label="Document", visible=True
                            )
                            directory_input_docs = gr.Textbox(
                                visible=False,
                                label="Document Path",
                                info="Example: /home/my_doc.pdf",
                                placeholder="Path goes here...",
                            )
                            input_doc_type.change(
                                fn=swap_visibility,
                                inputs=input_doc_type,
                                outputs=[
                                    text_docs,
                                    input_docs,
                                    directory_input_docs,
                                ],
                            )

                            gr.HTML()

                            tts_documents = gr.Dropdown(
                                list(
                                    filter(
                                        lambda x: x != "_XTTS_/AUTOMATIC.wav",
                                        SoniTr.tts_info.tts_list(),
                                    )
                                ),
                                value="en-US-EmmaMultilingualNeural-Female",
                                label="TTS",
                                visible=True,
                                interactive=True,
                            )

                            gr.HTML()

                            docs_SOURCE_LANGUAGE = gr.Dropdown(
                                LANGUAGES_LIST[1:],
                                value="English (en)",
                                label=lg_conf["sl_label"],
                                info=lg_conf["docs_source_info"],
                            )
                            docs_TRANSLATE_TO = gr.Dropdown(
                                LANGUAGES_LIST[1:],
                                value="English (en)",
                                label=lg_conf["tat_label"],
                                info=lg_conf["tat_info"],
                            )

                            with gr.Column():
                                with gr.Accordion(
                                    lg_conf["extra_setting"], open=False
                                ):
                                    docs_translate_process_dropdown = gr.Dropdown(
                                        DOCS_TRANSLATION_PROCESS_OPTIONS,
                                        value=DOCS_TRANSLATION_PROCESS_OPTIONS[
                                            0
                                        ],
                                        label="Translation process",
                                    )

                                    gr.HTML("<hr></h2>")

                                    docs_output_type = gr.Dropdown(
                                        DOCS_OUTPUT_TYPE_OPTIONS,
                                        value=DOCS_OUTPUT_TYPE_OPTIONS[2],
                                        label="Output type",
                                    )
                                    docs_OUTPUT_NAME = gr.Textbox(
                                        label="Final file name",
                                        value="",
                                        info=lg_conf["out_name_info"],
                                    )
                                    docs_chunk_size = gr.Number(
                                        label=lg_conf["chunk_size_label"],
                                        value=0,
                                        visible=True,
                                        interactive=True,
                                        info=lg_conf["chunk_size_info"],
                                    )
                                    gr.HTML("<hr></h2>")
                                    start_page_gui = gr.Number(
                                        step=1,
                                        value=1,
                                        minimum=1,
                                        maximum=99999,
                                        label="Start page",
                                    )
                                    end_page_gui = gr.Number(
                                        step=1,
                                        value=99999,
                                        minimum=1,
                                        maximum=99999,
                                        label="End page",
                                    )
                                    gr.HTML("<hr>Videobook config</h2>")
                                    videobook_width_gui = gr.Number(
                                        step=1,
                                        value=1280,
                                        minimum=100,
                                        maximum=4096,
                                        label="Width",
                                    )
                                    videobook_height_gui = gr.Number(
                                        step=1,
                                        value=720,
                                        minimum=100,
                                        maximum=4096,
                                        label="Height",
                                    )
                                    videobook_bcolor_gui = gr.Dropdown(
                                        BORDER_COLORS,
                                        value=BORDER_COLORS[0],
                                        label="Border color",
                                    )
                                    docs_dummy_check = gr.Checkbox(
                                        True, visible=False
                                    )

                            with gr.Row():
                                docs_button = gr.Button(
                                    lg_conf["docs_button"],
                                    variant="primary",
                                )
                            with gr.Row():
                                docs_output = gr.File(
                                    label="Result",
                                    interactive=False,
                                )

        with gr.Tab("Custom voice R.V.C. (Optional)"):

            with gr.Column():
                with gr.Accordion("Get the R.V.C. Models", open=True):
                    url_links = gr.Textbox(
                        label="URLs",
                        value="",
                        info=lg_conf["cv_url_info"],
                        placeholder="urls here...",
                        lines=1,
                    )
                    download_finish = gr.HTML()
                    download_button = gr.Button("DOWNLOAD MODELS")

                    def update_models():
                        models_path, index_path = upload_model_list()

                        dict_models = {
                            f"fmodel{i:02d}": gr.update(
                                choices=models_path
                            )
                            for i in range(MAX_TTS+1)
                        }
                        dict_index = {
                            f"findex{i:02d}": gr.update(
                                choices=index_path, value=None
                            )
                            for i in range(MAX_TTS+1)
                        }
                        dict_changes = {**dict_models, **dict_index}
                        return [value for value in dict_changes.values()]

            with gr.Column():
                with gr.Accordion(lg_conf["replace_title"], open=False):
                    with gr.Column(variant="compact"):
                        with gr.Column():
                            gr.Markdown(lg_conf["sec1_title"])
                            enable_custom_voice = gr.Checkbox(
                                False,
                                label="ENABLE",
                                info=lg_conf["enable_replace"]
                            )
                            workers_custom_voice = gr.Number(
                                step=1,
                                value=1,
                                minimum=1,
                                maximum=50,
                                label="workers",
                                visible=False,
                            )

                            gr.Markdown(lg_conf["sec2_title"])
                            gr.Markdown(lg_conf["sec2_subtitle"])

                            PITCH_ALGO_OPT = [
                                "pm",
                                "harvest",
                                "crepe",
                                "rmvpe",
                                "rmvpe+",
                            ]

                            def model_conf():
                                return gr.Dropdown(
                                    models_path,
                                    # value="",
                                    label="Model",
                                    visible=True,
                                    interactive=True,
                                )

                            def pitch_algo_conf():
                                return gr.Dropdown(
                                    PITCH_ALGO_OPT,
                                    value=PITCH_ALGO_OPT[3],
                                    label="Pitch algorithm",
                                    visible=True,
                                    interactive=True,
                                )

                            def pitch_lvl_conf():
                                return gr.Slider(
                                    label="Pitch level",
                                    minimum=-24,
                                    maximum=24,
                                    step=1,
                                    value=0,
                                    visible=True,
                                    interactive=True,
                                )

                            def index_conf():
                                return gr.Dropdown(
                                    index_path,
                                    value=None,
                                    label="Index",
                                    visible=True,
                                    interactive=True,
                                )

                            def index_inf_conf():
                                return gr.Slider(
                                    minimum=0,
                                    maximum=1,
                                    label="Index influence",
                                    value=0.75,
                                )

                            def respiration_filter_conf():
                                return gr.Slider(
                                    minimum=0,
                                    maximum=7,
                                    label="Respiration median filtering",
                                    value=3,
                                    step=1,
                                    interactive=True,
                                )

                            def envelope_ratio_conf():
                                return gr.Slider(
                                    minimum=0,
                                    maximum=1,
                                    label="Envelope ratio",
                                    value=0.25,
                                    interactive=True,
                                )

                            def consonant_protec_conf():
                                return gr.Slider(
                                    minimum=0,
                                    maximum=0.5,
                                    label="Consonant breath protection",
                                    value=0.5,
                                    interactive=True,
                                )

                            def button_conf(tts_name):
                                return gr.Button(
                                    lg_conf["cv_button_apply"]+" "+tts_name,
                                    variant="primary",
                                )

                            TTS_TABS = [
                                'TTS Speaker {:02d}'.format(i) for i in range(1, MAX_TTS+1)
                            ]

                            CV_SUBTITLES = [
                                lg_conf["cv_tts1"],
                                lg_conf["cv_tts2"],
                                lg_conf["cv_tts3"],
                                lg_conf["cv_tts4"],
                                lg_conf["cv_tts5"],
                                lg_conf["cv_tts6"],
                                lg_conf["cv_tts7"],
                                lg_conf["cv_tts8"],
                                lg_conf["cv_tts9"],
                                lg_conf["cv_tts10"],
                                lg_conf["cv_tts11"],
                                lg_conf["cv_tts12"],
                            ]

                            configs_storage = []

                            for i in range(MAX_TTS):  # Loop from 00 to 11
                                with gr.Accordion(CV_SUBTITLES[i], open=False):
                                    gr.Markdown(TTS_TABS[i])
                                    with gr.Column():
                                        tag_gui = gr.Textbox(
                                            value=TTS_TABS[i], visible=False
                                        )
                                        model_gui = model_conf()
                                        pitch_algo_gui = pitch_algo_conf()
                                        pitch_lvl_gui = pitch_lvl_conf()
                                        index_gui = index_conf()
                                        index_inf_gui = index_inf_conf()
                                        rmf_gui = respiration_filter_conf()
                                        er_gui = envelope_ratio_conf()
                                        cbp_gui = consonant_protec_conf()

                                        with gr.Row(variant="compact"):
                                            button_config = button_conf(
                                                TTS_TABS[i]
                                            )

                                            confirm_conf = gr.HTML()

                                        button_config.click(
                                            SoniTr.vci.apply_conf,
                                            inputs=[
                                                tag_gui,
                                                model_gui,
                                                pitch_algo_gui,
                                                pitch_lvl_gui,
                                                index_gui,
                                                index_inf_gui,
                                                rmf_gui,
                                                er_gui,
                                                cbp_gui,
                                            ],
                                            outputs=[confirm_conf],
                                        )

                                        configs_storage.append({
                                            "tag": tag_gui,
                                            "model": model_gui,
                                            "index": index_gui,
                                        })

                with gr.Column():
                    with gr.Accordion("Test R.V.C.", open=False):
                        with gr.Row(variant="compact"):
                            text_test = gr.Textbox(
                                label="Text",
                                value="This is an example",
                                info="write a text",
                                placeholder="...",
                                lines=5,
                            )
                            with gr.Column():
                                tts_test = gr.Dropdown(
                                    sorted(SoniTr.tts_info.list_edge),
                                    value="en-GB-ThomasNeural-Male",
                                    label="TTS",
                                    visible=True,
                                    interactive=True,
                                )
                                model_test = model_conf()
                                index_test = index_conf()
                                pitch_test = pitch_lvl_conf()
                                pitch_alg_test = pitch_algo_conf()
                        with gr.Row(variant="compact"):
                            button_test = gr.Button("Test audio")

                        with gr.Column():
                            with gr.Row():
                                original_ttsvoice = gr.Audio()
                                ttsvoice = gr.Audio()

                            button_test.click(
                                SoniTr.vci.make_test,
                                inputs=[
                                    text_test,
                                    tts_test,
                                    model_test,
                                    index_test,
                                    pitch_test,
                                    pitch_alg_test,
                                ],
                                outputs=[ttsvoice, original_ttsvoice],
                            )

                    download_button.click(
                        download_list,
                        [url_links],
                        [download_finish],
                        queue=False
                    ).then(
                        update_models,
                        [],
                        [
                            elem["model"] for elem in configs_storage
                        ] + [model_test] + [
                            elem["index"] for elem in configs_storage
                        ] + [index_test],
                    )

        with gr.Tab(lg_conf["tab_help"]):
            gr.Markdown(lg_conf["tutorial"])
            gr.Markdown(news)

            def play_sound_alert(play_sound):

                if not play_sound:
                    return None

                # silent_sound = "assets/empty_audio.mp3"
                sound_alert = "assets/sound_alert.mp3"

                time.sleep(0.25)
                # yield silent_sound
                yield None

                time.sleep(0.25)
                yield sound_alert

            sound_alert_notification = gr.Audio(
                value=None,
                type="filepath",
                format="mp3",
                autoplay=True,
                visible=False,
            )

        if logs_in_gui:
            logger.info("Logs in gui need public url")

            class Logger:
                def __init__(self, filename):
                    self.terminal = sys.stdout
                    self.log = open(filename, "w")

                def write(self, message):
                    self.terminal.write(message)
                    self.log.write(message)

                def flush(self):
                    self.terminal.flush()
                    self.log.flush()

                def isatty(self):
                    return False

            sys.stdout = Logger("output.log")

            def read_logs():
                sys.stdout.flush()
                with open("output.log", "r") as f:
                    return f.read()

            with gr.Accordion("Logs", open=False):
                logs = gr.Textbox(label=">>>")
                app.load(read_logs, None, logs, every=1)

        if SoniTr.tts_info.xtts_enabled:
            # Update tts list
            def update_tts_list():
                update_dict = {
                    f"tts_voice{i:02d}": gr.update(choices=SoniTr.tts_info.tts_list())
                    for i in range(MAX_TTS)
                }
                update_dict["tts_documents"] = gr.update(
                    choices=list(
                        filter(
                            lambda x: x != "_XTTS_/AUTOMATIC.wav",
                            SoniTr.tts_info.tts_list(),
                        )
                    )
                )
                return [value for value in update_dict.values()]

            create_xtts_wav.click(
                create_wav_file_vc,
                inputs=[
                    wav_speaker_name,
                    wav_speaker_file,
                    wav_speaker_start,
                    wav_speaker_end,
                    wav_speaker_dir,
                    wav_speaker_dereverb,
                ],
                outputs=[wav_speaker_output],
            ).then(
                update_tts_list,
                None,
                [
                    tts_voice00,
                    tts_voice01,
                    tts_voice02,
                    tts_voice03,
                    tts_voice04,
                    tts_voice05,
                    tts_voice06,
                    tts_voice07,
                    tts_voice08,
                    tts_voice09,
                    tts_voice10,
                    tts_voice11,
                    tts_documents,
                ],
            )

        # Run translate text
        subs_button.click(
            SoniTr.batch_multilingual_media_conversion,
            inputs=[
                video_input,
                blink_input,
                directory_input,
                HFKEY,
                PREVIEW,
                WHISPER_MODEL_SIZE,
                batch_size,
                compute_type,
                SOURCE_LANGUAGE,
                TRANSLATE_AUDIO_TO,
                min_speakers,
                max_speakers,
                tts_voice00,
                tts_voice01,
                tts_voice02,
                tts_voice03,
                tts_voice04,
                tts_voice05,
                tts_voice06,
                tts_voice07,
                tts_voice08,
                tts_voice09,
                tts_voice10,
                tts_voice11,
                VIDEO_OUTPUT_NAME,
                AUDIO_MIX,
                audio_accelerate,
                acceleration_rate_regulation_gui,
                volume_original_mix,
                volume_translated_mix,
                sub_type_output,
                edit_sub_check,  # TRUE BY DEFAULT
                dummy_false_check,  # dummy false
                subs_edit_space,
                avoid_overlap_gui,
                vocal_refinement_gui,
                literalize_numbers_gui,
                segment_duration_limit_gui,
                diarization_process_dropdown,
                translate_process_dropdown,
                input_srt,
                main_output_type,
                main_voiceless_track,
                voice_imitation_gui,
                voice_imitation_max_segments_gui,
                voice_imitation_vocals_dereverb_gui,
                voice_imitation_remove_previous_gui,
                voice_imitation_method_gui,
                wav_speaker_dereverb,
                text_segmentation_scale_gui,
                divide_text_segments_by_gui,
                soft_subtitles_to_video_gui,
                burn_subtitles_to_video_gui,
                enable_cache_gui,
                enable_custom_voice,
                workers_custom_voice,
                auto_detect_gender_gui,
                auto_emotion_fish_gui,
                default_male_voice_gui,   # <--- AJOUTE CETTE LIGNE
                default_female_voice_gui, # <--- AJOUTE CETTE LIGNE
                gemini_tts_model_gui,     # <--- AJOUTÉ
                custom_cloning_engine_gui, # <--- AJOUTÉ
                is_gui_dummy_check,
            ],
            outputs=subs_edit_space,
        ).then(
            play_sound_alert, [play_sound_gui], [sound_alert_notification]
        )

        # Run translate tts and complete
        video_button.click(
            SoniTr.batch_multilingual_media_conversion,
            inputs=[
                video_input,
                blink_input,
                directory_input,
                HFKEY,
                PREVIEW,
                WHISPER_MODEL_SIZE,
                batch_size,
                compute_type,
                SOURCE_LANGUAGE,
                TRANSLATE_AUDIO_TO,
                min_speakers,
                max_speakers,
                tts_voice00,
                tts_voice01,
                tts_voice02,
                tts_voice03,
                tts_voice04,
                tts_voice05,
                tts_voice06,
                tts_voice07,
                tts_voice08,
                tts_voice09,
                tts_voice10,
                tts_voice11,
                VIDEO_OUTPUT_NAME,
                AUDIO_MIX,
                audio_accelerate,
                acceleration_rate_regulation_gui,
                volume_original_mix,
                volume_translated_mix,
                sub_type_output,
                dummy_false_check,
                edit_sub_check,
                subs_edit_space,
                avoid_overlap_gui,
                vocal_refinement_gui,
                literalize_numbers_gui,
                segment_duration_limit_gui,
                diarization_process_dropdown,
                translate_process_dropdown,
                input_srt,
                main_output_type,
                main_voiceless_track,
                voice_imitation_gui,
                voice_imitation_max_segments_gui,
                voice_imitation_vocals_dereverb_gui,
                voice_imitation_remove_previous_gui,
                voice_imitation_method_gui,
                wav_speaker_dereverb,
                text_segmentation_scale_gui,
                divide_text_segments_by_gui,
                soft_subtitles_to_video_gui,
                burn_subtitles_to_video_gui,
                enable_cache_gui,
                enable_custom_voice,
                workers_custom_voice,
                auto_detect_gender_gui,
                auto_emotion_fish_gui,
                default_male_voice_gui,   # <--- AJOUTE CETTE LIGNE
                default_female_voice_gui, # <--- AJOUTE CETTE LIGNE
                gemini_tts_model_gui,     # <--- AJOUTÉ
                custom_cloning_engine_gui, # <--- AJOUTÉ
                is_gui_dummy_check,
            ],
            outputs=video_output,
            trigger_mode="multiple",
        ).then(
            play_sound_alert, [play_sound_gui], [sound_alert_notification]
        )

        # Run docs process
        docs_button.click(
            SoniTr.multilingual_docs_conversion,
            inputs=[
                text_docs,
                input_docs,
                directory_input_docs,
                docs_SOURCE_LANGUAGE,
                docs_TRANSLATE_TO,
                tts_documents,
                docs_OUTPUT_NAME,
                docs_translate_process_dropdown,
                docs_output_type,
                docs_chunk_size,
                enable_custom_voice,
                workers_custom_voice,
                start_page_gui,
                end_page_gui,
                videobook_width_gui,
                videobook_height_gui,
                videobook_bcolor_gui,
                docs_dummy_check,
            ],
            outputs=docs_output,
            trigger_mode="multiple",
        ).then(
            play_sound_alert, [play_sound_gui], [sound_alert_notification]
        )

    return app


def get_language_config(language_data, language=None, base_key="english"):
    base_lang = language_data.get(base_key)

    if language not in language_data:
        logger.error(
            f"Language {language} not found, defaulting to {base_key}"
        )
        return base_lang

    lg_conf = language_data.get(language, {})
    lg_conf.update((k, v) for k, v in base_lang.items() if k not in lg_conf)

    return lg_conf


def create_parser():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--theme",
        type=str,
        default="Taithrah/Minimal",
        help=(
            "Specify the theme; find themes in "
            "https://huggingface.co/spaces/gradio/theme-gallery;"
            " Example: --theme aliabid94/new-theme"
        ),
    )
    parser.add_argument(
        "--public_url",
        action="store_true",
        default=False,
        help="Enable public link",
    )
    parser.add_argument(
        "--logs_in_gui",
        action="store_true",
        default=False,
        help="Displays the operations performed in Logs",
    )
    parser.add_argument(
        "--verbosity_level",
        type=str,
        default="info",
        help=(
            "Set logger verbosity level: "
            "debug, info, warning, error, or critical"
        ),
    )
    parser.add_argument(
        "--language",
        type=str,
        default="english",
        help=" Select the language of the interface: english, spanish",
    )
    parser.add_argument(
        "--cpu_mode",
        action="store_true",
        default=False,
        help="Enable CPU mode to run the program without utilizing GPU acceleration.",
    )
    return parser


if __name__ == "__main__":

    parser = create_parser()

    args = parser.parse_args()
    # Simulating command-line arguments
    # args_list = "--theme aliabid94/new-theme --public_url".split()
    # args = parser.parse_args(args_list)

    set_logging_level(args.verbosity_level)

    for id_model in UVR_MODELS:
        m_path = os.path.join(mdxnet_models_dir, id_model)
        if not os.path.exists(m_path) or os.path.getsize(m_path) == 0:
            try:
                download_manager(
                    os.path.join(MDX_DOWNLOAD_LINK, id_model), mdxnet_models_dir
                )
            except Exception as e:
                logger.warning(
                    f"Avertissement UVR: Impossible de pré-télécharger {id_model} au démarrage ({e}). "
                    f"Le modèle sera téléchargé automatiquement à la demande lors de la séparation vocale."
                )

    models_path, index_path = upload_model_list()

    SoniTr = SoniTranslate(cpu_mode=args.cpu_mode)

    # ==========================================================================
    # MONKEY-PATCH : RE-DIRECTION DE LA LISTE DES VOIX DE L'INTERFACE WEB (BÉTON ARMÉ)
    # ==========================================================================
    original_tts_list_method = SoniTr.tts_info.tts_list
    _cached_custom_tts_list = None

    def patched_tts_list_method(force_refresh=False):
        global _cached_custom_tts_list
        if _cached_custom_tts_list is not None and not force_refresh:
            return _cached_custom_tts_list

        import os
        
        # Scan dynamique automatique de sécurité (vérifie voice_library et soni_translate/voice_library)
        list_custom_library = []
        for vlib_dir in ["voice_library", os.path.join("soni_translate", "voice_library")]:
            if os.path.exists(vlib_dir):
                for file in os.listdir(vlib_dir):
                    if file.lower().endswith(('.wav', '.mp3', '.flac')):
                        clean_name = file.rsplit('.', 1)[0]
                        v_id = f"Custom/{clean_name}"
                        v_omni = f"OmniVoice/{clean_name}"
                        v_fish = f"FishAudio/{clean_name}"
                        if v_id not in list_custom_library:
                            list_custom_library.append(v_id)
                        if v_omni not in list_custom_library:
                            list_custom_library.append(v_omni)
                        if v_fish not in list_custom_library:
                            list_custom_library.append(v_fish)
        
        list_custom_voices = [
            # --- TES VOIX DE RÉFÉRENCE FORCEES EN DUR (SÉCURITÉ UI) ---
            "OmniVoice/cosy",
            "OmniVoice/ref_homme_fr",
            "OmniVoice/ref_femme_fr",
            "FishAudio/cosy",
            "FishAudio/ref_homme_fr",
            "FishAudio/ref_femme_fr",
            "Custom/cosy",
            "Custom/ref_homme_fr",
            "Custom/ref_femme_fr",
            "ChatterBox/cosy",
            "ChatterBox/ref_homme_fr",
            "ChatterBox/ref_femme_fr",
            
            # --- KOKORO FRANÇAIS ---
            "Kokoro/ff_siwis",   # Seule voix française officielle (Femme)
            
            # --- KOKORO ESPAGNOL ---
            "Kokoro/ef_dora",    # Femme (ES)
            "Kokoro/em_alex",    # Homme (ES)
            "Kokoro/em_santa",   # Homme (ES)
            
            # --- KOKORO ITALIEN ---
            "Kokoro/if_sara",    # Femme (IT)
            "Kokoro/im_nicola",  # Homme (IT)
            
            # --- KOKORO PORTUGAIS ---
            "Kokoro/pf_dora",    # Femme (PT)
            "Kokoro/pm_alex",    # Homme (PT)
            "Kokoro/pm_santa",   # Homme (PT)
            
            # --- KOKORO ANGLAIS (US) ---
            "Kokoro/af_sarah",   # Femme (US)
            "Kokoro/af_nicole",  # Femme (US)
            "Kokoro/af_sky",     # Femme (US)
            "Kokoro/am_adam",    # Homme (US)
            "Kokoro/am_michael", # Homme (US)
            
            # --- KOKORO ANGLAIS (UK) ---
            "Kokoro/bf_emma",    # Femme (UK)
            "Kokoro/bm_george",  # Homme (UK)
            
            # --- KOKORO JAPONAIS ---
            "Kokoro/jf_alpha",   # Femme (JP)
            "Kokoro/jm_beta",    # Homme (JP)
            
            # --- CHINOIS ---
            "Kokoro/zf_xiaobei", # Femme (ZH)
            "Kokoro/zm_yunjian", # Homme (ZH)
            
            # --- GEMINI TTS (Cloud Google Ultra-Naturel) ---
            "Gemini/Puck",       # Homme (Dynamique & Expressif)
            "Gemini/Charon",     # Homme (Grave & Posé)
            "Gemini/Fenrir",     # Homme (Énergique & Puissant)
            "Gemini/Orus",       # Homme (Confiant & Direct)
            "Gemini/Aoede",      # Femme (Chaleureuse & Naturelle)
            "Gemini/Kore",       # Femme (Douce & Calme)
            "Gemini/Leda",       # Femme (Claire & Articulée)
            "Gemini/Zephyr",     # Neutre / Expressif
            
            # --- ELEVENLABS ---
            "ElevenLabs/Rachel",
            "ElevenLabs/Adam",
            "ElevenLabs/Antoni"
        ]
        
        # On fusionne la bibliothèque dynamique, les voix forcées en dur et l'origine
        # On utilise une liste propre pour éviter tout doublon si le fichier est présent sur le disque
        full_list = list_custom_library + list_custom_voices
        unique_list = []
        for x in full_list:
            if x not in unique_list:
                unique_list.append(x)
                
        _cached_custom_tts_list = unique_list + original_tts_list_method()
        return _cached_custom_tts_list

    SoniTr.tts_info.tts_list = patched_tts_list_method
    # ==========================================================================


    lg_conf = get_language_config(language_data, language=args.language)

    def start_cloudflare_tunnel(port=7860):
        """
        Lance un tunnel Cloudflare gratuit en arrière-plan comme secours garanti
        si les serveurs publics Gradio (gradio.live) sont hors-ligne.
        """
        import platform
        import shutil
        import subprocess
        import threading
        import time
        import re
        import os

        if platform.system().lower() != "linux":
            return

        def _tunnel_worker():
            cf_bin = shutil.which("cloudflared")
            if not cf_bin:
                cf_path = "/tmp/cloudflared"
                if not os.path.exists(cf_path):
                    try:
                        import urllib.request
                        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
                        urllib.request.urlretrieve(url, cf_path)
                        os.chmod(cf_path, 0o755)
                        cf_bin = cf_path
                    except Exception as e_dl:
                        logger.warning(f"Impossible de télécharger cloudflared : {e_dl}")
                        return
                else:
                    cf_bin = cf_path

            log_file = "/tmp/cloudflared_tunnel.log"
            with open(log_file, "w") as f_out:
                proc = subprocess.Popen(
                    [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}"],
                    stdout=f_out,
                    stderr=subprocess.STDOUT
                )

            for _ in range(25):
                time.sleep(1)
                if os.path.exists(log_file):
                    with open(log_file, "r") as f_in:
                        content = f_in.read()
                        m = re.findall(r'https://[a-zA-Z0-9-]+\.trycloudflare\.com', content)
                        if m:
                            cf_url = m[-1]
                            print("\n" + "=" * 65)
                            print("🚀 LIEN PUBLIC SECOURS CLOUDFLARE (Actif même si Gradio est en panne) :")
                            print(f"👉 {cf_url}")
                            print("=" * 65 + "\n", flush=True)
                            break

        t = threading.Thread(target=_tunnel_worker, daemon=True)
        t.start()

    if getattr(args, "public_url", False):
        try:
            start_cloudflare_tunnel(port=7860)
        except Exception as e_cf:
            logger.warning(f"Erreur initialisation tunnel Cloudflare : {e_cf}")

    app = create_gui(args.theme, logs_in_gui=args.logs_in_gui)
    app.queue()

    app.launch(
        max_threads=40,
        share=args.public_url,
        show_error=True,
        quiet=False,
        debug=(True if logger.isEnabledFor(logging.DEBUG) else False),
    )

