import os
import re
import io
import time
import logging

try:
    import numpy as np
except ImportError:
    np = None

try:
    import soundfile as sf
except ImportError:
    sf = None

from .base import BaseTTSProvider

try:
    from soni_translate.logging_setup import logger
except Exception:
    logger = logging.getLogger("sonitranslate")

# Suivi global des quotas et modèles sur la session
_COOLDOWN_UNTIL = {}      # (key, model) -> timestamp Unix jusqu'auquel attendre
_DEAD_COMBOS = set()      # (key, model) définitivement indisponibles (404, limit: 0, clé invalide)
_DAILY_EXHAUSTED = set()  # (key, model) ayant épuisé leur quota journalier (RPD)


class GeminiTTSProvider(BaseTTSProvider):
    """
    Provider TTS haute fidélité utilisant l'API Google Gemini (Audio Modality).
    Gère automatiquement :
    - La rotation multi-clés et le basculement multi-modèles
    - Le respect exact des délais 429 (retryDelay RPM Free Tier sans basculer prématurément sur Edge-TTS)
    - Les phrases courtes sans audio via recadrage MultiSpeakerVoiceConfig
    - La génération par lots Multi-Speaker (MultiSpeakerVoiceConfig) pour économiser le quota Free Tier
    - Le décodage PCM 16-bit -> WAV 24kHz normalisé
    """

    def __init__(self):
        super().__init__()
        # Liste officielle complète des voix pré-construites Gemini TTS
        self.valid_voices = {
            "puck": "Puck",
            "charon": "Charon",
            "fenrir": "Fenrir",
            "orus": "Orus",
            "aoede": "Aoede",
            "kore": "Kore",
            "leda": "Leda",
            "zephyr": "Zephyr",
            "callirrhoe": "Callirrhoe",
            "autonoe": "Autonoe",
            "europa": "Europa",
            "despina": "Despina",
            "thalassa": "Thalassa",
            "galatea": "Galatea",
            "iapetus": "Iapetus",
            "enceladus": "Enceladus",
            "umbriel": "Umbriel",
            "algieba": "Algieba",
            "erinome": "Erinome",
            "algenib": "Algenib",
            "rasalgethi": "Rasalgethi",
            "laomedeia": "Laomedeia",
            "achernar": "Achernar",
            "alnilam": "Alnilam",
            "schedar": "Schedar",
            "gacrux": "Gacrux",
            "pulcherrima": "Pulcherrima",
            "achird": "Achird",
            "zubenelgenubi": "Zubenelgenubi",
            "vindemiatrix": "Vindemiatrix",
            "sadachbia": "Sadachbia",
            "sadaltager": "Sadaltager",
            "sulafat": "Sulafat",
        }
        # Modèles TTS actifs et valides (sans les endpoints 404/non-TTS)
        self.default_models = [
            "gemini-2.5-flash-preview-tts",
            "gemini-3.8-flash-tts",
            "gemini-3.8-flash-lite-tts",
            "gemini-3.1-flash-tts-preview",
            "gemini-2.5-pro-preview-tts",
        ]
        self.invalid_legacy_models = {
            "gemini-2.5-flash-tts",
            "gemini-2.0-flash",
            "gemini-1.5-flash",
        }

    def normalize_voice(self, voice_str):
        """Assainit le nom de la voix et mappe vers une voix pré-construite Gemini valide."""
        if not voice_str:
            return "Puck"
        v = str(voice_str).strip()
        if "/" in v:
            v = v.split("/")[-1].strip()
        v_clean = re.sub(r'\(.*?\)', '', v).strip()
        v_lower = v_clean.lower()

        if v_lower == "fawkes":
            return "Charon"
        if v_lower in self.valid_voices:
            return self.valid_voices[v_lower]

        if any(w in v.lower() for w in ["femme", "female", "denise", "vivienne", "eloise", "kore", "aoede", "leda", "woman"]):
            return "Aoede"
        return "Puck"

    def _get_api_keys(self):
        """Récupère et déduplique toutes les clés Gemini configurées dans l'environnement."""
        keys = []
        try:
            from soni_translate.translate_segments import get_gemini_api_keys
            keys = get_gemini_api_keys()
        except Exception:
            pass
        for var in ["GOOGLE_API_KEY", "google_api_key", "GEMINI_API_KEY", "gemini_api_key"]:
            raw = os.getenv(var) or ""
            for part in re.split(r'[,;\n]+', raw):
                k = part.strip()
                if k and k not in keys:
                    keys.append(k)
        return keys

    def _get_models_to_try(self):
        """Retourne la liste ordonnée des modèles TTS valides à tester."""
        preferred = os.getenv("GEMINI_TTS_MODEL", "").strip()
        models = []
        if preferred and preferred not in self.invalid_legacy_models:
            models.append(preferred)
        for m in self.default_models:
            if m not in models:
                models.append(m)
        return models

    @staticmethod
    def _is_rate_limit_error(err_str):
        """Détecte précisément une erreur 429/quota sans faux positif sur 'generateContent'."""
        s = err_str.lower()
        return (
            "429" in s
            or "resource_exhausted" in s
            or "rate limit" in s
            or "rate_limit" in s
            or "too many requests" in s
            or "quota" in s
        )

    @staticmethod
    def _extract_retry_delay(err_str):
        """Extrait le délai d'attente recommandé par l'API Google (en secondes)."""
        m = re.search(r"(?:retryDelay['\"]?\s*:\s*['\"]?|retry in\s*)(\d+(?:\.\d+)?)s?", err_str, re.IGNORECASE)
        if m:
            try:
                val = float(m.group(1))
                return max(4.0, min(val + 1.5, 65.0))
            except Exception:
                pass
        return 22.0

    @staticmethod
    def _is_zero_free_tier_or_daily_exhausted(err_str):
        """Détermine si le modèle est désactivé (limit: 0) ou épuisé pour la journée (RPD)."""
        s = err_str.lower()
        if ("limit: 0" in s or "'quotavalue': '0'" in s or '"quotavalue": "0"' in s):
            return "zero_limit"
        if ("perday" in s or "per_day" in s or "requestsperday" in s) and "perminute" not in s:
            return "daily"
        return None

    def _build_single_speech_config(self, types, voice_clean):
        try:
            return types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_clean)
                )
            )
        except Exception:
            return {"voice_config": {"prebuilt_voice_config": {"voice_name": voice_clean}}}

    def _build_multi_speaker_speech_config(self, types, voice1, voice2):
        try:
            return types.SpeechConfig(
                multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                    speaker_voice_configs=[
                        types.SpeakerVoiceConfig(
                            speaker="Speaker 1",
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice1)
                            ),
                        ),
                        types.SpeakerVoiceConfig(
                            speaker="Speaker 2",
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice2)
                            ),
                        ),
                    ]
                )
            )
        except Exception:
            return {
                "multi_speaker_voice_config": {
                    "speaker_voice_configs": [
                        {"speaker": "Speaker 1", "voice_config": {"prebuilt_voice_config": {"voice_name": voice1}}},
                        {"speaker": "Speaker 2", "voice_config": {"prebuilt_voice_config": {"voice_name": voice2}}},
                    ]
                }
            }

    @staticmethod
    def _extract_audio_from_response(response):
        """Extrait (audio_bytes, mime_type, finish_reason, text_parts) d'une réponse Gemini."""
        audio_bytes = None
        mime_type = "audio/pcm;rate=24000"
        finish_reason = None
        text_snippets = []

        candidates = getattr(response, "candidates", None) or []
        for cand in candidates:
            if finish_reason is None:
                finish_reason = getattr(cand, "finish_reason", None)
            content = getattr(cand, "content", None)
            if not content:
                continue
            parts = getattr(content, "parts", None) or []
            for part in parts:
                inline_data = getattr(part, "inline_data", None)
                if inline_data and getattr(inline_data, "data", None):
                    audio_bytes = inline_data.data
                    mime_type = getattr(inline_data, "mime_type", mime_type) or mime_type
                    break
                txt = getattr(part, "text", None)
                if txt:
                    text_snippets.append(str(txt).strip())
            if audio_bytes:
                break

        return audio_bytes, mime_type, finish_reason, " ".join(text_snippets).strip()

    @staticmethod
    def _decode_and_save_wav(audio_bytes, mime_type, output_file, normalize_peak=0.96):
        """Décode le PCM brut ou conteneur et sauvegarde un fichier WAV standard valide."""
        if not audio_bytes or np is None or sf is None:
            return False

        if isinstance(audio_bytes, str):
            import base64
            audio_bytes = base64.b64decode(audio_bytes)

        saved = False
        if (
            audio_bytes.startswith(b"RIFF")
            or audio_bytes.startswith(b"ID3")
            or audio_bytes[:2] in [b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"]
        ):
            try:
                audio_np, sr = sf.read(io.BytesIO(audio_bytes))
                if audio_np.ndim > 1:
                    audio_np = audio_np.mean(axis=1)
                max_val = float(np.max(np.abs(audio_np))) if len(audio_np) > 0 else 0.0
                if max_val > 0.001 and normalize_peak:
                    audio_np = audio_np * (normalize_peak / max_val)
                sf.write(output_file, audio_np.astype(np.float32), sr)
                saved = True
            except Exception as e_dec:
                logger.debug(f"Gemini TTS : Échec décodage conteneur ({e_dec}), tentative PCM direct...")

        if not saved:
            sr = 24000
            if "rate=" in str(mime_type).lower():
                try:
                    sr_part = str(mime_type).lower().split("rate=")[-1].split(";")[0].strip()
                    sr = int(sr_part)
                except Exception:
                    sr = 24000

            if len(audio_bytes) % 2 != 0:
                audio_bytes = audio_bytes[:len(audio_bytes) - 1]
            if len(audio_bytes) < 400:
                return False

            audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            max_val = float(np.max(np.abs(audio_np))) if len(audio_np) > 0 else 0.0
            if max_val > 0.001 and normalize_peak:
                audio_np = audio_np * (normalize_peak / max_val)
            sf.write(output_file, audio_np, sr)
            saved = True

        return saved and os.path.exists(output_file) and os.path.getsize(output_file) > 1000

    def _execute_with_quota_scheduler(self, keys, models, request_fn):
        """
        Exécute `request_fn(client, model_name)` avec rotation de clés,
        bascule de modèles, suivi des erreurs 404/limit:0 et attente intelligente des 429 RPM.
        """
        from google import genai

        clients = {}
        for k in keys:
            try:
                clients[k] = genai.Client(api_key=k)
            except Exception as e_c:
                logger.warning(f"Gemini TTS : Clé invalide ignorée ({e_c}).")

        if not clients:
            return False

        max_wait_cycles = 4
        for cycle in range(max_wait_cycles):
            now = time.time()
            any_attempted = False
            min_cooldown_wait = None

            for key, client in clients.items():
                for model_name in models:
                    combo = (key, model_name)
                    if combo in _DEAD_COMBOS or combo in _DAILY_EXHAUSTED:
                        continue

                    wait_until = _COOLDOWN_UNTIL.get(combo, 0.0)
                    if wait_until > now:
                        rem = wait_until - now
                        if min_cooldown_wait is None or rem < min_cooldown_wait:
                            min_cooldown_wait = rem
                        continue

                    any_attempted = True
                    try:
                        ok, need_retry_after = request_fn(client, model_name, combo)
                        if ok:
                            return True
                        if need_retry_after is not None:
                            if min_cooldown_wait is None or need_retry_after < min_cooldown_wait:
                                min_cooldown_wait = need_retry_after
                    except Exception as e_gen:
                        err_str = str(e_gen)
                        s_low = err_str.lower()

                        if "api_key_invalid" in s_low or "api key not valid" in s_low:
                            logger.warning("Gemini TTS : Clé API rejetée par Google, passage à la clé suivante.")
                            for m in models:
                                _DEAD_COMBOS.add((key, m))
                            break

                        if "404" in err_str or "not_found" in s_low or "is not supported for" in s_low:
                            logger.warning(f"Gemini TTS : Modèle '{model_name}' non supporté (404), désactivé pour la session.")
                            _DEAD_COMBOS.add(combo)
                            continue

                        if self._is_rate_limit_error(err_str):
                            quota_kind = self._is_zero_free_tier_or_daily_exhausted(err_str)
                            if quota_kind == "zero_limit":
                                logger.warning(f"Gemini TTS : '{model_name}' n'a pas de palier gratuit (limit: 0), ignoré.")
                                _DEAD_COMBOS.add(combo)
                                continue
                            elif quota_kind == "daily":
                                logger.warning(f"Gemini TTS : Quota journalier (RPD) atteint sur '{model_name}' pour cette clé.")
                                _DAILY_EXHAUSTED.add(combo)
                                continue
                            else:
                                delay = self._extract_retry_delay(err_str)
                                _COOLDOWN_UNTIL[combo] = time.time() + delay
                                logger.warning(
                                    f"Gemini TTS : Limite RPM atteinte sur '{model_name}' (429). "
                                    f"Cooldown de {delay:.1f}s activé."
                                )
                                if min_cooldown_wait is None or delay < min_cooldown_wait:
                                    min_cooldown_wait = delay
                                continue

                        logger.warning(f"Gemini TTS : Erreur sur '{model_name}' : {err_str}")
                        continue

            # Si toutes les paires valides sont simplement en cooldown RPM temporaire, on attend !
            if min_cooldown_wait is not None and min_cooldown_wait <= 68.0 and cycle + 1 < max_wait_cycles:
                sleep_s = min(max(min_cooldown_wait, 2.0), 66.0)
                logger.info(
                    f"Gemini TTS : Pause automatique de {sleep_s:.1f}s pour respecter le quota RPM Google "
                    f"(reprise {cycle + 2}/{max_wait_cycles})..."
                )
                time.sleep(sleep_s)
                continue

            if not any_attempted and min_cooldown_wait is None:
                break

        return False

    def generate(self, text, voice, target_lang=None, output_file=None, **kwargs):
        """
        Génère la parole via l'API Gemini et écrit un fichier WAV valide et normalisé.
        """
        if not text or not str(text).strip():
            logger.warning("Gemini TTS : Texte vide fourni, saut de la génération.")
            return False

        if not output_file:
            logger.error("Gemini TTS : Aucun fichier de sortie 'output_file' spécifié.")
            return False

        os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)

        keys = self._get_api_keys()
        if not keys:
            logger.error("Gemini TTS : Aucune clé GOOGLE_API_KEY ou GEMINI_API_KEY trouvée dans l'environnement.")
            return False

        try:
            from google.genai import types
        except ImportError:
            logger.error("Gemini TTS : La bibliothèque 'google-genai' est requise (pip install google-genai).")
            return False

        voice_clean = self.normalize_voice(voice)
        alt_voice = "Aoede" if voice_clean != "Aoede" else "Puck"
        models_to_try = self._get_models_to_try()

        clean_text = re.sub(r'\s+', ' ', str(text)).strip()
        if clean_text and clean_text[-1] not in ('.', '!', '?', ':', ';', '…'):
            clean_text += '.'

        def _do_single_request(client, model_name, combo):
            # Pour les phrases très courtes ou ambiguës, on tente directement (ou en retry) le format Speaker 1
            # qui empêche Gemini d'interpréter l'entrée comme une requête conversationnelle textuelle.
            is_very_short = len(clean_text) <= 20
            attempts = (
                [
                    (f"Speaker 1: {clean_text}", self._build_multi_speaker_speech_config(types, voice_clean, alt_voice)),
                    (clean_text, self._build_single_speech_config(types, voice_clean)),
                ]
                if is_very_short
                else [
                    (clean_text, self._build_single_speech_config(types, voice_clean)),
                    (f"Speaker 1: {clean_text}", self._build_multi_speaker_speech_config(types, voice_clean, alt_voice)),
                ]
            )

            for attempt_idx, (payload_text, speech_cfg) in enumerate(attempts):
                config = types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=speech_cfg,
                )
                logger.info(
                    f"Gemini TTS : Synthèse '{model_name}' [{voice_clean}] "
                    f"({len(clean_text)} car., essai {attempt_idx + 1})..."
                )
                response = client.models.generate_content(
                    model=model_name,
                    contents=payload_text,
                    config=config,
                )
                audio_bytes, mime_type, finish_reason, text_fb = self._extract_audio_from_response(response)
                if audio_bytes:
                    if self._decode_and_save_wav(audio_bytes, mime_type, output_file, normalize_peak=0.96):
                        return True, None
                    logger.warning(f"Gemini TTS : Audio décodé trop court/invalide sur '{model_name}'.")
                else:
                    logger.warning(
                        f"Gemini TTS : Pas de données audio sur '{model_name}' "
                        f"(finish_reason={finish_reason}, texte='{text_fb[:60]}')."
                    )
            return False, None

        ok = self._execute_with_quota_scheduler(keys, models_to_try, _do_single_request)
        if not ok:
            logger.error(f"Gemini TTS : Échec pour '{clean_text[:40]}...' après rotation des modèles et clés.")
        return ok

    def generate_dialogue_batch(self, turns, voice_map, output_file, target_lang="fr"):
        """
        Génère un lot complet de dialogue (jusqu'à 35-45 répliques, Multi-Speaker) en UN SEUL appel API.
        turns: liste de dicts {"speaker": "Speaker 1" ou "Speaker 2", "text": "..."}
        voice_map: {"Speaker 1": "Charon", "Speaker 2": "Aoede"}
        """
        if not turns or not output_file:
            return False

        os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
        keys = self._get_api_keys()
        if not keys:
            logger.error("Gemini TTS Batch : Aucune clé GOOGLE_API_KEY ou GEMINI_API_KEY trouvée.")
            return False

        try:
            from google.genai import types
        except ImportError:
            return False

        v1 = self.normalize_voice(voice_map.get("Speaker 1", "Puck"))
        v2 = self.normalize_voice(voice_map.get("Speaker 2", "Aoede"))
        models_to_try = self._get_models_to_try()

        script_lines = []
        speakers_used = set()
        for t in turns:
            spk_label = t.get("speaker", "Speaker 1")
            if spk_label not in ("Speaker 1", "Speaker 2"):
                spk_label = "Speaker 1"
            txt = re.sub(r'\s+', ' ', str(t.get("text", ""))).strip()
            if not txt:
                continue
            if txt[-1] not in ('.', '!', '?', ':', ';', '…'):
                txt += '.'
            speakers_used.add(spk_label)
            script_lines.append(f"{spk_label}: {txt}")

        if not script_lines:
            return False

        # Si toutes les lignes du lot ont le même locuteur, utiliser MultiSpeaker ou Single cleanly
        contents = "\n".join(script_lines)
        speech_cfg = self._build_multi_speaker_speech_config(types, v1, v2)

        def _do_batch_request(client, model_name, combo):
            config = types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=speech_cfg,
            )
            logger.info(
                f"Gemini TTS Batch : Envoi d'un bloc de {len(script_lines)} répliques "
                f"({len(contents)} car.) sur '{model_name}' [{v1} / {v2}]..."
            )
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            audio_bytes, mime_type, finish_reason, text_fb = self._extract_audio_from_response(response)
            if audio_bytes:
                if self._decode_and_save_wav(audio_bytes, mime_type, output_file, normalize_peak=0.96):
                    return True, None
            logger.warning(
                f"Gemini TTS Batch : Pas de données audio sur '{model_name}' "
                f"(finish_reason={finish_reason}, texte='{text_fb[:80]}')."
            )
            return False, None

        return self._execute_with_quota_scheduler(keys, models_to_try, _do_batch_request)
