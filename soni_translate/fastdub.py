import os
import re
import time
import shutil
import hashlib
import logging
import tempfile
import numpy as np
import soundfile as sf
import subprocess

from .logging_setup import logger

# ==============================================================================
# MAPPING INTELLIGENT DES ÉMOTIONS (FRANÇAIS -> FISH AUDIO TAGS)
# ==============================================================================
FISH_EMOTIONS_MAP = {
    "admiratif": "excited",
    "enthousiaste": "excited",
    "joyeux": "excited",
    "heureux": "excited",
    "charmeur": "calm",
    "séducteur": "calm",
    "dragueur": "calm",
    "amoureux": "calm",
    "curieux": "calm",
    "calme": "calm",
    "posé": "calm",
    "neutre": "calm",
    "confiant": "calm",
    "froide": "calm",
    "distante": "calm",
    "méprisante": "calm",
    "hautaine": "calm",
    "hésitante": "calm",
    "gênée": "calm",
    "intéressée": "excited",
    "mielleuse": "excited",
    "surpris": "surprised",
    "étonné": "surprised",
    "choqué": "surprised",
    "abasourdi": "surprised",
    "amusé": "laughing",
    "riant": "laughing",
    "moqueur": "laughing",
    "rigole": "laughing",
    "taquin": "laughing",
    "ironique": "laughing",
    "sarcastique": "laughing",
    "agacé": "angry",
    "énervé": "angry",
    "colère": "angry",
    "furieux": "angry",
    "irrité": "angry",
    "triste": "sad",
    "déçu": "sad",
    "désespéré": "sad",
    "chuchote": "whisper",
    "discret": "whisper",
    "secret": "whisper",
    "soupir": "sigh",
    "soulagé": "sigh",
    "fatigué": "sigh",
}

VALID_FISH_TAGS = {"excited", "laughing", "whisper", "angry", "surprised", "sad", "sigh", "calm"}

def normalize_emotion_for_fish(raw_tag):
    """Convertit une étiquette d'émotion en balise native Fish Audio."""
    if not raw_tag:
        return ""
    tag_clean = raw_tag.lower().strip("[] \t\r\n")
    if not tag_clean:
        return ""
    if tag_clean in VALID_FISH_TAGS:
        return f"[{tag_clean}]"
    mapped = FISH_EMOTIONS_MAP.get(tag_clean, "")
    if mapped:
        return f"[{mapped}]"
    return ""


def get_fastdub_voices():
    """Récupère la liste des voix disponibles (voice_library + Edge-TTS Henri/Denise)."""
    voices = []
    candidate_dirs = [
        "voice_library",
        os.path.join("soni_translate", "voice_library"),
        "/content/SoniTranslate/voice_library"
    ]
    for d in candidate_dirs:
        if os.path.exists(d):
            for f in os.listdir(d):
                if f.endswith((".wav", ".mp3", ".flac")):
                    name = os.path.splitext(f)[0]
                    if name not in voices:
                        voices.append(name)

    edge_popular = [
        "fr-FR-HenriNeural (Edge-TTS Homme)",
        "fr-FR-RemyMultilingualNeural (Edge-TTS Homme)",
        "fr-FR-DeniseNeural (Edge-TTS Femme)",
        "fr-FR-VivienneMultilingualNeural (Edge-TTS Femme)",
        "fr-FR-EloiseNeural (Edge-TTS Femme)"
    ]

    gemini_popular = [
        "Gemini/Puck (Gemini Homme)",
        "Gemini/Charon (Gemini Homme Grave)",
        "Gemini/Fenrir (Gemini Homme Énergique)",
        "Gemini/Aoede (Gemini Femme)",
        "Gemini/Kore (Gemini Femme Douce)",
        "Gemini/Leda (Gemini Femme Claire)",
        "Gemini/Zephyr (Gemini Neutre)"
    ]

    ordered = []
    # Voix personnalisées prioritaires si présentes
    for pref in ["ref_homme_fr", "ref_femme_fr"]:
        if pref in voices and pref not in ordered:
            ordered.append(pref)
    for v in voices:
        if v not in ordered:
            ordered.append(v)

    # Ajout des voix Gemini TTS
    for gv in gemini_popular:
        if gv not in ordered:
            ordered.append(gv)

    # Ajout des voix Edge-TTS
    for ev in edge_popular:
        if ev not in ordered:
            ordered.append(ev)

    return ordered


# ==============================================================================
# UTILITAIRES HORODATAGE SRT
# ==============================================================================
def seconds_to_srt_time(seconds):
    """Convertit des secondes flottantes en chaîne d'horodatage SRT 'HH:MM:SS,mmm'."""
    millis = int(round((seconds - int(seconds)) * 1000))
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

def srt_time_to_seconds(time_str):
    """Convertit n'importe quel horodatage (HH:MM:SS,mmm, HH:MM:SS.mmm, MM:SS:mmm, etc.) en secondes flottantes."""
    if not time_str:
        return 0.0
    time_str = str(time_str).strip().replace(',', '.')
    parts = time_str.split(':')
    if len(parts) >= 4:
        # e.g. 00:08:08:261 -> h=00, m=08, s=08, ms=261
        return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2]) + float('0.' + parts[3])
    elif len(parts) == 3:
        p0, p1, p2 = parts[0], parts[1], parts[2]
        if '.' in p2:
            return float(p0) * 3600 + float(p1) * 60 + float(p2)
        elif len(p2) >= 3 and not ('.' in p0 or '.' in p1):
            # Format m:s:ms (ex: 00:10:473 -> 10s 473ms)
            return float(p0) * 60 + float(p1) + float('0.' + p2)
        else:
            return float(p0) * 3600 + float(p1) * 60 + float(p2)
    elif len(parts) == 2:
        p0, p1 = parts[0], parts[1]
        if '.' in p1:
            return float(p0) * 60 + float(p1)
        elif len(p1) >= 3:
            return float(p0) + float('0.' + p1)
        else:
            return float(p0) * 60 + float(p1)
    try:
        return float(time_str)
    except Exception:
        return 0.0


# ==============================================================================
# DÉCOUPAGE INTELLIGENT DES SEGMENTS EN PHRASES & TOURS DE PAROLE (1-4s)
# ==============================================================================
DANGLING_WORDS = {
    'you', 'i', 'he', 'she', 'we', 'they', 'it', 'my', 'your', 'his', 'her', 'our', 'their',
    'a', 'an', 'the', 'and', 'or', 'but', 'so', 'if', 'because', 'why', 'what', 'who', 'how',
    'when', 'where', 'to', 'in', 'on', 'at', 'for', 'with', 'by', 'about', 'tu', 'je', 'il',
    'elle', 'on', 'nous', 'vous', 'ils', 'elles', 'mon', 'ton', 'son', 'ma', 'ta', 'sa',
    'mes', 'tes', 'ses', 'le', 'la', 'les', 'un', 'une', 'des', 'et', 'ou', 'mais', 'donc',
    'car', 'que', 'qui', 'ce', 'cet', 'cette', 'ces'
}

ABBREVIATIONS = {
    'mr.', 'mrs.', 'ms.', 'dr.', 'prof.', 'st.', 'vs.', 'u.s.', 'etc.', 'approx.', 'jr.', 'sr.'
}

STANDALONE_WORDS = {
    'yes', 'no', 'yeah', 'yep', 'nope', 'oui', 'non', 'ouais', 'cool', 'exactement',
    'merci', 'thanks', 'sure', 'ok', 'okay', 'bye', 'hello', 'salut', 'wow', 'yo', 'right'
}

def split_segment_into_dialogue_sentences(seg):
    """
    Découpe un gros segment de transcription (ex: 14s) en répliques naturelles et rythmées (1 à 4s) :
    1. Si des mots horodatés ('words') sont disponibles via Wav2Vec2 ou Gemini :
       Regroupe les mots en phrases grammaticales complètes sans jamais découper les sujets/pronoms orphelins.
    2. Si aucun mot horodaté n'est disponible (Whisper brut) :
       Découpe le texte sur les frontières de phrases ([.?!…]) et distribue le temps proportionnellement.
    """
    raw_text = str(seg.get("text", "")).strip()
    if not raw_text:
        return []

    words = seg.get("words", [])
    speaker = seg.get("speaker", "SPEAKER_00")
    seg_start = float(seg.get("start", 0.0))
    seg_end = float(seg.get("end", 0.0))
    seg_dur = max(0.1, seg_end - seg_start)

    # 1. CAS AVEC MOTS HORODATÉS (Wav2Vec2 ou Gemini ASR)
    valid_words = [
        w for w in words 
        if isinstance(w, dict) and (w.get("word") or w.get("text")) and "start" in w and "end" in w
    ]
    if valid_words and len(valid_words) >= 2:
        sub_segs = []
        cur_words = []
        for i, w in enumerate(valid_words):
            w_text = str(w.get("word") or w.get("text") or "").strip()
            if not w_text:
                continue
            cur_words.append(w)
            
            clean_word = re.sub(r'^[^\w]+|[^\w]+$', '', w_text).lower()
            ends_sentence = w_text[-1:] in ['.', '!', '?', '…'] and w_text.lower() not in ABBREVIATIONS
            
            pause_after = 0.0
            if i + 1 < len(valid_words):
                next_w = valid_words[i + 1]
                try:
                    pause_after = max(0.0, float(next_w.get("start", 0)) - float(w.get("end", 0)))
                except (ValueError, TypeError):
                    pass

            cur_start = float(cur_words[0]["start"])
            cur_end = float(cur_words[-1]["end"])
            cur_dur = max(0.0, cur_end - cur_start)
            cur_count = len(cur_words)

            should_split = False
            # 1. Ponctuation forte de fin de phrase
            if ends_sentence:
                if clean_word in STANDALONE_WORDS or cur_count >= 2 or cur_dur >= 0.8:
                    should_split = True
            # 2. Vrai silence conversationnel (>= 0.85s) avec phrase consistante
            elif pause_after >= 0.85:
                if clean_word not in DANGLING_WORDS and (cur_count >= 3 or cur_dur >= 1.0):
                    should_split = True
            # 3. Sécurité longueur excessive (>= 4.5s) pour éviter l'emballement TTS
            elif cur_dur >= 4.5:
                if (w_text[-1:] == ',' or pause_after >= 0.4) and cur_count >= 4 and clean_word not in DANGLING_WORDS:
                    should_split = True
                elif cur_dur >= 6.0 and clean_word not in DANGLING_WORDS:
                    should_split = True

            if should_split:
                w_str = " ".join(str(cw.get("word") or cw.get("text") or "").strip() for cw in cur_words)
                s_start = float(cur_words[0]["start"])
                s_end = float(cur_words[-1]["end"])
                if s_end <= s_start:
                    s_end = s_start + 0.4
                sub_segs.append({
                    "start": round(s_start, 3),
                    "end": round(s_end, 3),
                    "text": w_str,
                    "speaker": speaker,
                    "words": cur_words
                })
                cur_words = []

        if cur_words:
            w_str = " ".join(str(cw.get("word") or cw.get("text") or "").strip() for cw in cur_words)
            s_start = float(cur_words[0]["start"])
            s_end = float(cur_words[-1]["end"])
            if s_end <= s_start:
                s_end = s_start + 0.4
            
            # Si le reliquat est un mot isolé ou trop court, le rattacher au segment précédent
            if sub_segs and (len(cur_words) == 1 or (s_end - s_start) < 0.6):
                sub_segs[-1]["end"] = round(s_end, 3)
                sub_segs[-1]["text"] = sub_segs[-1]["text"] + " " + w_str
                if "words" in sub_segs[-1]:
                    sub_segs[-1]["words"].extend(cur_words)
            else:
                sub_segs.append({
                    "start": round(s_start, 3),
                    "end": round(s_end, 3),
                    "text": w_str,
                    "speaker": speaker,
                    "words": cur_words
                })

        if sub_segs:
            return sub_segs

    # 2. CAS TEXTE BRUT : DÉCOUPAGE RÉGEX ET INTERPOLATION TEMPORELLE (AVEC SUPPORT CHINOIS / CJK)
    is_cjk = bool(re.search(r'[\u4e00-\u9fff]', raw_text))
    if is_cjk:
        # Découpage sur ponctuation chinoise de fin de phrase : 。！？…
        sentences = [s.strip() for s in re.split(r'(?<=[。！？…])', raw_text) if s.strip()]
        # Si aucune ponctuation forte et segment anormalement long (>= 8.0s), découper sur les points-virgules
        if len(sentences) <= 1 and seg_dur >= 8.0:
            sentences = [s.strip() for s in re.split(r'(?<=[；])', raw_text) if s.strip()]
    else:
        sentences = [s.strip() for s in re.split(r'(?<=[.!?…])\s+', raw_text) if s.strip()]

    if len(sentences) <= 1:
        return [seg]

    # Regrouper les micro-fragments accidentels avec la phrase voisine
    merged_sentences = []
    for s in sentences:
        is_tiny = (len(s) <= 3) if is_cjk else (len(s.split()) <= 2 or len(s) <= 4)
        has_end_punct = s[-1:] in ['.', '!', '?', '…', '。', '！', '？']
        if merged_sentences and is_tiny and not has_end_punct:
            separator = "" if is_cjk else " "
            merged_sentences[-1] += separator + s
        else:
            merged_sentences.append(s)

    if len(merged_sentences) <= 1:
        return [seg]

    total_weight = sum(max(len(s), 1) if is_cjk else max(len(s.split()), 1) for s in merged_sentences)
    sub_segs = []
    cur_start = seg_start

    for s in merged_sentences:
        weight = max(len(s), 1) if is_cjk else max(len(s.split()), 1)
        dur = (weight / total_weight) * seg_dur
        s_end = min(seg_end, cur_start + dur)
        if s_end <= cur_start:
            s_end = cur_start + 0.4
        sub_segs.append({
            "start": round(cur_start, 3),
            "end": round(s_end, 3),
            "text": s,
            "speaker": speaker
        })
        cur_start = s_end

    return sub_segs


def merge_only_broken_word_fragments(segments, max_gap=0.9):
    """
    Rattache UNIQUEMENT les fragments grammaticaux incomplets (mots orphelins sans ponctuation)
    à leur phrase suivante (ex: "You" + "look amazing." -> "You look amazing.").
    NE FUSIONNE JAMAIS deux répliques complètes ayant une ponctuation de fin ([.?!…])
    afin de préserver STRICTEMENT la séparation des locuteurs (Speaker 1 / Speaker 2).
    """
    if not segments or len(segments) <= 1:
        return segments

    merged = []
    i = 0
    while i < len(segments):
        cur = dict(segments[i])
        
        while i + 1 < len(segments):
            nxt = segments[i + 1]
            gap = float(nxt["start"]) - float(cur["end"])
            
            cur_text = cur.get("text", "").strip()
            nxt_text = nxt.get("text", "").strip()
            cur_words = cur_text.split()
            
            clean_last = re.sub(r'^[^\w]+|[^\w]+$', '', cur_words[-1] if cur_words else '').lower()
            ends_punct = cur_text[-1:] in ['.', '!', '?', '…', '。', '！', '？']
            
            # Ne fusionne QUE si cur est manifestement un mot brisé/incomplet (sans ponctuation de fin)
            is_broken_fragment = False
            if not ends_punct:
                if len(cur_words) == 1 or clean_last in DANGLING_WORDS:
                    is_broken_fragment = True

            if is_broken_fragment and gap <= max_gap:
                cur["end"] = nxt["end"]
                cur["text"] = f"{cur_text} {nxt_text}".strip()
                if "words" in cur and "words" in nxt:
                    cur["words"].extend(nxt.get("words", []))
                i += 1
            else:
                break
        
        merged.append(cur)
        i += 1

    return merged


# ==============================================================================
# 1. TRANSCRIPTION BRUTE VERS FORMAT SRT (WHISPER / GEMINI)
# ==============================================================================
def transcribe_media_to_srt(media_path, asr_model="large-v3", source_lang="en", compute_type="float16"):
    """
    Extrait l'audio d'une vidéo/audio et génère la transcription brute au format SRT,
    scindée intelligemment phrase par phrase (1 à 3 secondes).
    """
    if not media_path or not os.path.exists(media_path):
        raise FileNotFoundError(f"Fichier média introuvable : {media_path}")

    temp_dir = tempfile.mkdtemp(prefix="fastdub_asr_")
    temp_wav = os.path.join(temp_dir, "extracted_audio.wav")

    logger.info(f"FastDub ASR : Extraction audio depuis {media_path}...")
    cmd_extract = [
        "ffmpeg", "-y", "-i", media_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        temp_wav
    ]
    subprocess.run(cmd_extract, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

    # Normalisation du modèle ASR pour correspondre exactement à ASR_MODEL_OPTIONS
    raw_asr = str(asr_model).lower().strip()
    if "gemini" in raw_asr:
        asr_selected = "Gemini 3.5 Transcribe"
    elif "large-v3" in raw_asr or "large_v3" in raw_asr:
        asr_selected = "large-v3"
    elif "large-v2" in raw_asr or "large_v2" in raw_asr:
        asr_selected = "large-v2"
    elif "medium" in raw_asr:
        asr_selected = "medium"
    elif "small" in raw_asr:
        asr_selected = "small"
    elif "base" in raw_asr:
        asr_selected = "base"
    elif "tiny" in raw_asr:
        asr_selected = "tiny"
    else:
        asr_selected = "large-v3"

    import torch
    if compute_type == "float16" and not torch.cuda.is_available():
        compute_type = "int8"

    logger.info(f"FastDub ASR : Lancement de la transcription ({asr_selected}, {compute_type})...")
    from soni_translate.speech_segmentation import transcribe_speech
    
    audio, result = transcribe_speech(
        audio_wav=temp_wav,
        asr_model=asr_selected,
        compute_type=compute_type,
        batch_size=8,
        SOURCE_LANGUAGE=source_lang or "en",
        literalize_numbers=True,
        segment_duration_limit=15
    )

    # Tentative d'alignement phonétique Wav2Vec2 pour obtenir les mots horodatés
    if asr_selected != "Gemini 3.5 Transcribe":
        try:
            from soni_translate.speech_segmentation import align_speech
            logger.info("FastDub ASR : Lancement de l'alignement phonétique Wav2Vec2...")
            aligned_result = align_speech(audio, result)
            if aligned_result and aligned_result.get("segments"):
                result = aligned_result
                logger.info(f"FastDub ASR : Alignement Wav2Vec2 réussi ({len(result.get('segments', []))} segments).")
        except Exception as e_align:
            logger.warning(f"FastDub ASR : Alignement Wav2Vec2 non disponible ({e_align}), utilisation du découpage intelligent de phrases.")

    raw_segments = result.get("segments", [])
    if not raw_segments:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return ""

    # Conservation intégrale de la segmentation naturelle Whisper d'origine
    fine_segments = raw_segments

    # Détection si plusieurs locuteurs sont étiquetés (ex: Gemini ou Diarization)
    speakers_in_result = set(s.get("speaker") for s in fine_segments if s.get("speaker"))
    has_multiple_speakers = len(speakers_in_result) > 1

    # Construction du texte SRT
    srt_lines = []
    for idx, seg in enumerate(fine_segments, 1):
        start_str = seconds_to_srt_time(float(seg["start"]))
        end_str = seconds_to_srt_time(float(seg["end"]))
        text = str(seg.get("text", "")).strip()
        spk = seg.get("speaker")
        if has_multiple_speakers and spk:
            text = f"{spk}: {text}"
        srt_lines.append(f"{idx}\n{start_str} --> {end_str}\n{text}\n")

    shutil.rmtree(temp_dir, ignore_errors=True)

    # Libération immédiate et agressive de la VRAM après transcription et alignement
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            free_v = torch.cuda.mem_get_info()[0] / (1024 ** 3)
            tot_v = torch.cuda.mem_get_info()[1] / (1024 ** 3)
            logger.info(f"FastDub ASR : VRAM libérée avec succès (VRAM libre: {free_v:.2f} Go / {tot_v:.2f} Go).")
    except Exception:
        pass

    return "\n".join(srt_lines).strip()


# ==============================================================================
# 2. ADAPTATION VIA MASTER PROMPT GEMINI (1 SEUL APPEL API)
# ==============================================================================
FAST_DUB_MASTER_PROMPT = """**RÔLE ET MISSION :**
Tu es l'Adaptateur en Chef et Directeur Artistique de doublage français pour des vidéos virales de type **"Gold Digger Prank"**, caméras cachées et micro-trottoirs de drague aux USA.
Ta mission : transformer la transcription anglaise horodatée en un script de doublage français oral, ultra-naturel, percutant et parfaitement synchronisé avec les durées d'origine pour la synthèse vocale TTS.

**1. STRUCTURE NARRATIVE & RÔLES :**
- **Speaker 1 (L'Homme / Le Piégeur / Le Créateur)** :
  * Il aborde les filles dans la rue d'un ton détendu, charmeur ou taquin.
  * C'est lui qui possède la supercar / voiture de luxe (Lamborghini, Ferrari, BMW...).
  * C'est lui qui parle à la caméra cachée en aparté et qui fait les transitions pour ses abonnés.
- **Speaker 2 (La Fille abordée)** :
  * *Cas typique (Gold Digger)* : Méfiante, froide, occupée ou distante au début ("I have a boyfriend", "I'm busy", "My name's not here"). Dès qu'elle voit la voiture ou le signe de richesse, son énergie bascule radicalement : elle devient curieuse, mielleuse, charmeuse, flatteuse ("Is this your car?", "You must got money", "Can I get a ride?").
  * *Cas des filles sympas* : Certaines filles restent naturelles, polies ou souriantes dès le début. Adapte leur ton sans forcer d'agressivité.

**2. PHARES D'ANCRAGE LEXICAUX (RÈGLES D'ATTRIBUTION ABSOLUES) :**
Utilise ces expressions anglaises clés comme repères 100% indiscutables dans le texte :
- **Phrases EXCLUSIVES à Speaker 1 (L'Homme)** :
  * Abordage & compliments : *"Excuse me"*, *"How you doing?"*, *"You look amazing"*, *"What's your name?"*, *"Can I get your number / Insta?"*, *"Have a nice day"*, *"Take care"*.
  * Apartés caméra cachée : *"Another failed attempt"*, *"She's walking back"*, *"Look at her"*, *"Whole energy change"*, *"I spoke too soon"*.
  * Réactions propriétaire voiture : *"Yeah, it's mine"*, *"It's a Lambo / Ferrari"*, *"Hop in"*, *"Just kidding, I don't like gold diggers"*, *"I gotta go alone"*.
  * Transitions & CTA viewers : *"Drop a like"*, *"Subscribe guys"*, *"Lâchez un pouce bleu"*, *"Stay safe out there"*.
- **Phrases EXCLUSIVES à Speaker 2 (La Fille)** :
  * Rejet initial : *"I have a boyfriend / a man"*, *"My name's not here"*, *"I'm in a rush / busy"*, *"I'm waiting for someone"*, *"No thank you"*.
  * Intérêt soudain pour la richesse : *"Wait, is this your car?"*, *"What car is that?"*, *"What do you do for a living?"*, *"You must got money"*, *"Can you take me with you?"*, *"You're actually cute"*.

**3. HEURISTIQUE DES ÉCARTS TEMPORELS (SILENCES DU SRT) :**
Analyse les timestamps pour comprendre les mouvements spatiaux des personnages :
- **Écart court (< 1.5s entre deux répliques)** : C'est du **ping-pong conversationnel direct** en face-à-face. Applique l'alternance stricte (Speaker 1 -> Speaker 2 -> Speaker 1 -> Speaker 2).
- **Écart long (> 3.0s de silence dans le SRT)** : C'est une **rupture de scène ou un déplacement physique** :
  * Soit la fille s'est éloignée et le mec marche vers sa voiture en chuchotant à la caméra -> **Speaker 1 [whisper]**.
  * Soit la fille a aperçu la supercar, a fait demi-tour et revient interpeller le mec -> **Speaker 2 [curieux] ou [charmeur]**.

**4. PRINCIPE DU PING-PONG CONVERSATIONNEL (TURN-TAKING) :**
En face-à-face, les répliques s'alternent presque systématiquement :
Speaker 1 -> Speaker 2 -> Speaker 1 -> Speaker 2.
Une répétition du même Speaker (ex: Speaker 1 deux fois de suite) ne doit arriver QUE si :
a) Le créateur commente la scène tout seul face caméra.
b) Le créateur fait un appel aux abonnés / conseil (CTA).
c) Un interlocuteur hésite et complète sa propre pensée.

**5. COMPILATIONS MULTI-PRANKS & PHASES DE TRANSITION :**
- Entre deux pranks ou en cours de vidéo, le créateur s'adresse souvent directement à son audience (*"Lâchez un pouce bleu, abonnez-vous les gars !"*, *"C'est parti pour la suivante !"*, conseils de drague/michtos...).
- **RÈGLE FORMELLE :** Tout appel à l'action (like/abonnement), conseil face caméra ou phrase de transition est **OBLIGATOIREMENT Speaker 1 (Le Créateur)** avec l'émotion `[excited]`, `[amuse]` ou `[calme]`.
- Après cette transition, un nouveau prank démarre : Speaker 1 reste le créateur, mais Speaker 2 devient une **nouvelle fille** (la dynamique repart de zéro).

**6. RÈGLES DE CALIBRAGE RYTHMIQUE (LABIALE & TEMPO) :**
- **VÉLOCITÉ MAXIMALE :** Le français est naturellement plus long que l'anglais. Tu dois CONDENSER et PUNCHER pour respecter strictement la durée originale sans accélérer la voix TTS :
  * Réplique < 1.5s : 3 à 5 mots percutants max.
  * Réplique 2.0s à 3.5s : 6 à 9 mots max.
  * Réplique > 4.0s : 12 à 15 mots max.
- **STYLE STREET / PARLÉ VIVANT :**
  * Tutoiement direct et immédiat.
  * Bannis le français formel : supprime les "ne" de négation ("J'sais pas", "T'as pas vu", "C'est mort", "Laisse tomber").
  * Vocabulaire percutant : "Caisse" / "Bagnole", "Fric" / "Cash" / "Oseille", "Râteau", "Michto".
  * Ponctuation orale : utilise des virgules pour les micro-respirations et des points d'interrogation pour l'intonation TTS.

**7. BALISES D'ÉMOTIONS (NATIVES POUR FISH AUDIO TTS) :**
Place obligatoirement une balise entre crochets au début de chaque réplique :
- Pour le mec : [charmeur], [amuse], [calme], [whisper], [moqueur], [taquin], [ironique], [excited]
- Pour la fille : [froide], [distante], [surpris], [curieux], [charmeur], [mielleuse], [amuse], [agace], [choque]
- Balises natives reconnues : [excited], [laughing], [whisper], [angry], [surprised], [sad], [calm]

**8. EXEMPLES TYPES (FEW-SHOT LEARNING) :**
Exemple 1 (Abordage & Râteau) :
1
00:00:01,186 --> 00:00:03,800
Speaker 1: [charmeur] Salut ! T'es magnifique, c'est quoi ton prénom ?
2
00:00:04,100 --> 00:00:06,200
Speaker 2: [froide] Je suis occupée, et j'ai un copain.
3
00:00:06,500 --> 00:00:08,900
Speaker 1: [calme] Ça marche, passe une bonne journée alors !

Exemple 2 (Aparté & Demi-tour) :
4
00:00:15,000 --> 00:00:20,000
Speaker 1: [whisper] Bon, un râteau de plus... Attends, elle a vu la caisse, elle fait demi-tour direct !

Exemple 3 (Le Pivot de la voiture) :
5
00:00:22,000 --> 00:00:24,500
Speaker 2: [mielleuse] Re-salut... Dis, c'est ta voiture la Lamborghini ?
6
00:00:24,800 --> 00:00:26,500
Speaker 1: [amuse] Ouais, c'est la mienne. Tu kiffes ?
7
00:00:26,800 --> 00:00:29,400
Speaker 2: [charmeur] Elle est folle... T'as l'air d'avoir du fric toi, avoue...

Exemple 4 (Transition / Compilations) :
8
00:01:10,000 --> 00:01:13,200
Speaker 1: [excited] Lâchez un gros pouce bleu et abonnez-vous les gars ! C'est parti pour la suivante !

**FORMAT STRICT DE SORTIE :**
Conserve strictement la numérotation et les horodatages originaux de chaque segment.
Numéro
HH:MM:SS,mmm --> HH:MM:SS,mmm
Speaker X: [émotion] Texte français adapté

**RÈGLE D'OR ABSOLUE : UN SEUL LOCUTEUR PAR BLOC SRT !**
Chaque numéro de bloc SRT correspond à UNE SEULE personne qui parle (Speaker 1 OU Speaker 2).
- INTERDICTION ABSOLUE de mettre deux répliques pour deux personnes dans le même bloc.
- INTERDICTION ABSOLUE d'utiliser des tirets '-' de dialogue pour faire parler deux personnes dans un même bloc (ex: "Attends, c'est ta caisse ? - Ouais, c'est ma caisse." est TOTALEMENT INTERDIT).
- Chaque bloc SRT en entrée est la réplique d'UNE SEULE personne. Traduis UNIQUEMENT ce que dit cette personne dans ce bloc sans inventer la suite ou la réponse !
- Chaque bloc SRT doit comporter EXACTEMENT 3 lignes :
  1. Le numéro
  2. L'horodatage original
  3. "Speaker X: [émotion] Texte français"

(Ne mets JAMAIS de crochets autour de 'Speaker X'. Ne renvoie AUCUN commentaire, explication ou balise markdown ```. Commence directement par le premier numéro de bloc)."""

def enforce_srt_timestamps(generated_srt, original_srt):
    """
    Assure une fidélité temporelle absolue à 100% :
    Pour chaque bloc numéroté k dans le texte généré par l'IA,
    remplace intégralement la ligne d'horodatage par l'horodatage EXACT d'origine
    du bloc k de original_srt, peu importe le format ou les hallucinations du LLM.
    """
    if not generated_srt or not original_srt:
        return generated_srt

    gen_norm = generated_srt.replace('\r\n', '\n').strip()
    orig_norm = original_srt.replace('\r\n', '\n').strip()

    # 1. Extraction de tous les blocs d'origine
    orig_time_map = {}
    raw_orig_blocks = re.split(r'\n\s*\n', orig_norm)
    for b in raw_orig_blocks:
        b_lines = [l.strip() for l in b.split('\n') if l.strip()]
        if len(b_lines) >= 2:
            idx_match = re.match(r'^(\d+)$', b_lines[0])
            time_match = re.search(r'(\d{1,2}:\d{2}:\d{2}[,\.]\d{3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[,\.]\d{3})', b_lines[1])
            if idx_match and time_match:
                orig_time_map[int(idx_match.group(1))] = time_match.group(1).replace('.', ',')

    if not orig_time_map:
        return generated_srt

    # 2. Reconstruction des blocs générés
    raw_gen_blocks = re.split(r'\n\s*\n', gen_norm)
    reconstructed_blocks = []

    for b in raw_gen_blocks:
        lines = [l.strip() for l in b.split('\n') if l.strip()]
        if not lines:
            continue

        idx = None
        start_line_idx = 0
        for i, l in enumerate(lines):
            m = re.match(r'^(\d+)$', l)
            if m:
                idx = int(m.group(1))
                start_line_idx = i
                break

        if idx is None or idx not in orig_time_map:
            reconstructed_blocks.append("\n".join(lines))
            continue

        orig_time = orig_time_map[idx]
        
        content_lines = []
        found_arrow = False
        for l in lines[start_line_idx + 1:]:
            if '-->' in l and not found_arrow:
                found_arrow = True
                continue
            content_lines.append(l)

        if not found_arrow and len(lines) > start_line_idx + 1:
            content_lines = lines[start_line_idx + 2:]

        content_str = "\n".join(content_lines).strip()
        reconstructed_blocks.append(f"{idx}\n{orig_time}\n{content_str}")

    return "\n\n".join(reconstructed_blocks).strip()


def split_srt_into_cue_chunks(srt_text, chunk_size=70):
    """
    Découpe un texte SRT en sous-blocs de N répliques (cues) complètes
    pour éviter d'atteindre la limite max_output_tokens (8192) des LLM.
    """
    clean_text = srt_text.replace('\r\n', '\n').strip()
    raw_blocks = re.split(r'\n\s*\n', clean_text)
    valid_blocks = [b.strip() for b in raw_blocks if b.strip() and re.search(r'\d{1,2}:\d{2}:\d{2}', b)]
    if len(valid_blocks) <= chunk_size:
        return [clean_text]

    chunks = []
    for i in range(0, len(valid_blocks), chunk_size):
        chunk = "\n\n".join(valid_blocks[i:i + chunk_size])
        chunks.append(chunk)
    return chunks


def _call_gemini_or_groq_srt(input_text, sys_instruction, model_name="gemini-3.5-flash-lite"):
    """
    Exécute l'appel API LLM (Gemini avec fallback Groq) pour un segment de texte SRT.
    """
    if not input_text or not input_text.strip():
        return ""

    from soni_translate.translate_segments import get_gemini_api_keys
    keys = get_gemini_api_keys()
    if not keys:
        raise ValueError("Clé GOOGLE_API_KEY manquante. Renseigne ta clé Gemini pour utiliser l'adaptation automatique.")

    from google import genai
    from google.genai import types

    candidates = []
    for cand in [model_name, "gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]:
        if cand and cand not in candidates:
            candidates.append(cand)
    last_err = None

    for key in keys:
        client = genai.Client(api_key=key)
        for m in candidates:
            try:
                response = client.models.generate_content(
                    model=m,
                    contents=input_text.strip(),
                    config=types.GenerateContentConfig(
                        system_instruction=sys_instruction,
                        temperature=0.3,
                        max_output_tokens=8192
                    )
                )
                raw_out = response.text.strip()
                clean_out = re.sub(r'^```(?:srt)?\s*', '', raw_out)
                clean_out = re.sub(r'\s*```$', '', clean_out).strip()
                first_num_match = re.search(r'(?:\A|\n)(\d+\s*\n\s*\d{1,2}:\d{2}:\d{2})', clean_out)
                if first_num_match:
                    clean_out = clean_out[first_num_match.start(1):].strip()
                return clean_out
            except Exception as e:
                last_err = e
                logger.warning(f"FastDub LLM tentative '{m}' a échoué ({e}). Essai suivant...")
                continue

    # Fallback optionnel Groq si Gemini échoue
    groq_key = os.getenv("GROQ_API_KEY") or os.getenv("groq_api_key")
    if groq_key:
        try:
            logger.info("FastDub : Bascule de secours sur Groq LLaMA-3.3 70B...")
            from openai import OpenAI
            import httpx
            g_client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=groq_key, http_client=httpx.Client(timeout=60))
            chat = g_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": sys_instruction},
                    {"role": "user", "content": input_text.strip()}
                ],
                model="llama-3.3-70b-versatile",
                temperature=0.3,
                max_tokens=8000
            )
            raw_groq = chat.choices[0].message.content.strip()
            clean_groq = re.sub(r'^```(?:srt)?\s*', '', raw_groq)
            clean_groq = re.sub(r'\s*```$', '', clean_groq).strip()
            first_num_match = re.search(r'(?:\A|\n)(\d+\s*\n\s*\d{1,2}:\d{2}:\d{2})', clean_groq)
            if first_num_match:
                clean_groq = clean_groq[first_num_match.start(1):].strip()
            return clean_groq
        except Exception as ge:
            logger.error(f"Secours Groq FastDub échoué : {ge}")

    if last_err:
        raise last_err
    return ""


def adapt_script_gemini(srt_text, custom_prompt=None, model_name="gemini-3.5-flash-lite"):
    """
    Envoie le script SRT complet à Gemini (par lots si > 70 répliques) pour produire le script de doublage adapté.
    Garantit une fidélité temporelle absolue et aucune troncature de jetons.
    """
    if not srt_text or not srt_text.strip():
        return ""

    sys_instruction = custom_prompt.strip() if custom_prompt and custom_prompt.strip() else FAST_DUB_MASTER_PROMPT

    chunks = split_srt_into_cue_chunks(srt_text, chunk_size=70)
    adapted_parts = []

    for idx, chk in enumerate(chunks):
        if len(chunks) > 1:
            logger.info(f"FastDub Gemini : Adaptation du lot {idx + 1}/{len(chunks)} ({len(chk)} car.)...")
        else:
            logger.info(f"FastDub Gemini : Adaptation du script ({len(chk)} car.)...")
        part = _call_gemini_or_groq_srt(chk, sys_instruction, model_name=model_name)
        adapted_parts.append(part)

    full_adapted = "\n\n".join(p for p in adapted_parts if p.strip()).strip()
    # Rétablissement strict des horodatages originaux pour éliminer toute hallucination
    full_adapted = enforce_srt_timestamps(full_adapted, srt_text)
    return full_adapted


def translate_dubbing_script(script_text, target_lang="fr", model_name="gemini-3.5-flash-lite"):
    """
    Traduit et adapte localement le script de doublage (par exemple du Français vers l'Espagnol, l'Anglais, etc.)
    en préservant strictement les horodatages, les locuteurs (Speaker 1/2) et les balises d'émotions.
    Si la langue cible est le français, renvoie directement le script sans aucun appel API.
    """
    if not script_text or not script_text.strip():
        return ""

    clean_code = "fr"
    clean_name = "Français"
    lang_mapping = {
        "fr": "Français",
        "es": "Espagnol",
        "en": "Anglais",
        "pt": "Portugais",
        "it": "Italien",
        "de": "Allemand",
        "ru": "Russe",
        "ar": "Arabe",
        "ja": "Japonais",
        "zh": "Chinois",
        "ko": "Coréen"
    }
    raw_lower = str(target_lang).lower()
    for code, name in lang_mapping.items():
        if code in raw_lower or name.lower() in raw_lower:
            clean_code = code
            clean_name = name
            break

    # Si c'est déjà du français, aucune traduction nécessaire : copie directe instantanée !
    if clean_code == "fr":
        logger.info("FastDub : Langue cible française demandée, réutilisation directe du script français édité.")
        return script_text.strip()

    logger.info(f"FastDub : Traduction et localisation du script vers '{clean_name}' ({clean_code})...")

    translate_instruction = f"""**RÔLE :**
Tu es un Expert Adaptateur et Directeur Artistique de Doublage Rythmique Multimodal.
Ta mission : traduire et adapter localement ce script de doublage français pour des vidéos de type "Gold Digger Prank" / caméras cachées vers la langue cible : **{clean_name} ({clean_code})**.

**RÈGLES D'ADAPTATION STRICTES :**
1. **CONSERVER EXACTEMENT :**
   - La numérotation de chaque bloc.
   - Les horodatages exacts (HH:MM:SS,mmm --> HH:MM:SS,mmm).
   - Les étiquettes des locuteurs ("Speaker 1:", "Speaker 2:").
   - Les balises d'émotions entre crochets au début de chaque réplique (ex: [charmeur], [froide], [amuse], [whisper], [curieux], [excited]...).
2. **STYLE ET LOCALISATION NATURELLE :**
   - Traduis dans un registre **oral, vivant, jeune et contemporain (street / slang / argot naturel)** propre à la culture de la langue cible ({clean_name}).
   - Reste percutant et condensé : le texte traduit doit respecter la durée exacte de la réplique (ne fais pas de phrases trop longues pour le TTS).
3. **FORMAT STRICT DE SORTIE :**
   Numéro
   HH:MM:SS,mmm --> HH:MM:SS,mmm
   Speaker X: [émotion] Texte traduit et adapté

(Commence directement par le premier numéro de bloc sans aucun commentaire, explication ou balises markdown ```)."""

    chunks = split_srt_into_cue_chunks(script_text, chunk_size=70)
    translated_parts = []

    for idx, chk in enumerate(chunks):
        if len(chunks) > 1:
            logger.info(f"FastDub : Traduction vers {clean_name} du lot {idx + 1}/{len(chunks)}...")
        part = _call_gemini_or_groq_srt(chk, translate_instruction, model_name=model_name)
        translated_parts.append(part)

    full_translated = "\n\n".join(p for p in translated_parts if p.strip()).strip()
    full_translated = enforce_srt_timestamps(full_translated, script_text)
    return full_translated



# ==============================================================================
# 3. PARSEUR DE SCRIPT DE DOUBLAGE FASTDUB
# ==============================================================================
def clean_script_to_pure_srt(script_text):
    """
    Convertit un script de doublage (avec Speaker 1/2 et balises [émotion])
    en sous-titres SRT purs et professionnels prêts à être importés sur YouTube Studio :
    Uniquement Numérotation + Horodatages + Texte du dialogue propre (sans tags ni balises).
    """
    if not script_text or not script_text.strip():
        return ""

    line_pattern = re.compile(
        r'^\s*(?P<start>(?:\d{1,2}:){1,3}\d{1,3}(?:[,\.]\d{1,3})?)\s*(?:-->|->|—>|–>)\s*(?P<end>(?:\d{1,2}:){1,3}\d{1,3}(?:[,\.]\d{1,3})?)\s*$',
        re.MULTILINE
    )

    clean_text = script_text.replace('\r\n', '\n')
    matches = list(line_pattern.finditer(clean_text))
    if not matches:
        return ""

    speaker_regex = re.compile(
        r'^(?:[\*\s#_]*(?:Speaker\s*(\d+)|(Homme|Femme)|SPEAKER_(\d+))[\*\s_]*[:\-–]\s*[\*\s_]*)(.*)$',
        re.IGNORECASE
    )
    emotion_regex = re.compile(r'\[[^\]]+\]\s*')

    srt_blocks = []
    cue_counter = 1

    for idx, m in enumerate(matches):
        raw_start = m.group('start').strip().replace('.', ',')
        raw_end = m.group('end').strip().replace('.', ',')

        def normalize_ts(ts):
            ts = ts.replace(';', ':')
            parts = ts.split(':')
            if len(parts) == 4:
                return f"{parts[0]:0>2}:{parts[1]:0>2}:{parts[2]:0>2},{parts[3]:0<3}"
            elif len(parts) == 2:
                return f"00:{parts[0]:0>2}:{parts[1]}"
            elif len(parts) == 3:
                return f"{parts[0]:0>2}:{parts[1]:0>2}:{parts[2]}"
            return ts

        start_str = normalize_ts(raw_start)
        end_str = normalize_ts(raw_end)

        text_start = m.end()
        text_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(clean_text)
        chunk = clean_text[text_start:text_end].strip()

        raw_lines = [l.strip() for l in chunk.split('\n') if l.strip()]
        dialogue_lines = []
        for l in raw_lines:
            if re.match(r'^(?:#{1,4}\s*)?\d+[\.\)]?$', l):
                continue
            spk_m = speaker_regex.match(l)
            if spk_m:
                line_content = spk_m.group(4).strip()
            else:
                line_content = re.sub(r'^(?:[\*\s#_]*(?:Speaker\s*\d+|Homme|Femme)[\*\s_]*[:\-–]\s*[\*\s_]*)', '', l, flags=re.IGNORECASE).strip()

            line_content = emotion_regex.sub('', line_content).strip()
            line_content = line_content.strip('"\'*')
            if line_content:
                dialogue_lines.append(line_content)

        if not dialogue_lines:
            continue

        clean_dialogue = ' '.join(dialogue_lines).strip()
        srt_blocks.append(f"{cue_counter}\n{start_str} --> {end_str}\n{clean_dialogue}\n")
        cue_counter += 1

    return '\n'.join(srt_blocks).strip()


def parse_dubbing_script(script_text):
    """
    Parseur ultra-robuste avec réparation automatique d'horodatages :
    Répare automatiquement les horodatages tronqués (ex: 00:10:473 -> 00:04:10,473),
    les erreurs de frappe (start > end), les séparateurs colons/virgules/points,
    et garantit que 100% des répliques horodatées sont extraites et doublées.
    """
    if not script_text or not script_text.strip():
        return []

    clean_text = script_text.replace('\r\n', '\n')

    # Capture universelle de toutes les lignes d'horodatage fléchées
    line_pattern = re.compile(
        r'^\s*(?P<start>(?:\d{1,2}:){1,3}\d{1,3}(?:[,\.]\d{1,3})?)\s*(?:-->|->|—>|–>)\s*(?P<end>(?:\d{1,2}:){1,3}\d{1,3}(?:[,\.]\d{1,3})?)\s*$',
        re.MULTILINE
    )

    matches = list(line_pattern.finditer(clean_text))
    if not matches:
        logger.warning("FastDub : Aucun horodatage fléché trouvé dans le script.")
        return []

    speaker_regex = re.compile(
        r'^(?:[\*\s#_]*(?:Speaker\s*(\d+)|(Homme|Femme)|SPEAKER_(\d+))[\*\s_]*[:\-–]\s*[\*\s_]*)(.*)$',
        re.IGNORECASE
    )
    emotion_regex = re.compile(r'^\[([^\]]+)\]\s*(.*)$')

    parsed_dialogues = []
    prev_end_sec = 0.0

    for idx, m in enumerate(matches):
        raw_start = m.group('start')
        raw_end = m.group('end')

        end_sec = srt_time_to_seconds(raw_end)
        start_sec = srt_time_to_seconds(raw_start)

        # Réparation intelligente de start_sec si tronqué (ex: '00:10:473' alors que end='00:04:11,374')
        if end_sec > 60.0 and start_sec < 60.0 and (end_sec - start_sec) > 30.0:
            minute_base = int(end_sec // 60) * 60
            candidate_start = minute_base + start_sec
            if candidate_start > end_sec:
                candidate_start -= 60.0
            if 0 < (end_sec - candidate_start) <= 20.0:
                start_sec = candidate_start

        # Réparation si start_sec >= end_sec (ex: faute de frappe comme 354: start 10m06s, end 8m11s)
        if start_sec >= end_sec or (end_sec - start_sec) > 25.0 or start_sec < (prev_end_sec - 2.0):
            if prev_end_sec > 0 and prev_end_sec < end_sec and (end_sec - prev_end_sec) <= 12.0:
                start_sec = prev_end_sec
            else:
                start_sec = max(0.0, end_sec - 1.2)

        if end_sec <= start_sec:
            end_sec = start_sec + 0.5

        prev_end_sec = end_sec

        text_start = m.end()
        text_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(clean_text)
        chunk = clean_text[text_start:text_end].strip()

        raw_lines = [l.strip() for l in chunk.split('\n') if l.strip()]
        cleaned_lines = []
        for l in raw_lines:
            if re.match(r'^(?:#{1,4}\s*)?\d+[\.\)]?$', l):
                continue
            cleaned_lines.append(l)

        if not cleaned_lines:
            continue

        sub_cues = []
        for l in cleaned_lines:
            if speaker_regex.match(l):
                sub_cues.append(l)
            elif sub_cues:
                sub_cues[-1] += " " + l
            else:
                sub_cues.append(l)

        total_weight = sum(max(len(c.split()), 1) for c in sub_cues)
        cue_start = start_sec
        block_dur = max(end_sec - start_sec, 0.4)

        for c_text in sub_cues:
            weight = max(len(c_text.split()), 1)
            dur = (weight / max(total_weight, 1)) * block_dur
            cue_end = min(end_sec, cue_start + dur)
            if cue_end <= cue_start:
                cue_end = cue_start + 0.4

            speaker_id = 1
            emotion_tag = ""
            speech_text = c_text

            spk_match = speaker_regex.match(c_text)
            if spk_match:
                if spk_match.group(1):
                    speaker_id = int(spk_match.group(1))
                elif spk_match.group(2):
                    speaker_id = 2 if "femme" in spk_match.group(2).lower() else 1
                elif spk_match.group(3):
                    speaker_id = int(spk_match.group(3)) + 1
                speech_text = spk_match.group(4).strip()

            emo_match = emotion_regex.match(speech_text)
            if emo_match:
                raw_emo = emo_match.group(1).strip()
                emotion_tag = normalize_emotion_for_fish(raw_emo)
                speech_text = emo_match.group(2).strip()

            speech_text = re.sub(r'^(?:[\*\s#_]*(?:Speaker\s*\d+|Homme|Femme)[\*\s_]*[:\-–]\s*[\*\s_]*)', '', speech_text, flags=re.IGNORECASE).strip()
            speech_text = speech_text.strip('"\'*')
            speech_text = line_pattern.sub('', speech_text).strip()
            speech_text = re.sub(r'\b\d+\s*$', '', speech_text).strip()

            clean_speech = re.sub(r'\[[^\]]+\]|\([^\)]+\)', '', speech_text).strip()
            if not clean_speech or not re.search(r'\w', clean_speech):
                continue

            full_tts = f"{emotion_tag} {speech_text}".strip() if emotion_tag else speech_text

            parsed_dialogues.append({
                "start": round(cue_start, 3),
                "end": round(cue_end, 3),
                "duration": round(cue_end - cue_start, 3),
                "speaker": speaker_id,
                "emotion": emotion_tag,
                "text": speech_text,
                "full_tts_text": full_tts
            })
            cue_start = cue_end

    return parsed_dialogues


# ==============================================================================
# 4. SYNTHÈSE VOCALE ET MIXAGE VIDÉO FLASH
# ==============================================================================
def synthesize_edge_tts_robust(text, voice, out_path, max_retries=3):
    """
    Synthèse Edge-TTS ultra-robuste avec assainissement typographique,
    double méthode d'exécution (API asynchrone Python + binaire CLI edge-tts en sous-processus isolé),
    rotation automatique de voix officielles valides (Multilingual / Denise / Remy / Henri)
    et gestion de pause réseau anti-blocage.
    """
    import edge_tts
    import asyncio
    import time
    import subprocess

    # Assainissement typographique (suppression des guillemets spéciaux, tirets et préfixes bizarres)
    clean = str(text)
    clean = re.sub(r'\[[^\]]+\]|\([^\)]+\)', '', clean).strip()
    clean = clean.replace('«', '"').replace('»', '"').replace('“', '"').replace('”', '"')
    clean = clean.replace('‘', "'").replace('’', "'")
    clean = clean.replace('—', '-').replace('–', '-').replace('…', '...')
    clean = re.sub(r'^(?:[:\s"\'\-–]+|Speaker\s*\d+\s*:\s*)', '', clean).strip()
    clean = re.sub(r'[\u200b\u200c\u200d\ufeff]', '', clean).strip()
    clean = clean.strip('"\'')

    # Si le texte ne contient aucun mot ou lettre prononçable
    if not clean or not re.search(r'\w', clean):
        logger.warning(f"FastDub Edge-TTS : Réplique vide ou non prononçable ignorée ({repr(text)}).")
        return False

    clean_voice = voice.split()[0].strip() if voice else "fr-FR-HenriNeural"

    # Liste des voix officielles Azure Edge-TTS valides par ordre de priorité selon le genre
    is_female = any(x in clean_voice.lower() for x in ["femme", "female", "denise", "eloise", "vivienne", "katja", "elza", "jenny"])
    if is_female:
        voice_candidates = [clean_voice, "fr-FR-DeniseNeural", "fr-FR-VivienneMultilingualNeural", "fr-FR-EloiseNeural"]
    else:
        voice_candidates = [clean_voice, "fr-FR-HenriNeural", "fr-FR-RemyMultilingualNeural"]

    # Dédoublonnage en préservant l'ordre
    seen = set()
    voice_queue = []
    for v in voice_candidates:
        if v and v not in seen:
            seen.add(v)
            voice_queue.append(v)

    for v_idx, v_name in enumerate(voice_queue):
        for attempt in range(1, max_retries + 1):
            try:
                if os.path.exists(out_path):
                    try: os.remove(out_path)
                    except: pass

                # Tentative A : via l'API asynchrone edge_tts Communicate
                async def _run_edge(v_target):
                    comm = edge_tts.Communicate(clean, v_target)
                    await comm.save(out_path)

                try:
                    asyncio.run(_run_edge(v_name))
                except Exception as e_async:
                    # Tentative B de secours immédiat : via la commande CLI edge-tts (processus indépendant avec son propre loop)
                    cmd = ["edge-tts", "--voice", v_name, "--text", clean, "--write-media", out_path]
                    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)

                if os.path.exists(out_path) and os.path.getsize(out_path) > 300:
                    time.sleep(0.06)  # Pause pour éviter les drops serveurs Microsoft
                    return True
                else:
                    raise RuntimeError("Fichier audio non créé ou vide (< 300 octets)")

            except Exception as e:
                logger.warning(f"FastDub Edge-TTS : Tentative {attempt}/{max_retries} échouée pour '{v_name}' ({e}).")
                time.sleep(0.5 * attempt)

        # Si cette voix a échoué 3 fois, passer à la voix alternative
        if v_idx + 1 < len(voice_queue):
            logger.info(f"FastDub Edge-TTS : Basculement de secours sur '{voice_queue[v_idx + 1]}'...")

    logger.error(f"FastDub Edge-TTS : Échec définitif de synthèse sur la réplique ({clean[:35]}...).")
    return False


def extract_fastdub_voiceless_track(media_path, work_dir, progress=None):
    """
    Extrait la piste audio instrumentale (sans voix) du média source à l'aide d'UVR-MDX-Net.
    Comprend une mise en cache basée sur l'empreinte du fichier pour éviter de recalculer
    UVR si le même média est rejoué avec d'autres voix ou paramètres.
    """
    cache_dir = os.path.join("clean_song_output", "fastdub_cache")
    os.makedirs(cache_dir, exist_ok=True)

    try:
        st = os.stat(media_path)
        file_sig = f"{os.path.abspath(media_path)}_{st.st_size}_{int(st.st_mtime)}"
    except Exception:
        file_sig = f"{os.path.abspath(media_path)}"
    file_hash = hashlib.md5(file_sig.encode("utf-8")).hexdigest()[:12]
    cached_voiceless = os.path.join(cache_dir, f"{file_hash}_Voiceless.wav")

    if os.path.exists(cached_voiceless) and os.path.getsize(cached_voiceless) > 1000:
        logger.info(f"FastDub UVR : Piste sans voix trouvée en cache ({cached_voiceless}) ! Réutilisation immédiate.")
        return cached_voiceless

    # 1. Extraction d'un WAV stéréo propre à 44.1 kHz depuis le média source
    extracted_source_wav = os.path.join(work_dir, f"source_{file_hash}.wav")
    cmd_extract = [
        "ffmpeg", "-y",
        "-i", media_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "44100",
        "-ac", "2",
        extracted_source_wav
    ]
    try:
        subprocess.run(cmd_extract, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    except Exception as e_ext:
        logger.error(f"FastDub UVR : Impossible d'extraire l'audio source pour UVR ({e_ext}).")
        return None

    # 2. Exécution du modèle UVR MDX-Net
    try:
        if progress:
            progress(0.85, desc="Extraction de la piste sans voix (IA UVR)...")
        logger.info(f"FastDub UVR : Séparation de la piste sans voix avec UVR-MDX-Net sur '{os.path.basename(media_path)}'...")
        try:
            from .mdx_net import process_uvr_task
        except ImportError:
            from soni_translate.mdx_net import process_uvr_task

        uvr_voiceless_wav, _ = process_uvr_task(
            orig_song_path=extracted_source_wav,
            song_id=f"fastdub_{file_hash}",
            only_voiceless=True,
            remove_files_output_dir=False
        )
        if uvr_voiceless_wav and os.path.exists(uvr_voiceless_wav) and os.path.getsize(uvr_voiceless_wav) > 1000:
            shutil.copyfile(uvr_voiceless_wav, cached_voiceless)
            logger.info(f"FastDub UVR : Piste sans voix extraite avec succès et mise en cache ({cached_voiceless}).")
            return cached_voiceless
    except Exception as e_uvr:
        logger.error(f"FastDub UVR : Erreur lors de l'extraction UVR ({e_uvr}). Repli sur le fond sonore standard.")

    return None


def _find_quietest_cut_sample(audio_mono, sr, approx_sec, search_radius_sec=0.07):
    """Trouve l'instant de plus faible énergie acoustique (pause naturelle) autour de approx_sec."""
    if len(audio_mono) == 0:
        return 0
    center = int(round(approx_sec * sr))
    rad = int(round(search_radius_sec * sr))
    lo = max(0, center - rad)
    hi = min(len(audio_mono), center + rad)
    if hi <= lo + 32:
        return max(0, min(len(audio_mono), center))

    win = max(64, int(0.015 * sr))
    step = max(16, win // 3)
    best_pos = max(0, min(len(audio_mono), center))
    best_rms = float("inf")
    for p in range(lo, max(lo + 1, hi - win), step):
        seg = audio_mono[p:p + win]
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < best_rms:
            best_rms = rms
            best_pos = p + win // 2
    return best_pos


def _match_aligned_words_to_cues(cue_word_lists, raw_words):
    """
    Associe séquentiellement les mots alignés par Wav2Vec2 aux répliques d'un lot.
    Utilise l'indexation exacte 1:1 si les longueurs coïncident, sinon un alignement
    tolérant par mots normalisés pour ne jamais dériver.
    """
    total_space_tokens = sum(len(toks) for toks in cue_word_lists)
    if len(raw_words) == total_space_tokens and total_space_tokens > 0:
        result = []
        offset = 0
        for toks in cue_word_lists:
            result.append(raw_words[offset:offset + len(toks)])
            offset += len(toks)
        return result

    def _norm(s):
        return re.sub(r"[^\w]", "", str(s or "").lower())

    result = []
    w_ptr = 0
    n_words = len(raw_words)

    for cue_idx, toks in enumerate(cue_word_lists):
        cue_matched = []
        remaining_expected = sum(len(t) for t in cue_word_lists[cue_idx + 1:])
        for tok in toks:
            exp = _norm(tok)
            if not exp:
                continue
            found_at = None
            max_look = min(n_words, w_ptr + 5)
            for k in range(w_ptr, max_look):
                cand = _norm(raw_words[k].get("word") or raw_words[k].get("text"))
                if cand == exp or (len(exp) >= 3 and cand and (exp in cand or cand in exp)):
                    found_at = k
                    break
            if found_at is not None:
                cue_matched.extend(raw_words[w_ptr:found_at + 1])
                w_ptr = found_at + 1
            elif w_ptr < n_words and (n_words - w_ptr) > remaining_expected:
                cue_matched.append(raw_words[w_ptr])
                w_ptr += 1
        result.append(cue_matched)

    return result


def _synthesize_gemini_batches_for_fastdub(
    dialogues,
    speaker1_voice,
    speaker2_voice,
    tts_engine,
    clean_target_lang,
    chunks_dir,
    work_dir,
    gemini_provider,
    progress=None,
):
    """
    Synthétise les répliques Gemini par lots Multi-Speaker (jusqu'à 38 répliques par appel API)
    puis découpe chaque audio de lot avec précision milliseconde via Wav2Vec2 forced alignment.
    Réduit ~550 appels API à ~15 appels seulement (idéal pour les quotas Free Tier Gemini).
    Retourne l'ensemble des indices de répliques générés avec succès.
    """
    pregenerated = set()
    if not gemini_provider:
        return pregenerated

    gemini_indices = []
    # Si l'utilisateur force un moteur local explicite (omnivoice, chatterbox, edge_tts), ne pas lancer de batch Gemini
    if tts_engine not in ("omnivoice", "chatterbox", "edge_tts"):
        for idx, diag in enumerate(dialogues):
            v_ch = speaker2_voice if diag["speaker"] == 2 else speaker1_voice
            if tts_engine == "gemini" or (v_ch and "gemini" in str(v_ch).lower()):
                gemini_indices.append(idx)

    if len(gemini_indices) < 4:
        return pregenerated

    v1_norm = gemini_provider.normalize_voice(
        speaker1_voice if speaker1_voice and "gemini" in str(speaker1_voice).lower() else "Puck"
    )
    v2_norm = gemini_provider.normalize_voice(
        speaker2_voice if speaker2_voice and "gemini" in str(speaker2_voice).lower() else "Aoede"
    )
    voice_map = {"Speaker 1": v1_norm, "Speaker 2": v2_norm}

    # Construction des lots (max 38 répliques OU 1800 caractères par lot)
    batches = []
    cur_batch = []
    cur_chars = 0
    for idx in gemini_indices:
        diag = dialogues[idx]
        clean_t = re.sub(r'\[[^\]]+\]|\([^\)]+\)', '', str(diag.get("text", ""))).strip()
        if not clean_t:
            clean_t = str(diag.get("text", "")).strip()
        clean_t = re.sub(r'\s+', ' ', clean_t).strip()
        if not clean_t or not re.search(r'\w', clean_t):
            continue
        if clean_t[-1] not in ('.', '!', '?', ':', ';', '…'):
            clean_t += '.'

        if cur_batch and (len(cur_batch) >= 38 or (cur_chars + len(clean_t) > 1800)):
            batches.append(cur_batch)
            cur_batch = []
            cur_chars = 0

        spk_label = "Speaker 2" if diag.get("speaker") == 2 else "Speaker 1"
        cur_batch.append((idx, spk_label, clean_t))
        cur_chars += len(clean_t)

    if cur_batch:
        batches.append(cur_batch)

    if not batches:
        return pregenerated

    logger.info(
        f"FastDub Gemini Batch : {len(gemini_indices)} répliques regroupées en {len(batches)} lots Multi-Speaker "
        f"(au lieu de {len(gemini_indices)} requêtes séparées) [{v1_norm} / {v2_norm}]."
    )

    # Chargement unique du modèle d'alignement Wav2Vec2 pour découper les lots
    align_model = None
    align_metadata = None
    align_device = "cpu"
    whisperx_mod = None
    try:
        import gc
        import torch
        import whisperx
        from whisperx.alignment import DEFAULT_ALIGN_MODELS_TORCH as DAMT, DEFAULT_ALIGN_MODELS_HF as DAMHF
        from .language_configuration import EXTRA_ALIGN

        whisperx_mod = whisperx
        align_lang = clean_target_lang if (clean_target_lang in DAMHF or clean_target_lang in DAMT or clean_target_lang in EXTRA_ALIGN) else "fr"
        align_device = "cuda" if torch.cuda.is_available() else "cpu"
        custom_model = None if (align_lang in DAMHF or align_lang in DAMT) else EXTRA_ALIGN.get(align_lang)
        if custom_model == "":
            custom_model = None
        try:
            align_model, align_metadata = whisperx.load_align_model(
                language_code=align_lang,
                device=align_device,
                model_name=custom_model,
            )
        except Exception:
            align_device = "cpu"
            align_model, align_metadata = whisperx.load_align_model(
                language_code=align_lang,
                device="cpu",
                model_name=custom_model,
            )
        logger.info(f"FastDub Gemini Batch : Modèle d'alignement Wav2Vec2 ({align_lang}) prêt sur '{align_device}'.")
    except Exception as e_wm:
        logger.warning(f"FastDub Gemini Batch : Wav2Vec2 indisponible pour le découpage ({e_wm}), bascule en mode réplique par réplique.")
        return pregenerated

    try:
        import librosa
        for b_idx, batch in enumerate(batches):
            if progress:
                progress(
                    0.10 + (0.65 * (b_idx / max(len(batches), 1))),
                    desc=f"Gemini Batch {b_idx + 1}/{len(batches)} ({len(batch)} répliques)..."
                )

            batch_wav = os.path.join(work_dir, f"gemini_batch_{b_idx:03d}.wav")
            turns = [{"speaker": spk, "text": txt} for (_, spk, txt) in batch]
            ok_gen = gemini_provider.generate_dialogue_batch(
                turns=turns,
                voice_map=voice_map,
                output_file=batch_wav,
                target_lang=clean_target_lang,
            )
            if not ok_gen or not os.path.exists(batch_wav) or os.path.getsize(batch_wav) < 2000:
                logger.warning(f"FastDub Gemini Batch : Échec API sur lot {b_idx + 1}/{len(batches)}.")
                continue

            try:
                audio_np, sr_in = sf.read(batch_wav)
                if audio_np.ndim > 1:
                    audio_np = audio_np.mean(axis=1)
                audio_np = audio_np.astype(np.float32)
                batch_dur = len(audio_np) / float(sr_in)

                audio_16k = librosa.resample(audio_np, orig_sr=sr_in, target_sr=16000) if sr_in != 16000 else audio_np
                cue_word_lists = [txt.split() for (_, _, txt) in batch]
                full_text = " ".join(" ".join(toks) for toks in cue_word_lists)

                aligned = whisperx_mod.align(
                    [{"start": 0.0, "end": batch_dur, "text": full_text}],
                    align_model,
                    align_metadata,
                    audio_16k,
                    align_device,
                    return_char_alignments=False,
                    print_progress=False,
                )
                raw_words = []
                if aligned.get("segments"):
                    raw_words = aligned["segments"][0].get("words", [])
                if not raw_words:
                    raw_words = aligned.get("word_segments", [])

                matched_per_cue = _match_aligned_words_to_cues(cue_word_lists, raw_words)

                # Extraire les bornes [start_sec, end_sec] de chaque réplique
                bounds = []
                for cw in matched_per_cue:
                    timed = [w for w in cw if "start" in w and "end" in w]
                    if timed:
                        bounds.append([float(timed[0]["start"]), float(timed[-1]["end"])])
                    else:
                        bounds.append([None, None])

                # Interpoler les éventuelles bornes manquantes (ex: chiffres seuls)
                for j in range(len(bounds)):
                    if bounds[j][0] is None:
                        prev_e = next((bounds[p][1] for p in range(j - 1, -1, -1) if bounds[p][1] is not None), 0.0)
                        next_s = next((bounds[q][0] for q in range(j + 1, len(bounds)) if bounds[q][0] is not None), batch_dur)
                        if next_s > prev_e + 0.12:
                            bounds[j] = [prev_e + 0.02, next_s - 0.02]

                # Affiner les coupures sur les silences acoustiques entre répliques adjacentes
                cut_starts = []
                cut_ends = []
                for j in range(len(bounds)):
                    bs, be = bounds[j]
                    if bs is None or be is None or be <= bs:
                        cut_starts.append(None)
                        cut_ends.append(None)
                        continue
                    if j == 0:
                        s_samp = max(0, _find_quietest_cut_sample(audio_np, sr_in, max(0.0, bs - 0.04), 0.04))
                        if s_samp >= int(bs * sr_in):
                            s_samp = max(0, int((bs - 0.03) * sr_in))
                    else:
                        prev_end_sec = bounds[j - 1][1] if bounds[j - 1][1] is not None else bs
                        mid_sec = 0.5 * (prev_end_sec + bs)
                        s_samp = _find_quietest_cut_sample(audio_np, sr_in, mid_sec, max(0.04, abs(bs - prev_end_sec) * 0.45))

                    if j == len(bounds) - 1:
                        e_samp = min(len(audio_np), int((be + 0.08) * sr_in))
                    else:
                        next_start_sec = bounds[j + 1][0] if bounds[j + 1][0] is not None else be
                        mid_sec = 0.5 * (be + next_start_sec)
                        e_samp = _find_quietest_cut_sample(audio_np, sr_in, mid_sec, max(0.04, abs(next_start_sec - be) * 0.45))

                    cut_starts.append(s_samp)
                    cut_ends.append(e_samp)

                # Exportation de chaque réplique découpée vers chunks_dir/chunk_XXXX.wav
                batch_ok_indices = []
                for j, (orig_idx, _, _) in enumerate(batch):
                    s_samp = cut_starts[j]
                    e_samp = cut_ends[j]
                    if s_samp is None or e_samp is None or e_samp <= s_samp + int(0.10 * sr_in):
                        continue
                    clip = audio_np[s_samp:e_samp].copy()
                    max_v = float(np.max(np.abs(clip))) if len(clip) > 0 else 0.0
                    if max_v < 0.005:
                        continue

                    # Mini fondu aux bords (5ms) pour zéro clic acoustique
                    fade_n = min(len(clip) // 4, int(0.005 * sr_in))
                    if fade_n > 2:
                        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
                        clip[:fade_n] *= ramp
                        clip[-fade_n:] *= ramp[::-1]

                    if 0.05 < max_v < 0.70:
                        clip = clip * min(4.0, 0.85 / max_v)

                    out_chunk = os.path.join(chunks_dir, f"chunk_{orig_idx:04d}.wav")
                    sf.write(out_chunk, clip, sr_in)
                    if os.path.exists(out_chunk) and os.path.getsize(out_chunk) > 1000:
                        batch_ok_indices.append(orig_idx)

                # Garde-fou qualité : si moins de 65% du lot a été découpé proprement, on rejette le lot
                if len(batch_ok_indices) >= max(1, int(0.65 * len(batch))):
                    pregenerated.update(batch_ok_indices)
                    logger.info(
                        f"FastDub Gemini Batch : Lot {b_idx + 1}/{len(batches)} découpé avec succès "
                        f"({len(batch_ok_indices)}/{len(batch)} répliques alignées)."
                    )
                else:
                    for bad_idx in batch_ok_indices:
                        bad_p = os.path.join(chunks_dir, f"chunk_{bad_idx:04d}.wav")
                        if os.path.exists(bad_p):
                            try: os.remove(bad_p)
                            except Exception: pass
                    logger.warning(
                        f"FastDub Gemini Batch : Alignement insuffisant sur lot {b_idx + 1} "
                        f"({len(batch_ok_indices)}/{len(batch)}), bascule unitaire sécurisée pour ce lot."
                    )
            except Exception as e_slice:
                logger.warning(f"FastDub Gemini Batch : Erreur découpage lot {b_idx + 1} ({e_slice}).")

    finally:
        # Libération immédiate du modèle d'alignement Wav2Vec2
        try:
            import gc
            import torch
            if align_model is not None:
                del align_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                try: torch.cuda.ipc_collect()
                except Exception: pass
        except Exception:
            pass

    return pregenerated


def render_fastdub_video(
    media_path,
    script_text,
    speaker1_voice="ref_homme_fr",
    speaker2_voice="ref_femme_fr",
    tts_engine="fish_audio",
    target_lang="fr",
    voiceless_track=True,
    voice_volume=1.35,
    background_volume=0.85,
    progress=None
):
    """
    Synthétise toutes les répliques avec Fish Audio (cache VRAM) et les monte sur la vidéo avec FFmpeg.
    """
    if not media_path or not os.path.exists(media_path):
        raise FileNotFoundError(f"Fichier vidéo/audio introuvable : {media_path}")

    dialogues = parse_dubbing_script(script_text)
    if not dialogues:
        raise ValueError("Aucune réplique valide trouvée dans le script de doublage.")

    # Nettoyage préventif complet de la VRAM avant de lancer la synthèse TTS
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            free_v = torch.cuda.mem_get_info()[0] / (1024 ** 3)
            tot_v = torch.cuda.mem_get_info()[1] / (1024 ** 3)
            logger.info(f"FastDub Render : VRAM préparée pour TTS (VRAM libre: {free_v:.2f} Go / {tot_v:.2f} Go).")
    except Exception:
        pass

    clean_target_lang = "fr"
    if target_lang:
        raw_t = str(target_lang).lower()
        for c in ["fr", "es", "en", "pt", "it", "de", "ru", "ar", "ja", "zh", "ko"]:
            if c in raw_t:
                clean_target_lang = c
                break

    logger.info(f"FastDub Render : {len(dialogues)} répliques à synthétiser en '{clean_target_lang}' ({tts_engine})...")
    if progress:
        progress(0.05, desc="Préparation du mixage FastDub...")

    work_dir = tempfile.mkdtemp(prefix="fastdub_render_")
    chunks_dir = os.path.join(work_dir, "chunks")
    os.makedirs(chunks_dir, exist_ok=True)

    # Obtenir la durée totale du média source
    info_cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", media_path
    ]
    try:
        dur_res = subprocess.run(info_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        total_media_duration = float(dur_res.stdout.strip())
    except Exception:
        total_media_duration = max([d["end"] for d in dialogues]) + 2.0

    max_diag_end = max([d["end"] for d in dialogues]) + 2.0 if dialogues else 0.0
    total_media_duration = max(total_media_duration, max_diag_end)

    target_sr = 44100
    total_samples = int(np.ceil(total_media_duration * target_sr))
    master_audio = np.zeros(total_samples, dtype=np.float32)

    # 1. ÉTAPE PRIORITAIRE : Extraction préalable de la piste sans voix (IA UVR)
    # Exécutée EN PREMIER tant que la VRAM GPU est 100% disponible (Fish Audio non encore chargé) !
    use_voiceless = True
    if isinstance(voiceless_track, bool):
        use_voiceless = voiceless_track
    elif isinstance(voiceless_track, (int, float)):
        use_voiceless = float(voiceless_track) > 0.0
        if float(voiceless_track) > 0.0:
            background_volume = float(voiceless_track)

    voiceless_bg_path = None
    if use_voiceless:
        if progress:
            progress(0.06, desc="Extraction préalable de la piste sans voix (IA UVR)...")
        voiceless_bg_path = extract_fastdub_voiceless_track(media_path, work_dir, progress=progress)

        # Nettoyage rigoureux de la VRAM après UVR pour garantir 100% de mémoire libre à Fish Audio
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                try: torch.cuda.ipc_collect()
                except Exception: pass
            free_v = torch.cuda.mem_get_info()[0] / (1024 ** 3)
            tot_v = torch.cuda.mem_get_info()[1] / (1024 ** 3)
            logger.info(f"FastDub UVR : Prêt (VRAM disponible pour Fish Audio: {free_v:.2f} Go / {tot_v:.2f} Go).")
        except Exception:
            pass

    # Initialisation du TTS Provider
    fish_provider = None
    chatterbox_provider = None
    omnivoice_provider = None
    gemini_provider = None

    explicit_local_engine = tts_engine in ("omnivoice", "chatterbox", "edge_tts")
    both_speakers_gemini = (
        speaker1_voice and "gemini" in str(speaker1_voice).lower()
        and speaker2_voice and "gemini" in str(speaker2_voice).lower()
    )
    any_speaker_gemini = any("gemini" in str(v).lower() for v in [speaker1_voice, speaker2_voice] if v)

    if tts_engine == "gemini" or (not explicit_local_engine and any_speaker_gemini):
        try:
            from soni_translate.tts_providers.gemini_tts import GeminiTTSProvider
            gemini_provider = GeminiTTSProvider()
            logger.info("FastDub : Initialisation du provider Gemini TTS...")
        except ImportError:
            try:
                from .tts_providers.gemini_tts import GeminiTTSProvider
                gemini_provider = GeminiTTSProvider()
                logger.info("FastDub : Initialisation du provider Gemini TTS...")
            except Exception as e_gem:
                logger.error(f"FastDub : Impossible de charger Gemini TTS ({e_gem}).")

    if tts_engine == "omnivoice":
        try:
            from soni_translate.tts_providers.omnivoice import OmniVoiceProvider
            omnivoice_provider = OmniVoiceProvider()
            logger.info("FastDub : Initialisation du provider OmniVoice (clonage haute fidélité compatible T4)...")
        except ImportError:
            try:
                from .tts_providers.omnivoice import OmniVoiceProvider
                omnivoice_provider = OmniVoiceProvider()
                logger.info("FastDub : Initialisation du provider OmniVoice (clonage haute fidélité compatible T4)...")
            except Exception as e_ov:
                logger.error(f"FastDub : Impossible de charger OmniVoice ({e_ov}).")
    elif tts_engine == "fish_audio" and not both_speakers_gemini:
        try:
            from soni_translate.tts_providers.fish_audio import FishAudioProvider
            fish_provider = FishAudioProvider()
        except ImportError:
            from soni_translate.tts_providers.fish_audio import FishAudioTTSProvider
            fish_provider = FishAudioTTSProvider()
    elif tts_engine == "chatterbox":
        try:
            from soni_translate.tts_providers.chatterbox import ChatterBoxProvider
            chatterbox_provider = ChatterBoxProvider()
            logger.info("FastDub : Initialisation du provider Chatterbox Multilingual...")
        except ImportError:
            try:
                from .tts_providers.chatterbox import ChatterBoxProvider
                chatterbox_provider = ChatterBoxProvider()
                logger.info("FastDub : Initialisation du provider Chatterbox Multilingual...")
            except Exception as e_cb:
                logger.error(f"FastDub : Impossible de charger Chatterbox ({e_cb}).")

    # Synthèse groupée Multi-Speaker Gemini (économie maximale du quota Free Tier)
    pregenerated_gemini_indices = set()
    if gemini_provider is not None:
        pregenerated_gemini_indices = _synthesize_gemini_batches_for_fastdub(
            dialogues=dialogues,
            speaker1_voice=speaker1_voice,
            speaker2_voice=speaker2_voice,
            tts_engine=tts_engine,
            clean_target_lang=clean_target_lang,
            chunks_dir=chunks_dir,
            work_dir=work_dir,
            gemini_provider=gemini_provider,
            progress=progress,
        )

    total_diag = len(dialogues)
    last_speaker_end_sample = {}
    last_any_end_sample = 0
    for idx, diag in enumerate(dialogues):
        if progress:
            emo_info = f" ({diag['emotion']})" if diag.get("emotion") else ""
            progress(0.1 + (0.75 * (idx / max(total_diag, 1))), desc=f"Synthèse réplique {idx+1}/{total_diag}{emo_info}...")

        voice_chosen = speaker2_voice if diag["speaker"] == 2 else speaker1_voice
        # Nettoyage total et garanti pour tous les moteurs TTS (Fish Audio, Chatterbox et Edge-TTS)
        clean_speech = re.sub(r'\[[^\]]+\]|\([^\)]+\)', '', str(diag.get("text", ""))).strip()
        if not clean_speech:
            clean_speech = str(diag.get("text", "")).strip()

        tts_text = clean_speech
        out_chunk_path = os.path.join(chunks_dir, f"chunk_{idx:04d}.wav")

        generated_ok = False
        try:
            is_gemini = (tts_engine == "gemini") or (
                (not explicit_local_engine) and voice_chosen and "gemini" in str(voice_chosen).lower()
            )
            if idx in pregenerated_gemini_indices and os.path.exists(out_chunk_path) and os.path.getsize(out_chunk_path) > 1000:
                generated_ok = True
            elif is_gemini:
                if not gemini_provider:
                    try:
                        from soni_translate.tts_providers.gemini_tts import GeminiTTSProvider
                        gemini_provider = GeminiTTSProvider()
                    except Exception:
                        pass
                if gemini_provider:
                    try:
                        gem_v = voice_chosen
                        if not gem_v or "neural" in str(gem_v).lower() or "gemini" not in str(gem_v).lower():
                            gem_v = "Gemini/Aoede" if diag["speaker"] == 2 else "Gemini/Puck"
                        logger.info(f"FastDub Gemini TTS : Synthèse réplique {idx+1}/{total_diag} ({tts_text[:35]}...) [{gem_v}]")
                        res_gem = gemini_provider.generate(
                            text=tts_text,
                            voice=gem_v,
                            target_lang=clean_target_lang,
                            output_file=out_chunk_path
                        )
                        if res_gem and os.path.exists(out_chunk_path) and os.path.getsize(out_chunk_path) > 1000:
                            generated_ok = True
                    except Exception as e_gem_synth:
                        logger.warning(f"FastDub : Gemini TTS en échec sur réplique {idx+1} ({e_gem_synth}). Basculement sur Edge-TTS...")

            elif tts_engine == "omnivoice" and omnivoice_provider:
                try:
                    ov_voice = voice_chosen
                    if not ov_voice or "neural" in str(ov_voice).lower() or "gemini" in str(ov_voice).lower() or "(" in str(ov_voice):
                        ov_voice = "ref_femme_fr" if diag["speaker"] == 2 else "ref_homme_fr"
                    seg_dur = max(0.5, float(diag.get("end", 0.0)) - float(diag.get("start", 0.0)))
                    logger.info(f"FastDub OmniVoice : Synthèse réplique {idx+1}/{total_diag} ({tts_text[:35]}...) [{ov_voice}]")
                    omnivoice_provider.generate(
                        text=tts_text,
                        voice=ov_voice,
                        target_lang=clean_target_lang,
                        output_file=out_chunk_path,
                        seed=42,
                        seg_duration=seg_dur
                    )
                    if os.path.exists(out_chunk_path) and os.path.getsize(out_chunk_path) > 1000:
                        generated_ok = True
                except Exception as e_ov_synth:
                    logger.warning(f"FastDub : OmniVoice en échec sur réplique {idx+1} ({e_ov_synth}). Basculement de secours sur Edge-TTS...")

            elif tts_engine == "chatterbox" and chatterbox_provider:
                try:
                    cb_voice = voice_chosen
                    if not cb_voice or "neural" in str(cb_voice).lower() or "gemini" in str(cb_voice).lower() or "(" in str(cb_voice):
                        cb_voice = "ref_femme_fr" if diag["speaker"] == 2 else "ref_homme_fr"
                    seg_dur = max(0.5, float(diag.get("end", 0.0)) - float(diag.get("start", 0.0)))
                    logger.info(f"FastDub Chatterbox : Synthèse réplique {idx+1}/{total_diag} ({tts_text[:35]}...) [{cb_voice}]")
                    chatterbox_provider.generate(
                        text=tts_text,
                        voice=cb_voice,
                        target_lang=clean_target_lang,
                        output_file=out_chunk_path,
                        seg_duration=seg_dur
                    )
                    if os.path.exists(out_chunk_path) and os.path.getsize(out_chunk_path) > 1000:
                        generated_ok = True
                except Exception as e_chatt:
                    logger.warning(f"FastDub : Chatterbox en échec sur réplique {idx+1} ({e_chatt}). Basculement de secours sur Edge-TTS...")

            elif (not generated_ok) and tts_engine == "fish_audio" and fish_provider:
                try:
                    fish_voice = voice_chosen
                    if not fish_voice or "neural" in str(fish_voice).lower() or "gemini" in str(fish_voice).lower() or "(" in str(fish_voice):
                        fish_voice = "ref_femme_fr" if diag["speaker"] == 2 else "ref_homme_fr"
                    fish_tts_text = str(diag.get("full_tts_text") or tts_text).strip()
                    res_fish = fish_provider.generate(
                        text=fish_tts_text,
                        voice=fish_voice,
                        target_lang=clean_target_lang,
                        output_file=out_chunk_path
                    )
                    # Vérifier que la génération a réussi (res_fish=True) et n'est pas un fichier de silence de sécurité
                    if res_fish and os.path.exists(out_chunk_path) and os.path.getsize(out_chunk_path) > 1000:
                        generated_ok = True
                except Exception as e_fish:
                    logger.warning(f"FastDub : Fish Audio en échec sur réplique {idx+1} ({e_fish}). Basculement sur Edge-TTS...")

            if not generated_ok:
                # Synthèse Edge-TTS blindée avec retry automatique et assainissement
                edge_voices_by_lang = {
                    "fr": ("fr-FR-HenriNeural", "fr-FR-DeniseNeural"),
                    "es": ("es-ES-AlvaroNeural", "es-ES-ElviraNeural"),
                    "en": ("en-US-GuyNeural", "en-US-JennyNeural"),
                    "pt": ("pt-BR-AntonioNeural", "pt-BR-FranciscaNeural"),
                    "it": ("it-IT-DiegoNeural", "it-IT-ElsaNeural"),
                    "de": ("de-DE-ConradNeural", "de-DE-KatjaNeural"),
                    "ru": ("ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural"),
                    "ar": ("ar-SA-HamedNeural", "ar-SA-ZariyahNeural"),
                    "ja": ("ja-JP-KeitaNeural", "ja-JP-NanamiNeural"),
                }

                if voice_chosen and "neural" in str(voice_chosen).lower():
                    edge_v = str(voice_chosen).split()[0].strip()
                else:
                    m_v, f_v = edge_voices_by_lang.get(clean_target_lang, ("fr-FR-HenriNeural", "fr-FR-DeniseNeural"))
                    edge_v = f_v if diag["speaker"] == 2 else m_v

                raw_speech = str(diag.get("text", "")).strip()
                logger.info(f"FastDub TTS : Synthèse réplique {idx+1}/{total_diag} ({raw_speech[:35]}...) [{edge_v}]")
                generated_ok = synthesize_edge_tts_robust(raw_speech, edge_v, out_chunk_path)

            # Lecture de l'audio généré
            if os.path.exists(out_chunk_path) and os.path.getsize(out_chunk_path) > 1000:
                audio_data, sr = sf.read(out_chunk_path)
                logger.info(f"FastDub TTS : Réplique {idx+1}/{total_diag} générée avec succès.")
                if audio_data.ndim > 1:
                    audio_data = audio_data.mean(axis=1)

                # Rééchantillonnage vers 44.1kHz si nécessaire
                if sr != target_sr:
                    import librosa
                    audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=target_sr)

                # 1. Élimination des silences de conteneur MP3 (Edge-TTS) au début et à la fin
                # pour ne mesurer et ne caler que la parole réelle (évite d'accélérer du silence)
                valid_idx = np.where(np.abs(audio_data) > 0.005)[0]
                if len(valid_idx) > 0:
                    pad_s = int(0.035 * target_sr)  # 35ms de marge naturelle
                    s_trim = max(0, valid_idx[0] - pad_s)
                    e_trim = min(len(audio_data), valid_idx[-1] + 1 + pad_s)
                    audio_data = audio_data[s_trim:e_trim]

                # 2. Régulation rythmique intelligente et emprunt du silence suivant
                nom_dur = float(diag["duration"])
                if idx + 1 < total_diag:
                    next_s = float(dialogues[idx + 1]["start"])
                    avail_dur = max(nom_dur, next_s - float(diag["start"]))
                else:
                    avail_dur = max(nom_dur, total_media_duration - float(diag["start"]))

                # Espace utilisable sans empiéter sur la réplique suivante (laisse 50ms de respiration)
                usable_dur = max(nom_dur, avail_dur - 0.05)
                target_chunk_len = int(usable_dur * target_sr)

                # Ajustement de tempo fluide si la parole dépasse l'espace utilisable
                if len(audio_data) > target_chunk_len * 1.08 and target_chunk_len > 0:
                    speed_factor = len(audio_data) / target_chunk_len
                    # Plafond strict à 1.18x : garantit zéro effet chipmunk ou voix hachée en 'chunks'
                    speed_factor = min(speed_factor, 1.18)

                    if speed_factor > 1.04:
                        speed_wav = os.path.join(chunks_dir, f"speed_{idx:04d}.wav")
                        temp_44k = os.path.join(chunks_dir, f"temp44k_{idx:04d}.wav")
                        # Sauvegarde du signal déjà tronqué et garanti à 44100 Hz
                        sf.write(temp_44k, audio_data, target_sr)

                        cmd_speed = [
                            "ffmpeg", "-y", "-i", temp_44k,
                            "-filter:a", f"atempo={speed_factor:.3f}",
                            "-ar", str(target_sr),
                            speed_wav
                        ]
                        subprocess.run(cmd_speed, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                        if os.path.exists(speed_wav):
                            audio_data, new_sr = sf.read(speed_wav)
                            if audio_data.ndim > 1:
                                audio_data = audio_data.mean(axis=1)
                            if new_sr != target_sr:
                                import librosa
                                audio_data = librosa.resample(audio_data, orig_sr=new_sr, target_sr=target_sr)

                # 3. Placement précis sur la piste master aux millisecondes indiquées
                # avec protection anti-chevauchement intelligente
                start_sample = int(diag["start"] * target_sr)
                spk_key = diag.get("speaker", 1)

                # Si deux répliques se suivent sans chevauchement originel, on assure un enchaînement propre
                prev_orig_end = float(dialogues[idx - 1]["end"]) if idx > 0 else 0.0
                originally_overlapped = (float(diag["start"]) < (prev_orig_end - 0.08)) if idx > 0 else False

                if not originally_overlapped and idx > 0:
                    if start_sample < last_any_end_sample:
                        start_sample = last_any_end_sample + int(0.04 * target_sr)
                elif spk_key in last_speaker_end_sample and start_sample < last_speaker_end_sample[spk_key]:
                    start_sample = last_speaker_end_sample[spk_key] + int(0.04 * target_sr)

                end_sample = min(start_sample + len(audio_data), total_samples)
                length_to_paste = end_sample - start_sample

                if length_to_paste > 0:
                    master_audio[start_sample:end_sample] += audio_data[:length_to_paste]
                    last_speaker_end_sample[spk_key] = start_sample + len(audio_data)
                    last_any_end_sample = start_sample + len(audio_data)

        except Exception as e_tts:
            logger.error(f"Erreur synthèse FastDub réplique {idx+1}: {e_tts}")
        finally:
            try:
                if (idx + 1) % 15 == 0:
                    import gc
                    gc.collect()
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    # Normalisation optimale de la piste voix complète à -0.35 dB (0.96)
    max_amp = float(np.abs(master_audio).max()) if len(master_audio) > 0 else 0.0
    if max_amp > 0.001:
        master_audio = (master_audio / max_amp) * 0.96

    dubbed_vocals_wav = os.path.join(work_dir, "master_dubbed_vocals.wav")
    sf.write(dubbed_vocals_wav, master_audio, target_sr)

    # Mixage audio final
    mixed_audio_wav = os.path.join(work_dir, "final_mixed_audio.wav")

    # Si la piste sans voix n'avait pas été extraite au début, tentative de secours
    if use_voiceless and (not voiceless_bg_path or not os.path.exists(voiceless_bg_path)):
        if progress:
            progress(0.88, desc="Extraction de secours de la piste sans voix (IA UVR)...")
        voiceless_bg_path = extract_fastdub_voiceless_track(media_path, work_dir, progress=progress)

    vol_bg = f"{background_volume:.2f}" if background_volume else "0.85"
    vol_voc = f"{voice_volume:.2f}" if voice_volume else "1.35"

    if use_voiceless and voiceless_bg_path and os.path.exists(voiceless_bg_path):
        if progress:
            progress(0.92, desc="Mixage de la musique et bruitages avec le doublage...")
        logger.info(f"FastDub Mixage : Fusion de la piste sans voix (vol={vol_bg}) et du doublage vocal (vol={vol_voc})...")
        cmd_mix = [
            "ffmpeg", "-y",
            "-i", voiceless_bg_path,
            "-i", dubbed_vocals_wav,
            "-filter_complex", f"[0:a]volume={vol_bg}[bg];[1:a]volume={vol_voc}[voc];[bg][voc]amix=inputs=2:duration=first:dropout_transition=2[aout]",
            "-map", "[aout]",
            "-ac", "2", "-ar", "44100",
            mixed_audio_wav
        ]
        subprocess.run(cmd_mix, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    elif use_voiceless:
        logger.warning(f"FastDub Mixage : Piste UVR indisponible, repli sur l'atténuation sonore standard (voix vol={vol_voc}).")
        cmd_mix = [
            "ffmpeg", "-y",
            "-i", media_path,
            "-i", dubbed_vocals_wav,
            "-filter_complex", f"[0:a]volume=0.15[bg];[1:a]volume={vol_voc}[voc];[bg][voc]amix=inputs=2:duration=first:dropout_transition=2[aout]",
            "-map", "[aout]",
            "-ac", "2", "-ar", "44100",
            mixed_audio_wav
        ]
        subprocess.run(cmd_mix, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    else:
        logger.info(f"FastDub Mixage : Piste sans voix désactivée. Doublage voix solo (vol={vol_voc}).")
        if voice_volume and float(voice_volume) != 1.0:
            cmd_boost = [
                "ffmpeg", "-y",
                "-i", dubbed_vocals_wav,
                "-filter:a", f"volume={vol_voc},alimiter=limit=0.95",
                "-ac", "2", "-ar", "44100",
                mixed_audio_wav
            ]
            subprocess.run(cmd_boost, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        else:
            mixed_audio_wav = dubbed_vocals_wav

    def has_video_stream(fpath):
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_type",
            "-of", "default=noprint_wrappers=1:nokey=1",
            fpath
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            return "video" in res.stdout.lower()
        except Exception:
            ext = os.path.splitext(fpath)[1].lower()
            return ext in [".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv"]

    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(media_path))[0]
    is_video = has_video_stream(media_path)

    if is_video:
        if progress:
            progress(0.95, desc="Rendu vidéo final (Muxing instantané -c:v copy)...")
        final_output_path = os.path.join(output_dir, f"{base_name}_FastDub.mp4")
        cmd_mux = [
            "ffmpeg", "-y",
            "-i", media_path,
            "-i", mixed_audio_wav,
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
            final_output_path
        ]
        subprocess.run(cmd_mux, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    else:
        if progress:
            progress(0.95, desc="Rendu audio final (Encodage MP3)...")
        final_output_path = os.path.join(output_dir, f"{base_name}_FastDub.mp3")
        cmd_mux = [
            "ffmpeg", "-y",
            "-i", mixed_audio_wav,
            "-c:a", "libmp3lame", "-b:a", "192k",
            final_output_path
        ]
        subprocess.run(cmd_mux, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

    logger.info(f"FastDub terminé avec succès ! Média généré : {final_output_path}")
    if progress:
        progress(1.0, desc="FastDub terminé avec succès !")

    return final_output_path
