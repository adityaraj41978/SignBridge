import re

# Clean merged INCLUDE dataset labels into readable English words
GLOSS_CLEANUP = {
    "thankyou": "thank you",
    "goodmorning": "good morning",
    "goodafternoon": "good afternoon",
    "goodevening": "good evening",
    "goodnight": "good night",
    "howareyou": "how are you",
    "youplural": "you all",
    "storeorshop": "store",
    "streetorroad": "street",
    "trainstation": "train station",
    "alright": "alright",
}

GREETINGS = {
    "hello", "thank you", "good morning", "good afternoon",
    "good evening", "good night", "how are you", "pleased",
}

TIME_WORDS = {
    "today", "yesterday", "tomorrow", "morning", "afternoon", "evening", "night",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "week", "month", "year", "hour", "minute", "second", "time",
}
PAST_TIMES = {"yesterday"}
FUTURE_TIMES = {"tomorrow"}

PRONOUNS = {"i", "you", "you all", "he", "she", "it", "we", "they"}

PLACES = {
    "bank", "city", "court", "ground", "hospital", "house", "india", "library",
    "location", "market", "office", "park", "restaurant", "school", "store",
    "street", "temple", "train station", "university",
}

PEOPLE_NOUNS = {
    "adult", "baby", "boy", "brother", "child", "daughter", "family", "father",
    "friend", "girl", "grandfather", "grandmother", "husband", "king", "man",
    "mother", "neighbour", "parent", "player", "president", "queen", "sister",
    "son", "wife", "woman", "teacher", "student", "doctor",
}

# Common adjectives / states in INCLUDE
ADJECTIVES = {
    "alright", "happy", "sad", "good", "bad", "big", "small", "hot", "cold",
    "fast", "slow", "tall", "short", "young", "old", "rich", "poor", "clean",
    "dirty", "easy", "hard", "heavy", "light", "loud", "quiet", "new", "strong",
    "weak", "beautiful", "ugly", "healthy", "sick", "tired", "hungry", "thirsty",
}


def clean_glosses(raw_words: list[str]) -> list[str]:
    """Normalize dataset tokens and collapse accidental back-to-back duplicates."""
    cleaned = []
    for w in raw_words:
        token = GLOSS_CLEANUP.get(w.strip().lower(), w.strip().lower())
        if not cleaned or cleaned[-1] != token:
            cleaned.append(token)
    return cleaned


def be_verb(subject: str, tense: str) -> str:
    if tense == "past":
        return "was" if subject in {"i", "he", "she", "it"} or subject not in PRONOUNS else "were"
    if tense == "future":
        return "will be"
    if subject == "i":
        return "am"
    if subject in {"you", "you all", "we", "they"}:
        return "are"
    return "is"


def format_isl_sentence(raw_words: list[str]) -> str:
    """Convert a sequence of ISL glosses into a natural English sentence."""
    tokens = clean_glosses(raw_words)
    if not tokens:
        return ""

    # Separate leading/standalone greetings (e.g., "hello i happy")
    leading_greetings = []
    rest = []
    for t in tokens:
        if t in GREETINGS and not rest:
            leading_greetings.append(t.capitalize())
        else:
            rest.append(t)

    if not rest:
        out = ", ".join(leading_greetings)
        return out + ("?" if out.lower().endswith("how are you") else ".")

    # Detect tense from time words
    tense = "present"
    time_tokens = [t for t in rest if t in TIME_WORDS]
    core = [t for t in rest if t not in TIME_WORDS]

    if any(t in PAST_TIMES for t in time_tokens):
        tense = "past"
    elif any(t in FUTURE_TIMES for t in time_tokens):
        tense = "future"

    # Build the core clause
    clause = ""
    if not core:
        clause = " ".join(time_tokens)
    elif len(core) == 1:
        w = core[0]
        if w in PLACES:
            clause = f"at the {w}"
        elif w in PEOPLE_NOUNS:
            clause = f"my {w}"
        else:
            clause = w
    else:
        subj = core[0]
        tail = core[1:]

        # Format subject
        subj_phrase = f"my {subj}" if subj in PEOPLE_NOUNS else ("I" if subj == "i" else subj)

        # Case 1: Subject + Place (e.g., "i school" -> "I am going to school" / "I am at the school")
        if len(tail) == 1 and tail[0] in PLACES:
            place = tail[0]
            if tense == "past":
                clause = f"{subj_phrase} {be_verb(subj, 'past')} at the {place}"
            elif tense == "future":
                clause = f"{subj_phrase} will go to the {place}"
            else:
                clause = f"{subj_phrase} {be_verb(subj, 'present')} at the {place}"

        # Case 2: Subject + Person/Role (e.g., "he friend" -> "He is my friend", "i adult" -> "I am an adult")
        elif len(tail) == 1 and tail[0] in PEOPLE_NOUNS:
            noun = tail[0]
            article = "an" if noun[0] in "aeiou" else "a"
            pred = f"{article} {noun}" if subj == "i" or noun in {"teacher", "student", "doctor", "player", "adult", "child"} else f"my {noun}"
            clause = f"{subj_phrase} {be_verb(subj, tense)} {pred}"

        # Case 3: Subject + Adjective (e.g., "i alright" -> "I am alright")
        elif len(tail) == 1 and tail[0] in ADJECTIVES:
            clause = f"{subj_phrase} {be_verb(subj, tense)} {tail[0]}"

        # Case 4: General fallback — insert 'am/is/are' after subject pronoun if missing
        else:
            if subj in PRONOUNS or subj in PEOPLE_NOUNS:
                # Reorder trailing place if present ("i market go" -> "I am going to market")
                if tail[-1] == "go":
                    dest = " ".join(tail[:-1])
                    verb = "went" if tense == "past" else ("will go" if tense == "future" else f"{be_verb(subj, 'present')} going")
                    clause = f"{subj_phrase} {verb} to {dest}".strip()
                else:
                    formatted_tail = [f"the {w}" if w in PLACES else w for w in tail]
                    clause = f"{subj_phrase} {be_verb(subj, tense)} {' '.join(formatted_tail)}"
            else:
                clause = " ".join(core)

    # Attach time word cleanly
    if time_tokens and clause:
        time_str = " ".join(time_tokens)
        if time_str in {"today", "yesterday", "tomorrow"}:
            clause = f"{time_str.capitalize()}, {clause}"
        else:
            clause = f"{clause} ({time_str})"

    # Capitalize & combine with any leading greetings
    if clause:
        clause = clause[0].upper() + clause[1:]

    parts = []
    if leading_greetings:
        greet_str = ", ".join(leading_greetings)
        parts.append(greet_str + ("?" if greet_str.lower().endswith("how are you") else "!"))
    if clause:
        parts.append(clause + ".")

    result = " ".join(parts)
    result = re.sub(r"\bi\b", "I", result)
    return result