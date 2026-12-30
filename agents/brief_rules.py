"""
Keyword reader for briefs
=========================
Reads a brief without Gemini: when no key is set, or when every free model is out of quota or busy. It
understands less than Gemini does, so the page says when it was used (SearchConstraints.read_by_rules).

`read_one` reads a single message; `fallback_parse` lays a follow-up over the earlier brief, so only what
the new message says changes. Scores on the brief evals: python -m evals.vocabulary_eval --rules
"""

import re
from typing import Dict, List, Optional, Tuple

from models.llm_schemas import SearchConstraints

CLUB_ALIASES = {
    "man city": "Manchester City", "city": "Manchester City", "man utd": "Manchester United",
    "man united": "Manchester United", "united": "Manchester United", "spurs": "Tottenham",
    "tottenham hotspur": "Tottenham", "villa": "Aston Villa", "wolves": "Wolverhampton Wanderers",
    "forest": "Nottingham Forest", "palace": "Crystal Palace", "newcastle united": "Newcastle United",
    "west ham united": "West Ham", "brighton & hove albion": "Brighton", "brighton and hove albion": "Brighton",
    "barca": "Barcelona", "barça": "Barcelona", "atleti": "Atletico Madrid", "atletico": "Atletico Madrid",
    "real": "Real Madrid", "madrid": "Real Madrid", "inter milan": "Inter", "internazionale": "Inter",
    "milan": "AC Milan", "juve": "Juventus", "psg": "Paris Saint Germain", "paris": "Paris Saint Germain",
    "bayern": "Bayern Munich", "bvb": "Borussia Dortmund", "dortmund": "Borussia Dortmund",
    "leverkusen": "Bayer Leverkusen", "gladbach": "Borussia M.Gladbach", "leipzig": "RasenBallsport Leipzig",
}
CLUBS = ("arsenal", "chelsea", "liverpool", "everton", "brentford", "fulham", "bournemouth", "brighton", "newcastle", "leeds",
         "sunderland", "burnley", "west ham", "aston villa", "manchester city", "manchester united", "tottenham",
         "crystal palace", "nottingham forest", "barcelona", "real madrid", "atletico madrid", "sevilla", "valencia",
         "villarreal", "bayern munich", "juventus", "napoli", "roma", "lazio", "inter", "atalanta", "monaco", "marseille",
         "lyon", "lille")
BIG_SIX = ["Arsenal", "Chelsea", "Liverpool", "Manchester City", "Manchester United", "Tottenham"]
_EVERYDAY = ("real", "city", "united", "paris", "forest", "palace", "madrid", "villa")   # clubs only after "for", "at"...

LEAGUES = {"premier league": "premier_league", "epl": "premier_league", "la liga": "la_liga", "laliga": "la_liga",
           "bundesliga": "bundesliga", "serie a": "serie_a", "ligue 1": "ligue_1", "ligue un": "ligue_1"}
_LEAGUE_OF = {"england": "premier_league", "spain": "la_liga", "germany": "bundesliga", "italy": "serie_a", "france": "ligue_1"}
_OTHER_LEAGUES = (r"\bchampionship\b|league one|eredivisie|\bmls\b|saudi|primeira liga|liga portugal|segunda|serie b|"
                  r"brasileir\w+|scottish prem\w*|2\. ?bundesliga|super lig")

NATIONS = {"brazilian": "Brazil", "argentin(?:e|ian)": "Argentina", "french": "France", "english": "England", "spanish": "Spain",
           "german": "Germany", "italian": "Italy", "portuguese": "Portugal", "dutch": "Netherlands", "belgian": "Belgium",
           "croatian": "Croatia", "danish": "Denmark", "swedish": "Sweden", "norwegian": "Norway", "polish": "Poland",
           "serbian": "Serbia", "turkish": "Turkey", "ukrainian": "Ukraine", "austrian": "Austria", "swiss": "Switzerland",
           "uruguayan": "Uruguay", "colombian": "Colombia", "ecuadorian": "Ecuador", "moroccan": "Morocco",
           "senegalese": "Senegal", "nigerian": "Nigeria", "ghanaian": "Ghana", "ivorian": "Ivory Coast", "algerian": "Algeria",
           "egyptian": "Egypt", "cameroonian": "Cameroon", "american": "United States", "canadian": "Canada", "mexican": "Mexico",
           "japanese": "Japan", "(?:south )?korean": "South Korea", "scottish": "Scotland", "welsh": "Wales", "irish": "Ireland"}
_REGIONS = {"south american": ["Brazil", "Argentina", "Uruguay", "Colombia", "Ecuador", "Chile", "Paraguay", "Peru", "Venezuela"],
            "scandinavian": ["Sweden", "Norway", "Denmark"],
            "home[- ]?grown": ["England", "Wales", "Scotland", "Northern Ireland", "Republic of Ireland"]}

# The earliest match in the text is the position; at the same place, the longest.
POSITIONS = [(re.compile(rf"(?<![a-z\d])(?:{p})", re.I), name) for p, name in [
    (r"inverted winger", "inverted winger"),
    (r"left[- ]wing(?:er)?(?![- ]?back)\b|\blw\b|extremo izquierdo|ailier gauche", "left winger"),
    (r"right[- ]wing(?:er)?(?![- ]?back)\b|\brw\b|extremo derecho|ailier droit", "right winger"),
    (r"wingers?\b|wide (?:man|player|forward|attacker)|extremo\b|ailier", "winger"),
    (r"(?:\w+[- ]sided )?(?:centre|center|central)[- ]?(?:backs?|half|halves|defenders?)\b|cbs?\b|stopper\b|"
     r"at the back\b(?! post)|defensa central|zaguero|d[ée]fenseur central|defenders?\b", "centre-back"),
    (r"left[- ]?(?:sided )?(?:full[- ]?)?backs?\b|lbs?\b|lateral izquierdo|arri[èe]re gauche", "left-back"),
    (r"right[- ]?(?:sided )?(?:full[- ]?)?backs?\b|rbs?\b|lateral derecho|arri[èe]re droit", "right-back"),
    (r"full[- ]?backs?\b", "full-back"), (r"(?:left |right )?wing[- ]?backs?\b|[lr]wbs?\b", "wing-back"),
    (r"box[- ]to[- ]box", "box-to-box midfielder"),
    (r"attacking mid\w*|(?:a|an|the|no\.?|number|creative) ?(?:10|ten)\b(?! (?:goals|m\b|mil))|cam\b|playmaker|mediapunta|mezzala", "attacking midfielder"),
    (r"(?:defensive|holding) mid\w*|c?dm\b|(?:no\.?|number) ?(?:6|six)\b|regista|anchor(?:man)?\b|ball[- ]winner", "defensive midfielder"),
    (r"midfield(?:er|ers)?\b|cm\b|(?:no\.?|number) ?(?:8|eight)\b|mediocampista|centrocampista|milieu", "midfielder"),
    (r"strikers?\b|(?:centre|center)[- ]?forwards?\b|(?:no\.?|number) ?(?:9|nine)\b|a 9\b|cf\b|forwards?\b|poacher|finisher|"
     r"goal ?scorer\b|fox in the box|target man|up (?:front|top)\b|penalty[- ]box|we need goals|need(?:s)? goals|delantero|attaquant|"
     r"buteur", "striker"),
    (r"goal ?keep\w*|keepers?\b|goalies?\b|gk\b|shot[- ]stopper|portero", "goalkeeper"),
]]

_SYSTEMS = [("Klopp gegenpressing", r"klopp|gegenpress"), ("Guardiola possession", r"guardiola|\bpep\b|possession|tiki"),
            ("Xabi Alonso", r"\balonso\b|\bxabi\b"), ("Arteta positional play", r"arteta"), ("Arne Slot 4-3-3", r"(?:arne|for|under|slot'?s?) slot|slot'?s |4-3-3"),
            ("Conte 3-5-2", r"\bconte\b|3-5-2"), ("deep block and counter-attack", r"counter[- ]?attack|\bcounter\b|on the break|deep block|(?:play|sit) deep"),
            ("long ball", r"long[- ]ball|direct (?:team|side|football)"), ("high press", r"high press|press(?:es|ing)? high|pressing (?:team|side|system)")]

_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                                     "sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_M = r"(?:m|mil|mill|mn|mio|millions?|millones|crore)\b"
_NUM = r"(\d+(?:\.\d+)?)"
# a word after "like" or "replace" that isn't a player
_NOT_NAME = {"a", "an", "the", "him", "her", "his", "that", "this", "these", "them", "it", "how", "what", "someone", "player", "players",
             "direct", "like", "for", "one", "our", "my", "who", "to", "in", "we", "i", "of", "old", "goalkeeper", "is", "and", "but"}
_NAME = r"((?!\d)[\w'\u00c0-\u024f-]{3,}(?: (?:van|de|di|dos)(?: de[rn]?)? [\w\u00c0-\u024f'-]+)?)"
GREETING = re.compile(r"\W*(?:hi+|hey+|hello+|yo+|sup|thanks?|thank you|ok(?:ay)?|test(?:ing)?|good (?:morning|evening|afternoon)|how are you)\W*", re.I)


def _digits(text: str) -> str:
    """'thirty five million' -> '35 million', 'half of 120m' -> '60m', '60k' -> '0.06m' (a wage keeps its k)."""
    tens, ones = "|".join(_TENS), "|".join(_WORDS)
    text = re.sub(rf"\b({tens})[ -]({ones})\b", lambda m: str(_TENS[m[1]] + _WORDS[m[2]]), text)
    text = re.sub(rf"\b({tens})\b", lambda m: str(_TENS[m[1]]), text)
    text = re.sub(rf"\b({ones})(?= (?:{_M}|hundred))", lambda m: str(_WORDS[m[1]]), text)
    text = re.sub(r"\b(\d+|a) hundred\b", lambda m: str(100 * (1 if m[1] == "a" else int(m[1]))), text)
    text = re.sub(r"\bhalf a million\b", "0.5m", text)
    text = re.sub(rf"\bhalf (?:of )?{_NUM}\s*{_M}", lambda m: f"{float(m[1]) / 2:g}m", text)
    return re.sub(rf"\b{_NUM}\s*k\b(?!\s*(?:a|per|p|/)?\s*(?:week|wk|pw|w\b))", lambda m: f"{float(m[1]) / 1000:g}m", text)


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text) is not None


def _positions(t: str) -> List[Tuple[int, int, str]]:
    """Every position named, in order, without overlaps."""
    found = [(m.start(), m.end(), name) for pat, name in POSITIONS for m in pat.finditer(t)]
    out: List[Tuple[int, int, str]] = []
    for s, e, name in sorted(found, key=lambda x: (x[0], -x[1])):
        if not out or s >= out[-1][1]:
            out.append((s, e, name))
    return out


def _wanted_positions(t: str) -> Dict:
    t = re.sub(r"\b(?:no|not|forget|instead of|rather than|(?:have|got) (?:enough|plenty of|loads of)) (?:an? |any |more |another |the )*(?=\w)(?:[\w-]+ ){0,1}?(?:" +
               r"defenders?|strikers?|wingers?|midfielders?|keepers?|goalkeepers?|forwards?|full[- ]?backs?|centre[- ]?backs?)\b", " ", t)
    # "a goalkeeper replacement? no, I want a striker", "a backup keeper... actually make that a left back"
    for m in reversed(list(re.finditer(r"\b(?:actually|no,|instead,|scratch that|make that|i mean)", t))):
        if _positions(t[m.end():]):
            t = t[m.end():]
            break
    if _has(r"both (?:full[- ]?back|flanks at the back)", t):
        return {"position": "left-back", "second_position": "right-back", "must_play_both": True}
    found = _positions(t)
    if not found:
        return {}
    out = {"position": found[0][2]}
    if len(found) > 1 and found[1][2] != found[0][2] and re.fullmatch(r"\s*(?:or|and|/|,)\s*(?:an? |the )?(?:\w+ )?", t[found[0][1]:found[1][0]]):
        out["second_position"] = found[1][2]
        out["must_play_both"] = _has(r"play both|both positions|either position", t)
    return out


def _players_named(raw: str) -> List[str]:
    """'is Palmer worth 120m?', 'compare Saka and Raphinha', 'should we go for Isak or Gyokeres'."""
    low = raw.lower()
    name = r"([\w'\u00c0-\u024f-]+(?: [\w'\u00c0-\u024f-]+){0,2}?)"
    end = r"(?=\s*(?:[,.?!]|$|\bfor\b|\bat\b|\bwith\b|\d|€|£))"
    m = re.search(rf"\bis {name} (?:really |actually )?worth\b", low) \
        or re.search(rf"\bcompare {name} (?:and|with|to|vs?\.?) {name}{end}", low) \
        or re.search(rf"\b(?:go for|buy|sign|get|choose|pick) {name} or {name}{end}", low) \
        or re.search(rf"\bwhat do you (?:make|think) of {name}{end}", low) \
        or re.search(rf"^\W*{name} (?:vs?\.?|versus|or) {name}{end}", low) \
        or re.search(rf"\bwould {name} be (?:a |an |any )?(?:good|right|smart|decent|worth)", low) \
        or re.fullmatch(rf"\W*(?:what|how) about {name}\W*", low)
    names = [g.strip() for g in m.groups()] if m else []
    if not names or any(set(n.split()) & _NOT_NAME or _positions(n) for n in names):
        return []
    return [n.title() for n in names]


def _ruled_out(t: str) -> Dict:
    """'no one from barcelona', 'not from the big six', 'anyone but rashford', 'no brazilians'."""
    no = (r"(?:no ?one|nobody|no players?|none|not|don'?t want (?:anyone|anybody)|except|outside|other than|apart from|bar)\s+(?:playing\s+)?"
          r"(?:from|at|in|of)?\s*(?:the\s+)?")
    clubs = [CLUB_ALIASES.get(n, n.title()) for n in dict.fromkeys((*CLUB_ALIASES, *CLUBS)) if _has(no + re.escape(n) + r"\b", t)]
    if _has(no + r"(?:(?:big|top|traditional) (?:six|6)|a rival)", t):
        clubs += BIG_SIX
    players = [m.title() for m in re.findall(r"(?:anyone|anybody|everyone) (?:but|except) ([\w'\u00c0-\u024f-]+(?: [\w'\u00c0-\u024f-]{4,})?)", t)]
    leagues = {v for k, v in LEAGUES.items() if _has(no + re.escape(k), t)} \
        | {v for k, v in _LEAGUE_OF.items() if _has(rf"(?:outside|not (?:from|in|play(?:ing)? in|based in)|apart from) (?:of )?{k}", t)}
    return {"exclude_clubs": list(dict.fromkeys(clubs)), "exclude_players": players,
            "exclude_nationalities": [v for k, v in NATIONS.items() if _has(rf"\b(?:no|not) (?:more )?{k}", t)], "leagues_out": leagues}


def _club(t: str, out: List[str]) -> Optional[str]:
    """The buying club: any club named, unless he'd come from it or it's ruled out."""
    names = sorted({**{c: c.title() for c in CLUBS}, **CLUB_ALIASES}.items(), key=lambda kv: -len(kv[0]))
    best = None
    for nick, club in names:
        for m in re.finditer(rf"(?<![\w]){re.escape(nick)}\b", t):
            before = t[:m.start()]
            buying = _has(r"(?:for|at|to|join|joining|para el|para|pour)\s+(?:the\s+)?$", before)
            asked = buying or _has(r"^\s*(?:need|want|are|is|fan|look|have|should|sign)", t[m.end():])
            if nick == "real" or nick in _EVERYDAY and not (asked or m.end() == len(t.rstrip(" .!?"))) or club in out \
                    or _has(r"(?:from|leaving|ex|than|not)[ -]+(?:the )?$", before):
                continue
            rank = (not buying, -len(nick), m.start())
            if best is None or rank < best[0]:
                best = (rank, club)
    return best[1] if best else None


def _benchmark(t: str) -> Dict:
    """'like Salah', 'a Salah replacement', 'kante type', 'better than Jackson', 'to partner Saliba'."""
    better = r"(?:better than|upgrade on|improvement on|superior to)"
    pats = [rf"{better} {_NAME}", rf"\b{_NAME} (?:replacement|type\b|esque|mould|mold)", rf"\b(?:replace|replacing|partner|succeed|next to|alongside|pair(?:ing|ed)? (?:for|with)) {_NAME}",
            rf"\b(?:like|similar to|alternatives? to|in the mould of|as good as) (?:a |an )?(?:prime |peak |young |early )?{_NAME}",
            rf"\b(?:lost|losing|sold|selling) {_NAME}", rf"(?:^|[,.;] ?){_NAME} (?:left|is leaving|has gone|got injured|is injured)\b"]
    clubs = {*CLUBS, *CLUB_ALIASES}
    for i, p in enumerate(pats):
        for m in re.finditer(p, t):
            who = m.group(1).strip("'-")
            if who.split()[0] in _NOT_NAME or who in clubs or _positions(who) or who.endswith(("ing", "ly")) \
                    or any(re.fullmatch(k, who) for k in NATIONS):
                continue
            return {"benchmark_player": who.title(), "beat_benchmark": i == 0}
    return {}


def _money(t: str) -> Dict:
    t = re.sub(r"\b[12]\.\d{1,2} ?m\b(?= (?:or|tall|plus|\+|and over|minimum))|\b(?:1\.[5-9]\d|2\.0\d) ?m\b", " ", t)     # 1.85m is a height
    t = re.sub(rf"{_NUM}\s*{_M}(?= (?:fans|people|followers|views))", " ", t)
    low = re.search(rf"{_NUM}\s*(?:{_M})?\s*(?:-|–|to|and)\s*[€£$]?\s*{_NUM}\s*{_M}", t)
    if low and float(low[1]) < float(low[2]):
        out = {"budget_min_m": float(low[1]), "budget_max_m": float(low[2])}
    else:
        amounts = list(re.finditer(rf"(?:(?:budget|max|up to|under|below|less than|menos de|moins de|around|about|fee|[€£$])[\w ]{{0,12}}?\s*[€£$]?\s*)?{_NUM}\s*{_M}", t))
        if not amounts:
            bare = re.search(rf"[€£$]\s*{_NUM}(?!\d)", t)
            if not bare:
                return {}
            amounts = [bare]
        stated = [m for m in amounts if not m.group(0)[0].isdigit()]
        out = {"budget_max_m": float((stated or amounts)[0].group(1))}
        if _has(r"(?:at least|minimum|(?<!not )(?<!no )more than) (?:of )?[€£$]?\s*" + re.escape((stated or amounts)[0].group(1)), t):
            return {}
    if _has(r"£|\b(?:pounds?|quid|gbp|sterling)\b", t):
        out["budget_currency"] = "GBP"
    elif _has(r"\$|\b(?:dollars?|usd|bucks)\b", t):
        out["budget_currency"] = "USD"
    return out


def _ages(t: str) -> Dict:
    after = r"(?!\d|\.\d|\s*(?:" + _M[:-2] + r"\b|goals?|assists?|%|cm|caps|games|k\b|euro|quid|pound|ft|foot|'))"
    age = r"(1[5-9]|[23]\d|4[0-2])" + after
    out: Dict = {}
    m = re.search(rf"(?<![\d€£$.]){age[:-len(after)]}\s*(?:-|–|to|and)\s*{age}", t)
    if m and int(m[1]) < int(m[2]):
        return {"min_age": int(m[1]), "max_age": int(m[2])}
    for pat, field, add in [(rf"\b(?:under|below|younger than|less than)[ -]?(?:the age of )?{age}", "max_age", -1), (r"\bu-?(1[5-9]|2\d)\b", "max_age", -1),
                            (rf"\b(?:not (?:older than|over)|no older than|max(?:imum)?(?: age)?(?: of)?|aged? up to|at most|up to) {age}", "max_age", 0),
                            (rf"\b{age} (?:or|and) (?:younger|under|below)", "max_age", 0),
                            (rf"\b{age} (?:max|maximum|tops|at most)\b", "max_age", 0),
                            (rf"(?<!not )(?<!no )\b(?:over|older than|above) {age}", "min_age", 1),
                            (rf"\b(?:at least|aged? at least|minimum(?: age)?(?: of)?) {age}(?! goals)", "min_age", 0),
                            (rf"\b{age}(?:\s*\+| (?:or|and) (?:older|over|above))", "min_age", 0)]:
        m = re.search(pat, t)
        if m and field not in out:
            out[field] = int(m[1]) + add
    return out


def _physical(t: str) -> Dict:
    out: Dict = {}
    if _has(r"two[- ]footed|both feet|ambipedal|either foot", t):
        out["foot"] = "both"
    elif _has(r"(?<!not )(?:left[- ]foot|\bleft(?:ie|y)\b)", t):
        out["foot"] = "left"
    elif _has(r"(?<!not )right[- ]foot", t):
        out["foot"] = "right"
    feet = re.search(r"(under|below|shorter than|smaller than|less than)?\s*\b([5-6])\s*(?:ft|foot|feet|')\s*(\d{1,2})?", t)
    cm = re.search(r"(under|below|shorter than|smaller than|less than)?\s*\b(?:(1[5-9]\d|20\d)\s*cm|([12]\.\d{2})\s*m\b)", t)
    if feet and not feet[1]:
        out["min_height_cm"] = round((int(feet[2]) * 12 + int(feet[3] or 0)) * 2.54)
    elif cm:
        out["max_height_cm" if cm[1] else "min_height_cm"] = int(cm[2]) if cm[2] else round(float(cm[3]) * 100)
    elif _has(r"(?:taller than|over|at least) 1[6-9]\d\b(?! ?(?:m|k|g))", t):
        out["min_height_cm"] = int(re.search(r"(?:taller than|over|at least) (1[6-9]\d)\b", t)[1])
    elif not feet and _has(r"\btall\b|\balto\b|\bgrand\b|imposing|\bgiant\b|aerial presence|towering|\bbig (?:centre|center|striker|cb)", t):
        out["min_height_cm"] = 186
    if _has(r"injury[- ]prone|stays fit|durable|robust|ever[- ]present|iron man|plays every (?:game|week)|reliable fitness|"
            r"(?:doesn'?t|never|not|rarely|hardly)(?: ever)? (?:get |gets )?injured|clean injury|no injur|always (?:fit|available)", t):
        out["durability"] = "durable"
    return out


def _calibre(t: str) -> Dict:
    out: Dict = {}
    value = _has(r"bargain|cheap|\bsasta\b|\bbarato\b|undervalued|underrated|under the radar|\bgems?\b|moneyball|shoestring|value for money|best value|"
                 r"nobody(?:'s| has)? (?:ever )?heard|unknown|sell[- ]on|sell (?:him )?(?:on|for profit)|resale|budget'?s? (?:is )?tight", t)
    if _has(r"world[- ]class|\belite\b|(?:best|most lethal|greatest)(?: [\w-]+){0,4} in (?:the world|europe)|marquee|superstar|"
            r"galactico|statement signing|ballon d", t):
        out["level"] = "world_class"
    elif _has(r"back[- ]?up|rotation|\bdepth\b|squad (?:player|filler)|\bcover for|as cover|stopgap", t):
        out["level"] = "squad"
    elif _has(r"established|top[- ]level|champions league|top[- ](?:four|4)|big[- ]club|ready[- ]made|proven|"
              r"title (?:push|side|challenge|race|contender)|win(?:ning)? the league", t):
        out["level"] = "top_club"
    elif _has(r"\bregular(?:ly)?\b|first[- ]team|\bstarter\b|reliable|dependable|start(?:s)? every", t):
        out["level"] = "starter"
    if _has(r"wonderkid|prospect|high ceiling|one for the future|youngster|\byoung\b|\bjoven\b|\bjeune\b|\bteenage|\bto develop\b|next big thing", t):
        out["experience"] = "prospect"
    if _has(r"\bexperienc|seasoned|veteran|battle[- ]tested|proven|been there|established|ground running|no time to (?:bed|settle)|"
            r"slot (?:straight |right )?into|plug[- ]and[- ]play|no projects?|captain|\bleader\b|ready to start|\b\d+\+? caps", t) \
            and not _has(r"\bno experience|not experienced", t):
        out["experience"] = "proven"
    if _has(r"money(?:'?s| is)? no object|whatever it takes|best available|blank cheque|price (?:doesn'?t matter|is no)|"
            r"(?:don'?t|do not) care about (?:\w+ or |the )*(?:price|money|cost)", t):
        out["price_attitude"] = "quality_first"
    elif value:
        out["price_attitude"] = "value"
    elif out.get("level") in ("world_class", "top_club"):
        out["price_attitude"] = "quality_first"
    if _has(r"talisman|main man|focal point|go-to|best (?:goal )?threat|main (?:goal )?(?:threat|creator|man|source)|the 10 of|number 10 of|"
            r"first name on the team ?sheet|carr(?:y|ies) the team|match[- ]winner|difference[- ]maker|\bstar (?:man|player|midfielder|winger|striker)|"
            r"the star\b|dominant (?:player|figure)|top scorer (?:at|of|for|in) (?:his|the)|runs the show|best player (?:at|of|in) (?:his|the) (?:club|team|side)", t):
        out["team_role"] = "talisman"
    elif _has(r"key (?:part|player|man|attacker|figure)|important (?:player|part)|big part of|one of (?:their|the) best|top [23] (?:attacker|player)", t):
        out["team_role"] = "key_player"
    out["team_role_club"] = "his_club" if _has(r"\bhis (?:current )?(?:club|team|side)\b|\bat a [\w -]*(?:club|side|team)\b", t) else "buying_club"
    return out


def _situation(t: str) -> Dict:
    out: Dict = {}
    if _has(r"contract (?:is )?(?:running|winding|runs|winds) (?:down|out)|contract (?:is )?(?:up|ends|expir)|expiring|final year|on a free|"
            r"free agent|free transfer|bosman|pre-contract|out of contract|last year of his (?:deal|contract)", t):
        out["contract"] = "expiring"
    elif _has(r"willing to leave|wants? (?:out|a move|to leave)|unsettled|pushing for a move|gettable|attainable|realistic|pipe dream", t):
        out["contract"] = "gettable"
    if _has(r"\binternational\b|tournament experience|\bcapped\b|\bcaps\b|plays for his (?:country|national)|"
            r"played for (?:england|france|spain|germany|italy|brazil|his country)", t):
        out["international"] = "capped"
    many = {w: n for w, n in list(_WORDS.items())[1:11]}
    who = r"(?:\w+ )?(?:names?|options?|players?|picks?|strikers?|wingers?|midfielders?|defenders?|\w+[- ]?backs?|forwards?|cbs?)"
    m = re.search(rf"\b(?:give me|show me|find me|list|name|need|want|top|just|only) (?:the |me )?(?:best |top )?(\d{{1,2}}|{'|'.join(many)}) {who}\b", t)
    if m and not (m[1] == "one" and "just" not in m[0] and "only" not in m[0]):
        out["max_results"] = many.get(m[1]) or int(m[1])
    m = re.search(r"\b(\d{1,2})\s*\+?\s*(?:or more |plus )?(?:league )?goals?\b(?! contributions)|scor(?:es|ing|ed) (?:at least |over )?(\d{1,2})\+?(?: goals?)? (?:a|per|every) (?:season|year)", t)
    if m or "double figures" in t:
        out["min_goals"] = int(m[1] or m[2]) if m else 10
        if m and _has(r"goals? (?:over|across|in) (?:the last )?(?:two|2) seasons", t):
            out["min_goals"] = round(out["min_goals"] / 2)
    m = re.search(r"\b(\d{1,2})\s*\+?\s*(?:or more |plus )?(?:league )?assists?\b", t)
    if m:
        out["min_assists"] = int(m[1])
    cant = [m[0].strip() for m in (re.search(p, t) for p in (r"\b(?:on |a )?loan(?: deal)?\b", r"(?:wages?|salary)[^,.;]{0,40}|\d+k (?:a|per) week",
            _OTHER_LEAGUES, r"set[- ]pieces?|free[- ]kicks?|penalt(?:y taker|ies)", r"speaks? \w+")) if m]
    if cant:
        out["cant_check"] = cant
    return out


def _places(t: str) -> Dict:
    out = _ruled_out(t)
    leagues_out = out.pop("leagues_out")
    leagues = {v for k, v in LEAGUES.items() if k in t} | {v for k, v in _LEAGUE_OF.items() if _has(rf"(?:playing|plays|based) in {k}", t)}
    leagues -= leagues_out
    if leagues_out and not leagues:
        leagues = set(LEAGUES.values()) - leagues_out
    out["target_leagues"] = sorted(leagues)
    nations: List[str] = []
    for k, group in _REGIONS.items():
        if _has(rf"\b{k}", t):
            nations += group
    for k, country in NATIONS.items():                 # "a French winger", not "a French club"
        if not nations and _has(rf"(?<!no )(?<!not )(?<!more )(?<!south )\b{k}\b(?!s?[- ](?:league|side|club|team|football|top flight))", t):
            out.setdefault("nationalities", []).append(country)
    if nations:
        out["nationalities"] = nations
    if out.get("nationalities") and _has(r"\bprefer|ideally|if possible|would be nice|bonus", t):
        out["nationality_optional"] = True
    club = _club(t, out["exclude_clubs"])
    if club:
        out["target_team"] = club
    return out


def read_one(request: str) -> Dict:
    """What one message says: only the fields it states."""
    raw = request.replace("’", "'")
    t = _digits(re.sub(r"\s+", " ", raw.lower()).strip())
    out = {**_wanted_positions(t), **_places(t), **_money(t), **_ages(t), **_physical(t), **_calibre(t), **_situation(t), **_benchmark(t)}
    if _has(r"penalty[- ]box|fox in the box|poacher", t):
        out["role"] = "poacher"
    system = next((name for name, p in _SYSTEMS if _has(p, t)), None)
    if system:
        out["tactical_system"] = system
    named = _players_named(raw)
    if named:
        out.update(request_kind="named_players", named_players=named)
    return {k: v for k, v in out.items() if v not in (None, [], "", False)}


_FOOTBALL = re.compile(r"\bplayers?\b|\bsign|\bscout|football|\bsquad\b|\bteam\b|transfer|recruit|\bgoals?\b|\bsomeone\b|\bbudget\b|\bclub\b", re.I)


def fallback_parse(request: str, previous: str = "") -> SearchConstraints:
    """A brief read with keyword rules. A follow-up changes only what it mentions."""
    now = read_one(request)
    low = request.lower()
    if previous:
        merged = read_one(previous)
        if now.get("position"):
            merged.pop("second_position", None)
            merged.pop("must_play_both", None)
        for k in ("exclude_clubs", "exclude_players", "exclude_nationalities"):
            now[k] = list(dict.fromkeys(merged.get(k, []) + now.get(k, [])))
        if re.search(r"\bage (?:doesn'?t|does not|isn'?t) |(?:any|no) age|(?:forget|ignore|drop) (?:the )?age", low):
            for k in ("min_age", "max_age", "experience"):
                merged.pop(k, None)
        if re.search(r"cheaper|less money|lower (?:the )?budget", low) and "budget_max_m" not in now and merged.get("budget_max_m"):
            now["budget_max_m"] = round(merged["budget_max_m"] * 2 / 3, 1)
            now.pop("price_attitude", None)
        if "budget_max_m" in now:
            merged.pop("budget_min_m", None)
        if now.get("team_role_club") and "team_role" not in now:
            now.pop("team_role_club")
        fields = {**merged, **now}
        if fields.get("target_team") in fields["exclude_clubs"] and "target_team" not in now:
            fields.pop("target_team")
    else:
        fields = now
        said = set(fields) - {"team_role_club"}
        if GREETING.fullmatch(request.strip()) or not said and not _FOOTBALL.search(request):
            return SearchConstraints(position="any", request_kind="not_scouting")
    fields.setdefault("position", "any")
    return SearchConstraints(**fields)
