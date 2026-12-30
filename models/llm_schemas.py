"""
LLM I/O Schemas
===============
Every LLM call returns one of these pydantic models (via Gemini structured output),
so the field descriptions double as the prompt's output spec and the result is
validated before any agent touches it.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

LeagueKey = Literal["premier_league", "la_liga", "bundesliga", "serie_a", "ligue_1"]


RoleKey = Literal["poacher", "complete_forward", "inside_forward", "creative_winger", "playmaker",
                  "box_to_box", "deep_playmaker", "attacking_fullback", "ball_playing_cb", "stopper_cb",
                  "defensive_fullback", "ball_winner", "target_forward", "pressing_forward"]


class SearchConstraints(BaseModel):
    """Structured version of the user's scouting request."""

    request_kind: Literal["search", "named_players", "not_scouting"] = Field(
        default="search", description="search: find players for a brief, including vague ones ('we need goals', "
        "'who should Arsenal sign?'), a replacement ('replace Trent'), a partner, 'someone like Rodri', or "
        "'alternatives to Isak'. named_players: the request asks about specific named players themselves, not for new "
        "names: 'is Palmer worth 120m?', 'compare Saka and Raphinha', 'should we buy Isak or Gyokeres?', 'what do "
        "you make of Rashford for Villa?'. not_scouting: nothing to do with finding or judging a footballer: a "
        "greeting, small talk, weather, homework, random letters.")
    named_players: List[str] = Field(default_factory=list, description="Only for named_players: the full names of the "
                                     "players asked about ('Saka' -> 'Bukayo Saka').")
    position: str = Field(description="Playing role wanted, e.g. 'inverted winger', 'box-to-box midfielder', 'right-back'. "
                          "Keep a side if one is named: 'left winger', 'left-back'. For named_players, their own "
                          "position. A right-sided or left-sided centre-back is a 'centre-back', not a "
                          "full-back. A position, not a style: 'striker', never 'poacher'. 'any' if the request "
                          "names or implies none.")
    second_position: Optional[str] = Field(default=None, description="A second position the request names: 'a left "
                                           "winger or a number 10' -> position 'left winger', second 'attacking "
                                           "midfielder'; 'both full-back spots' -> 'left-back' and 'right-back'. Null "
                                           "if only one is named.")
    must_play_both: bool = Field(default=False, description="True when one player must be able to play both positions "
                                 "('can play both', 'covers both full-back spots'); false for 'X or Y'.")
    tactical_system: Optional[str] = Field(default=None, description="Coach, system or team style named, e.g. 'Arne Slot 4-3-3', "
                                          "'Guardiola possession', 'deep block and counter-attack', 'high press', 'long "
                                          "ball'. Null if none.")
    budget_max_m: Optional[float] = Field(default=None, description="Maximum transfer fee in millions, exactly as the "
                                          "user wrote it, in budget_currency; do not convert currencies. In MILLIONS: '60k' is "
                                          "0.06, 'half a million' 0.5, '1.2 billion' 1200. The top of a range "
                                          "('40 to 60m' is 60). A price asked about counts: 'is Palmer worth 120m?' is 120. "
                                          "Never a wage. Null if not stated.")
    budget_min_m: Optional[float] = Field(default=None, description="The bottom of a price range, in millions: '40 to "
                                          "60m' is 40. Only when the request gives a range or a minimum. Null otherwise.")
    budget_currency: Literal["EUR", "GBP", "USD"] = Field(default="EUR", description="Currency the budget was written "
                                                          "in: euros/€ EUR, pounds/£/quid GBP, dollars/$ USD. "
                                                          "Only from a symbol or word the request writes; a bare "
                                                          "'10m' or '20 million' is EUR.")
    budget_stated: Optional[str] = Field(default=None, description="Leave null (filled in by code).")
    min_age: Optional[int] = Field(default=None, description="Minimum age in years ('over 28' means 29, '28 or older' "
                                   "means 28). Null if not stated.")
    max_age: Optional[int] = Field(default=None, description="Maximum age in years ('under 25' means 24). Null if not stated.")
    benchmark_player: Optional[str] = Field(default=None, description="A reference player the user compares to ('like Salah') or wants to replace ('Eze left, who replaces him?'). Null if none.")
    beat_benchmark: bool = Field(default=False, description="True when he must be BETTER than benchmark_player: "
                                 "'better than Jackson', 'an upgrade on Jackson'. False for 'like' or 'replace'.")
    key_attributes: List[str] = Field(default_factory=list, description="Qualities the user emphasises, e.g. 'pressing', 'pace'.")
    target_leagues: List[LeagueKey] = Field(default_factory=list, description="Leagues to search; empty means all five.")
    exclude_players: List[str] = Field(default_factory=list, description="Players ruled out: 'anyone but Rashford', "
                                       "'not Isak'.")
    exclude_clubs: List[str] = Field(default_factory=list, description="Clubs he must not come from: 'no one from "
                                     "Barcelona', 'not a rival'. Spell a group out: 'not from the big six' -> Arsenal, "
                                     "Chelsea, Liverpool, Manchester City, Manchester United, Tottenham.")
    exclude_nationalities: List[str] = Field(default_factory=list, description="Countries he must not be from, in "
                                             "English: 'no Brazilians' -> Brazil; 'won't leave for AFCON' -> the main "
                                             "African football countries. Only about the player: 'outside England' "
                                             "or 'not from the Premier League' is where he plays (target_leagues).")
    min_goals: Optional[int] = Field(default=None, description="League goals a season, only if a number is stated: "
                                     "'15+ goals', 'scores 20 a season', 'double figures' (10). '30 goals over two "
                                     "seasons' is 15. Null for 'scores goals' or 'prolific'.")
    min_assists: Optional[int] = Field(default=None, description="League assists a season, only if a number is stated.")
    max_results: Optional[int] = Field(default=None, description="How many players the request asks for ('give me 5', "
                                       "'top 3', 'just one name' -> 1). Null if not stated.")
    cant_check: List[str] = Field(
        default_factory=list, description="Parts of the request that football data can't answer, each in 2 to 6 of the "
        "user's own words: wages ('wages under 150k a week'), a loan deal, leagues other than the five supported "
        "('the Championship'), languages, height of defensive line, taking set pieces. NOT here: anything another "
        "field holds, or pace, dribbling, passing, pressing, aerials, finishing, injuries, character, contract, "
        "price, form, youth, potential, or how the team plays.")
    read_by_rules: bool = Field(default=False, description="Leave false (filled in by code).")
    position_assumed: bool = Field(default=False, description="Leave false (filled in by code).")
    min_minutes: int = Field(default=600, description="Minimum league minutes this season for a reliable sample.")
    role: Optional[RoleKey] = Field(default=None, description="Closest role profile to what the user wants, e.g. a "
                                    "John Stones replacement is ball_playing_cb, a 'fox in the box' is poacher.")
    target_team: Optional[str] = Field(default=None, description="The club the player would join, if stated "
                                       "('for Man City'). Also the club of a player he replaces or partners ('someone "
                                       "to partner Saliba' -> Arsenal). Null if not stated.")
    level: Literal["any", "squad", "starter", "top_club", "world_class"] = Field(
        default="any", description="The calibre the request asks for, read from its wording and tone, not only "
        "exact words. world_class: world class, elite, best in the world, top-tier, marquee, statement or "
        "galactico signing, a superstar, ballon d'or level, 'the best money can buy'. top_club: established, "
        "proven at the top level, Champions League standard, top-four quality, a big-club player, ready-made, "
        "a leader for a title side, dominant or standout performances in a top league, a top performer, "
        "consistently excellent, among the best in his position in the league. starter: a regular, first-team, a starter, reliable, solid, dependable. "
        "squad: a backup, rotation, depth, squad filler, cover, a stopgap. any: no level stated, or a "
        "prospect/bargain hunt (a 'hidden gem' is about price, not level).")
    experience: Literal["any", "prospect", "proven"] = Field(
        default="any", description="proven: experienced, seasoned, battle-tested, been there and done it, "
        "veteran, a leader, an established name, plug-and-play, hits the ground running, fits in and starts "
        "performing straight away, an immediate impact, no bedding-in period, ready-made, has established himself "
        "in a league. prospect: young, a wonderkid, high ceiling, "
        "raw, one for the future, develop and sell. any otherwise. A hidden gem, an unknown or 'nobody's heard of "
        "him' is about price and profile, not youth: any. Experience never sets min_age or max_age; only ages "
        "the request states do.")
    team_role: Literal["any", "key_player", "talisman"] = Field(
        default="any", description="Whether the player must be a main man at his current club. talisman: the "
        "best goal threat of his team, the main man, the star, the focal point, the go-to guy, the talisman, "
        "'the 10 of the club', the club's number 10 or main creator, carries the team, the first name on the "
        "team sheet, the difference-maker, a match-winner, the one who makes things happen, dominant, the "
        "standout, leads the line for them. key_player: an important or key player, a big part of their attack, "
        "among their main attackers, one of their best players, a regular contributor. any: not stated. Only "
        "for attacking players (goals and assists); a defender leader is not a talisman.")
    team_role_club: Literal["his_club", "buying_club"] = Field(
        default="his_club", description="Which club team_role is about. buying_club: he should become a main "
        "man at the club he joins: 'the 10 of the club', 'the best goal threat of the team', 'the star of "
        "Villa', 'our main man', 'lead our attack', 'become their talisman', when 'the club' or 'the team' "
        "is the buying club named in the brief. Rule: when the brief names a buying club (target_team) and "
        "says 'the club', 'the team' or 'the side' without 'his', it means the buying club, even with words "
        "like 'remaining' or 'staying' ('should be the 10 of the club while remaining the best goal threat "
        "of the team' -> buying_club). his_club: he already is the main man where he plays now: "
        "'the star at his club', 'top scorer for his team', 'carries his side', 'an unsettled star at a "
        "Bundesliga club', 'the go-to goalscorer at a mid-table side'.")
    foot: Literal["any", "left", "right", "both"] = Field(
        default="any", description="Preferred foot if stated: left-footed, a leftie, natural left foot, a left "
        "footer -> left; right-footed -> right; two-footed, both feet, ambipedal -> both. An inverted winger or "
        "a left-sided centre-back does not by itself state a foot.")
    min_height_cm: Optional[int] = Field(
        default=None, description="Minimum height in cm if stated or clearly implied: '6ft' or '6 foot' 183, "
        "'6ft 2' 188, 'tall', 'big', 'imposing', 'a giant', 'physically dominant in the air', 'aerial "
        "presence', 'a target man with height' 186. Null otherwise.")
    max_height_cm: Optional[int] = Field(default=None, description="Maximum height in cm if stated: 'under 5 foot 8' "
                                         "173, 'small', 'low centre of gravity' leave null.")
    nationalities: List[str] = Field(
        default_factory=list, description="Countries the player must be from, in English, if stated: "
        "'English' -> England, 'a Brazilian' -> Brazil, 'South American' -> Argentina, Brazil, Uruguay, "
        "Colombia, Chile, Ecuador, Paraguay, Peru, Venezuela, Bolivia. 'Homegrown' for an English club means "
        "England, Wales, Scotland, Northern Ireland, Republic of Ireland. Empty if not stated.")
    nationality_optional: bool = Field(default=False, description="True when the nationality is a wish, not a "
                                       "condition: 'French preferably', 'ideally English'.")
    contract: Literal["any", "gettable", "expiring"] = Field(
        default="any", description="expiring: the contract itself is ending: contract running down, final "
        "year(s) of his deal, out of contract, available on a free or a Bosman, a pre-contract. gettable: about "
        "his willingness, not his contract: willing to leave, wants out, wants a move, unsettled, pushing for a "
        "move, attainable, gettable, realistic, not a pipe dream. any otherwise.")
    durability: Literal["any", "durable"] = Field(
        default="any", description="durable: not injury prone, stays fit, reliable fitness, robust, "
        "durable, an ever-present, available every week, plays every game, iron man, clean medical "
        "history. any otherwise.")
    international: Literal["any", "capped"] = Field(
        default="any", description="capped: a full international, international experience, plays for his "
        "country, tournament experience. any otherwise.")
    price_attitude: Literal["value", "balanced", "quality_first"] = Field(
        default="balanced", description="How much price should matter in the ranking (the budget is always a "
        "hard cap). value: bargain, cheap, undervalued, hidden gem, low risk, sell-on value, Moneyball, on a "
        "shoestring. quality_first: money no object, whatever it takes, the best available, world class or "
        "top_club level with a big budget, a marquee signing. balanced otherwise.")


EmphasisKey = Literal["build_up", "chance_creation", "goal_threat", "shooting", "involvement",
                      "defending", "aerial", "ball_winning", "dribbling", "ball_security"]
PositionKey = Literal["winger", "striker", "attacking_mid", "central_mid", "defensive_mid", "fullback", "centre_back"]


class BeatSpec(BaseModel):
    player: str = Field(description="Player to out-produce, as named.")
    quality: EmphasisKey = Field(description="What to beat him at: goal_threat for goals or scoring.")


class BriefSpec(BaseModel):
    """A scout's free-text brief, read into the forecast model's filters (forecast.brief)."""

    interpretation: str = Field(description="One plain sentence restating what the user is asking for.")
    replace_player: Optional[str] = Field(default=None, description="Player the user wants to REPLACE, as named "
                                          "('replace Fofana'). Null if none.")
    similar_to: Optional[str] = Field(default=None, description="Player named as a style reference: 'like Madueke', "
                                      "'a Madueke type', 'similar to Rodri'. Null if none.")
    similar_to_traits: List[EmphasisKey] = Field(default_factory=list, description="Only if similar_to is a retired "
                                                 "player or one outside Europe's big five since 2014 (e.g. Kaka, "
                                                 "Zidane): the measurable qualities he was known for.")
    similar_to_position: Optional[PositionKey] = Field(default=None, description="That retired player's position.")
    must_beat: List[BeatSpec] = Field(default_factory=list, description="Players the target must out-produce: 'outdo "
                                      "Saka for goals' -> player 'Saka', quality goal_threat.")
    positions: List[PositionKey] = Field(default_factory=list, description="Positions wanted. A winger of any kind "
                                         "(inside, inverted, wide forward) is winger, never striker.")
    also_positions: List[PositionKey] = Field(default_factory=list, description="Positions he must ALSO be able to "
                                              "play: 'a goalscoring midfielder who can play holding mid' -> positions "
                                              "[central_mid], also_positions [defensive_mid]. Only when the user names "
                                              "a second position he must play. 'Backup for X' or 'alongside X' is NOT "
                                              "an also_position. Not for emergency cover ('if forced', 'at a push'): "
                                              "put that in unmeasured.")
    side: Optional[Literal["left", "right"]] = Field(default=None, description="Side mentioned ('can play on the "
                                                     "left', 'left winger').")
    side_only: bool = Field(default=False, description="True only if the player must play that side ('a left "
                                            "winger'); false for 'can play on the left too'.")
    squad_role: Optional[Literal["starter", "rotation", "backup"]] = Field(default=None, description="Squad role "
                                                                            "stated: 'backup', 'squad player', 'starter'.")
    upside: bool = Field(default=False, description="True when the user wants potential or room to grow.")
    target_club: Optional[str] = Field(default=None, description="Club the player would join ('for Chelsea', 'my team "
                                       "is Arsenal'). Null if not stated.")
    role: Optional[RoleKey] = Field(default=None, description="Closest role profile. A goalscoring or inside winger is "
                                    "inside_forward; a creative/crossing winger is creative_winger; a ball-playing or "
                                    "Stones-type centre-back is ball_playing_cb; a dominant, no-nonsense or Terry-type centre-back is "
                                    "stopper_cb; a holding/deep passer is deep_playmaker; a ball-winning or destroyer "
                                    "midfielder is ball_winner; a target man is target_forward; a striker who presses "
                                    "from the front is pressing_forward; a full-back valued for defending is "
                                    "defensive_fullback.")
    emphasis: List[EmphasisKey] = Field(default_factory=list, description="Measurable qualities stressed: build_up "
                                        "(progressive passing, on the ball, distribution), chance_creation (creative, "
                                        "assists, key passes), goal_threat (goals, finishing), shooting (shot volume), "
                                        "involvement (link-up, combination play), defending (tackling, interceptions, tracking back, "
                                        "reliable defensively, holds his ground), aerial (in the air, heading), "
                                        "dribbling (take-ons, beats his man, 1v1, carries the ball), ball_security "
                                        "(technical, press-resistant, tidy, pass accuracy), "
                                        "ball_winning (pressing, work rate, winning the ball back).")
    min_age: Optional[int] = Field(default=None, description="Minimum age in years. 'between 25-30' means 25.")
    max_age: Optional[int] = Field(default=None, description="Maximum age in years. 'under 25' means 24, 'u21' means 21.")
    younger_than_replaced: bool = Field(default=False, description="True when the user wants someone younger than the "
                                        "replaced player without giving an age.")
    max_value_eur_m: Optional[float] = Field(default=None, description="Maximum market value or budget in millions of "
                                             "euros (treat pounds as euros). Null if not stated.")
    include_leagues: List[LeagueKey] = Field(default_factory=list, description="Only these leagues ('from Serie A'). "
                                             "Empty means no restriction.")
    exclude_leagues: List[LeagueKey] = Field(default_factory=list, description="Leagues to leave out ('outside the "
                                             "Premier League').")
    experience_leagues: List[LeagueKey] = Field(default_factory=list, description="Leagues he must have played in "
                                                "before (any past season): 'EPL experience', 'proven in the Premier "
                                                "League', 'knows the league' (= the target club's league). This is not "
                                                "a filter on where he plays now.")
    experience_min_minutes: Optional[int] = Field(default=None, description="Career minutes needed in that league, "
                                                  "only if stated ('50+ Premier League games' -> 4000). Default 1800.")
    penalty_taker: bool = Field(default=False, description="True when he should take penalties.")
    partner_player: Optional[str] = Field(default=None, description="Player he would play ALONGSIDE: 'partner for "
                                          "Saliba', 'play next to Rice', 'or play alongside him' (him = the player "
                                          "named just before). Not the player he replaces.")
    min_pass_completion_pct: Optional[float] = Field(default=None, description="Minimum pass completion in per cent, "
                                                     "only if stated ('at least 85% pass success' -> 85).")
    position_is_generic: bool = Field(default=False, description="True when the user said only 'midfielder', "
                                      "'midfield player' or similar with no specific role (6, 8, 10, holding, "
                                      "box-to-box, attacking); positions is then [central_mid].")
    min_minutes: Optional[int] = Field(default=None, description="Minimum league minutes last season: 1800 for "
                                       "'reliable', 'regular starter', 'proven'; 450 for a squad or rotation player.")
    min_goals: Optional[float] = Field(default=None, description="League goals per season the user requires ('15+ goals').")
    min_assists: Optional[float] = Field(default=None, description="League assists per season the user requires.")
    hidden_talent: bool = Field(default=False, description="True for hidden, unknown, undervalued, bargain or "
                                "'not the obvious names' requests.")
    unmeasured: List[str] = Field(default_factory=list, description="Asks the data cannot measure, as short "
                                  "phrases: pace, versatility, leadership, physicality, dribbling, goalkeeping, "
                                  "character. Defending, aerials and work rate ARE measured: use emphasis.")


class CharacterAnalysis(BaseModel):
    """What news coverage says about a player's character."""

    attitude_score: float = Field(ge=0, le=10, description="0-10; 7.5 means nothing notable either way.")
    discipline_issues: List[str] = Field(default_factory=list, description="Concrete incidents found in the articles only.")
    maturity_assessment: str = Field(description="One sentence on professional maturity, based only on the articles.")
    locker_room_presence: Literal["Positive", "Neutral", "Negative", "Unknown"]
    key_concerns: List[str] = Field(default_factory=list, description="Red flags a buying club should know about.")


class PlayerSummary(BaseModel):
    player_id: str
    summary: str = Field(description="3-4 sentences: tactical fit, the #1 strength, the #1 risk, a clear recommendation.")


class ExecutiveSummaries(BaseModel):
    summaries: List[PlayerSummary]


class SummaryJudgement(BaseModel):
    """LLM-as-judge verdict on one executive summary (used by evals)."""

    faithfulness: int = Field(ge=1, le=5, description="5 = every claim is supported by the facts given; 1 = invents facts.")
    has_clear_recommendation: bool
    reasoning: str = Field(description="One sentence.")


class ScoutPick(BaseModel):
    name: str = Field(description="Full name as commonly written, e.g. 'Maghnes Akliouche'.")
    club: str = Field(description="The club he plays for NOW, as far as you know.")
    why: str = Field(description="One sentence: why he fits this brief.")


class ScoutPicks(BaseModel):
    """A scout's own shortlist for a brief, from football knowledge. The data model checks it."""

    picks: List[ScoutPick] = Field(description="8 to 12 players, best fit first. Only players who currently play "
                                   "in the Premier League, La Liga, Bundesliga, Serie A or Ligue 1.")
