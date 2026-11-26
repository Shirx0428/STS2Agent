"""Surgical SimMain.cs patch: CardReward uses a second model; all other decisions use --model.

This does not modify the official sim/ tree. The caller writes the returned
source to an isolated build directory. Existing public play CLI has no
--card-reward-model and the text session does not emit encoded observations,
so mixed routing cannot be done from Python against the official DLL.
"""
from __future__ import annotations

import re

LOAD_OFFICIAL = 'var net = new Sts2Ai.Shared.Inference.PolicyNet(Arg("--model", "model.bin"));'
FORWARD_OFFICIAL = "var o = net.Forward(enc.B);"

# Cases that exist on the teacher-augmented SimMain but would pull privileged
# teacher / stratsearch types into the isolated official-play build.
STRIP_CASES = ("teachermulti", "stratplay")

INSERT_AFTER_LOAD = """
                string cardRewardModelPath = Arg("--card-reward-model", "");
                Sts2Ai.Shared.Inference.PolicyNet? cardRewardNet = cardRewardModelPath.Length == 0
                    ? null
                    : new Sts2Ai.Shared.Inference.PolicyNet(cardRewardModelPath);
"""

# Replaces the original EncodeAllies line inside the play case only when we also
# need to refuse a student/official feature-flag mismatch.
ENCODE_LINE = "StateEncoder.EncodeAllies |= net.EncodeAllies;"
ENCODE_REPLACEMENT = """StateEncoder.EncodeAllies |= net.EncodeAllies;
                if (cardRewardNet != null && cardRewardNet.EncodeAllies != net.EncodeAllies)
                    throw new ArgumentException("--card-reward-model EncodeAllies does not match --model; refusing mixed play");
"""

FORWARD_REPLACEMENT = """var activeNet = (cardRewardNet != null && d.Type == DecisionType.CardReward) ? cardRewardNet : net;
                    var o = activeNet.Forward(enc.B);
                    if (cardRewardNet != null)
                        Count(d.Type == DecisionType.CardReward ? "mixed.cardreward.student" : "mixed.other.official");
"""


class PatchError(ValueError):
    pass


def select_policy_net(decision_type: str, card_reward_model_loaded: bool) -> str:
    """Python specification of the C# mixed-play router. Official is default."""
    if card_reward_model_loaded and decision_type == "CardReward":
        return "student"
    return "official"


def _case_span(src: str, name: str) -> tuple[int, int] | None:
    m = re.search(rf'\bcase\s+"{re.escape(name)}"\s*:', src)
    if not m:
        return None
    i = m.start()
    # Either a single-statement case or a braced block; consume through its break.
    brace = src.find("{", m.end())
    break_pos = src.find("break;", m.end())
    if break_pos < 0:
        raise PatchError(f'case "{name}" has no break')
    # Prefer a nearby opening brace that belongs to this case (before the next case / break).
    next_case = re.search(r'\bcase\s+"', src[m.end():])
    next_case_at = m.end() + next_case.start() if next_case else len(src)
    if 0 <= brace < break_pos and brace < next_case_at:
        depth = 0
        for j in range(brace, len(src)):
            if src[j] == "{":
                depth += 1
            elif src[j] == "}":
                depth -= 1
                if depth == 0:
                    end = j + 1
                    # include a following break; if break already inside braces, stop here
                    after = src[end:end + 32]
                    if "break;" in src[brace:end]:
                        return i, end
                    k = src.find("break;", end)
                    if k >= 0:
                        return i, k + len("break;")
                    return i, end
        raise PatchError(f'case "{name}" brace not closed')
    return i, break_pos + len("break;")


def strip_privileged_cases(src: str) -> str:
    """Drop teachermulti / stratplay cases from a *copy* so the isolated play
    DLL does not compile MultiDecisionTeacher or StratSearch into official play.
    """
    out = src
    for name in STRIP_CASES:
        while True:
            span = _case_span(out, name)
            if span is None:
                break
            a, b = span
            # also drop a trailing newline
            if b < len(out) and out[b] == "\n":
                b += 1
            out = out[:a] + out[b:]
    return out


def apply_mixed_play_patch(src: str) -> str:
    if "card-reward-model" in src and "cardRewardNet" in src and "activeNet" in src:
        raise PatchError("SimMain.cs already looks mixed-patched; refusing to patch twice")
    src = strip_privileged_cases(src)
    span = _case_span(src, "play")
    if span is None:
        raise PatchError('SimMain.cs has no case "play":; cannot apply mixed routing')
    a, b = span
    play = src[a:b]
    if play.count(LOAD_OFFICIAL) != 1:
        raise PatchError(
            "play case does not contain exactly one official PolicyNet(--model) load; "
            "refusing to invent a mixed-play interface"
        )
    if play.count(FORWARD_OFFICIAL) != 1:
        raise PatchError("play case does not contain exactly one net.Forward(enc.B); refusing to patch")
    if ENCODE_LINE not in play:
        raise PatchError("play case is missing StateEncoder.EncodeAllies |= net.EncodeAllies")
    play = play.replace(LOAD_OFFICIAL, LOAD_OFFICIAL + INSERT_AFTER_LOAD, 1)
    play = play.replace(ENCODE_LINE, ENCODE_REPLACEMENT, 1)
    play = play.replace(FORWARD_OFFICIAL, FORWARD_REPLACEMENT, 1)
    if "cardRewardNet" not in play or "activeNet" not in play:
        raise PatchError("mixed-play patch did not land in the play case")
    return src[:a] + play + src[b:]


def mixed_play_cli(dotnet: str, mixed_sim: str, official_model: str, student_model: str,
                   character: str, ascension: int, seed: str) -> list[str]:
    """CLI for the isolated mixed-play DLL. Official weights stay on --model."""
    return [
        dotnet, mixed_sim, "play",
        "--model", official_model,
        "--card-reward-model", student_model,
        "--character", character,
        "--ascension", str(ascension),
        "--runs", "1",
        "--game-seed", seed,
        "--seed-protocol", "canonical",
        "--quiet",
    ]
