"""Generalized mixed-play SimMain patch: a configurable set of decision types
routes to a student net; everything else (always including Combat) routes to
the frozen official --model net. Never modifies the official sim/ tree; the
caller writes the patched source into an isolated build directory.
"""
from __future__ import annotations

import re

LOAD_OFFICIAL = 'var net = new Sts2Ai.Shared.Inference.PolicyNet(Arg("--model", "model.bin"));'
FORWARD_OFFICIAL = "var o = net.Forward(enc.B);"
ENCODE_LINE = "StateEncoder.EncodeAllies |= net.EncodeAllies;"

STRIP_CASES = ("teachermulti", "stratplay")

# DecisionType names (shared/Encoding/ObsSpec.cs). Combat and None can never
# be routed to the student.
ALLOWED_STUDENT_DECISIONS = (
    "CardSelect", "CardReward", "Rewards", "Map", "Event", "Rest",
    "Shop", "Treasure", "RelicSelect", "BundleSelect", "Other",
)

INSERT_AFTER_LOAD = """
                string studentModelPath = Arg("--student-model", "");
                string studentDecisionsSpec = Arg("--student-decisions", "CardReward");
                Sts2Ai.Shared.Inference.PolicyNet? studentNet = studentModelPath.Length == 0
                    ? null
                    : new Sts2Ai.Shared.Inference.PolicyNet(studentModelPath);
                var studentDecisions = new HashSet<DecisionType>(
                    studentDecisionsSpec.Split(',', System.StringSplitOptions.RemoveEmptyEntries | System.StringSplitOptions.TrimEntries)
                        .Select(s => (DecisionType)System.Enum.Parse(typeof(DecisionType), s, true)));
                if (studentDecisions.Contains(DecisionType.Combat) || studentDecisions.Contains(DecisionType.None))
                    throw new ArgumentException("--student-decisions may never include Combat or None");
"""

ENCODE_REPLACEMENT = """StateEncoder.EncodeAllies |= net.EncodeAllies;
                if (studentNet != null && studentNet.EncodeAllies != net.EncodeAllies)
                    throw new ArgumentException("--student-model EncodeAllies does not match --model; refusing mixed play");
"""

FORWARD_REPLACEMENT = """bool studentRoute = studentNet != null && studentDecisions.Contains(d.Type);
                    var activeNet = studentRoute ? studentNet : net;
                    var o = activeNet.Forward(enc.B);
                    if (studentNet != null)
                        Count(studentRoute ? "mixed." + d.Type + ".student" : "mixed.other.official");
"""


class PatchError(ValueError):
    pass


def parse_student_decisions(spec: str) -> list[str]:
    names = [s.strip() for s in spec.split(",") if s.strip()]
    if not names:
        raise PatchError("--student-decisions must name at least one DecisionType")
    for name in names:
        if name not in ALLOWED_STUDENT_DECISIONS:
            raise PatchError(f"decision type not routable to the student: {name}")
    return names


def select_policy_net(decision_type: str, spec: str, student_model_loaded: bool) -> str:
    """Python specification of the C# router: student iff listed and loaded."""
    if not student_model_loaded:
        return "official"
    return "student" if decision_type in parse_student_decisions(spec) else "official"


def _case_span(src: str, name: str) -> tuple[int, int] | None:
    m = re.search(rf'\bcase\s+"{re.escape(name)}"\s*:', src)
    if not m:
        return None
    i = m.start()
    brace = src.find("{", m.end())
    break_pos = src.find("break;", m.end())
    if break_pos < 0:
        raise PatchError(f'case "{name}" has no break')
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
    out = src
    for name in STRIP_CASES:
        while True:
            span = _case_span(out, name)
            if span is None:
                break
            a, b = span
            if b < len(out) and out[b] == "\n":
                b += 1
            out = out[:a] + out[b:]
    return out


def apply_mixed_play_patch_v3(src: str) -> str:
    if "studentDecisions" in src and "studentRoute" in src:
        raise PatchError("SimMain.cs already looks v3-patched; refusing to patch twice")
    src = strip_privileged_cases(src)
    span = _case_span(src, "play")
    if span is None:
        raise PatchError('SimMain.cs has no case "play":; cannot apply mixed routing')
    a, b = span
    play = src[a:b]
    if play.count(LOAD_OFFICIAL) != 1:
        raise PatchError("play case does not contain exactly one official PolicyNet(--model) load")
    if play.count(FORWARD_OFFICIAL) != 1:
        raise PatchError("play case does not contain exactly one net.Forward(enc.B); refusing to patch")
    if ENCODE_LINE not in play:
        raise PatchError("play case is missing StateEncoder.EncodeAllies |= net.EncodeAllies")
    play = play.replace(LOAD_OFFICIAL, LOAD_OFFICIAL + INSERT_AFTER_LOAD, 1)
    play = play.replace(ENCODE_LINE, ENCODE_REPLACEMENT, 1)
    play = play.replace(FORWARD_OFFICIAL, FORWARD_REPLACEMENT, 1)
    if "studentDecisions" not in play or "studentRoute" not in play:
        raise PatchError("v3 mixed-play patch did not land in the play case")
    return src[:a] + play + src[b:]


def mixed_play_cli_v3(dotnet: str, mixed_sim: str, official_model: str, student_model: str,
                      student_decisions: str, character: str, ascension: int, seed: str) -> list[str]:
    parse_student_decisions(student_decisions)
    return [
        dotnet, mixed_sim, "play",
        "--model", official_model,
        "--student-model", student_model,
        "--student-decisions", student_decisions,
        "--character", character,
        "--ascension", str(ascension),
        "--runs", "1",
        "--game-seed", seed,
        "--seed-protocol", "canonical",
        "--quiet",
    ]
