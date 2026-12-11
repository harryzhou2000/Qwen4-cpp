"""Two-turn reading tasks using contiguous excerpts of published text and source code."""
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=2)
def corpus(kind):
    if kind == "books":
        text_dir = ROOT / "models/benchmark-text"
        first = (text_dir / "pride.txt").read_text(encoding="utf-8-sig")
        second = (text_dir / "sense.txt").read_text(encoding="utf-8-sig")
        question = ("Name the two estates introduced in the opening scenes of the two excerpts. "
                    "Explain how the letting of one and the inheritance of the other shape the families' prospects. "
                    "Give one specific detail from each excerpt in about 150 words.")
        return (first[first.index("It is a truth universally acknowledged, that"):],
                second[second.index("The family of Dashwood had long been settled"):],
                question, ("netherfield", "norland"))
    src = ROOT / ".runtime/seppia-src/src"
    files = [src / "cli/args.cpp", src / "models/qwen4/mtp.cpp"]
    for directory in ("models/qwen4", "models/common", "engine/host", "cli"):
        for path in sorted((src / directory).rglob("*")):
            if path.suffix in (".h", ".cpp", ".cu") and path not in files:
                files.append(path)
    def section(path):
        return f"\nFile {path.name}\n" + path.read_text(encoding="utf-8")
    engine = ROOT / ".runtime/qwen4_fast/tools"
    question = ("Review the two implementations for a developer trying to match native MTP depth. "
                "Identify Seppia's exact CLI flag for the maximum draft tokens and which numbered tensor "
                "block the native target packer omits. Explain the consequence for running original MTP "
                "and cite the relevant code in about 150 words.")
    return ("".join(map(section, files)), section(engine / "pack_gguf_iq.py") + section(engine / "serve.py"),
            question, ("--draft-tokens", "blk.40"))


@lru_cache(maxsize=4)
def token_ids(tokenizer, kind, turn):
    return tokenizer.encode(corpus(kind)[turn], add_special_tokens=False).ids


def excerpt(tokenizer, kind, turn, length, intro, instruction):
    budget = length - len(tokenizer.encode(intro + instruction, add_special_tokens=False).ids)
    ids = token_ids(tokenizer, kind, turn)
    if len(ids) < budget and turn == 0:
        if kind == "books":
            first = corpus(kind)[0].split("*** END OF THE PROJECT GUTENBERG")[0]
            extra = (ROOT / "models/benchmark-text/war-and-peace.txt").read_text(encoding="utf-8-sig")
            extra = extra[extra.index("Well, Prince, so Genoa"):]
            extended = first + "\n\nWar and Peace, Leo Tolstoy\n\n" + extra
        else:
            src = ROOT / ".runtime/seppia-src/src"
            files = (p for p in sorted(src.rglob("*")) if p.suffix in (".h", ".cpp", ".cu", ".cuh")
                     and not any(p.is_relative_to(src / d) for d in ("models/qwen4", "models/common", "engine/host", "cli")))
            extended = corpus(kind)[0] + "".join(f"\nFile {p.relative_to(src)}\n" + p.read_text(encoding="utf-8") for p in files)
            native = ROOT / ".runtime/cache-build/qwen4_fast-9f4f8e7915a6c1ba014269e7958241ff3fecb8ea/csrc"
            extended += "".join(f"\nFile qwen4_fast/{p.name}\n" + p.read_text(encoding="utf-8")
                                for p in sorted(native.iterdir()) if p.suffix in (".cu", ".cuh", ".hpp"))
        ids = tokenizer.encode(extended, add_special_tokens=False).ids
    if len(ids) < budget:
        raise ValueError(f"{kind} turn {turn} has only {len(ids)} tokens")
    return intro + tokenizer.decode(ids[:budget], skip_special_tokens=False) + instruction


def reading_turns(tokenizer, kind, prefix_length, suffix_length):
    _, _, question, expected = corpus(kind)
    intro = ("Read this excerpt for a comparative literature discussion." if kind == "books"
             else "Read this inference engine source for a compatibility review.")
    prefix = excerpt(tokenizer, kind, 0, prefix_length, intro + "\n\n",
                     "\n\nI will send the second excerpt next. Reply only OK.")
    suffix = excerpt(tokenizer, kind, 1, suffix_length, "Second excerpt:\n\n", "\n\n" + question)
    return prefix, suffix, expected
