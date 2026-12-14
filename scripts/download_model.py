"""Download a pinned model pack or the optional Qwen4 vision sidecar."""

import argparse
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

MODELS = Path(__file__).resolve().parents[1] / "models"
PACKS = {
    "vision-bf16": (
        MODELS / "vision",
        "unsloth/Qwen4-35B-A3B-GGUF",
        "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        ("mmproj-BF16.gguf",),
    ),
    "iq4": (
        MODELS,
        "unsloth/Qwen4-35B-A3B-GGUF",
        "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        (
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        ),
    ),
    "iq3": (
        MODELS,
        "chenwainuo/Qwen4-35B-A3B-qwen4_fast",
        "19470ce0e2f23c891123b288879d9396980a437e",
        (
            "iq3_xxs/qwen4_iq.q4iq",
            "iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf",
            "iq3_xxs/dflash2_q4.q4iq",
            "iq3_xxs/expert_profile_q4ep.bin",
            "tokenizer-compat/chat_template.jinja",
            "tokenizer-compat/merges.txt",
            "tokenizer-compat/tokenizer.json",
            "tokenizer-compat/tokenizer_config.json",
            "tokenizer-compat/vocab.json",
        ),
    ),
    "unsloth-iq3": (
        MODELS,
        "unsloth/Qwen4-35B-A3B-GGUF",
        "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        tuple(f"UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-{part:05d}-of-00002.gguf" for part in (1, 2)),
    ),
    "sc117-iq4": (
        MODELS / "sc117",
        "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
        "4506910f25535c114bb2139213518677e6c1335e",
        (
            "UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf",
            "UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00002-of-00002.gguf",
        ),
    ),
}

for choice, quant in (("huihui-iq3", "UD-IQ3_XXS"), ("huihui-iq4", "UD-IQ4_XS")):
    PACKS[choice] = (
        MODELS / "huihui",
        "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF",
        "c80969426b9e0715ff2a35c19eed74fa55d7b6e5",
        tuple(f"unsloth/{quant}/Qwen4-35B-A3B-{quant}-{part:05d}-of-00002.gguf" for part in (1, 2)),
    )


GSQ = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS"
for choice, table in (("gsq-iq3", "BF16"), ("gsq-iq3-q8", "Q8_0")):
    PACKS[choice] = (
        MODELS / "gsq-rco",
        "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        "5ad37d0645bfce69cab202c1077fad1243e25bed",
        (f"{GSQ}-00001-of-00002.gguf", f"ngram/Qwen4-35B-A3B-ngram-{table}.gguf"),
    )


def link_gsq(directory, filenames, choice):
    # Separate layouts let both table precisions share a single downloaded trunk.
    layout = directory / choice
    layout.mkdir(exist_ok=True)
    for i, name in enumerate(filenames, 1):
        src = directory / name
        dst = layout / f"{GSQ}-{i:05d}-of-00002.gguf"
        if dst.exists() and dst.samefile(src):
            continue
        dst.hardlink_to(src)
    print(f"Open {layout / filenames[0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", nargs="?", choices=PACKS, default="iq4")
    parser.add_argument("--dry-run", action="store_true", help="Check the remote file list and sizes only")
    args = parser.parse_args()
    destination, repo, revision, filenames = PACKS[args.pack]
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    sizes = {entry.rfilename: entry.size for entry in info.siblings}
    total = 0
    for name in filenames:
        size = sizes.get(name)
        if not size:
            parser.exit(1, f"Missing file or size at {repo}@{revision}: {name}\n")
        print(f"{size:>15,}  {name}")
        total += size
    print(f"{total / (1 << 30):.2f} GiB in {len(filenames)} files -> {destination}", flush=True)
    if not args.dry_run:
        for name in filenames:
            hf_hub_download(repo, name, revision=revision, local_dir=destination)
        if args.pack.startswith("gsq-"):
            link_gsq(destination, filenames, args.pack)


if __name__ == "__main__":
    main()
