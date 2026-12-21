"""Download or verify pinned Qwen4, Muse Glimmer and Nemotron Cascade 3 files."""

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

MODELS = Path(__file__).resolve().parents[1] / "models"
FAST_REPO = "chenwainuo/Qwen4-35B-A3B-qwen4_fast"
FAST_REVISION = "19470ce0e2f23c891123b288879d9396980a437e"
NC3_TARGET = "Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8"
NC3_DRAFT = "Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-EXL3-8.0bpw"
TOKENIZER = (
    "tokenizer-compat/chat_template.jinja",
    "tokenizer-compat/merges.txt",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/vocab.json",
)
PACKS = {
    "nc3-exl3": (
        MODELS / "nc3" / "targets" / NC3_TARGET,
        f"leventct/{NC3_TARGET}",
        "e776cfd4361a83563554633360e9875053786152",
        (
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "quantization_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors.index.json",
            *(f"model-{part:05d}-of-00003.safetensors" for part in (1, 2, 3)),
        ),
    ),
    "nc3-dflash2": (
        MODELS / "nc3" / "drafts" / NC3_DRAFT,
        f"leventct/{NC3_DRAFT}",
        "1db54525569d42d426526d58fb274b5eda44338e",
        ("config.json", "quantization_config.json", "model.safetensors"),
    ),
    "glimmer-1.5-int4": (
        MODELS / "muse-glimmer-1.5-30b",
        "meta-models/Muse-Glimmer-1.5-30B-GGUF",
        "916bf4e6737f6e99751310a7d4c569f21da516aa",
        (
            "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
        ),
    ),
    "dflash2": (
        MODELS / "dflash2",
        "RadixArk/Qwen4-35B-A3B-Dflash2",
        "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
        ("config.json", "model.safetensors"),
    ),
    "tokenizer": (MODELS, FAST_REPO, FAST_REVISION, TOKENIZER),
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
        FAST_REPO,
        FAST_REVISION,
        (
            "iq3_xxs/qwen4_iq.q4iq",
            "iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf",
            "iq3_xxs/dflash2_q4.q4iq",
            "iq3_xxs/expert_profile_q4ep.bin",
            *TOKENIZER,
        ),
    ),
    "unsloth-iq3": (
        MODELS,
        "unsloth/Qwen4-35B-A3B-GGUF",
        "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        tuple(
            f"UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-{part:05d}-of-00002.gguf"
            for part in (1, 2)
        ),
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
BUNDLES = {"nc3": ("nc3-exl3", "nc3-dflash2")}

for choice, quant in (("huihui-iq3", "UD-IQ3_XXS"), ("huihui-iq4", "UD-IQ4_XS")):
    PACKS[choice] = (
        MODELS / "huihui",
        "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF",
        "c80969426b9e0715ff2a35c19eed74fa55d7b6e5",
        tuple(
            f"unsloth/{quant}/Qwen4-35B-A3B-{quant}-{part:05d}-of-00002.gguf"
            for part in (1, 2)
        ),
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


def verify_file(path, entry):
    """Check the LFS SHA-256 or ordinary Git blob ID advertised by the pinned commit."""
    if not path.is_file() or path.stat().st_size != entry.size:
        raise ValueError(f"Missing file or unexpected size for {path}")
    if entry.lfs:
        digest = hashlib.sha256()
        expected = entry.lfs.sha256
    else:
        digest = hashlib.sha1(
            f"blob {entry.size}\0".encode("ascii"), usedforsecurity=False
        )
        expected = entry.blob_id
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Hash mismatch for {path}")
    print(f"Verified {entry.rfilename}  {expected}", flush=True)


def inventory(api, choice):
    destination, repo, revision, filenames = PACKS[choice]
    info = api.model_info(repo, revision=revision, files_metadata=True)
    entries = {entry.rfilename: entry for entry in info.siblings}
    print(f"{choice}: {repo}@{revision}")
    total = 0
    for name in filenames:
        size = entries[name].size if name in entries else None
        if not size:
            raise SystemExit(f"Missing file or size at {repo}@{revision}: {name}")
        print(f"{size:>15,}  {name}")
        total += size
    print(
        f"{total / (1 << 30):.2f} GiB in {len(filenames)} files -> {destination}",
        flush=True,
    )
    return entries, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pack",
        nargs="?",
        choices=(*PACKS, *BUNDLES),
        default="iq4",
        help="Default: iq4. Use nc3 for both the EXL3 target and DFlash2 drafter.",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--dry-run",
        action="store_true",
        help="Check the remote file list and sizes only",
    )
    action.add_argument(
        "--verify",
        action="store_true",
        help="Hash existing files against the Hub without downloading weights",
    )
    args = parser.parse_args()
    choices = BUNDLES.get(args.pack, (args.pack,))
    api = HfApi()
    # Validate both repositories before starting a multi-GB transfer.
    plan = {choice: inventory(api, choice) for choice in choices}
    if len(plan) > 1:
        total = sum(size for _, size in plan.values())
        print(f"Total: {total / (1 << 30):.2f} GiB", flush=True)
    if args.dry_run:
        return
    for choice, (entries, _) in plan.items():
        destination, repo, revision, filenames = PACKS[choice]
        if args.verify:
            for name in filenames:
                verify_file(destination / name, entries[name])
        else:
            for name in filenames:
                hf_hub_download(repo, name, revision=revision, local_dir=destination)
            if choice.startswith("gsq-"):
                link_gsq(destination, filenames, choice)


if __name__ == "__main__":
    main()
