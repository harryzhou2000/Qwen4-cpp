"""Download one pinned text-inference pack into the repository's models directory."""

import argparse
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


MODELS = Path(__file__).resolve().parents[1] / "models"
PACKS = {
    "iq4": (
        "unsloth/Qwen4-35B-A3B-GGUF",
        "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        (
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        ),
    ),
    "iq3": (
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
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", nargs="?", choices=PACKS, default="iq4")
    parser.add_argument("--dry-run", action="store_true", help="Check the remote file list and sizes only")
    args = parser.parse_args()
    repo, revision, filenames = PACKS[args.pack]
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    sizes = {entry.rfilename: entry.size for entry in info.siblings}
    total = 0
    for name in filenames:
        size = sizes.get(name)
        if not size:
            parser.exit(1, f"Missing file or size at {repo}@{revision}: {name}\n")
        print(f"{size:>15,}  {name}")
        total += size
    print(f"{total / (1 << 30):.2f} GiB in {len(filenames)} files -> {MODELS}", flush=True)
    if not args.dry_run:
        for name in filenames:
            hf_hub_download(repo, name, revision=revision, local_dir=MODELS)


if __name__ == "__main__":
    main()
