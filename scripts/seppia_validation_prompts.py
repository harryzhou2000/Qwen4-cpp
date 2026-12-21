"""Build the public Seppia validation cases from a pinned upstream checkout."""

import argparse
import ast
import json
from pathlib import Path


def identity_prompts(source):
    for node in ast.parse(source).body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "DEFAULT_PROMPTS"
        ):
            return [
                {"name": name, "prompt": prompt}
                for name, prompt in ast.literal_eval(node.value)
            ]
    raise ValueError("Missing DEFAULT_PROMPTS in check_serve_identity.py")


def prompts(source):
    tree = ast.parse(source)

    def select(*names):
        nodes = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        if len(nodes) != len(names):
            raise ValueError("Unexpected profile_mem.py version")
        return "\n\n".join(ast.get_source_segment(source, node) for node in nodes)

    proc = select(
        "parse_proc_stat",
        "discover_cgroup_dir",
        "discover_tree",
        "sample_tree",
        "kill_pids",
    )
    memory = select("_poll_until_exit", "run_once", "finalize_cgroup", "evaluate_gates")
    return [
        {
            "name": "short-control",
            "prompt": (
                "Write a Python function which deduplicates hashable items without reordering them. "
                "Add a regression test for the empty input."
            ),
        },
        {
            "name": "procfs-review",
            "prompt": (
                "Review these helpers used to monitor a Linux process tree. "
                "Identify two races and give one minimal Python fix.\n\n" + proc
            ),
        },
        {
            "name": "memory-test",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "I am debugging a Python resource monitor on Linux. Here is the implementation.\n"
                        + memory
                    ),
                },
                {"role": "assistant", "content": "Which part should I check?"},
                {
                    "role": "user",
                    "content": "Review how the exit status and the GPU leak checks interact. Suggest two tests.",
                },
            ],
        },
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--identity", action="store_true", help="Use all default serve-identity prompts"
    )
    args = parser.parse_args()
    script = "check_serve_identity.py" if args.identity else "profile_mem.py"
    source = (args.upstream / "scripts" / script).read_text(encoding="utf-8")
    cases = identity_prompts(source) if args.identity else prompts(source)
    args.output.write_text(
        json.dumps(cases, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
