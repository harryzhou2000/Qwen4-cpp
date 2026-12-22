"""Measure NC3's verified or ordinary decode between the first and last sampling kernels."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import nc3_bench as bench


def inputs():
    pilot = next(bench.coding())[1]
    return [dict(pilot[1], max_tokens=48), dict(pilot[2], max_tokens=96)]


def measure(stem):
    # Export one Nsight Systems report per CLI invocation with CUDA graph node tracing.
    doc = bench.load(stem.with_suffix(".json"))
    prime, answer = doc["items"]
    for expected, row in zip(inputs(), (prime, answer), strict=True):
        if (
            row["name"] != expected["name"]
            or len(row["token_ids"]) != expected["max_tokens"]
        ):
            raise ValueError(
                "Expected a 48-token warmup and a 96-token HumanEval/32 request"
            )
    spec = answer["spec_rounds"] > 0
    metric = "argmax_fast_kernel" if spec else "sample_slots_kernel"
    kernel = "CUPTI_ACTIVITY_KIND_KERNEL"
    node = "CUPTI_ACTIVITY_KIND_GRAPH_HOST_NODE_AND_HOST_LAUNCH"
    path = stem.with_suffix(".sqlite").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        ticks = db.execute(
            f"SELECT t.end FROM {kernel} t JOIN StringIds s ON t.shortName=s.id "
            "WHERE s.value=? ORDER BY t.start",
            (metric,),
        ).fetchall()
        counts = [
            1 + r["spec_rounds"] if spec else r["generated_tokens"]
            for r in doc["items"]
        ]
        if len(ticks) != sum(counts):
            raise ValueError(
                f"Unexpected {metric} count. Check the Nsight capture options"
            )
        span = ticks[counts[0]][0], ticks[-1][0]
        wall = (span[1] - span[0]) * 1e-6
        if abs(wall / (answer["decode_s"] * 1000) - 1) > 0.01:
            raise ValueError(
                "Device sampling interval differs from engine decode by over 1%"
            )

        def total(table, name=None):
            sql = f"SELECT COUNT(*), SUM(t.end-t.start)*1e-6 FROM {table} t "
            if name:
                sql += "JOIN StringIds s ON t.shortName=s.id "
            sql += "WHERE t.start>=? AND t.end<=?"
            if name:
                sql += " AND s.value=?"
            count, ms = db.execute(sql, (*span, name) if name else span).fetchone()
            if not count:
                raise ValueError(
                    f"Missing {name or table}. Expected windowed expert spill"
                )
            return {"count": count, "ms": round(ms, 3)}

        def runtime(api):
            count, ms = db.execute(
                "SELECT COUNT(*), SUM(t.end-t.start)*1e-6 "
                "FROM CUPTI_ACTIVITY_KIND_RUNTIME t JOIN StringIds s ON t.nameId=s.id "
                "WHERE t.start>=? AND t.end<=? AND s.value LIKE ?",
                (*span, api + "_v%"),
            ).fetchone()
            return {"count": count, "ms": round(ms or 0, 3)}

        return {
            "gpu": doc["gpu_name"],
            "prompt_sha256": bench.digest(json.dumps(answer["prompt_ids"]).encode()),
            "output_sha256": bench.digest(json.dumps(answer["token_ids"]).encode()),
            "rounds": answer["spec_rounds"],
            "accepted": answer["spec_accepted_tokens"],
            "intervals": len(answer["token_ids"]) - 1,
            "wall_ms": round(wall, 3),
            "ttft_ms": round(answer["ttft_s"] * 1000, 3),
            "engine_decode_ms": round(answer["decode_s"] * 1000, 3),
            "host_nodes": total(node),
            "all_kernels": total(kernel),
            "instantiations": runtime("cudaGraphInstantiate"),
            "exec_destroys": runtime("cudaGraphExecDestroy"),
            "graph_launches": runtime("cudaGraphLaunch"),
            "cache_fills": total(kernel, "fill_kernel"),
            "exl3_products": total(kernel, "product"),
            "mamba": total(kernel, "mamba_scan_kernel"),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare", type=Path, help="Write the two fixed prompts and exit"
    )
    parser.add_argument(
        "--target", type=Path, help="Common basename of target-only SQLite and CLI JSON"
    )
    parser.add_argument(
        "--spec", type=Path, help="Common basename of draft SQLite and CLI JSON"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare:
        bench.save(args.prepare, inputs())
        return
    if not all((args.target, args.spec, args.output)):
        parser.error("Provide --prepare or all of --target, --spec and --output")
    target, draft = measure(args.target), measure(args.spec)
    if target["rounds"] or not draft["accepted"]:
        raise ValueError(
            "Expected a target-only and a speculative run with real acceptance"
        )
    for key in ("gpu", "prompt_sha256", "output_sha256"):
        if target[key] != draft[key]:
            raise ValueError(f"Unmatched trace field {key}")
    bench.save(args.output, {"target": target, "spec": draft})


if __name__ == "__main__":
    main()
