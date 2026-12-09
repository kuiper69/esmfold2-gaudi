#!/usr/bin/env python3
"""ESMFold2 inference on Intel Gaudi (HPU).

Gaudi layer (everything else is plain ESMFold2):
  * PT_HPU_GPU_MIGRATION / PT_GPU_HPU_MIGRATION (default 0: native fp32; 1 degraded ipTM in testing) and PT_HPU_LAZY_MODE=0 (eager),
    set before torch is imported; habana_frameworks.torch imported to register "hpu".
  * --precision fp32 (default) or bf16. bf16 = ESMC weights in bf16 + ESMFold2's own bf16 autocast
    regions enabled on HPU (ESMFOLD2_HPU_AMP=1, see _amp_on in layers.py), with the HPU autocast op
    lists from gaudi/autocast_*.txt (matmul/conv in bf16; norms, softmax, reductions in fp32).
  * EsmFold2Model.from_pretrained(..., device="hpu", esmc_precision=<precision>).
  * set_kernel_backend(None): reference PyTorch path, no Triton.
  * No apply_torch_compile (inductor) and no row sharding / Fold-CP (CUDA/NCCL only).
  * HPU synchronize around timings; HPU peak-memory stats.

ESMFold2 layer: every ESMFold2InputBuilder.fold() parameter is exposed with fold()'s own
default (except early_exit / msa_subsample_at_inference, which fold() ignores).

Inputs (one file = one complex = one inference run)
  FASTA : one record per protein chain -> chains A, B, C, ... in file order.
          --msa-dir DIR loads DIR/<chain>.a3m for every chain (the converters' output).
  JSON  : full StructurePredictionInput (protein/dna/rna/ligand, homomer ids, modifications,
          per-chain msa paths, pocket, covalent_bonds, distogram_conditioning); see --help-json.
  DIR   : batch mode. Every *.fasta/.fa/.faa/.fas/.json in DIR (sorted by name) is one target;
          the model is loaded once. Default: no MSAs. With --msa-root ROOT, a FASTA X.fasta uses
          ROOT/X/<chain>.a3m when ROOT/X/ exists, otherwise it runs single-sequence (no MSA).
          JSON targets use the msa paths inside the JSON. The first failure stops the batch.

Outputs (OUT/<name>/<UTC timestamp>/ per target; in batch mode <name> = file stem)
  run_config.json, run.log, input copy, ranking.json,
  seed<S>/sample<K>.cif, seed<S>/sample<K>_scores.json, seed<S>/sample<K>_plddt.npy,
  seed<S>/sample<K>_pae.npy (+ pde / distogram / embeddings when requested)
  and one row per sample appended to OUT/results.tsv.
"""

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

JSON_HELP = """\
JSON input example (paths are relative to the JSON file):
{
  "name": "example",
  "sequences": [
    {"type": "protein", "id": "A", "sequence": "MKT...", "msa": "msa/A.a3m",
     "modifications": [{"position": 3, "ccd": "SEP"}]},
    {"type": "protein", "id": ["B", "C"], "sequence": "GSH..."},
    {"type": "dna", "id": "D", "sequence": "ACGT"},
    {"type": "rna", "id": "E", "sequence": "ACGU", "msa": "msa/E.a3m"},
    {"type": "ligand", "id": "L", "ccd": ["SAH"]},
    {"type": "ligand", "id": "M", "smiles": "CCO"}
  ],
  "pocket": {"binder_chain_id": "L", "contacts": [["A", 10], ["A", 42]]},
  "covalent_bonds": [{"chain_id1": "A", "res_idx1": 5, "atom_idx1": 5,
                      "chain_id2": "L", "res_idx2": 0, "atom_idx2": 0}],
  "distogram_conditioning": [{"chain_id": "A", "distogram": "dist_A.npy"}]
}
Indices are 0-based, as in ESMFold2's dataclasses."""


# ----------------------------------------------------------------------------- CLI
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ESMFold2 inference on Intel Gaudi.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", nargs="?", type=Path,
                   help="FASTA (.fa/.fasta/.faa/.fas), JSON (.json), or a directory of them (batch)")
    p.add_argument("--help-json", action="store_true", help="print the JSON input format and exit")
    p.add_argument("--name", help="run name (single-file mode only); None = input file stem / JSON 'name'")
    p.add_argument("--out", type=Path, default=Path("/data/esmfold2/runs"), help="output root")
    p.add_argument("--results-tsv", type=Path, help="summary table; None = OUT/results.tsv")
    p.add_argument("--msa-dir", type=Path,
                   help="single FASTA input: directory with <chain>.a3m per chain")
    p.add_argument("--msa-root", type=Path,
                   help="batch mode: ROOT/<fasta stem>/<chain>.a3m when that folder exists; "
                        "otherwise the target runs without MSA")

    m = p.add_argument_group("model (EsmFold2Model.from_pretrained)")
    m.add_argument("--checkpoint", default="biohub/ESMFold2", help="HF repo or local dir")
    m.add_argument("--precision", choices=["fp32", "bf16"], default="fp32",
                   help="fp32: everything fp32. bf16: ESMC weights bf16 + HPU bf16 autocast "
                        "(gaudi/autocast_*.txt op lists)")
    m.add_argument("--chunk-size", default="model-default",
                   help="set_chunk_size: an int, 'none', or 'model-default' (leave untouched)")
    m.add_argument("--memory-mode", choices=["none", "big"], default="none",
                   help="set_memory_mode; 'big' is untested on HPU")

    f = p.add_argument_group("fold (ESMFold2InputBuilder.fold; defaults = fold()'s defaults)")
    f.add_argument("--num-loops", type=int, default=20, help="trunk loops")
    f.add_argument("--num-sampling-steps", type=int, default=200, help="diffusion steps (fold() default; README examples use 100)")
    f.add_argument("--num-diffusion-samples", type=int, default=1, help="samples per fold() call")
    f.add_argument("--seeds", default=None,
                   help="comma list and/or ranges, e.g. '0,1,5-7'; one fold() call per seed. "
                        "Default: a single call with seed=None (fold() default)")
    f.add_argument("--noise-scale", type=float, default=None, help="None = checkpoint config")
    f.add_argument("--step-scale", type=float, default=None, help="None = checkpoint config")
    f.add_argument("--max-inference-sigma", type=float, default=None, help="None = checkpoint config")
    f.add_argument("--lm-mask-pct", type=float, default=None, help="None = checkpoint config")
    f.add_argument("--lm-dropout", type=float, default=0.3, help="LM-embedding dropout; 0 disables")
    f.add_argument("--msa-max-depth", type=int, default=1024, help="MSA rows kept per loop")
    f.add_argument("--msa-column-mask-rate", type=float, default=0.1, help="MSA column mask fraction")
    f.add_argument("--include-embeddings", action="store_true", help="save pooled pair embedding")
    f.add_argument("--complex-id", default="pred", help="CIF data-block id")

    g = p.add_argument_group("Gaudi")
    g.add_argument("--gpu-migration", type=int, choices=[0, 1], default=0,
                   help="PT_HPU_GPU_MIGRATION (also PT_GPU_HPU_MIGRATION); 1.24 notes say the "
                        "toolkit is scheduled for deprecation")

    o = p.add_argument_group("outputs")
    o.add_argument("--save-pde", action="store_true", help="also save PDE matrix")
    o.add_argument("--save-distogram", action="store_true", help="also save distogram")
    o.add_argument("--rank-by", choices=["iptm", "ptm", "plddt"], default="iptm",
                   help="iptm falls back to ptm for single-chain inputs")
    a = p.parse_args()
    if a.help_json:
        print(JSON_HELP)
        sys.exit(0)
    if a.input is None:
        p.error("input is required")
    return a


def parse_seeds(spec: str | None) -> list[int | None]:
    if spec is None:
        return [None]
    seeds: list[int] = []
    for part in filter(None, (s.strip() for s in spec.split(","))):
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            seeds.extend(range(lo, hi + 1))
        else:
            seeds.append(int(part))
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"duplicate seeds in {spec!r}")
    return seeds


# --------------------------------------------------------------------------- inputs
def read_fasta(path: Path) -> list[tuple[str, str]]:
    out, tag, buf = [], None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if tag is not None:
                out.append((tag, "".join(buf)))
            tag, buf = line[1:].strip(), []
        elif line.strip():
            buf.append(line.strip())
    if tag is not None:
        out.append((tag, "".join(buf)))
    if not out:
        raise SystemExit(f"{path}: no FASTA records")
    return out


def spec_from_fasta(path: Path, msa_dir: Path | None) -> dict:
    """Normalise a FASTA file into the JSON spec form."""
    seqs = []
    for i, (tag, s) in enumerate(read_fasta(path)):
        cid = chr(65 + i)
        entry = {"type": "protein", "id": cid, "sequence": s, "description": tag}
        if msa_dir is not None:
            a3m = (msa_dir / f"{cid}.a3m").resolve()
            if not a3m.exists():
                raise SystemExit(f"{path.name}: MSA folder {msa_dir} has no {cid}.a3m")
            entry["msa"] = str(a3m)
        seqs.append(entry)
    return {"name": path.stem, "sequences": seqs}


def spec_from_json(path: Path) -> dict:
    spec = json.loads(path.read_text())
    base = path.parent

    def resolve(p):
        q = Path(p)
        return str(q if q.is_absolute() else (base / q).resolve())

    for e in spec["sequences"]:
        if e.get("msa"):
            e["msa"] = resolve(e["msa"])
    for d in spec.get("distogram_conditioning") or []:
        d["distogram"] = resolve(d["distogram"])
    spec.setdefault("name", path.stem)
    return spec


def build_input(spec: dict, E):
    """spec dict -> StructurePredictionInput. E is the esm.models.esmfold2 module."""
    import numpy as np

    items = []
    for e in spec["sequences"]:
        t = e.get("type", "protein").lower()
        mods = [E.Modification(position=int(m["position"]), ccd=m["ccd"])
                for m in e.get("modifications") or []] or None
        msa = E.MSA.from_a3m(e["msa"]) if e.get("msa") else None
        if t == "protein":
            if msa is not None and msa.entries[0].sequence != e["sequence"]:
                raise SystemExit(f"chain {e['id']}: MSA row 0 does not match the sequence")
            items.append(E.ProteinInput(id=e["id"], sequence=e["sequence"], modifications=mods, msa=msa))
        elif t == "rna":
            items.append(E.RNAInput(id=e["id"], sequence=e["sequence"], modifications=mods, msa=msa))
        elif t == "dna":
            if msa is not None:
                raise SystemExit(f"chain {e['id']}: DNAInput takes no MSA")
            items.append(E.DNAInput(id=e["id"], sequence=e["sequence"], modifications=mods))
        elif t == "ligand":
            items.append(E.LigandInput(id=e["id"], smiles=e.get("smiles"), ccd=e.get("ccd")))
        else:
            raise SystemExit(f"unknown sequence type {t!r}")
    pocket = None
    if spec.get("pocket"):
        # ESMFold2's own check (prepare_input.py) never fires: clean_esmfold2_input drops pocket.
        raise NotImplementedError("pocket conditioning is not implemented for ESMFold2; fold without it.")
    bonds = [E.CovalentBond(**{k: (int(v) if k.startswith(("res_", "atom_")) else v)
                               for k, v in b.items()})
             for b in spec.get("covalent_bonds") or []] or None
    dists = [E.DistogramConditioning(chain_id=d["chain_id"], distogram=np.load(d["distogram"]))
             for d in spec.get("distogram_conditioning") or []] or None
    return E.StructurePredictionInput(sequences=items, pocket=pocket,
                                      covalent_bonds=bonds, distogram_conditioning=dists)


def describe_chains(spec: dict) -> list[str]:
    out = []
    for e in spec["sequences"]:
        ids = e["id"] if isinstance(e["id"], list) else [e["id"]]
        what = e.get("sequence") or e.get("smiles") or ",".join(e.get("ccd") or [])
        n = len(e["sequence"]) if e.get("sequence") else "-"
        depth = "-"
        if e.get("msa"):
            depth = sum(1 for line in open(e["msa"]) if line.startswith(">"))
        out.append(f"{e.get('type', 'protein')} {'/'.join(ids)}: len={n} msa_rows={depth} "
                   f"{(e.get('description') or what)[:60]}")
    return out


# -------------------------------------------------------------------------- outputs
def chain_names(cplx) -> list[str]:
    """Chain names in the order used by pair_chains_iptm (sorted numeric chain ids)."""
    import numpy as np

    lookup = getattr(getattr(cplx, "metadata", None), "chain_lookup", None) or {}
    return [str(lookup.get(int(c), int(c))) for c in np.unique(cplx.chain_id)]


def scores_of(res) -> tuple[dict, "np.ndarray"]:
    import numpy as np

    cplx = res.complex
    # Per-token pLDDT as stored on the complex (the same values written to the CIF B-factors).
    plddt = np.asarray(cplx.plddt, dtype=np.float32).reshape(-1)
    names = chain_names(cplx)
    ids = np.unique(cplx.chain_id)
    per_chain = {names[i]: round(float(plddt[cplx.chain_id == c].mean()), 5)
                 for i, c in enumerate(ids)}
    pci = None
    if res.pair_chains_iptm is not None:
        pci = np.asarray(res.pair_chains_iptm.float().cpu()).round(5).tolist()
    s = {
        "plddt": round(float(plddt.mean()), 5),
        "plddt_per_chain": per_chain,
        "ptm": None if res.ptm is None else round(float(res.ptm), 5),
        "iptm": None if res.iptm is None else round(float(res.iptm), 5),
        "pair_chains_iptm": pci,
        "pair_chains_iptm_order": names,
        "pair_chains_iptm_definition": "[c1][c2] = max over rows i in chain c2 of mean over "
                                       "columns j in chain c1 (model.py); iptm = max off-diagonal",
        "n_tokens": int(res.num_tokens) if res.num_tokens is not None else int(plddt.shape[0]),
        "n_chains": len(names),
    }
    return s, plddt


def save_tensor(path: Path, t) -> None:
    import numpy as np

    if t is not None:
        np.save(path, np.asarray(t.float().cpu() if hasattr(t, "cpu") else t))


RESULT_COLS = ["run_name", "run_dir", "utc_start", "input", "checkpoint", "esmc_precision",
               "gpu_migration", "msa", "seed", "sample", "n_tokens", "n_chains", "plddt",
               "plddt_per_chain", "ptm", "iptm", "pair_chains_iptm", "num_loops",
               "num_sampling_steps", "lm_dropout", "msa_max_depth", "fold_s", "peak_hpu_gib", "cif"]


def append_results(tsv: Path, rows: list[dict]) -> None:
    new = not tsv.exists()
    tsv.parent.mkdir(parents=True, exist_ok=True)
    with tsv.open("a") as fh:
        if new:
            fh.write("\t".join(RESULT_COLS) + "\n")
        for r in rows:
            fh.write("\t".join("" if r.get(c) is None else str(r[c]) for c in RESULT_COLS) + "\n")


def versions(checkpoint: str) -> dict:
    import importlib.metadata as md
    import subprocess

    v = {"python": sys.version.split()[0]}
    for pkg in ("torch", "habana-torch-plugin", "esm", "transformers", "numpy", "biotite"):
        try:
            v[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            v[pkg] = None
    try:
        import esm

        repo = Path(esm.__file__).resolve().parents[1]
        v["esm_git_commit"] = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                             capture_output=True, text=True).stdout.strip() or None
    except Exception:
        v["esm_git_commit"] = None
    hf = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    ref = hf / "hub" / f"models--{checkpoint.replace('/', '--')}" / "refs" / "main"
    v["checkpoint_snapshot"] = ref.read_text().strip() if ref.exists() else None
    return v


class Tee:
    def __init__(self, path: Path):
        self.fh = path.open("a")

    def __call__(self, msg: str) -> None:
        line = f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()


# ----------------------------------------------------------------------------- main
INPUT_SUFFIXES = (".fa", ".fasta", ".faa", ".fas", ".json")
AMP_DIR = Path(__file__).resolve().parent / "gaudi"
AMP_ENV = ("ESMFOLD2_HPU_AMP", "PT_HPU_AUTOCAST_LOWER_PRECISION_OPS_LIST",
           "PT_HPU_AUTOCAST_FP32_OPS_LIST")


def set_precision_env(precision: str) -> None:
    """bf16: enable ESMFold2's autocast on HPU with our op lists; fp32: clear any inherited setting."""
    if precision == "bf16":
        lists = (AMP_DIR / "autocast_lower_precision_ops.txt", AMP_DIR / "autocast_fp32_ops.txt")
        for f in lists:
            if not f.exists():
                raise SystemExit(f"--precision bf16 needs {f}")
        os.environ.update(zip(AMP_ENV, ("1", *map(str, lists))))
    else:
        for k in AMP_ENV:
            os.environ.pop(k, None)


def collect_targets(args) -> list[tuple[Path, dict, str]]:
    """[(input path, spec, run name)], all parsed and validated before the model loads."""
    if args.input.is_dir():
        if args.name:
            raise SystemExit("--name is single-file only; batch targets are named after their files")
        if args.msa_dir:
            raise SystemExit("--msa-dir is single-file only; use --msa-root for a batch")
        files = sorted(f for f in args.input.iterdir()
                       if f.is_file() and f.suffix.lower() in INPUT_SUFFIXES)
        if not files:
            raise SystemExit(f"{args.input}: no FASTA/JSON files")
        targets = []
        for f in files:
            if f.suffix.lower() == ".json":
                spec = spec_from_json(f)
            else:
                msa_dir = None
                if args.msa_root is not None and (args.msa_root / f.stem).is_dir():
                    msa_dir = args.msa_root / f.stem
                spec = spec_from_fasta(f, msa_dir)  # stops if a chain's .a3m is missing
            targets.append((f, spec, f.stem))
        return targets
    if args.msa_root:
        raise SystemExit("--msa-root is for batch (directory) input; use --msa-dir for one file")
    suffix = args.input.suffix.lower()
    if suffix == ".json":
        if args.msa_dir:
            raise SystemExit("--msa-dir is for FASTA input; put 'msa' paths in the JSON")
        spec = spec_from_json(args.input)
    elif suffix in INPUT_SUFFIXES:
        spec = spec_from_fasta(args.input, args.msa_dir)
    else:
        raise SystemExit(f"unsupported input type {suffix!r} (use FASTA, JSON or a directory)")
    return [(args.input, spec, args.name or spec["name"])]


def run_target(args, ctx: dict, path: Path, spec: dict, name: str, seeds: list) -> None:
    """One complex: build input, fold every seed, write outputs, append results.tsv."""
    E, ht, model, builder = ctx["E"], ctx["ht"], ctx["model"], ctx["builder"]
    mig = os.environ["PT_HPU_GPU_MIGRATION"]
    start = datetime.now(timezone.utc)
    run_dir = args.out / name / start.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    log = Tee(run_dir / "run.log")
    shutil.copy2(path, run_dir / f"input{path.suffix.lower()}")
    (run_dir / "input_spec.json").write_text(json.dumps(spec, indent=2))
    log(f"target {name} ({path})")
    for line in describe_chains(spec):
        log(line)

    try:
        spi = build_input(spec, E)
        fold_kwargs = dict(
            num_loops=args.num_loops, num_sampling_steps=args.num_sampling_steps,
            num_diffusion_samples=args.num_diffusion_samples, noise_scale=args.noise_scale,
            step_scale=args.step_scale, max_inference_sigma=args.max_inference_sigma,
            lm_mask_pct=args.lm_mask_pct, lm_dropout=args.lm_dropout,
            msa_max_depth=args.msa_max_depth, msa_column_mask_rate=args.msa_column_mask_rate,
            include_embeddings=args.include_embeddings, complex_id=args.complex_id,
        )
        config = {
            "run_name": name, "run_dir": str(run_dir), "utc_start": start.isoformat(),
            "command": sys.argv, "input": str(path.resolve()), "seeds": seeds,
            "checkpoint": args.checkpoint, "precision": args.precision,
            "chunk_size": args.chunk_size, "memory_mode": args.memory_mode,
            "kernel_backend": None, "fold_kwargs": fold_kwargs, "load_s": ctx["load_s"],
            "env": {k: os.environ.get(k) for k in ("PT_HPU_GPU_MIGRATION", "PT_GPU_HPU_MIGRATION",
                                                   "PT_HPU_LAZY_MODE", "HF_HOME", *AMP_ENV)},
            "triton_kernels_available": ctx["triton"], "versions": ctx["versions"],
        }
        (run_dir / "run_config.json").write_text(json.dumps(config, indent=2, default=str))

        msa_label = ";".join(f"{e['id']}={e['msa']}" for e in spec["sequences"]
                             if e.get("msa")) or "none"
        rows, ranking = [], []
        for seed in seeds:
            sdir = run_dir / f"seed{seed}"
            sdir.mkdir()
            try:
                ht.hpu.reset_peak_memory_stats()
            except Exception:
                pass
            t0 = time.perf_counter()
            out = builder.fold(model, spi, seed=seed, **fold_kwargs)
            ht.hpu.synchronize()
            fold_s = time.perf_counter() - t0
            try:
                peak = ht.hpu.max_memory_allocated() / 2**30
            except Exception:
                peak = None
            results = out if isinstance(out, list) else [out]
            log(f"seed {seed}: {len(results)} sample(s) in {fold_s:.1f} s, peak "
                f"{'NA' if peak is None else f'{peak:.1f} GiB'}")
            for k, res in enumerate(results):
                scores, plddt = scores_of(res)
                scores.update(seed=seed, sample=k, fold_s=round(fold_s, 2),
                              peak_hpu_gib=None if peak is None else round(peak, 2))
                cif = sdir / f"sample{k}.cif"
                cif.write_text(res.complex.to_mmcif())
                (sdir / f"sample{k}_scores.json").write_text(json.dumps(scores, indent=2))
                save_tensor(sdir / f"sample{k}_plddt.npy", plddt)
                save_tensor(sdir / f"sample{k}_pae.npy", res.pae)
                if args.save_pde:
                    save_tensor(sdir / f"sample{k}_pde.npy", res.pde)
                if args.save_distogram:
                    save_tensor(sdir / f"sample{k}_distogram.npy", res.distogram)
                if args.include_embeddings:
                    save_tensor(sdir / f"sample{k}_pair_pooled.npy",
                                res.output_embedding_pair_pooled)
                log(f"  sample {k}: pLDDT {scores['plddt']:.3f} {scores['plddt_per_chain']} "
                    f"pTM {scores['ptm']} ipTM {scores['iptm']}")
                key = scores["plddt"] if args.rank_by == "plddt" else (
                    scores["ptm"] if args.rank_by == "ptm" or scores["iptm"] is None or scores["n_chains"] == 1
                    else scores["iptm"])
                ranking.append({"cif": str(cif.relative_to(run_dir)), "seed": seed, "sample": k,
                                "rank_value": key,
                                **{m: scores[m] for m in ("plddt", "ptm", "iptm")}})
                rows.append({
                    "run_name": name, "run_dir": str(run_dir), "utc_start": start.isoformat(),
                    "input": str(path), "checkpoint": args.checkpoint,
                    "esmc_precision": args.precision, "gpu_migration": mig,
                    "msa": msa_label, "seed": seed, "sample": k,
                    "n_tokens": scores["n_tokens"], "n_chains": scores["n_chains"],
                    "plddt": scores["plddt"],
                    "plddt_per_chain": json.dumps(scores["plddt_per_chain"]),
                    "ptm": scores["ptm"], "iptm": scores["iptm"],
                    "pair_chains_iptm": json.dumps(scores["pair_chains_iptm"]),
                    "num_loops": args.num_loops, "num_sampling_steps": args.num_sampling_steps,
                    "lm_dropout": args.lm_dropout, "msa_max_depth": args.msa_max_depth,
                    "fold_s": round(fold_s, 2), "peak_hpu_gib": scores["peak_hpu_gib"],
                    "cif": str(cif),
                })
    except BaseException as exc:  # record in this target's run.log, then stop the batch
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise

    ranking.sort(key=lambda r: -1.0 if r["rank_value"] is None else r["rank_value"], reverse=True)
    (run_dir / "ranking.json").write_text(
        json.dumps({"rank_by": args.rank_by, "ranking": ranking}, indent=2))
    tsv = args.results_tsv or (args.out / "results.tsv")
    append_results(tsv, rows)
    best = ranking[0]
    log(f"best ({args.rank_by}): {best['cif']} = {best['rank_value']}; "
        f"{len(rows)} row(s) appended to {tsv}")


def main() -> None:
    args = parse_args()

    # Gaudi environment: must be set before torch / habana_frameworks are imported.
    mig = str(args.gpu_migration)
    os.environ["PT_HPU_GPU_MIGRATION"] = mig
    os.environ["PT_GPU_HPU_MIGRATION"] = mig
    os.environ["PT_HPU_LAZY_MODE"] = "0"
    set_precision_env(args.precision)

    targets = collect_targets(args)
    seeds = parse_seeds(args.seeds)
    batch = args.input.is_dir()
    if batch:
        print(f"batch: {len(targets)} target(s) from {args.input}", flush=True)
        for path, spec, name in targets:
            msa = "msa" if any(e.get("msa") for e in spec["sequences"]) else "no msa"
            print(f"  {name}: {len(spec['sequences'])} input entries, {msa}", flush=True)

    import habana_frameworks.torch as ht  # registers the hpu device
    import torch  # noqa: F401

    import esm.models.esmfold2 as E
    from esm.models.esmfold2 import layers as E_layers

    t0 = time.perf_counter()
    model = E.EsmFold2Model.from_pretrained(
        args.checkpoint, device="hpu", esmc_precision=args.precision
    ).eval()
    model.set_kernel_backend(None)
    if args.chunk_size != "model-default":
        model.set_chunk_size(None if args.chunk_size.lower() == "none" else int(args.chunk_size))
    if args.memory_mode == "big":
        model.set_memory_mode("big")
    ctx = {
        "E": E, "ht": ht, "model": model, "builder": E.ESMFold2InputBuilder(),
        "load_s": round(time.perf_counter() - t0, 2),
        "triton": getattr(E_layers, "TRITON_KERNELS_AVAILABLE", None),
        "versions": versions(args.checkpoint),
    }
    print(f"model loaded in {ctx['load_s']:.1f} s on {model.device}; precision={args.precision} "
          f"gpu_migration={mig} triton_kernels_available={ctx['triton']}", flush=True)

    for i, (path, spec, name) in enumerate(targets, 1):
        if batch:
            print(f"=== [{i}/{len(targets)}] {name}", flush=True)
        try:
            run_target(args, ctx, path, spec, name, seeds)
        except BaseException:
            if batch:
                print(f"batch stopped at [{i}/{len(targets)}] {name}; "
                      f"{i - 1} target(s) completed", flush=True)
            raise
    if batch:
        print(f"batch done: {len(targets)} target(s)", flush=True)


if __name__ == "__main__":
    main()
