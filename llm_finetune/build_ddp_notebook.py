"""Write ddp_scaling_t4x2.ipynb: a self-contained Kaggle notebook that measures QLoRA training throughput for the
same model, data and settings as sales_llm_qlora_vllm.ipynb, on one GPU and on two GPUs with PyTorch
DistributedDataParallel (torchrun). llm_finetune/data/train.jsonl is embedded (gzip + base64).

  python llm_finetune/build_ddp_notebook.py     (app venv, like build_notebook.py; no torch needed)
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

from build_notebook import MODEL, PINS, _code, _md, fill

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "ddp_scaling_t4x2.ipynb"
# TRL's own test model (same tokenizer and chat template as Qwen2.5), used only by the CPU smoke test
SMOKE_MODEL = ("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", "edca82771e1fad8f0b7ce110ffe770c682043fec")
MICRO_BATCH, GRAD_ACCUM, MAX_LEN = 2, 8, 2048  # per GPU, as in the main notebook
WARMUP_STEPS, TIMED_STEPS = 3, 30

INTRO = """# Data-parallel QLoRA training on two T4s: throughput and scaling efficiency

**Status: not yet run on a GPU.** Checked locally on a CPU only (two processes, gloo backend, a tiny model); see
`llm_finetune/README.md`, "Data-parallel training benchmark".

`sales_llm_qlora_vllm.ipynb` trained on one GPU and used the second only for tensor-parallel vLLM serving. This
notebook measures what the second GPU adds to **training**: the same QLoRA fine-tune of {model} on the same
{n_train} training examples, run

1. **on one GPU**, as one process, and
2. **on two GPUs with PyTorch DistributedDataParallel (DDP)**, one process per GPU launched by `torchrun` from a
   subprocess. Each rank loads its own 4-bit copy of the model onto its own GPU (`device_map={{"": local_rank}}`), and
   the LoRA adapter gradients are all-reduced once per optimizer step.

**Same per-GPU work in both runs**: micro-batch {micro} sequences, gradient accumulation {accum}, sequences up to
{max_len} tokens, LoRA r {r} on all attention and MLP projections, fp16 autocast with the adapters kept in fp32 (as in
the main notebook). So one optimizer step is {g1} sequences on one GPU and {g2} on two (weak scaling: two GPUs process
twice the sequences per step). Each run does {warm} warm-up steps and then {timed} timed optimizer steps.

**Measured**: step time (p50 and spread), sequences/s and tokens/s, scaling efficiency = 2-GPU throughput / (2 x
1-GPU throughput), peak GPU memory per GPU, the training loss after the fixed steps (a sanity check only), the GPU
names, library and NCCL versions, the NCCL transport used, and whether the GPUs have peer-to-peer access or NVLink
(Kaggle's T4 pairs are expected to be PCIe only). Everything goes to `results_ddp.json`, which is rewritten after each
stage with any failure's log tail.

**Run**: Kaggle: Settings > Accelerator > GPU T4 x2, Internet on, then Run all (or Save & Run All). With one GPU the
DDP stage is skipped and recorded as skipped.
"""

CONFIG = r"""import os, sys, json, time, platform, subprocess, re, signal, shutil, threading

SMOKE = os.environ.get("SALES_DDP_SMOKE") == "1"  # CPU, gloo, tiny model: tests this notebook's code before release

MODEL_ID, MODEL_REVISION = <<MODEL>>
SEED = 42
QLORA = True  # 4-bit NF4 base (bitsandbytes), as in the main run
MICRO_BATCH, GRAD_ACCUM = <<MICRO>>, <<ACCUM>>  # per GPU, as in the main run
MAX_LEN = <<MAX_LEN>>
LEARNING_RATE = 2e-4
LORA = {"r": 16, "alpha": 32, "dropout": 0.05,
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
WARMUP_STEPS, TIMED_STEPS = <<WARMUP>>, <<TIMED>>  # optimizer steps; only the timed ones count
STAGE_TIMEOUT_S = 2700
OMP_THREADS = max(1, (os.cpu_count() or 2) // 2)  # the same CPU threads per process in both stages
if SMOKE:
    MODEL_ID, MODEL_REVISION = <<SMOKE_MODEL>>
    MICRO_BATCH, GRAD_ACCUM, WARMUP_STEPS, TIMED_STEPS, STAGE_TIMEOUT_S = 1, 2, 1, 2, 1800
HOST = "kaggle" if os.path.isdir("/kaggle/working") else ("colab" if os.path.isdir("/content") else "local")
OUT_DIR = os.environ.get("SALES_DDP_OUT") or {"kaggle": "/kaggle/working/sales_llm_ddp",
                                             "colab": "/content/sales_llm_ddp"}.get(HOST, os.path.abspath("ddp_scaling_out"))
WORK_DIR = os.environ.get("SALES_DDP_WORK") or ("/tmp/sales_llm_ddp_work" if HOST != "local" else os.path.join(OUT_DIR, "_work"))
for d in (OUT_DIR, WORK_DIR):
    os.makedirs(d, exist_ok=True)
RESULTS_PATH = os.path.join(OUT_DIR, "results_ddp.json")
STAGES, SCALING, TIMES, ENV, TOPO = {}, {}, {}, {}, {}
T_START = time.time()
print("model", MODEL_ID, "| smoke" if SMOKE else "", "| outputs in", OUT_DIR)
"""

INSTALL = r"""import importlib.metadata as md

PINS = <<PINS>>  # the versions that ran the main notebook on Kaggle


def installed(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


need = [f"{p}=={v}" for p, v in PINS.items() if installed(p) != v]
if need:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])
# Kaggle's image ships torchao 0.10; peft rejects torchao < 0.16 in some code paths, and nothing here uses it
if installed("torchao"):
    subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
print({p: installed(p) for p in [*PINS, "torch", "torchao"]})
assert all(installed(p) == v for p, v in PINS.items()), "pinned versions are not active: restart the session, run all"
"""

DATA_ENV = r"""# llm_finetune/data/train.jsonl, embedded by build_ddp_notebook.py
import base64, gzip, hashlib

TRAIN_B64 = <<BLOB>>
TRAIN_SHA256 = <<SHA>>
train_text = gzip.decompress(base64.b64decode(TRAIN_B64)).decode("utf-8")
assert hashlib.sha256(train_text.encode("utf-8")).hexdigest() == TRAIN_SHA256, "embedded train.jsonl is corrupt"
TRAIN_PATH = os.path.join(WORK_DIR, "train.jsonl")
with open(TRAIN_PATH, "w", encoding="utf-8", newline="\n") as f:
    f.write(train_text)
N_TRAIN = sum(1 for line in train_text.splitlines() if line.strip())
print(N_TRAIN, "training rows, sha256", TRAIN_SHA256)


def sh(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {exc!r}"


# GPUs and interconnect from nvidia-smi (no CUDA context in this kernel; the training runs in subprocesses)
query = sh(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max",
            "--format=csv,noheader"])
GPUS = [line.split(",")[1].strip() for line in query.splitlines() if re.match(r"^\d+,", line)]
topo = re.sub(r"\x1b\[[0-9;]*m", "", sh(["nvidia-smi", "topo", "-m"]))
# GPU0's connection to GPU1: NV# = NVLink; PIX, PXB, PHB, NODE or SYS = a PCIe path
link = re.search(r"^GPU0\s+X\s+(\S+)", topo, re.M) if len(GPUS) >= 2 else None
nvlink = sh(["nvidia-smi", "nvlink", "--status"])
TOPO = {"gpus_nvidia_smi": query.splitlines(), "gpu0_gpu1_link": link.group(1) if link else None,
        "nvlink": (bool(link and link.group(1).startswith("NV")) or bool(re.search(r"Link \d+: [\d.]+ GB/s", nvlink))
                   if len(GPUS) >= 2 else None),
        "topo_matrix": topo, "p2p_read_matrix": sh(["nvidia-smi", "topo", "-p2p", "r"]), "nvlink_status": nvlink}
ENV = {"python": platform.python_version(), "host": HOST, "cpu_count": os.cpu_count(), "gpus_physical": GPUS,
       **{p: installed(p) for p in [*PINS, "torch"]}}
print(json.dumps(ENV, indent=1))
print(topo)
print("GPU0-GPU1 link:", TOPO["gpu0_gpu1_link"], "| NVLink:", TOPO["nvlink"])
"""

SCRIPT_INTRO = """## 3. The benchmark script

Written to disk and run in a subprocess: `python ddp_bench.py` for one GPU, `python -m torch.distributed.run
--standalone --nproc_per_node 2 ddp_bench.py` (torchrun) for two. Hugging Face's `Trainer` (through TRL's
`SFTTrainer` and accelerate) wraps the model in DDP when it sees the torchrun environment.

* **Data**: the training rows are cycled (reshuffled on each pass) to exactly warm-up + timed steps x micro-batch x
  accumulation x GPUs sequences, so every optimizer step has the same number of full micro-batches and none is cut
  short at an epoch boundary. The two runs therefore see different (equally sized) samples per step; tokens/s
  accounts for any difference in sequence length.
* **Timing**: a callback records the wall clock at the end of every optimizer step after `torch.cuda.synchronize()`.
  The timed window runs from the end of the last warm-up step to the end of the last step, with a barrier across
  ranks at both ends. Step time is the difference between consecutive step ends on rank 0.
* **Tokens**: each rank counts the non-padding tokens (attention mask) and the padded tokens (what the GPU computes)
  of every micro-batch it trains on, on the device, read only at the window boundaries; the notebook sums the ranks.
  TRL's own gathered `num_tokens` is recorded as a cross-check.
* **Memory**: `torch.cuda.max_memory_allocated` and `max_memory_reserved` per rank, for model load plus warm-up and
  for the timed window separately, and the peak `memory.used` per GPU from nvidia-smi (includes the CUDA context and
  NCCL buffers).
* **NCCL**: run with `NCCL_DEBUG=INFO`; the version and the channel transports (P2P, SHM or NET) are parsed from the
  log. Peer access is read with `torch.cuda.can_device_access_peer` on rank 0.
"""

DDP_SCRIPT = r'''"""QLoRA training throughput: one process (one GPU), or one process per GPU under torchrun (DDP).

Written by ddp_scaling_t4x2.ipynb (generated by llm_finetune/build_ddp_notebook.py). Each rank writes
<out>/rank<RANK>.json; the notebook combines them.
"""
import argparse
import importlib.metadata as md
import json
import os
import platform
import random
import statistics
import time

import torch
import torch.distributed as dist
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--revision")
ap.add_argument("--micro-batch", type=int, required=True)
ap.add_argument("--grad-accum", type=int, required=True)
ap.add_argument("--max-len", type=int, required=True)
ap.add_argument("--warmup-steps", type=int, required=True)
ap.add_argument("--timed-steps", type=int, required=True)
ap.add_argument("--lr", type=float, required=True)
ap.add_argument("--lora", required=True, help="JSON with r, alpha, dropout, targets")
ap.add_argument("--qlora", type=int, default=1)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--cpu", action="store_true", help="CPU smoke test with gloo; never used for a reported number")
a = ap.parse_args()

RANK = int(os.environ.get("RANK", 0))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))
CUDA = torch.cuda.is_available() and not a.cpu
if CUDA:
    torch.cuda.set_device(LOCAL_RANK)
DTYPE = torch.float16 if CUDA else torch.float32  # a T4 has no bf16
TOTAL = a.warmup_steps + a.timed_steps
LORA = json.loads(a.lora)
assert a.warmup_steps >= 1 and a.timed_steps >= 2
set_seed(a.seed)
os.makedirs(a.out, exist_ok=True)
PHASES = {}


def log(*x):
    print(f"[rank {RANK}/{WORLD}]", *x, flush=True)


def version(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def distributed():
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def barrier():
    if distributed():
        if CUDA:
            dist.barrier(device_ids=[LOCAL_RANK])
        else:
            dist.barrier()


def sync():
    if CUDA:
        torch.cuda.synchronize()


def gib(n):
    return round(n / 2 ** 30, 3)


# Exactly TOTAL optimizer steps of full micro-batches on every rank: the training rows are cycled, reshuffled on each
# pass, so no step is cut short at an epoch boundary and every step has the same number of sequences.
rows = [json.loads(line) for line in open(a.train, encoding="utf-8") if line.strip()]
need = TOTAL * a.micro_batch * a.grad_accum * WORLD
rng, order = random.Random(a.seed), []
while len(order) < need:
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    order += idx
order = order[:need]


def example(r):
    return {"prompt": [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["prompt"]}],
            "completion": [{"role": "assistant", "content": r["target"]}]}


train_ds = Dataset.from_list([example(rows[i]) for i in order])

t0 = time.time()
tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=DTYPE) if a.qlora else None
# QLoRA with DDP: every rank loads its own full 4-bit copy onto its own GPU
model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=DTYPE, quantization_config=quant,
                                             device_map={"": LOCAL_RANK} if CUDA else None)
if a.qlora:
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
PHASES["load_model_s"] = round(time.time() - t0, 1)

args = SFTConfig(
    output_dir=os.path.join(a.out, "trainer"), max_steps=TOTAL, per_device_train_batch_size=a.micro_batch,
    gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, lr_scheduler_type="cosine",
    warmup_steps=max(1, round(0.05 * TOTAL)), weight_decay=0.0, max_grad_norm=1.0, optim="adamw_torch",
    fp16=CUDA, bf16=False, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    max_length=a.max_len, packing=False, completion_only_loss=True, eval_strategy="no", save_strategy="no",
    logging_steps=1, disable_tqdm=True, seed=a.seed, data_seed=a.seed, report_to="none", use_cpu=not CUDA,
    dataloader_drop_last=True, ddp_find_unused_parameters=False,
    **({"ddp_backend": "nccl" if CUDA else "gloo"} if WORLD > 1 else {}))
peft_config = LoraConfig(r=LORA["r"], lora_alpha=LORA["alpha"], lora_dropout=LORA["dropout"],
                         target_modules=LORA["targets"], bias="none", task_type="CAUSAL_LM")


class CountingSFTTrainer(SFTTrainer):
    """Counts the non-padding and padded tokens this rank trains on, on the device (no extra sync per micro-batch)."""

    tokens = None

    def training_step(self, model, inputs, *rest, **kw):
        ids, mask = inputs["input_ids"], inputs.get("attention_mask")
        if self.tokens is None:
            self.tokens = torch.zeros(2, dtype=torch.long, device=ids.device)
        self.tokens[0] += mask.sum() if mask is not None else ids.numel()
        self.tokens[1] += ids.numel()
        return super().training_step(model, inputs, *rest, **kw)


class StepTimer(TrainerCallback):
    """Wall clock at the end of every optimizer step (after a CUDA sync); a barrier at both ends of the timed window."""

    def __init__(self):
        self.ends, self.marks, self.trainer = {}, {}, None

    def on_train_begin(self, args, state, control, **kw):
        sync()
        self.ends[0] = time.perf_counter()

    def on_step_end(self, args, state, control, **kw):
        s = state.global_step
        sync()
        edge = s in (a.warmup_steps, TOTAL)
        if edge:
            barrier()
        self.ends[s] = time.perf_counter()
        if edge:
            self.marks[s] = {"t": self.ends[s], "tokens": self.trainer.tokens.tolist(),
                             "peak_allocated_gib": gib(torch.cuda.max_memory_allocated()) if CUDA else None,
                             "peak_reserved_gib": gib(torch.cuda.max_memory_reserved()) if CUDA else None}
            if CUDA and s == a.warmup_steps:
                torch.cuda.reset_peak_memory_stats()
        if RANK == 0:
            log(f"step {s}/{TOTAL}: {self.ends[s] - self.ends[s - 1]:.3f} s")


t0 = time.time()
tok.padding_side = "right"
timer = StepTimer()
trainer = CountingSFTTrainer(model=model, args=args, train_dataset=train_ds, processing_class=tok,
                             peft_config=peft_config, callbacks=[timer])
timer.trainer = trainer
# TRL 1.17.1 casts QLoRA adapter weights to bf16. A T4 has no bf16 and fp16 loss scaling cannot unscale bf16
# gradients, so the trainable adapters are kept in fp32 (as in the main notebook).
recast = 0
for _, p in trainer.model.named_parameters():
    if p.requires_grad and p.dtype != torch.float32:
        p.data = p.data.float()
        recast += 1
lengths = [len(x) for x in trainer.train_dataset["input_ids"]]
assert len(lengths) == need, f"TRL kept {len(lengths)} of {need} sequences; the step accounting needs all of them"
PHASES["build_trainer_s"] = round(time.time() - t0, 1)
log(f"world size {WORLD}, {'cuda:' + str(LOCAL_RANK) if CUDA else 'cpu'}, {need} sequences, adapters recast to fp32:",
    recast)

t0 = time.time()
out = trainer.train()
PHASES["train_s"] = round(time.time() - t0, 1)

m0, m1 = timer.marks[a.warmup_steps], timer.marks[TOTAL]
step_times = [timer.ends[s] - timer.ends[s - 1] for s in range(1, TOTAL + 1)]
result = {
    "rank": RANK, "local_rank": LOCAL_RANK, "world_size": WORLD,
    "device": torch.cuda.get_device_name(LOCAL_RANK) if CUDA else "cpu",
    "backend": dist.get_backend() if distributed() else None,
    "wrapped_model": type(trainer.model_wrapped).__name__,  # DistributedDataParallel when DDP is in use
    "optimizer_steps": trainer.state.global_step, "warmup_steps": a.warmup_steps, "timed_steps": a.timed_steps,
    "window_s": round(m1["t"] - m0["t"], 4),
    "warmup_step_times_s": [round(x, 4) for x in step_times[:a.warmup_steps]],
    "step_times_s": [round(x, 4) for x in step_times[a.warmup_steps:]],
    "tokens_window": {"non_padding": m1["tokens"][0] - m0["tokens"][0], "padded": m1["tokens"][1] - m0["tokens"][1]},
    "memory": {"peak_allocated_gib_load_and_warmup": m0["peak_allocated_gib"],
               "peak_reserved_gib_load_and_warmup": m0["peak_reserved_gib"],
               "peak_allocated_gib_timed": m1["peak_allocated_gib"],
               "peak_reserved_gib_timed": m1["peak_reserved_gib"]},
    "phases_s": PHASES,
}
if RANK == 0:
    hist = trainer.state.log_history
    loss = {h["step"]: h["loss"] for h in hist if "loss" in h}
    trl_tokens = {h["step"]: h["num_tokens"] for h in hist if "num_tokens" in h}
    n_gpu = torch.cuda.device_count() if CUDA else 0
    try:
        nccl = torch.cuda.nccl.version() if CUDA else None
        nccl = ".".join(map(str, nccl)) if isinstance(nccl, tuple) else nccl
    except Exception as exc:  # recorded, not raised
        nccl = f"unavailable: {exc!r}"
    last = [loss[s] for s in range(TOTAL - 4, TOTAL + 1) if s in loss]
    result.update({
        "loss": {"step_1": loss.get(1), "last_step": loss.get(TOTAL),
                 "mean_last_5_steps": round(statistics.mean(last), 5) if last else None, "by_step": loss},
        "train_loss_mean_all_steps": out.training_loss,
        "trl_num_tokens_window": (trl_tokens[TOTAL] - trl_tokens[a.warmup_steps]
                                  if TOTAL in trl_tokens and a.warmup_steps in trl_tokens else None),
        "dataset": {"rows": len(rows), "sequences": need, "mean_tokens_per_sequence": round(statistics.mean(lengths), 1),
                    "max_tokens_per_sequence": max(lengths)},
        "trainable_params": sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
        "adapters_recast_fp32": recast, "base_loaded_in_4bit": bool(getattr(model, "is_loaded_in_4bit", False)),
        "env": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                "nccl": nccl, "backend": result["backend"], "world_size": WORLD,
                **{p: version(p) for p in ("transformers", "peft", "trl", "accelerate", "bitsandbytes", "datasets")},
                "visible_gpus": [torch.cuda.get_device_name(i) for i in range(n_gpu)],
                "compute_capability": [".".join(map(str, torch.cuda.get_device_capability(i))) for i in range(n_gpu)],
                "p2p_access": {f"{i}->{j}": torch.cuda.can_device_access_peer(i, j)
                               for i in range(n_gpu) for j in range(n_gpu) if i != j} or None,
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                "nccl_env": {k: v for k, v in os.environ.items() if k.startswith("NCCL_")}},
        "log_history": hist,
    })
with open(os.path.join(a.out, f"rank{RANK}.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, indent=1)
log(f"timed {a.timed_steps} steps in {result['window_s']:.2f} s, step p50 "
    f"{statistics.median(result['step_times_s']):.3f} s, tokens {result['tokens_window']['non_padding']}")
barrier()
if dist.is_available() and dist.is_initialized():
    dist.destroy_process_group()
'''

HELPERS = r"""import numpy as np

DDP_SCRIPT = <<SCRIPT>>
SCRIPT_PATH = os.path.join(WORK_DIR, "ddp_bench.py")
with open(SCRIPT_PATH, "w", encoding="utf-8") as f:
    f.write(DDP_SCRIPT)


def tail(path, n=60):
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""


class GpuMem:
    # Polls nvidia-smi; peak memory.used per GPU (MiB) while the block runs.

    def __init__(self, every=0.5):
        self.peak, self._stop = {}, threading.Event()
        self._t = threading.Thread(target=self._loop, args=(every,), daemon=True)

    @staticmethod
    def read():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=30).stdout
            return {int(a): int(b) for a, b in (line.split(",") for line in out.strip().splitlines())}
        except (OSError, ValueError, subprocess.SubprocessError):
            return {}

    def _loop(self, every):
        while not self._stop.is_set():
            for i, v in self.read().items():
                self.peak[i] = max(self.peak.get(i, 0), v)
            self._stop.wait(every)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(5)


def run_process(cmd, env, log_path, timeout):
    # Runs cmd with output to log_path; prints the log's last line every 2 minutes; kills the whole process group on
    # timeout, so no rank is left holding a GPU.
    print("$", " ".join(cmd)[:400], flush=True)
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                **({"start_new_session": True} if os.name == "posix" else {}))
        t0 = last = time.time()
        while proc.poll() is None:
            if time.time() - t0 > timeout:
                os.killpg(proc.pid, signal.SIGKILL) if os.name == "posix" else proc.kill()
                proc.wait(60)
                raise TimeoutError(f"no result after {timeout} s")
            if time.time() - last > 120:
                lines = [x for x in tail(log_path, 5).splitlines() if x.strip()]
                print(f"  {time.time() - t0:.0f} s:", lines[-1][:200] if lines else "", flush=True)
                last = time.time()
            time.sleep(2)
    return proc.returncode


def parse_nccl(log_path):
    try:
        text = open(log_path, errors="replace").read()
    except OSError:
        return {}
    ver = re.findall(r"NCCL version (\S+)", text)
    keep = [line.strip()[:220] for line in text.splitlines() if "NCCL INFO" in line and
            re.search(r" via |P2P|SHM|NVLS|Using network|Connected all|comm 0x", line)]
    return {"version_from_log": ver[-1] if ver else None,
            "channel_transports": sorted(set(re.findall(r"Channel \d+/\d+ ?: .*? via (\S+)", text))),
            "p2p_disabled_or_unsupported": bool(re.search(r"P2P is disabled|P2P is not supported|NCCL_P2P_DISABLE",
                                                          text)),
            "sample_lines": keep[:40]}


def pct(xs, q):
    return round(float(np.percentile(xs, q)), 4)


def summarise(ranks, nproc):
    r0 = ranks[0]
    window = max(r["window_s"] for r in ranks)
    steps = r0["step_times_s"]
    seqs = TIMED_STEPS * MICRO_BATCH * GRAD_ACCUM * nproc
    tokens = sum(r["tokens_window"]["non_padding"] for r in ranks)
    padded = sum(r["tokens_window"]["padded"] for r in ranks)
    return {
        "global_batch_sequences": MICRO_BATCH * GRAD_ACCUM * nproc, "warmup_steps": WARMUP_STEPS,
        "timed_steps": TIMED_STEPS, "window_s": round(window, 3),
        "step_time_s": {"p50": pct(steps, 50), "p10": pct(steps, 10), "p90": pct(steps, 90),
                        "mean": round(float(np.mean(steps)), 4), "min": min(steps), "max": max(steps),
                        "timed_steps_rank0": steps, "warmup_steps_rank0": r0["warmup_step_times_s"]},
        "sequences_timed": seqs, "tokens_timed": tokens, "padded_tokens_timed": padded,
        "mean_tokens_per_sequence_timed": round(tokens / seqs, 1),
        "samples_per_s": round(seqs / window, 4), "tokens_per_s": round(tokens / window, 1),
        "padded_tokens_per_s": round(padded / window, 1),
        "samples_per_s_per_gpu": round(seqs / window / nproc, 4),
        "tokens_per_s_per_gpu": round(tokens / window / nproc, 1),
        "trl_num_tokens_timed": r0.get("trl_num_tokens_window"),
        "loss": r0["loss"], "train_loss_mean_all_steps": r0["train_loss_mean_all_steps"],
        "per_rank": [{"rank": r["rank"], "device": r["device"], "wrapped_model": r["wrapped_model"],
                      "window_s": r["window_s"],
                      "step_time_p50_s": pct(r["step_times_s"], 50), "tokens_timed": r["tokens_window"]["non_padding"],
                      **r["memory"]} for r in ranks],
        "dataset": r0["dataset"], "trainable_params": r0["trainable_params"],
        "adapters_recast_fp32": r0["adapters_recast_fp32"], "base_loaded_in_4bit": r0["base_loaded_in_4bit"],
        "phases_s_rank0": r0["phases_s"], "env": r0["env"],
        "trainer_log_rank0": r0["log_history"],
    }


NOTES = [
    "weak scaling: the same per-GPU micro-batch, gradient accumulation and maximum length in both runs, so one "
    "optimizer step is MICRO_BATCH x GRAD_ACCUM sequences per GPU and the 2-GPU run processes twice the sequences per step",
    "scaling efficiency = 2-GPU throughput / (2 x 1-GPU throughput); 1.0 is linear scaling",
    "timed window: from the end of the last warm-up step to the end of the last step, CUDA sync and a barrier across "
    "ranks at both ends; step time p50 is over the timed steps on rank 0",
    "tokens = non-padding tokens (attention mask) summed over ranks; padded tokens are what the GPUs computed",
    "the two runs train on different but equally sized cycles of the training rows, so tokens/s is the fairer "
    "throughput figure; sequences/s is exact because every step has the same number of sequences",
    "DDP all-reduces the LoRA gradients once per optimizer step (no_sync during accumulation); TRL's SFTTrainer also "
    "gathers token and accuracy metrics across ranks on every micro-batch, as it did in the main run",
    "loss is a sanity check only: the 2-GPU run takes the same number of optimizer steps with twice the batch",
    "one run per configuration, no repeats",
]


def write_results(status="partial"):
    results = {
        "what": "QLoRA training throughput for the Sales AI Copilot fine-tune: one GPU vs two GPUs with PyTorch DDP",
        "status": status, "smoke_run": SMOKE, "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "config": {"seed": SEED, "qlora": QLORA, "micro_batch_per_gpu": MICRO_BATCH, "grad_accum": GRAD_ACCUM,
                   "max_len": MAX_LEN, "learning_rate": LEARNING_RATE, "lr_schedule": "cosine, 5% warm-up",
                   "lora": LORA, "warmup_steps": WARMUP_STEPS, "timed_steps": TIMED_STEPS,
                   "precision": "fp16 autocast, 4-bit NF4 base, LoRA adapters in fp32" if not SMOKE else "fp32 (CPU)",
                   "gradient_checkpointing": True, "omp_num_threads_per_process": OMP_THREADS,
                   "global_batch_sequences": {"1gpu": MICRO_BATCH * GRAD_ACCUM, "2gpu_ddp": MICRO_BATCH * GRAD_ACCUM * 2},
                   "train_rows": N_TRAIN, "train_sha256": TRAIN_SHA256},
        "env": ENV, "interconnect": TOPO, "stages": STAGES, "scaling": SCALING, "seconds": TIMES, "notes": NOTES,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)


def run_stage(name, nproc):
    out, log_path = os.path.join(WORK_DIR, name), os.path.join(WORK_DIR, name + ".log")
    shutil.rmtree(out, ignore_errors=True)
    launcher = ([sys.executable] if nproc == 1 else
                [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes", "1",
                 "--nproc_per_node", str(nproc)])
    cmd = [*launcher, SCRIPT_PATH, "--train", TRAIN_PATH, "--out", out, "--model", MODEL_PATH,
           "--micro-batch", str(MICRO_BATCH), "--grad-accum", str(GRAD_ACCUM), "--max-len", str(MAX_LEN),
           "--warmup-steps", str(WARMUP_STEPS), "--timed-steps", str(TIMED_STEPS), "--lr", str(LEARNING_RATE),
           "--lora", json.dumps(LORA), "--qlora", str(int(QLORA)), "--seed", str(SEED), *(["--cpu"] if SMOKE else [])]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if SMOKE else ",".join(map(str, range(nproc))),
               OMP_NUM_THREADS=str(OMP_THREADS), TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
               NCCL_DEBUG="INFO", PYTHONUNBUFFERED="1")
    res = STAGES[name] = {"status": "started", "processes": nproc, "launcher": "python" if nproc == 1 else "torchrun",
                          "command": cmd, "log": log_path}
    write_results()
    t0 = time.time()
    try:
        with GpuMem() as mem:
            rc = run_process(cmd, env, log_path, STAGE_TIMEOUT_S)
        res["wall_s"] = round(time.time() - t0, 1)
        res["nvidia_smi_peak_mib"] = mem.peak
        if nproc > 1:
            res["nccl"] = parse_nccl(log_path)
        if rc:
            raise RuntimeError(f"exit code {rc}")
        ranks = []
        for r in range(nproc):
            with open(os.path.join(out, f"rank{r}.json"), encoding="utf-8") as f:
                ranks.append(json.load(f))
        res.update(summarise(ranks, nproc))
        if nproc > 1 and {r["wrapped_model"] for r in ranks} != {"DistributedDataParallel"}:
            raise RuntimeError(f"the model was not wrapped in DDP: {[r['wrapped_model'] for r in ranks]}")
        res["status"] = "ok"
        print(f"{name}: step p50 {res['step_time_s']['p50']} s, {res['samples_per_s']} sequences/s, "
              f"{res['tokens_per_s']} tokens/s, loss at step {WARMUP_STEPS + TIMED_STEPS} {res['loss']['last_step']}, "
              f"peak allocated GiB per rank {[r['peak_allocated_gib_timed'] for r in res['per_rank']]}")
    except Exception as exc:  # recorded, not raised: the results file keeps the failure and the log tail
        res["status"] = "failed"
        res["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        res["log_tail"] = tail(log_path, 80)
        print("FAILED", name, res["error"], "\n", res["log_tail"][-4000:])
    finally:
        res.setdefault("wall_s", round(time.time() - t0, 1))
        TIMES[f"stage_{name}_s"] = res["wall_s"]
        write_results()
    return res
"""

DOWNLOAD = r"""from huggingface_hub import snapshot_download

# Download once here, so the ranks read the same local copy (HF_HUB_OFFLINE=1 in the stages) and never race on it
if not SMOKE and not GPUS:
    raise RuntimeError("No GPU. Kaggle: Settings > Accelerator > GPU T4 x2.")
t0 = time.time()
MODEL_PATH = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
TIMES["download_model_s"] = round(time.time() - t0, 1)
print(MODEL_PATH, TIMES["download_model_s"], "s")
write_results()
"""

STAGE_1 = r"""S1 = run_stage("1gpu", 1)
"""

STAGE_2 = r"""if SMOKE or len(GPUS) >= 2:
    S2 = run_stage("2gpu_ddp", 2)
else:
    STAGES["2gpu_ddp"] = {"status": f"skipped: {len(GPUS)} GPU(s) in this session"}
    write_results()
    print(STAGES["2gpu_ddp"]["status"])
"""

SUMMARY = r"""s1, s2 = STAGES.get("1gpu", {}), STAGES.get("2gpu_ddp", {})
if s1.get("status") == "ok" and s2.get("status") == "ok":
    SCALING = {
        "definition": "2-GPU throughput / (2 x 1-GPU throughput), same per-GPU micro-batch, accumulation and length",
        "global_batch_sequences": {"1gpu": s1["global_batch_sequences"], "2gpu_ddp": s2["global_batch_sequences"]},
        "speedup_samples_per_s": round(s2["samples_per_s"] / s1["samples_per_s"], 3),
        "scaling_efficiency_samples": round(s2["samples_per_s"] / (2 * s1["samples_per_s"]), 3),
        "speedup_tokens_per_s": round(s2["tokens_per_s"] / s1["tokens_per_s"], 3),
        "scaling_efficiency_tokens": round(s2["tokens_per_s"] / (2 * s1["tokens_per_s"]), 3),
        "step_time_p50_ratio_2gpu_over_1gpu": round(s2["step_time_s"]["p50"] / s1["step_time_s"]["p50"], 3),
    }
else:
    SCALING = {"status": "not computed: a stage did not finish",
               "stages": {k: v.get("status") for k, v in STAGES.items()}}
TIMES["total_s"] = round(time.time() - T_START, 1)
write_results("complete")

cols = ("GPUs", "global batch", "step p50 s", "step p90 s", "seq/s", "tokens/s", "tokens/s/GPU", "peak alloc GiB",
        "peak smi MiB", "loss last")
print(f"{'stage':10}" + "".join(f"{c:>15}" for c in cols))
for name, s in STAGES.items():
    if s.get("status") != "ok":
        print(f"{name:10} {s.get('status')}: {s.get('error', '')[:150]}")
        continue
    vals = (s["processes"], s["global_batch_sequences"], s["step_time_s"]["p50"], s["step_time_s"]["p90"],
            s["samples_per_s"], s["tokens_per_s"], s["tokens_per_s_per_gpu"],
            "/".join(str(r["peak_allocated_gib_timed"]) for r in s["per_rank"]),
            "/".join(str(v) for v in s.get("nvidia_smi_peak_mib", {}).values()) or "-",
            round(s["loss"]["last_step"], 4))
    print(f"{name:10}" + "".join(f"{str(v):>15}" for v in vals))
print(json.dumps(SCALING, indent=1))
print("NCCL:", json.dumps({k: v for k, v in s2.get("nccl", {}).items() if k != "sample_lines"}),
      "| GPU0-GPU1 link:", TOPO.get("gpu0_gpu1_link"), "| NVLink:", TOPO.get("nvlink"),
      "| peer access:", s2.get("env", {}).get("p2p_access"))
print("saved", RESULTS_PATH, "| total minutes", round(TIMES["total_s"] / 60, 1))
"""


def build(data: Path = DATA, out: Path = OUT) -> Path:
    raw = (data / "train.jsonl").read_bytes()
    text = raw.decode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    blob = base64.b64encode(gzip.compress(raw, compresslevel=9, mtime=0)).decode("ascii")
    n_train = sum(1 for line in text.splitlines() if line.strip())
    cells = [
        _md(INTRO.format(model=MODEL[0], n_train=n_train, micro=MICRO_BATCH, accum=GRAD_ACCUM, max_len=MAX_LEN, r=16,
                         g1=MICRO_BATCH * GRAD_ACCUM, g2=MICRO_BATCH * GRAD_ACCUM * 2, warm=WARMUP_STEPS,
                         timed=TIMED_STEPS)),
        _code(fill(CONFIG, MODEL=MODEL, SMOKE_MODEL=SMOKE_MODEL, MICRO=MICRO_BATCH, ACCUM=GRAD_ACCUM, MAX_LEN=MAX_LEN,
                   WARMUP=WARMUP_STEPS, TIMED=TIMED_STEPS)),
        _md("## 1. Install the pinned training libraries (the preinstalled CUDA build of torch is used)"),
        _code(fill(INSTALL, PINS=PINS)),
        _md("## 2. Embedded training data, GPUs and interconnect"),
        _code(fill(DATA_ENV, BLOB=blob, SHA=sha)),
        _md(SCRIPT_INTRO),
        _code(fill(HELPERS, SCRIPT=DDP_SCRIPT)),
        _code(DOWNLOAD),
        _md("## 4. One GPU (one process)"),
        _code(STAGE_1),
        _md("## 5. Two GPUs, DistributedDataParallel (torchrun, one process per GPU)"),
        _code(STAGE_2),
        _md("## 6. Scaling\n\nScaling efficiency = 2-GPU throughput / (2 x 1-GPU throughput). `results_ddp.json` is in "
            "the output folder (Kaggle: the Output panel, `/kaggle/working/sales_llm_ddp`)."),
        _code(SUMMARY),
    ]
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "accelerator": "GPU",
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
        "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = hashlib.sha1(f"ddp{i}".encode()).hexdigest()[:8]
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB; train.jsonl blob {len(blob) / 1024:.0f} KiB, "
          f"{n_train} rows)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    build(a.data, a.out)
