
"""Check that the process-pool replay rebuild (ROBOHARNESS_REPLAY_PROCS) produces exactly the rows the thread-pool rebuild does.

CPU only, no Ray, no GPU. For N recorded episodes (roboharness_rl.rl.episode_rows output, e.g. <run dir>/rows_s<k>):
  1. thread path  : the builder in the main process, rows rebuilt concurrently in a thread pool (what the agent loop did);
  2. process path : roboharness_rl.rl.replay_agent_loop._proc_init/_proc_build in a spawned process pool;
and compares, row by row: prompt ids (thread vs process vs the ids recorded at rollout) and the decoded images
(pixel-exact). Prints the mismatch counts and the wall time of both paths.

usage (verl venv, PYTHONPATH on the checkout under test):
  PYTHONPATH=$W:$W/third_party/verl/src python replay_rebuild_check.py --model <merged SFT model> \
      --rows <run dir>/rows_s<k> --episodes 6 --procs 16 --max-pixels 81920 --min-pixels 65536
"""
import argparse
import concurrent.futures
import glob
import io
import json
import multiprocessing
import os
import sys
import time

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from roboharness_rl.rl import replay_agent_loop as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", required=True, help="rows_s<k> directory (<task>__s<seed>/*.json)")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8, help="thread-pool concurrency of the reference path (ROW_CONCURRENCY)")
    ap.add_argument("--max-pixels", type=int, default=81920)
    ap.add_argument("--min-pixels", type=int, default=65536)
    ap.add_argument("--chat-kwargs", default='{"enable_thinking": false}', help="data.apply_chat_template_kwargs as JSON (train_rl_replay.sh: enable_thinking=False)")
    ap.add_argument("--longest-first", action="store_true", help="pick the episodes with the most rows (the stragglers)")
    ap.add_argument("--skip-thread", action="store_true", help="only time the process path (reference = recorded ids)")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.rows, "*", "*.json")))
    eps = [json.load(open(f)) for f in files]
    if a.longest_first:
        eps.sort(key=lambda e: -len(e["rows"]))
    eps = eps[: a.episodes]
    rows = [r for e in eps for r in e["rows"]]
    print(f"{len(eps)} episodes, {len(rows)} rows, model {a.model}", flush=True)

    from transformers import AutoConfig
    from verl.utils.tokenizer import hf_processor, hf_tokenizer
    from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder
    mm_kw = {"size": {"longest_edge": a.max_pixels, "shortest_edge": a.min_pixels}}
    ct_kw = json.loads(a.chat_kwargs)
    print("chat_template_kwargs", ct_kw, "mm_processor_kwargs", mm_kw, flush=True)
    hf_model_type = AutoConfig.from_pretrained(a.model, trust_remote_code=False).model_type


    t0 = time.time()
    pool = concurrent.futures.ProcessPoolExecutor(
        max_workers=a.procs, mp_context=multiprocessing.get_context("spawn"), initializer=R._proc_init,
        initargs=(a.model, False, hf_model_type, ct_kw, mm_kw))
    futs = [pool.submit(R._proc_build, r["request_path"]) for r in rows]
    proc_out = [f.result() for f in futs]
    t_proc = time.time() - t0
    pool.shutdown()
    print(f"process path ({a.procs} procs, incl. start-up): {t_proc:.1f} s", flush=True)

    rec_mismatch = sum(list(o[0]) != list(r["prompt_token_ids"]) for o, r in zip(proc_out, rows))
    print(f"process vs recorded prompt ids: {rec_mismatch} mismatches of {len(rows)}", flush=True)

    if a.skip_thread:
        return


    tok = hf_tokenizer(a.model, trust_remote_code=False)
    proc = hf_processor(a.model, trust_remote_code=False)
    builder = create_continuous_token_builder(tok, hf_model_type=hf_model_type, chat_template_kwargs=ct_kw,
                                              mm_processor_kwargs=mm_kw, processor=proc)

    def thread_build(row):
        req = R._load_json(row["request_path"])
        msgs = R._vllm_tool_call_order(R._to_verl_messages(req["messages"]))
        images = [p["image"] for m in msgs if isinstance(m.get("content"), list)
                  for p in m["content"] if p.get("type") == "image"]
        ids = builder.build_initial_tokens(msgs, tools=R._vllm_tool_order(req.get("tools")), images=images or None,
                                           mm_inputs_out={})
        return list(ids), images

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(a.threads) as ex:
        thr_out = list(ex.map(thread_build, rows))
    t_thr = time.time() - t0
    print(f"thread path ({a.threads} threads): {t_thr:.1f} s  -> speed-up x{t_thr / max(t_proc, 1e-9):.1f}", flush=True)

    id_mismatch = img_mismatch = 0
    for (p_ids, jpegs), (t_ids, t_imgs) in zip(proc_out, thr_out):
        if list(p_ids) != list(t_ids):
            id_mismatch += 1
        p_imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in jpegs]
        if len(p_imgs) != len(t_imgs) or any(x.size != y.size or x.tobytes() != y.tobytes() for x, y in zip(p_imgs, t_imgs)):
            img_mismatch += 1
    thr_rec = sum(list(o[0]) != list(r["prompt_token_ids"]) for o, r in zip(thr_out, rows))
    print(f"thread vs recorded prompt ids: {thr_rec} mismatches; process vs thread: ids {id_mismatch}, images {img_mismatch} "
          f"(of {len(rows)} rows)", flush=True)
    print("RESULT", "PASS" if (id_mismatch == 0 and img_mismatch == 0 and rec_mismatch == thr_rec) else "FAIL")


if __name__ == "__main__":
    main()
