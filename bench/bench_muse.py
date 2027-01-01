"""Run the Muse retrieval workload on a fresh xInfer server and export Strata jobs.

Run before any other requests. Read the server's prefill and decode metrics for
each length. Discard repetition zero and take the median of the other three.
Feed the job file to strata-glimmer --jobs after stopping xInfer.
"""

import argparse
import json
import random
import urllib.request
from pathlib import Path

# Manifest rows and trailing audit marks for the Muse Glimmer 1.5 chat template.
CASES = {1024: (74, 11), 4096: (353, 14), 8192: (725, 18), 15872: (1388, 16)}


def manifest(rows, marks):
    rng = random.Random(548)
    entries = []
    for i in range(1, rows + 1):
        color = rng.choice("blue orange brown yellow green gray red".split())
        city = rng.choice("Rome Paris Sydney Berlin London Boston Denver".split())
        entries.append(f"Box {i} holds {rng.randint(2, 97)} {color} books for {city}.")
    return (
        "Warehouse manifest\n"
        + "\n".join(entries)
        + "\nAudit marks:"
        + " x" * marks
        + "\nOne special box labelled DELTA holds 17 red books and 25 blue books for Oslo."
        + "\nAnswer from the DELTA box only. Which city is its destination and how many books "
        + 'does it hold in total? Reply in the format "City, number".'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--jobs", type=Path, default=Path("muse-jobs.jsonl"))
    args = parser.parse_args()

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(route, payload):
        request = urllib.request.Request(
            args.url.rstrip("/") + route,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(request, timeout=600) as response:
            return json.load(response)

    with opener.open(args.url.rstrip("/") + "/v1/models", timeout=30) as response:
        model = json.load(response)["data"][0]["id"]

    def complete(messages, limit):
        return post(
            "/v1/chat/completions",
            dict(model=model, messages=messages, temperature=0, max_tokens=limit, stream=False),
        )

    complete([{"role": "user", "content": "What is 17 + 25? Give only the number."}], 300)
    with args.jobs.open("w") as jobs:
        for size, (rows, marks) in CASES.items():
            messages = [{"role": "user", "content": manifest(rows, marks)}]
            ids = post("/tokenize", {"messages": messages})["tokens"]
            if len(ids) != size:
                raise ValueError(f"Expected {size} prompt tokens, got {len(ids)}. Check the template.")
            for rep in range(4):
                name = f"{size}_{rep}"
                job = dict(id=name, gen=512, prompt_ids=ids, tf=0)
                print(json.dumps(job), file=jobs, flush=True)
                result = complete(messages, job["gen"])
                answer = result["choices"][0]["message"]["content"]
                usage = result["usage"]
                print(name, usage["completion_tokens"], answer, flush=True)
                if usage["prompt_tokens"] != size or answer.strip() != "Oslo, 42":
                    raise ValueError(f"{name} failed the prompt length or final answer check")


if __name__ == "__main__":
    main()
