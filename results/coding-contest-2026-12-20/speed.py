import json, sys, urllib.request as u
P = ["Write a Python class for a thread-safe bounded queue with put, get and timeouts, with docstrings.",
     "Write a Python script that reads a CSV of sales (date, product, amount) and prints monthly totals per product as a table.",
     "Explain, with a short Python example, how asyncio.gather differs from asyncio.wait.",
     "Write a Python function that finds all anagram groups in a list of 100,000 words efficiently, and explain its complexity."]
tot_n = tot_t = 0
for q in P:
    b = {"messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False}}
    d = json.load(u.urlopen(u.Request("http://127.0.0.1:8395/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
    t = d["timings"]; tot_n += t["predicted_n"]; tot_t += t["predicted_ms"] / 1000
print(sys.argv[1], f"{tot_n / tot_t:.1f}")
