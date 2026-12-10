import requests, time, subprocess, sys, re
def free():
    m=re.search(r"free percentage: (\d+)%", subprocess.run(["memory_pressure"],capture_output=True,text=True).stdout); return m.group(1)
for model in sys.argv[1:]:
    body={"model":model,"stream":False,"think":False,"keep_alive":"5m","options":{"temperature":0,"num_ctx":8192,"num_predict":300},
          "messages":[{"role":"user","content":"Write a 250-word explanation of how UPI payments work in India."}]}
    for i in range(2):
        r=requests.post("http://localhost:11434/api/chat",json=body,timeout=600).json()
        print(f"{model} run{i}: load {r['load_duration']/1e9:.1f}s | prompt {r['prompt_eval_count']} tok @ {r['prompt_eval_count']/(r['prompt_eval_duration']/1e9):.0f} tok/s | gen {r['eval_count']} tok @ {r['eval_count']/(r['eval_duration']/1e9):.1f} tok/s")
    print(subprocess.run(["ollama","ps"],capture_output=True,text=True).stdout.strip().splitlines()[-1], "| sys free", free()+"%")
    requests.post("http://localhost:11434/api/generate",json={"model":model,"keep_alive":0}); time.sleep(3)
