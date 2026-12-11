import bench_irrigation as B
for m in ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]:
    try:
        print(m, B.chat_anthropic(m, "Reply with one word.", [{"role": "user", "content": "Say ok"}], max_tokens=20))
    except Exception as e:
        import requests
        print(m, "ERR", e, getattr(getattr(e, "response", None), "text", "")[:300])
