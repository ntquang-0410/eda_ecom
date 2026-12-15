import subprocess
subprocess.Popen(
    ["uvicorn", "proxy:app", "--host", "0.0.0.0", "--port", "8000"],
    cwd="/content/vllm",
    stdout=open("/content/vllm/proxy_server.log", "ab"),
    stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL,
    start_new_session=True,
)
print("LAUNCHED")
