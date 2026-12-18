import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "./notebooks/final_model")
SYSTEM_PROMPT = (
    "You are a concise Python coding assistant. "
    "Output only a single valid Python function inside a ```python code block. "
    "Do not include explanations or test assertions."
)

RUNNER_SCRIPT = r"""
import json, sys
from pathlib import Path
payload_path, result_path = sys.argv[1], sys.argv[2]
p = json.loads(Path(payload_path).read_text(encoding="utf-8"))
tests = p["tests"]
ns = {}
try:
    exec(p["code"], ns)
except BaseException as e:
    Path(result_path).write_text(json.dumps({"passed": 0, "total": len(tests), "error": str(e)}), encoding="utf-8")
    raise SystemExit(0)
passed, details = 0, []
for t in tests:
    try:
        exec(t, ns)
        passed += 1
        details.append({"test": t, "ok": True, "err": ""})
    except BaseException as e:
        details.append({"test": t, "ok": False, "err": f"{type(e).__name__}: {e}"})
Path(result_path).write_text(json.dumps({"passed": passed, "total": len(tests), "details": details}), encoding="utf-8")
"""

@st.cache_resource
def load_model(repo_id: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(repo_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        mdl = AutoModelForCausalLM.from_pretrained(repo_id, dtype=dtype).to(device)
    except TypeError:
        mdl = AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=dtype).to(device)
    mdl.eval()
    return mdl, tok, device

def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        for b in blocks:
            if "def " in b:
                return b.strip()
        return blocks[0].strip()
    return text.strip()

def run_tests(code: str, tests: list[str], timeout_s: float = 3.0):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "runner.py").write_text(RUNNER_SCRIPT, encoding="utf-8")
        (d / "payload.json").write_text(json.dumps({"code": code, "tests": tests}), encoding="utf-8")
        res_file = d / "result.json"
        try:
            subprocess.run(
                [sys.executable, "-I", str(d / "runner.py"), str(d / "payload.json"), str(res_file)],
                timeout=timeout_s,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            return {"passed": 0, "total": len(tests), "error": "Execution timed out", "details": []}
        if not res_file.exists():
            return {"passed": 0, "total": len(tests), "error": "Runner crashed", "details": []}
        return json.loads(res_file.read_text(encoding="utf-8"))

st.set_page_config(page_title="MBPP RL Python Generator", layout="centered")
st.title("Python Function Generator (GRPO-Trained LLM)")
st.caption(f"Loading the trained model from `{MODEL_ID}`")
st.info("Optional unit tests execute generated Python locally. Only run tests and generated code you trust.")

with st.sidebar:
    st.header("Generation Settings")
    max_new_tokens = st.slider("Max new tokens", 64, 512, 256, 32)
    temperature = st.slider("Temperature", 0.0, 1.2, 0.0, 0.1)
    enable_tests = st.checkbox("Run optional assert tests locally", value=True)

example = st.selectbox(
    "Quick example",
    [
        "Custom",
        "Largest number in a list",
        "Check palindrome",
        "Sum of even numbers",
    ],
)
presets = {
    "Custom": ("", "", ""),
    "Largest number in a list": (
        "Write a function that returns the largest number in a non-empty list.",
        "def max_number(nums):",
        "assert max_number([3, 9, 2]) == 9\nassert max_number([-5, -1, -9]) == -1",
    ),
    "Check palindrome": (
        "Write a function that returns True if a string is a palindrome (ignoring case and spaces).",
        "def is_palindrome(s):",
        "assert is_palindrome('Race car') == True\nassert is_palindrome('hello') == False",
    ),
    "Sum of even numbers": (
        "Write a function that returns the sum of all even integers in a list.",
        "def sum_evens(nums):",
        "assert sum_evens([1, 2, 3, 4, 6]) == 12\nassert sum_evens([1, 3, 5]) == 0",
    ),
}
p_desc, p_sig, p_tests = presets[example]

task = st.text_area("Function description", value=p_desc, height=90)
signature = st.text_input("Optional function signature", value=p_sig)
tests_raw = st.text_area("Optional unit tests (one assert per line)", value=p_tests, height=90)

if st.button("Generate Code", type="primary"):
    if not task.strip():
        st.warning("Please enter a function description.")
    else:
        with st.spinner("Loading model and generating..."):
            model, tok, device = load_model(MODEL_ID)
            user_msg = f"Task: {task.strip()}\n"
            if signature.strip():
                user_msg += f"Use this exact function signature:\n{signature.strip()}\n"
            user_msg += "Write the complete Python implementation."

            prompt_text = tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tok(prompt_text, return_tensors="pt").to(device)
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0.0,
                "pad_token_id": tok.pad_token_id,
                "eos_token_id": tok.eos_token_id,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature

            with torch.no_grad():
                out = model.generate(**inputs, **gen_kwargs)
            decoded = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            code = extract_code(decoded)

        st.subheader("Generated Code")
        st.code(code, language="python")

        tests = [line.strip() for line in tests_raw.splitlines() if line.strip()]
        if enable_tests and tests:
            st.subheader("Unit Test Result (Local Subprocess)")
            res = run_tests(code, tests)
            score = res["passed"] / res["total"] if res["total"] else 0.0
            st.metric("Reward (passed / total)", f"{res['passed']}/{res['total']} ({score:.2f})")
            if res.get("error"):
                st.error(res["error"])
            for d in res.get("details", []):
                st.write(("✅ " if d["ok"] else "❌ ") + f"`{d['test']}`" + (f" — {d['err']}" if d["err"] else ""))
