"""Local UI for paper-to-Alpha research and guarded BRAIN execution."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import streamlit as st

import ace_lib as ace

from pipeline.attachment_jobs import create_attachment_job
from pipeline.brain_auth import (
    PendingBrainBiometric,
    current_login as current_brain_login,
    finish_biometric,
    clear_login,
    login as brain_login,
)
from pipeline.dedup import CandidateCache
from pipeline.executor import BrainExecutor, ExecutionPolicy
from pipeline.live_guard import LiveExecutionDenied, require_live_confirmation
from pipeline.extract_paper import read_source
from pipeline.job_runner import process_job
from pipeline.map_to_brain import load_default_registry
from pipeline.schemas import AlphaCandidate
from pipeline.scheduler import SimulationBudget
from pipeline.structured_extract import build_extraction_prompt
from pipeline.ui_state import load_ui_state, save_ui_state


st.set_page_config(page_title="WorldQuant Paper-to-Alpha", layout="wide")
st.title("WorldQuant BRAIN — Paper-to-Alpha")
st.caption("Upload a paper, extract hypotheses, map them to BRAIN, and run a guarded simulation workflow.")

persisted_state = load_ui_state()
# A hard refresh creates a new Streamlit UI session, but the Python process
# may still hold a valid BRAIN HTTP session. Reattach that session here.
if "brain_login" not in st.session_state:
    retained_login = current_brain_login()
    if retained_login is not None:
        st.session_state["brain_login"] = retained_login
provider_options = ["openai", "mistral", "chatgpt_app"]
stored_provider = persisted_state.get("provider", "openai")
if stored_provider not in provider_options:
    stored_provider = "openai"
if "provider" not in st.session_state:
    st.session_state["provider"] = stored_provider
if "regions" not in st.session_state:
    st.session_state["regions"] = persisted_state.get("regions", ["USA"])
if "categories" not in st.session_state:
    st.session_state["categories"] = persisted_state.get("categories", [])
if "model" not in st.session_state:
    st.session_state["model"] = persisted_state.get("model", "")

with st.sidebar:
    provider = st.selectbox("Extraction provider", provider_options, key="provider")
    default_model = {
        "openai": "gpt-6.1-sol",
        "mistral": "mistral-large-latest",
        "chatgpt_app": "chatgpt-app-handoff",
    }[provider]
    if not st.session_state.get("model") or persisted_state.get("provider") != provider:
        st.session_state["model"] = default_model
    model = st.text_input("Model", key="model")
    if provider == "chatgpt_app":
        provider_api_key = ""
        st.info("No API key required. Prepare a handoff for this ChatGPT conversation, then paste its JSON response below.")
    else:
        provider_key_label = "OpenAI API key" if provider == "openai" else "Mistral API key"
        provider_api_key = st.text_input(provider_key_label, type="password")
        st.caption("Used only for this run. Leave blank to use the matching environment variable.")
    regions = st.multiselect("Regions", ["USA", "CHN", "EUR", "GLB", "JPN", "KOR", "ASI"], key="regions")
    categories = st.multiselect(
        "Categories",
        ["momentum", "reversal", "value", "quality", "volatility", "event", "alternative_data", "fundamental"],
        key="categories",
    )
    st.divider()
    st.subheader("WorldQuant BRAIN login")
    brain_email = st.text_input("BRAIN email", value="")
    brain_password = st.text_input("BRAIN password", type="password", value="")
    if st.button("Log in to WorldQuant"):
        try:
            st.session_state["brain_login"] = brain_login(brain_email, brain_password)
            st.session_state.pop("brain_biometric", None)
            st.success("Logged in for this app session. Password was not saved to disk.")
        except ace.BrainBiometricRequired as exc:
            st.session_state["brain_biometric"] = PendingBrainBiometric(
                session=exc.session,
                verification_url=exc.verification_url,
                email=brain_email.strip(),
            )
            st.warning("BRAIN requires biometric verification. Open the verification page, complete it, then finish login here.")
        except Exception as exc:
            st.session_state.pop("brain_login", None)
            clear_login()
            st.error(str(exc))
    biometric = st.session_state.get("brain_biometric")
    if biometric:
        st.link_button("Open biometric verification", biometric.verification_url)
        if st.button("I completed biometrics — finish login"):
            try:
                st.session_state["brain_login"] = finish_biometric(biometric)
                st.session_state.pop("brain_biometric", None)
                st.success("Logged in for this app session. Password was not saved to disk.")
            except Exception as exc:
                st.error(str(exc))
    if st.session_state.get("brain_login"):
        st.success(f"Connected as {st.session_state['brain_login'].email}")
        st.caption("This session is kept in memory and reused until WorldQuant expires it or the app restarts.")
    else:
        st.caption("If BRAIN requests biometrics, complete it in the browser and finish login here.")

save_ui_state(
    {
        "provider": provider,
        "model": model,
        "regions": regions,
        "categories": categories,
        "latest_result_path": persisted_state.get("latest_result_path", ""),
        "latest_job_dir": persisted_state.get("latest_job_dir", ""),
        "chatgpt_handoff_path": persisted_state.get("chatgpt_handoff_path", ""),
    }
)

uploaded = st.file_uploader("Upload a research paper", type=["pdf", "txt", "md", "markdown", "html", "htm"])

if uploaded and st.button("Extract and prepare dry-run", type="primary"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as temporary:
        temporary.write(uploaded.getvalue())
        temporary_path = Path(temporary.name)
    try:
        manifest_path = create_attachment_job(
            temporary_path,
            inbox="research/inbox",
            provider=provider,
            model=model,
            regions=regions or ["USA"],
            categories=categories,
        )
        if provider == "chatgpt_app":
            st.session_state.pop("latest_result", None)
            st.session_state.pop("execution_results", None)
            manifest_data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            paper_path = Path(manifest_data["attachment"])
            paper_text = read_source(paper_path)
            handoff_prompt = build_extraction_prompt(paper_text, paper_path)
            st.session_state["chatgpt_handoff"] = {
                "manifest_path": str(manifest_path),
                "prompt": handoff_prompt,
            }
            handoff_path = Path(manifest_path).parent / "chatgpt_handoff_prompt.txt"
            handoff_path.write_text(handoff_prompt, encoding="utf-8")
            persisted_state["chatgpt_handoff_path"] = str(handoff_path)
            persisted_state["latest_result_path"] = ""
            persisted_state["latest_job_dir"] = str(Path(manifest_path).parent)
            save_ui_state(persisted_state)
            st.info("Handoff prepared. Use the prompt below in this ChatGPT conversation, then paste the JSON response into the box further down.")
        else:
            st.session_state.pop("chatgpt_handoff", None)
            st.session_state.pop("execution_results", None)
            result = process_job(
                manifest_path,
                registry=load_default_registry(),
                provider_api_key=provider_api_key or None,
            )
            st.session_state["latest_result"] = result
            st.session_state["latest_job_dir"] = str(Path(manifest_path).parent)
            result_path = Path(manifest_path).parent / "dry_run.json"
            persisted_state["latest_result_path"] = str(result_path)
            persisted_state["latest_job_dir"] = str(Path(manifest_path).parent)
            persisted_state["chatgpt_handoff_path"] = ""
            save_ui_state(persisted_state)
    except Exception as exc:
        st.error(str(exc))
    finally:
        temporary_path.unlink(missing_ok=True)

handoff = st.session_state.get("chatgpt_handoff")
if not handoff and persisted_state.get("chatgpt_handoff_path"):
    saved_handoff_path = Path(persisted_state["chatgpt_handoff_path"])
    saved_manifest_path = saved_handoff_path.parent / "job.json"
    if saved_handoff_path.exists() and saved_manifest_path.exists():
        handoff = {
            "manifest_path": str(saved_manifest_path),
            "prompt": saved_handoff_path.read_text(encoding="utf-8"),
        }
        st.session_state["chatgpt_handoff"] = handoff
if handoff:
    st.divider()
    st.subheader("ChatGPT app handoff")
    st.code(handoff["prompt"], language="text")
    st.download_button(
        "Download ChatGPT handoff prompt",
        data=handoff["prompt"],
        file_name="chatgpt_extraction_prompt.txt",
        mime="text/plain",
    )
    chatgpt_json = st.text_area("Paste the JSON response from ChatGPT", height=260)
    if st.button("Continue pipeline from ChatGPT response", type="primary"):
        response_path = None
        try:
            if not chatgpt_json.strip():
                raise ValueError("Paste the structured JSON response before continuing.")
            with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".json", encoding="utf-8") as response_file:
                response_file.write(chatgpt_json)
                response_path = Path(response_file.name)
            result = process_job(
                handoff["manifest_path"],
                registry=load_default_registry(),
                structured_response_path=response_path,
            )
            st.session_state["latest_result"] = result
            st.session_state["latest_job_dir"] = str(Path(handoff["manifest_path"]).parent)
            st.session_state.pop("chatgpt_handoff", None)
            persisted_state["latest_result_path"] = str(Path(handoff["manifest_path"]).parent / "dry_run.json")
            persisted_state["latest_job_dir"] = str(Path(handoff["manifest_path"]).parent)
            persisted_state["chatgpt_handoff_path"] = ""
            save_ui_state(persisted_state)
            st.success(f"Completed ChatGPT handoff for job {result['job_id']}.")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))
        finally:
            if response_path:
                response_path.unlink(missing_ok=True)

result = st.session_state.get("latest_result")
if result is None and persisted_state.get("latest_result_path"):
    saved_result_path = Path(persisted_state["latest_result_path"])
    if saved_result_path.exists():
        try:
            result = json.loads(saved_result_path.read_text(encoding="utf-8"))
            st.session_state["latest_result"] = result
            st.session_state["latest_job_dir"] = str(saved_result_path.parent)
            st.info(f"Restored saved dry-run: {result.get('job_id', saved_result_path.parent.name)}")
        except (OSError, json.JSONDecodeError):
            result = None
if result:
    st.divider()
    st.subheader("Dry-run output")
    st.success(f"Prepared job {result['job_id']}")
    metric_columns = st.columns(3)
    metric_columns[0].metric("Hypotheses", len(result["paper"]["hypotheses"]))
    metric_columns[1].metric("Candidates", len(result["candidates"]))
    metric_columns[2].metric("Planned simulations", sum(item["action"] == "submit" for item in result["simulation_plan"]))
    st.subheader("Extracted hypotheses")
    st.json(result["paper"]["hypotheses"])
    st.subheader("Generated candidates")
    st.dataframe(result["candidates"], use_container_width=True)
    python_candidates = result.get("python_alpha_candidates") or [
        item for item in result["candidates"] if item.get("language") == "PYTHON"
    ]
    st.subheader("Python Alpha candidates")
    if python_candidates:
        st.caption("These are executable BRAIN Python Alpha baselines. Benchmark-dependent paper ideas are labeled as proxies in their provenance and code comments.")
        st.dataframe(
            [
                {
                    "candidate_id": item["candidate_id"],
                    "hypothesis_id": item["hypothesis_id"],
                    "region": item["region"],
                    "universe": item["universe"],
                    "delay": item["delay"],
                    "lookback": item["lookback"],
                    "category": item["category"],
                }
                for item in python_candidates
            ],
            use_container_width=True,
        )
        selected_python_id = st.selectbox(
            "Inspect Python Alpha code",
            [item["candidate_id"] for item in python_candidates],
        )
        selected_python = next(item for item in python_candidates if item["candidate_id"] == selected_python_id)
        st.code(selected_python["expression"], language="python")
        st.download_button(
            "Download Python Alpha candidates",
            data=json.dumps(python_candidates, indent=2, ensure_ascii=False),
            file_name="python_alpha_candidates.json",
            mime="application/json",
        )
    else:
        st.info("No Python Alpha candidates were generated for this job. Re-run the paper after updating the pipeline.")
    st.subheader("Simulation plan")
    st.dataframe(result["simulation_plan"], use_container_width=True)
    st.download_button(
        "Download dry-run JSON",
        data=json.dumps(result, indent=2, ensure_ascii=False),
        file_name="dry_run.json",
        mime="application/json",
    )
    st.divider()
    st.subheader("Live simulation gate")
    st.warning("Live submission sends simulations to WorldQuant and consumes quota. Review the dry-run first.")
    live_limit = st.number_input("Maximum live submissions", min_value=1, max_value=100, value=5, step=1)
    live_confirm = st.checkbox("I reviewed the dry-run and authorize these simulations to be submitted to BRAIN.")
    typed_confirm = st.text_input("Type SUBMIT LIVE to enable submission", type="password")
    if st.button("Submit selected simulations to BRAIN", type="secondary"):
        try:
            require_live_confirmation(live_flag=True, confirm_flag=live_confirm and typed_confirm == "SUBMIT LIVE")
            login_state = st.session_state.get("brain_login")
            if not login_state:
                raise RuntimeError("Log in to WorldQuant before submitting live simulations.")
            candidates = [AlphaCandidate(**{key: value for key, value in item.items() if key in AlphaCandidate.__dataclass_fields__}) for item in result["candidates"]]
            cache = CandidateCache(Path(st.session_state["latest_job_dir"]) / "candidates.json")
            executor = BrainExecutor(cache, ExecutionPolicy(dry_run=False, budget=SimulationBudget(max_submissions=int(live_limit))))
            execution_results = executor.run(candidates, session=login_state.session)
            st.session_state["execution_results"] = [item.__dict__ for item in execution_results]
            execution_path = Path(st.session_state["latest_job_dir"]) / "execution_results.json"
            execution_path.write_text(
                json.dumps(st.session_state["execution_results"], indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            st.success("Live execution completed or recorded per candidate. Review the results below.")
        except (LiveExecutionDenied, Exception) as exc:
            st.error(str(exc))

if not st.session_state.get("execution_results") and result is not None:
    saved_execution_path = Path(st.session_state.get("latest_job_dir", "")) / "execution_results.json"
    if saved_execution_path.exists():
        try:
            st.session_state["execution_results"] = json.loads(saved_execution_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass

if st.session_state.get("execution_results"):
    st.subheader("Live execution results")
    st.dataframe(st.session_state["execution_results"], use_container_width=True)
