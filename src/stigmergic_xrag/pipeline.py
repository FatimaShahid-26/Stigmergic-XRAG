"""Orchestration for the frozen Stigmergic-XRAG exploratory study.

The historical algorithms share one explicit experiment namespace to retain
notebook semantics (including changing fitness weights). There is no notebook
execution, implicit API call, source-project mutation, or unsafe checkpoint
unpickling in the cache-first reporting path.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances
from tqdm.auto import tqdm

try:
    from IPython.display import display
except ImportError:
    def display(value):
        print(value)

PACKAGE_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = PACKAGE_DIR.parents[1]
STAGE_DIR = PACKAGE_DIR / "stages"

ORIGINAL_FEATURES = [
    "total_funding", "funding_rounds", "company_age", "funding_velocity",
    "milestones", "milestone_velocity", "relationships", "relationship_density",
]
FUNDING_FEATURES = [
    "total_funding", "funding_rounds", "company_age", "funding_velocity",
    "unique_investors", "average_round_size", "investor_density", "time_since_last_funding",
]
METADATA_COLUMNS = ["company_id", "prediction_date", "outcome_date", "outcome_deadline", "label"]
ORIGINAL_METHODS = ["ZeroShot", "Top10", "Random10", "Greedy", "MMR", "RandomSearch", "ACO_NoPheromone", "ACO"]
REVISED_METHODS = [
    "ZeroShot", "Original_Top10", "Original_ACO", "Expanded_Top10", "Expanded_Original_ACO",
    "Tuned_ACO", "Revised_Greedy", "Revised_ACO_NoPheromone", "Revised_ACO",
]


def read_jsonl(path: Path) -> list[dict]:
    """Read append-only cache; tolerate blank lines, fail loudly on corruption."""
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed cache record at {path}:{line_number}; preserve the original and inspect before proceeding") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Non-object cache record at {path}:{line_number}")
            records.append(record)
    return records


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ResearchPipeline:
    """Run the frozen study in a new output directory, using explicit stages.

    `source_project` is the user's existing Stigmergic-XRAG directory.
    `output_project` is a distinct workspace. Use the same output workspace to
    resume inference; use a fresh instance for a different analysis mode.
    """

    def __init__(self, source_project, output_project, *, config_path=None):
        self.source = Path(source_project).expanduser().resolve()
        self.output = Path(output_project).expanduser().resolve()
        if not self.source.is_dir():
            raise FileNotFoundError(f"Original project directory not found: {self.source}")
        if self.source == self.output or self.output in self.source.parents:
            raise ValueError("Output must be a separate directory, not the original project or its parent.")
        # Permit a dedicated subdirectory but forbid output inside an existing input/artifact tree.
        for folder in ("data", "results", "models", "configs"):
            protected = self.source / folder
            if self.output == protected or protected in self.output.parents:
                raise ValueError(f"Choose output outside original {folder}/ tree.")
        self.config = json.loads(Path(config_path or BUNDLE_DIR / "configs/research.json").read_text())
        canonical = json.loads((BUNDLE_DIR / "configs/research.json").read_text())
        require(self.config == canonical, "This bundle reproduces a frozen experiment. Changing the configuration requires a separately versioned experiment.")
        self.output.mkdir(parents=True, exist_ok=True)
        self.history: list[dict] = []
        self.inputs: dict[str, str] = {}
        self.mode = None
        self._report_prepared = False
        self._finished = False
        self.state = self._new_state()

    def _new_state(self):
        cfg = self.config
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        paths = {
            "PROJECT_DIR": self.output,
            "FEATURE_DIR": self.output / "data/processed/primary_2013",
            "CONFIG_DIR": self.output / "configs",
            "AUDIT_DIR": self.output / "results/audit/primary_2013",
            "OPTIMIZATION_DIR": self.output / "results/optimization",
            "LLM_RESULTS_DIR": self.output / "results/llm",
            "INTERIM_DIR": self.output / "results/llm/interim_evaluation",
            "RETRIEVAL_DIR": self.output / "results/retrieval",
            "DEVELOPMENT_DIR": self.output / "results/development",
            "REVISED_DIR": self.output / "results/revised_evaluation",
            "NTDS_DIR": self.source / "data/raw/crunchbase2013_ntds",
        }
        for key, path in paths.items():
            if key != "NTDS_DIR":
                path.mkdir(parents=True, exist_ok=True)
        state = dict(
            __name__="stigmergic_xrag.experiment_state", np=np, pd=pd, plt=plt,
            Path=Path, json=json, hashlib=hashlib, time=time, random=random,
            os=os, warnings=warnings, display=display, tqdm=tqdm,
            datetime=datetime, timezone=timezone, euclidean_distances=euclidean_distances,
            SEED=cfg["seed"], CANDIDATE_K=cfg["candidate_k"], CONTEXT_K=cfg["context_k"],
            N_INTERIM=cfg["expected_companies"],
            ORIGINAL_FEATURES=list(ORIGINAL_FEATURES), FUNDING_FEATURES=list(FUNDING_FEATURES),
            METADATA_COLUMNS=list(METADATA_COLUMNS), LLM_METHODS=list(ORIGINAL_METHODS),
            REVISED_LLM_METHODS=list(REVISED_METHODS), REUSED_METHODS=list(REVISED_METHODS[:3]),
            NEW_METHODS=list(REVISED_METHODS[3:]),
            FITNESS_WEIGHTS=cfg["fitness_weights"].copy(),
            ORIGINAL_FITNESS_WEIGHTS=cfg["fitness_weights"].copy(),
            ACO_CONFIG=cfg["original_aco"].copy(),
            FROZEN_SEARCH_CONFIG=cfg["tuned_aco"].copy(),
            FINAL_TUNED_ACO_CONFIG=cfg["tuned_aco"].copy(),
            LLM_MODEL=cfg["llm_model"], LLM_BASE_URL=cfg["llm_base_url"],
            LLM_TEMPERATURE=cfg["llm_temperature"], LLM_MAX_TOKENS=cfg["llm_max_tokens"],
            **paths,
        )
        (paths["CONFIG_DIR"] / "frozen_pipeline_config.json").write_text(json.dumps(cfg, indent=2))
        return state

    def _source_file(self, relative):
        path = self.source / relative
        if not path.is_file():
            raise FileNotFoundError(f"Required saved artifact missing: {path}\nUse the original Google Drive project with saved outputs; the notebook alone does not contain the full data/cache.")
        self.inputs[str(relative)] = file_sha256(path)
        return path

    def _read_csv(self, relative):
        return pd.read_csv(self._source_file(relative))

    def _run(self, name):
        """Execute a packaged, reviewed stage script in the experiment state."""
        path = STAGE_DIR / f"{name}.py"
        if not path.is_file() or name.startswith("_") or Path(name).name != name:
            raise ValueError(f"Unknown stage: {name}")
        start = time.perf_counter()
        record = {"stage": name, "status": "running", "started_utc": datetime.now(timezone.utc).isoformat()}
        self.history.append(record)
        print(f"\n{'=' * 12} {name} {'=' * 12}")
        try:
            # Static source files packaged with the pipeline, never user notebook cells.
            exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), self.state)
            record["status"] = "completed"
        except BaseException as exc:
            record.update(status="failed", error_type=type(exc).__name__)
            raise
        finally:
            record["seconds"] = round(time.perf_counter() - start, 3)
            self._write_run_manifest()

    def _write_run_manifest(self):
        manifest = {
            "source_project": str(self.source), "output_project": str(self.output),
            "mode": self.mode, "evaluation_status": "exploratory",
            "source_artifacts_sha256": self.inputs, "stages": self.history,
            "live_inference_enabled": getattr(self, "_live_enabled", False),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__},
        }
        import sklearn, scipy, matplotlib, sys
        manifest["versions"].update(python=sys.version.split()[0], scikit_learn=sklearn.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__)
        (self.output / "run_manifest.json").write_text(json.dumps(manifest, indent=2))

    def _load_original_artifacts(self):
        s = self.state
        s["original_df"] = self._read_csv("data/processed/primary_2013/original_features_raw.csv")
        s["quality_df"] = self._read_csv("data/processed/primary_2013/feature_quality_indicators.csv")
        s["quality_lookup"] = s["quality_df"].set_index("company_id")
        s["label_lookup"] = s["original_df"].set_index("company_id")["label"]
        s["candidates_df"] = self._read_csv("results/retrieval/top50_candidates.csv")
        s["optimization_results"] = self._read_csv("results/optimization/optimization_results.csv")
        s["selected_contexts"] = self._read_csv("results/optimization/selected_contexts.csv")
        s["baseline_predictions_df"] = self._read_csv("results/baselines/all_baseline_predictions.csv")
        s["complete_query_ids"] = json.loads(self._source_file("results/llm/interim_evaluation/interim_query_ids.json").read_text())
        s["REVISED_EVALUATION_IDS"] = sorted(s["complete_query_ids"])
        require(len(s["original_df"]) == 1654 and s["original_df"]["company_id"].is_unique, "Unexpected frozen feature population")
        require(s["quality_lookup"].index.is_unique and set(s["quality_lookup"].index) == set(s["label_lookup"].index), "Feature/quality populations differ")
        require(len(s["candidates_df"]) == 20350, "Unexpected original candidate count")
        original_candidates = s["candidates_df"]
        require(original_candidates.groupby("query_id").size().eq(50).all(), "Original Top-50 counts changed")
        require(not original_candidates.duplicated(["query_id", "candidate_id"]).any(), "Duplicate original candidate")
        require(original_candidates["query_id"].ne(original_candidates["candidate_id"]).all(), "Original self-retrieval detected")
        qdate = pd.to_datetime(original_candidates["query_prediction_date"], errors="raise")
        require((pd.to_datetime(original_candidates["candidate_outcome_date"], errors="raise") < qdate).all(), "Original outcome-date restriction failed")
        require((pd.to_datetime(original_candidates["candidate_outcome_deadline"], errors="raise") < qdate).all(), "Original maturity restriction failed")
        require(len(s["optimization_results"]) == 2849 and len(s["selected_contexts"]) == 28490, "Original context artifacts are incomplete")
        require(len(s["baseline_predictions_df"]) == 21978, "Unexpected ML baseline population")
        require(len(set(s["complete_query_ids"])) == 58, "Expected the frozen 58-company exploratory cohort")
        historical = s["candidates_df"][["candidate_id", "candidate_label"]].drop_duplicates().rename(columns={"candidate_id":"company_id", "candidate_label":"label"}).reset_index(drop=True)
        require(len(historical) == 239 and historical["company_id"].is_unique, "Unexpected original historical population")
        require(np.array_equal(historical["company_id"].map(s["label_lookup"]).to_numpy(), historical["label"].to_numpy()), "Historical labels differ from feature artifact")
        s["retrieval_train_metadata"] = historical
        s["train_ids"] = set(historical["company_id"])
        s["test_ids"] = set(s["candidates_df"]["query_id"])
        require(len(s["test_ids"]) == 407 and s["train_ids"].isdisjoint(s["test_ids"]), "Unexpected original split")
        require(set(s["REVISED_EVALUATION_IDS"]).issubset(s["test_ids"]), "Evaluation cohort outside original test set")
        require(s["label_lookup"].loc[s["REVISED_EVALUATION_IDS"]].value_counts().to_dict() == {0: 33, 1: 25}, "Evaluation labels differ from frozen population")
        # Audit original context membership, temporal eligibility, and uniqueness.
        context = s["selected_contexts"]
        require(context.groupby(["query_id", "method"]).size().eq(10).all(), "Incorrect original context sizes")
        require(not context.duplicated(["query_id", "method", "candidate_id"]).any(), "Duplicate original peers")
        membership = context.merge(s["candidates_df"][["query_id", "candidate_id"]].drop_duplicates(), on=["query_id", "candidate_id"], how="left", indicator=True)
        require(membership["_merge"].eq("both").all(), "Original context outside Top-50 pool")
        s["ORIGINAL_CACHE_PATH_V2"] = self._source_file("results/llm/llm_response_cache_v2.jsonl")
        s["cache_records"] = read_jsonl(s["ORIGINAL_CACHE_PATH_V2"])
        s["cache_audit_df"] = pd.DataFrame(s["cache_records"])
        self._run("evaluation_function")
        self._run("evidence_serialization")
        require(hashlib.sha256(s["SYSTEM_PROMPT"].encode()).hexdigest() == self.config["prompt_sha256"], "System prompt changed")
        self._run("original_contexts")
        self._run("original_cache_verification")
        # Reconstruct paired rows from validated JSON, rather than parsing citation-list strings from CSV.
        cache = {(r["query_id"],r["method"]):r for r in s["cache_records"] if r.get("status") == "success"}
        rows = [cache[(q,m)].copy() for q in s["REVISED_EVALUATION_IDS"] for m in ORIGINAL_METHODS]
        paired = pd.DataFrame(rows)
        paired["actual_label"] = paired["query_id"].map(s["label_lookup"]).astype(int)
        saved = self._read_csv("results/llm/interim_evaluation/interim_paired_predictions.csv")
        check = paired.merge(saved[["query_id","method","prediction","actual_label","cache_key"]],on=["query_id","method"],validate="one_to_one",suffixes=("_validated","_saved"))
        require(len(check) == len(saved) == 464, "Original paired population changed")
        for field in ("prediction", "actual_label", "cache_key"):
            require(check[f"{field}_validated"].eq(check[f"{field}_saved"]).all(), f"Original paired {field} mismatch")
        s["paired_llm_results"] = paired
        print("PASS: saved core artifacts and 464 original paired predictions validated.")

    def _validate_revised_contexts(self):
        s = self.state
        frame = s["revised_selected_contexts"]
        require(len(frame) == 3480, "Expected 3480 revised evidence rows")
        require(not frame.duplicated(["query_id", "method", "candidate_id"]).any(), "Duplicate revised evidence")
        require(not frame.duplicated(["query_id", "method", "context_position"]).any(), "Duplicate context positions")
        require(set(frame["method"]) == set(s["NEW_METHODS"]), "Unexpected revised method names")
        require(set(frame["query_id"]) == set(s["REVISED_EVALUATION_IDS"]), "Unexpected revised query population")
        require(frame.groupby(["query_id", "method"])["context_position"].apply(lambda p: sorted(p.tolist()) == list(range(1,11))).all(), "Non-consecutive context positions")
        candidates = s["revised_candidates_df"]
        pools = {m: "Revised_Predictive" if m.startswith("Revised_") else "Expanded_Euclidean" for m in s["NEW_METHODS"]}
        joined = frame.assign(pool=frame["method"].map(pools)).merge(candidates[["query_id","pool","candidate_id","candidate_rank"]], on=["query_id","pool","candidate_id","candidate_rank"], how="left",indicator=True,validate="many_to_one")
        require(joined["_merge"].eq("both").all(), "Revised context outside its declared ranked candidate pool")
        self._run("context_integrity")

    def prepare(self, *, rebuild_contexts=False):
        """Load and validate saved data, build exact prompts, prepare a cache.

        No API calls. Set rebuild_contexts=True to rerun only the expanded
        retrieval/ACO step, then compare to the saved frozen context manifest.
        """
        if self._report_prepared:
            if rebuild_contexts:
                raise RuntimeError("Create a fresh ResearchPipeline for a context rebuild")
            return self
        self.mode = "rebuild_contexts" if rebuild_contexts else "report"
        self._load_original_artifacts()
        s = self.state
        self._run("freeze_architecture")
        self._run("expanded_population")
        if rebuild_contexts:
            self._run("development_algorithms")
            self._run("revised_context_generation")
            # Refuse to mix old LLM responses with changed evidence.
            original = self._read_csv("results/revised_evaluation/revised_selected_contexts.csv")
            fields = ["query_id","method","context_position","candidate_id","candidate_label","candidate_rank"]
            a = original[fields].sort_values(fields[:3]).reset_index(drop=True)
            b = s["revised_selected_contexts"][fields].sort_values(fields[:3]).reset_index(drop=True)
            pd.testing.assert_frame_equal(a,b,check_dtype=False)
            print("PASS: rebuilt ordered context selections match the frozen saved contexts.")
        else:
            s["revised_selected_contexts"] = self._read_csv("results/revised_evaluation/revised_selected_contexts.csv")
            s["revised_candidates_df"] = self._read_csv("results/revised_evaluation/revised_candidates.csv")
            s["revised_optimization_df"] = self._read_csv("results/revised_evaluation/revised_optimization_results.csv")
            for name, key in (("revised_selected_contexts", "revised_selected_contexts"), ("revised_candidates", "revised_candidates_df"), ("revised_optimization_results", "revised_optimization_df")):
                s[key].to_csv(s["REVISED_DIR"] / f"{name}.csv", index=False)
        self._validate_revised_contexts()
        self._run("context_audit")
        self._run("revised_messages")
        frozen_manifest = self.source / "results/revised_evaluation/revised_request_manifest.jsonl"
        if frozen_manifest.exists():
            original = pd.DataFrame(read_jsonl(self._source_file("results/revised_evaluation/revised_request_manifest.jsonl")))
            fields = ["query_id", "method", "cache_key", "message_hash"]
            a = original[fields].sort_values(fields[:2]).reset_index(drop=True)
            b = s["revised_request_df"][fields].sort_values(fields[:2]).reset_index(drop=True)
            pd.testing.assert_frame_equal(a,b,check_dtype=False)
            print("PASS: all 348 reconstructed request hashes match saved manifest.")
        # Separate cache file; original source remains untouched. Preserve failed attempts too.
        target = s["REVISED_DIR"] / "revised_llm_response_cache_v2.jsonl"
        source_cache = self.source / "results/revised_evaluation/revised_llm_response_cache_v2.jsonl"
        if not target.exists() and source_cache.exists():
            shutil.copy2(self._source_file("results/revised_evaluation/revised_llm_response_cache_v2.jsonl"), target)
        s["CACHE_PATH_V2"] = target
        s["response_cache_v2"] = {}
        valid = set(s["revised_request_df"]["cache_key"])
        if target.exists():
            for record in read_jsonl(target):
                if record.get("status") != "success":
                    continue
                key = record["cache_key"]
                require(key in valid, "Revised cache contains a key outside the frozen manifest; do not mix contexts")
                require(key == s["get_request_cache_key_v2"](record["query_id"], record["method"]), "Revised cache key mismatch")
                require(record.get("model") == s["LLM_MODEL"] and record.get("finish_reason") == "stop", "Invalid cached model/finish state")
                parsed = s["parse_llm_response"](record["raw_response"], record["method"])
                require(parsed["prediction"] == record["prediction"], "Cached prediction disagrees with parsed response")
                for field in ("explanation", "cited_evidence", "limitations", "citation_ids_valid"):
                    require(parsed[field] == record[field], f"Cached {field} disagrees with parsed response")
                require(key not in s["response_cache_v2"], "Duplicate successful revised cache key")
                s["response_cache_v2"][key] = record
        self._run("inference_engine")
        self._report_prepared = True
        self._write_run_manifest()
        print(f"\nPrepared: {len(s['response_cache_v2'])}/348 revised predictions cached. No API calls made.")
        return self

    def complete(self, *, api_budget=0, api_key=None):
        """Resume ONLY when an explicit positive attempt budget is supplied.

        API key is read from an argument or GEMINI_API_KEY environment variable;
        it is never saved. Zero budget is offline and reuses cached predictions.
        """
        if not self._report_prepared:
            self.prepare()
        if not isinstance(api_budget,int) or api_budget < 0:
            raise ValueError("api_budget must be a nonnegative integer (all attempts, including retries)")
        s = self.state
        pending = 348 - len(s["response_cache_v2"])
        if pending and api_budget:
            key = api_key or os.environ.get("GEMINI_API_KEY")
            if not key:
                from getpass import getpass
                key = getpass("Enter Gemini API key (hidden): ")
            require(bool(key.strip()), "Missing API key")
            from openai import OpenAI
            s["client"] = OpenAI(api_key=key, base_url=s["LLM_BASE_URL"], timeout=120.0, max_retries=0)
            self._live_enabled = True
            self.mode = "resume"
            try:
                results, summary = s["run_resilient_experiment"](s["REVISED_EVALUATION_IDS"], s["NEW_METHODS"], api_budget)
            finally:
                s.pop("client",None)
        else:
            results = pd.DataFrame([r for q in s["REVISED_EVALUATION_IDS"] for m in s["NEW_METHODS"] if (r:=s["get_cached_prediction_v2"](q,m)) is not None])
            summary = {"planned_predictions":348,"successful_predictions":len(results),"remaining_predictions":348-len(results),"new_api_attempts":0,"stop_reason":"completed_from_cache" if len(results)==348 else "offline_cache_incomplete"}
        s["revised_llm_results"], s["revised_execution_summary"] = results, summary
        results.to_csv(s["REVISED_DIR"] / "revised_llm_results.csv",index=False)
        (s["REVISED_DIR"] / "revised_execution_summary.json").write_text(json.dumps(summary,indent=2))
        self._run("completion_audit")
        self._write_run_manifest()
        return summary

    def evaluate(self):
        """Regenerate Cell 304–318 results and statistical comparisons."""
        if self._finished:
            return self.state["final_ml_llm_comparison"]
        if "revised_llm_results" not in self.state:
            self.complete(api_budget=0)
        if len(self.state["revised_llm_results"]) != 348:
            raise RuntimeError("Incomplete revised cache; final 58-company paired evaluation is not valid. Resume explicitly or keep this as a partial run.")
        for stage in ("final_metrics", "statistics", "variability"):
            self._run(stage)
        self._validate_reported_results()
        self._finished = True
        return self.state["final_ml_llm_comparison"]

    def _validate_reported_results(self):
        s=self.state
        observed=s["final_ml_llm_comparison"].set_index("method")["macro_f1"]
        checks=[]
        for method, value in self.config["expected_metrics"].items():
            score=float(observed.loc[method]); match=abs(score-value)<=0.00006
            checks.append({"check":f"Macro-F1: {method}","expected_rounded":value,"observed":score,"matches_reported_rounding":match})
        checks.extend([
            {"check":"paired prediction matrix","expected_rounded":"58 x 19","observed":str(s["prediction_matrix"].shape),"matches_reported_rounding":s["prediction_matrix"].shape==(58,19)},
            {"check":"McNemar significant comparisons","expected_rounded":0,"observed":int(s["final_mcnemar_df"]["significant"].sum()),"matches_reported_rounding":not bool(s["final_mcnemar_df"]["significant"].any())},
            {"check":"paired bootstrap intervals excluding zero","expected_rounded":0,"observed":int(s["final_paired_bootstrap_df"]["ci_excludes_zero"].sum()),"matches_reported_rounding":not bool(s["final_paired_bootstrap_df"]["ci_excludes_zero"].any())},
            {"check":"identical-prompt pairs","expected_rounded":18,"observed":len(s["identical_message_df"]),"matches_reported_rounding":len(s["identical_message_df"])==18},
        ])
        output=pd.DataFrame(checks)
        output.to_csv(s["REVISED_DIR"] / "reported_result_reconciliation.csv",index=False)
        display(output)
        if not output["matches_reported_rounding"].all():
            warnings.warn("Some regenerated metrics differ from the notebook's rounded reference results. Investigate the reconciliation file; do not claim exact reproduction.")
        else:
            print("PASS: selected regenerated metrics match the supplied notebook's reported values.")

    def run_report(self):
        """Default safe, offline workflow for the existing completed experiment."""
        self.prepare()
        self.complete(api_budget=0)
        return self.evaluate()

    def run_original(self, *, from_raw=False):
        """Optional expensive rebuild of original offline experiments.

        Raw mode uses the seven original relational CSVs; otherwise it copies
        the three existing feature CSVs. No LLM inference is performed.
        """
        self.mode = "original_rebuild_raw" if from_raw else "original_rebuild_features"
        if from_raw:
            for name in ("data_audit", "features"):
                self._run(name)
        else:
            for filename in ("original_features_raw.csv","funding_features_raw.csv","feature_quality_indicators.csv"):
                source=self._source_file(f"data/processed/primary_2013/{filename}")
                shutil.copy2(source,self.state["FEATURE_DIR"]/filename)
        for name in ("preprocess","baselines","original_retrieval","original_aco"):
            self._run(name)
        print("Original offline rebuild completed. Existing LLM predictions are not automatically attached to newly rebuilt contexts.")
        return self

    def run_development(self):
        """Optional offline reproduction of all development screening experiments.

        This can be computationally expensive. Frozen architecture remains the
        one recorded in configs/research.json; the development stages retain
        their original screening selection rules for audit/reproduction.
        """
        self.mode = "development_rebuild"
        self._load_original_artifacts()
        s=self.state
        # Development cell 219 reads quality.csv; keep input copying explicit.
        shutil.copy2(self._source_file("data/processed/primary_2013/feature_quality_indicators.csv"),s["FEATURE_DIR"]/"feature_quality_indicators.csv")
        for name in ("original_diagnostics","development_population","development_algorithms","search_budget","alpha_beta","boundary_evaporation","optimizer_verification","fitness_sensitivity","predictive_relevance","predictive_retrieval","freeze_architecture"):
            self._run(name)
        require(s["FROZEN_SEARCH_CONFIG"]==self.config["tuned_aco"],"Rebuilt tuning selected a different configuration; preserve as a separate exploratory result")
        print("Development rebuild completed; no live inference made.")
        return self

    def run_interim(self):
        """Recreate original paired 58-company interim analysis and diagnostics."""
        self.mode="interim_replay"
        self._load_original_artifacts()
        for name in ("interim_statistics","original_diagnostics"):
            self._run(name)
        return self
