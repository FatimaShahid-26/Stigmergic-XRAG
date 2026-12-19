"use client";

import { useState } from "react";
import { predictionApi } from "../services/api.js";
import PredictionResults from "./PredictionResults.js";

const initialForm = {
    startup_name: "Demo Startup",
    total_funding: "1500000",
    funding_rounds: "2",
    company_age: "3",
    milestones: "4",
    relationships: "8",
    distinct_people: "6",
    funding_amount_coverage: "1",
    prediction_date: "2010-06-15"
};

const fields = [
    ["total_funding", "Total funding (USD)", "any", 0],
    ["funding_rounds", "Funding rounds", "1", 0],
    ["company_age", "Company age (years)", "any", 0],
    ["milestones", "Milestones", "1", 0],
    ["relationships", "Relationships", "1", 0],
    ["distinct_people", "Distinct people", "1", 0],
    ["funding_amount_coverage", "Funding amount coverage", "any", 0]
];

function formatValue(value) {
    if (value === null || value === undefined) {
        return "Unknown";
    }

    if (typeof value === "number") {
        return value.toLocaleString("en-US", {
            maximumFractionDigits: 4
        });
    }

    if (typeof value === "object") {
        return JSON.stringify(value);
    }

    return String(value);
}

function DataCards({ data }) {
    if (!data || typeof data !== "object") {
        return <p>{formatValue(data)}</p>;
    }

    return (
        <div className="data-grid">
            {Object.entries(data)
                .filter(([, value]) =>
                    value === null ||
                    typeof value !== "object"
                )
                .map(([key, value]) => (
                    <div className="data-card" key={key}>
                        <small>{key.replaceAll("_", " ")}</small>

                        <strong>{formatValue(value)}</strong>
                    </div>
                ))}
        </div>
    );
}

export default function PredictionForm({ token }) {
    const [form, setForm] = useState(initialForm);
    const [useLLM, setUseLLM] = useState(false);
    const [preview, setPreview] = useState(null);
    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState("");
    const [error, setError] = useState("");

    function updateField(key, value) {
        setForm(previous => ({
            ...previous,
            [key]: value
        }));

        setPreview(null);
        setResult(null);
        setError("");
    }

    function buildPayload() {
        return {
            total_funding: Number(form.total_funding),
            funding_rounds: Number(form.funding_rounds),
            company_age: Number(form.company_age),
            milestones: Number(form.milestones),
            relationships: Number(form.relationships),
            distinct_people: Number(form.distinct_people),
            funding_amount_coverage: Number(
                form.funding_amount_coverage
            ),
            prediction_date: form.prediction_date
        };
    }

    async function handleSubmit(event) {
        event.preventDefault();

        const action = event.nativeEvent.submitter?.value
            || "preview";

        setLoading(action);
        setError("");

        try {
            const payload = buildPayload();

            if (action === "preview") {
                setPreview(null);
                setPreview(
                    await predictionApi.validate(payload, token)
                );
            } else {
                setResult(null);

                const data = await predictionApi.predict({
                    ...payload,
                    startup_name: form.startup_name.trim(),
                    use_llm: useLLM
                }, token);

                setResult(data);
            }
        } catch (err) {
            setError(err.message);
        } finally {
            setLoading("");
        }
    }

    function resetForm() {
        setForm({ ...initialForm });
        setUseLLM(false);
        setPreview(null);
        setResult(null);
        setError("");
    }

    return (
        <>
            <header className="dashboard-header">
                <div>
                    <h1>Startup prediction</h1>

                    <p className="muted">
                        Evaluate a startup using historical
                        evidence and predictive modelling.
                    </p>
                </div>
            </header>

            <div className="notice prediction-panel">
                Experimental predictions use historical
                startup data. They are not guarantees of
                future business outcomes.
            </div>

            <section className="panel prediction-panel">
                <h2>Startup information</h2>

                <form onSubmit={handleSubmit}>
                    <fieldset disabled={Boolean(loading)}
                        style={{ border: 0, padding: 0, margin: 0 }}
                    >
                        <div className="field-grid">
                            <label>
                                Startup name
                                <input
                                    value={form.startup_name}
                                    onChange={e => updateField(
                                        "startup_name",
                                        e.target.value
                                    )}
                                    required
                                />
                            </label>

                            <label>
                                Prediction date
                                <input
                                    type="date"
                                    value={form.prediction_date}
                                    onChange={e => updateField(
                                        "prediction_date",
                                        e.target.value
                                    )}
                                    required
                                />
                            </label>

                            {fields.map(([key, label, step, min]) => (
                                <label key={key}>
                                    {label}

                                    <input
                                        type="number"
                                        step={step}
                                        min={min}
                                        max={
                                            key === "funding_amount_coverage"
                                                ? 1
                                                : undefined
                                        }
                                        value={form[key]}
                                        onChange={e => updateField(
                                            key,
                                            e.target.value
                                        )}
                                        required
                                    />
                                </label>
                            ))}
                        </div>

                        <p className="muted">
                            Funding coverage must be between 0 and 1.
                        </p>

                        <label className="checkbox-label">
                            <input
                                type="checkbox"
                                checked={useLLM}
                                onChange={e => {
                                    setUseLLM(e.target.checked);
                                    setResult(null);
                                }}
                            />

                            Request Gemini-assisted prediction
                        </label>

                        <small>
                            Optional. Requires live LLM access
                            to be enabled on the PHP backend.
                        </small>

                        <div className="form-actions">
                            <button
                                className="secondary"
                                type="submit"
                                value="preview"
                            >
                                {loading === "preview"
                                    ? "Validating..."
                                    : "Preview engineered features"}
                            </button>

                            <button
                                type="submit"
                                value="predict"
                            >
                                {loading === "predict"
                                    ? "Generating..."
                                    : "Generate prediction"}
                            </button>

                            <button
                                className="secondary"
                                type="button"
                                onClick={resetForm}
                            >
                                Reset sample
                            </button>
                        </div>
                    </fieldset>
                </form>

                {error && (
                    <p role="alert" className="error">
                        {error}
                    </p>
                )}
            </section>

            {preview && (
                <section className="panel prediction-panel">
                    <h2>Engineered feature preview</h2>

                    <DataCards data={
                        preview.features || preview
                    }/>

                    <details>
                        <summary>View complete validation response</summary>

                        <pre>{JSON.stringify(preview, null, 2)}</pre>
                    </details>
                </section>
            )}

            {result && (
                <PredictionResults result={result}/>
            )}

        </>
    );
}

