"use client";

import { useEffect, useState } from "react";
import { explorerApi } from "../services/api.js";

const tableOptions = [
    ["metrics", "ML and LLM performance"],
    ["llm-metrics", "LLM performance metrics"],
    ["optimization", "Context optimization"],
    ["grounding", "Semantic grounding"],
    ["statistics", "Predictive paired statistics"],
    ["grounding-statistics", "Grounding paired statistics"],
    ["citations", "Citation evaluation"]
];

function displayName(value) {
    return String(value).replaceAll("_", " ");
}

function displayValue(value) {
    if (value === null || value === undefined || value === "") {
        return "Unavailable";
    }

    if (typeof value === "object") {
        return JSON.stringify(value, null, 2);
    }

    return String(value);
}

function ResearchTable({ rows }) {
    if (!rows.length) {
        return <p className="muted">No matching records found.</p>;
    }

    const columns = [
        ...new Set(rows.flatMap(row => Object.keys(row)))
    ];

    return (
        <div className="table-scroll">
            <table className="evidence-table research-table">
                <thead>
                    <tr>
                        {columns.map(column => (
                            <th key={column}>
                                {displayName(column)}
                            </th>
                        ))}
                    </tr>
                </thead>

                <tbody>
                    {rows.map((row, index) => (
                        <tr key={index}>
                            {columns.map(column => (
                                <td key={column}>
                                    {displayValue(row[column])}
                                </td>
                            ))}
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    );
}

function HistoricalExplorer({ token }) {
    const [companies, setCompanies] = useState([]);
    const [methods, setMethods] = useState([]);
    const [company, setCompany] = useState("");
    const [method, setMethod] = useState("");
    const [prediction, setPrediction] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");

    useEffect(() => {
        let cancelled = false;

        explorerApi.startups(token)
            .then(data => {
                if (!cancelled) {
                    const startups = data.startups || [];
                    const availableMethods = data.methods || [];

                    setCompanies(startups);
                    setMethods(availableMethods);
                    setCompany(startups[0] || "");
                    setMethod(availableMethods[0] || "");
                }
            })
            .catch(err => {
                if (!cancelled) {
                    setError(err.message);
                }
            });

        return () => {
            cancelled = true;
        };
    }, [token]);

    async function loadPrediction() {
        setLoading(true);
        setError("");
        setPrediction(null);

        try {
            const data = await explorerApi.prediction(
                company,
                method,
                token
            );

            setPrediction(data);
        } catch (err) {
            setError(err.message);
        } finally {
            setLoading(false);
        }
    }

    return (
        <section className="panel prediction-panel">
            <h2>Historical prediction explorer</h2>

            <p className="muted">
                Inspect predictions from the completed research
                experiments without rerunning the models.
            </p>

            <div className="field-grid">
                <label>
                    Historical startup

                    <select
                        value={company}
                        disabled={loading}
                        onChange={e => {
                            setCompany(e.target.value);
                            setPrediction(null);
                        }}
                    >
                        {companies.map(item => (
                            <option key={item} value={item}>
                                {item}
                            </option>
                        ))}
                    </select>
                </label>

                <label>
                    Research method

                    <select
                        value={method}
                        disabled={loading}
                        onChange={e => {
                            setMethod(e.target.value);
                            setPrediction(null);
                        }}
                    >
                        {methods.map(item => (
                            <option key={item} value={item}>
                                {displayName(item)}
                            </option>
                        ))}
                    </select>
                </label>
            </div>

            <div className="form-actions">
                <button
                    onClick={loadPrediction}
                    disabled={loading || !company || !method}
                >
                    {loading
                        ? "Loading..."
                        : "View research prediction"}
                </button>
            </div>

            {error && (
                <p className="error" role="alert">{error}</p>
            )}

            {prediction && (
                <div className="historical-result">
                    <h3>Saved experimental result</h3>

                    {Object.entries(prediction.prediction || {})
                        .map(([key, value]) => (
                            <div
                                className="research-result-field"
                                key={key}
                            >
                                <h4>{displayName(key)}</h4>

                                <p>{displayValue(value)}</p>
                            </div>
                        ))}

                    {prediction.evidence && (
                        <details>
                            <summary>
                                View supplied historical evidence
                            </summary>

                            <pre>
                                {JSON.stringify(
                                    prediction.evidence, null, 2
                                )}
                            </pre>
                        </details>
                    )}
                </div>
            )}
        </section>
    );
}

function ReliabilityExplorer({ token }) {
    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");

    async function loadReliability() {
        setLoading(true);
        setError("");
        setResult(null);

        try {
            setResult(
                await explorerApi.reliability(token)
            );
        } catch (err) {
            setError(err.message);
        } finally {
            setLoading(false);
        }
    }

    return (
        <section className="panel prediction-panel">
            <h2>Evaluator reliability</h2>

            <p className="muted">
                Inspect same-model repeatability and cross-model
                validation of the semantic grounding evaluation.
            </p>

            <button
                className="secondary"
                onClick={loadReliability}
                disabled={loading}
            >
                {loading
                    ? "Loading..."
                    : "Load reliability results"}
            </button>

            {error && (
                <p className="error" role="alert">{error}</p>
            )}

            {result && (
                <div className="reliability-grid">
                    {[
                        ["repeat", "Same-model repeatability"],
                        ["cross", "Cross-model validation"]
                    ].map(([key, title]) => (
                        <div className="reliability-card" key={key}>
                            <h3>{title}</h3>

                            {result[key]?.execution_complete === false && (
                                <p className="notice">
                                    This validation is incomplete.
                                </p>
                            )}

                            <pre>
                                {JSON.stringify(result[key], null, 2)}
                            </pre>
                        </div>
                    ))}
                </div>
            )}
        </section>
    );
}

export default function ResearchExplorer({ token }) {
    const [selectedTable, setSelectedTable] = useState("metrics");
    const [rows, setRows] = useState([]);
    const [search, setSearch] = useState("");
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState("");

    useEffect(() => {
        let cancelled = false;

        explorerApi.table(selectedTable, token)
            .then(data => {
                if (!cancelled) {
                    setRows(
                        Array.isArray(data.rows) ? data.rows : []
                    );
                }
            })
            .catch(err => {
                if (!cancelled) {
                    setError(err.message);
                }
            })
            .finally(() => {
                if (!cancelled) {
                    setLoading(false);
                }
            });

        return () => {
            cancelled = true;
        };
    }, [selectedTable, token]);

    function changeTable(value) {
        if (value === selectedTable) {
            return;
        }

        setRows([]);
        setSearch("");
        setError("");
        setLoading(true);
        setSelectedTable(value);
    }

    const filteredRows = rows.filter(row =>
        Object.values(row).some(value =>
            String(value ?? "")
                .toLowerCase()
                .includes(search.trim().toLowerCase())
        )
    );

    return (
        <>
            <header className="dashboard-header">
                <div>
                    <h1>Research Explorer</h1>

                    <p className="muted">
                        Experimental findings and reproducibility
                    </p>
                </div>
            </header>

            <div className="notice prediction-panel">
                This page displays previously completed research
                experiments. No live inference requests are made.
            </div>

            <section className="panel prediction-panel">
                <h2>Experimental comparisons</h2>

                <div className="field-grid">
                    <label>
                        Result table

                        <select
                            value={selectedTable}
                            onChange={e =>
                                changeTable(e.target.value)
                            }
                        >
                            {tableOptions.map(([value, name]) => (
                                <option key={value} value={value}>
                                    {name}
                                </option>
                            ))}
                        </select>
                    </label>

                    <label>
                        Search table

                        <input
                            type="search"
                            placeholder="Search methods or values..."
                            value={search}
                            onChange={e => setSearch(e.target.value)}
                        />
                    </label>
                </div>

                {error && (
                    <p className="error" role="alert">{error}</p>
                )}

                {loading ? (
                    <p className="muted result-note">
                        Loading research results...
                    </p>
                ) : (
                    <div className="result-note">
                        <p className="muted">
                            Showing {filteredRows.length} of {rows.length}
                            {" records"}
                        </p>

                        <ResearchTable rows={filteredRows}/>
                    </div>
                )}
            </section>

            <HistoricalExplorer token={token}/>

            <ReliabilityExplorer token={token}/>
        </>
    );
}
