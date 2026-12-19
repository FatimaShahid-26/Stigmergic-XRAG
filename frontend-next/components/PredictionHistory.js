"use client";

import { useEffect, useState } from "react";
import { historyApi } from "../services/api.js";
import PredictionResults from "./PredictionResults.js";

function formatDate(timestamp) {
    if (timestamp === null || timestamp === undefined) {
        return "Unknown";
    }

    const date = new Date(Number(timestamp) * 1000);

    if (Number.isNaN(date.getTime())) {
        return "Unknown";
    }

    return date.toLocaleString();
}

export default function PredictionHistory({ token }) {
    const [records, setRecords] = useState([]);
    const [search, setSearch] = useState("");
    const [selected, setSelected] = useState(null);
    const [loading, setLoading] = useState(true);
    const [detailLoading, setDetailLoading] = useState(false);
    const [error, setError] = useState("");
    const [refreshKey, setRefreshKey] = useState(0);

    useEffect(() => {
        let cancelled = false;

        historyApi.list(token)
            .then(data => {
                if (!cancelled) {
                    setRecords(
                        Array.isArray(data.predictions)
                            ? data.predictions
                            : []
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
    }, [token, refreshKey]);

    function refreshHistory() {
        setError("");
        setLoading(true);
        setRefreshKey(previous => previous + 1);
    }

    async function viewPrediction(id) {
        setDetailLoading(true);
        setError("");

        try {
            const detail = await historyApi.detail(id, token);

            if (!detail.result ||
                typeof detail.result !== "object") {

                throw new Error(
                    "Saved prediction result is unavailable."
                );
            }

            setSelected({
                ...detail.result,
                record_id: detail.id,
                startup_name: detail.startup_name,
                created_at: detail.created_at
            });

            window.scrollTo({
                top: 0,
                behavior: "smooth"
            });
        } catch (err) {
            setError(err.message);
        } finally {
            setDetailLoading(false);
        }
    }

    const filtered = records.filter(record =>
        String(record.startup_name || "")
            .toLowerCase()
            .includes(search.trim().toLowerCase())
    );

    if (selected) {
        return (
            <>
                <header className="dashboard-header">
                    <div>
                        <h1>Saved prediction</h1>

                        <p className="muted">
                            Created: {formatDate(selected.created_at)}
                        </p>
                    </div>

                    <button
                        className="secondary"
                        onClick={() => setSelected(null)}
                    >
                        Back to history
                    </button>
                </header>

                <div className="notice prediction-panel">
                    You are viewing a previously saved result.
                    No new prediction or external LLM request
                    has been executed.
                </div>

                <PredictionResults result={selected}/>
            </>
        );
    }

    return (
        <>
            <header className="dashboard-header">
                <div>
                    <h1>Prediction history</h1>

                    <p className="muted">
                        Review your previously generated startup
                        predictions.
                    </p>
                </div>

                <button
                    className="secondary"
                    onClick={refreshHistory}
                    disabled={loading || detailLoading}
                >
                    {loading ? "Loading..." : "Refresh history"}
                </button>
            </header>

            <div className="metric-card history-count">
                <span>Saved prediction records</span>

                <strong>
                    {loading ? "--" : records.length}
                </strong>
            </div>

            <section className="panel prediction-panel">
                <div className="history-toolbar">
                    <h2>Saved predictions</h2>

                    <input
                        type="search"
                        placeholder="Search startup name..."
                        aria-label="Search startup name"
                        value={search}
                        onChange={e => setSearch(e.target.value)}
                    />
                </div>

                {error && (
                    <p className="error" role="alert">
                        {error}
                    </p>
                )}

                {loading ? (
                    <p className="muted">
                        Loading saved predictions...
                    </p>
                ) : filtered.length === 0 ? (
                    <div className="empty-state">
                        <h3>No predictions found</h3>

                        <p className="muted">
                            {search
                                ? "Try a different startup name."
                                : "Generate a startup prediction to create your first record."}
                        </p>
                    </div>
                ) : (
                    <div className="table-scroll">
                        <table className="evidence-table">
                            <thead>
                                <tr>
                                    <th>Record ID</th>
                                    <th>Startup name</th>
                                    <th>Created at</th>
                                    <th>Action</th>
                                </tr>
                            </thead>

                            <tbody>
                                {filtered.map(record => (
                                    <tr key={record.id}>
                                        <td>#{record.id}</td>

                                        <td>
                                            <strong>
                                                {record.startup_name}
                                            </strong>
                                        </td>

                                        <td>
                                            {formatDate(record.created_at)}
                                        </td>

                                        <td>
                                            <button
                                                className="secondary"
                                                disabled={detailLoading}
                                                onClick={() =>
                                                    viewPrediction(record.id)
                                                }
                                            >
                                                {detailLoading
                                                    ? "Loading..."
                                                    : "View prediction"}
                                            </button>
                                        </td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                )}
            </section>
        </>
    );
}
