"use client";

import { useState } from "react";
import PredictionForm from "./PredictionForm.js";
import PredictionHistory from "./PredictionHistory.js";
import ResearchExplorer from "./ResearchExplorer.js";
import { researchApi } from "../services/api.js";

export default function Dashboard({
    user,
    token,
    initialOverview,
    onLogout
}) {
    const [overview, setOverview] = useState(initialOverview);
    const [activePage, setActivePage] = useState("dashboard");

function navigate(page) {
    setActivePage(page);
    window.scrollTo({ top: 0 });
}
    const [error, setError] = useState("");
    const [loading, setLoading] = useState(false);

    async function refreshOverview() {
        setLoading(true);
        setError("");

        try {
            setOverview(await researchApi.overview(token));
        } catch (err) {
            setError(err.message);
        } finally {
            setLoading(false);
        }
    }

    const metrics = [
        {
            title: "Evaluated startups",
            value: overview?.companies
        },
        {
            title: "Compared methods",
            value: overview?.compared_methods
        },
        {
            title: "Research predictions",
            value: overview?.predictions
        },
        {
            title: "LLM methods",
            value: overview?.llm_methods
        }
    ];

    const grounding = overview?.pooled_grounding;

    return (
        <div className="dashboard-layout">
            <aside className="sidebar">
                <div className="brand">Stigmergic-XRAG</div>

                <nav>
                    <button
    className={activePage === "dashboard" ? "nav-active" : ""}
    onClick={() => navigate("dashboard")}
>
    Dashboard
</button>

<button
    className={activePage === "predict" ? "nav-active" : ""}
    onClick={() => navigate("predict")}
>
    Startup prediction
</button>

                    <button
    className={activePage === "history" ? "nav-active" : ""}
    onClick={() => navigate("history")}
>
    Prediction history
</button>

<button
    className={activePage === "research" ? "nav-active" : ""}
    onClick={() => navigate("research")}
>
    Research Explorer
</button>


<a
                        href="/system"
                        target="_blank"
                        rel="noopener noreferrer"
                    >
                        System connectivity
                    </a>
                </nav>

                <div className="sidebar-bottom">
                    <p>{user?.name || "Research user"}</p>
                    <small>{user?.email}</small>

                    <button
                        className="secondary full-width"
                        onClick={onLogout}
                    >
                        Sign out
                    </button>
                </div>
            </aside>

            <main className="dashboard-content">
    {activePage === "predict" ? (
        <PredictionForm token={token}/>
    ) : activePage === "history" ? (
        <PredictionHistory token={token}/>
    ) : activePage === "research" ? (
        <ResearchExplorer token={token}/>
    ) : (
        <>
                <header className="dashboard-header">
                    <div>
                        <h1>
                            Welcome, {user?.name || "Researcher"}
                        </h1>

                        <p className="muted">
                            Startup outcome prediction and research analysis
                        </p>
                    </div>

                    <button
                        className="secondary"
                        onClick={refreshOverview}
                        disabled={loading}
                    >
                        {loading ? "Refreshing..." : "Refresh data"}
                    </button>
                </header>

                {error && (
                    <p className="error" role="alert">{error}</p>
                )}

                <h2>Research overview</h2>

                <div className="metrics-grid">
                    {metrics.map((metric) => (
                        <div
                            className="metric-card"
                            key={metric.title}
                        >
                            <span>{metric.title}</span>

                            <strong>
                                {metric.value ?? "--"}
                            </strong>
                        </div>
                    ))}
                </div>

                <div className="dashboard-grid">
                    <section className="panel">
                        <h2>Semantic grounding</h2>

                        <div className="large-number">
                            {typeof grounding === "number"
                                ? `${(grounding * 100).toFixed(2)}%`
                                : "--"}
                        </div>

                        <progress
                            max="100"
                            value={
                                typeof grounding === "number"
                                    ? grounding * 100
                                    : 0
                            }
                            aria-label="Pooled semantic grounding"
                        />

                        <p className="muted">
                            Proportion of assessable claims supported
                            by the supplied historical evidence.
                        </p>
                    </section>

                    <section className="panel">
                        <h2>Explanation analysis</h2>

                        <div className="stat-row">
                            <span>Supported claims</span>
                            <strong>
                                {overview?.supported ?? "--"}
                            </strong>
                        </div>

                        <div className="stat-row">
                            <span>Contradicted claims</span>
                            <strong>
                                {overview?.contradicted ?? "--"}
                            </strong>
                        </div>

                        <div className="stat-row">
                            <span>Insufficient evidence</span>
                            <strong>
                                {overview?.insufficient ?? "--"}
                            </strong>
                        </div>
                    </section>
                </div>

                <section className="panel">
                    <h2>Research interpretation</h2>

                    <p className="muted">
                        These metrics summarize completed historical
                        experiments. They do not represent guaranteed
                        accuracy for present-day startups.
                    </p>
                </section>
                    </>
    )}
</main>
        </div>
    );
}





