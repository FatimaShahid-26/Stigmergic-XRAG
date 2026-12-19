"use client";

function formatNumber(value, digits = 4) {
    if (value === null || value === undefined) {
        return "Unknown";
    }

    if (typeof value !== "number") {
        return String(value);
    }

    return value.toLocaleString("en-US", {
        maximumFractionDigits: digits
    });
}

function OutcomeBadge({ outcome }) {
    const status = String(outcome || "UNKNOWN").toUpperCase();

    const style = status === "SUCCESS"
        ? "outcome-success"
        : status === "FAILURE"
            ? "outcome-failure"
            : "outcome-neutral";

    return (
        <span className={`outcome-badge ${style}`}>
            {status}
        </span>
    );
}

function Metric({ label, value }) {
    return (
        <div className="metric-card">
            <span>{label}</span>
            <strong>{value ?? "--"}</strong>
        </div>
    );
}

function DistributionBar({ title, success, failure }) {
    if (!Number.isFinite(success) || !Number.isFinite(failure)) {
        return null;
    }

    const total = success + failure;

    if (total <= 0) {
        return null;
    }

    const successPercent = success / total * 100;
    const failurePercent = failure / total * 100;

    return (
        <div className="distribution">
            <div className="distribution-heading">
                <strong>{title}</strong>
                <span>{total} companies</span>
            </div>

            <div
                className="distribution-track"
                role="img"
                aria-label={
                    `${success} successful and ${failure} failed companies`
                }
            >
                <div
                    className="distribution-success"
                    style={{ width: `${successPercent}%` }}
                >
                    {successPercent >= 8 ? success : ""}
                </div>

                <div
                    className="distribution-failure"
                    style={{ width: `${failurePercent}%` }}
                >
                    {failurePercent >= 8 ? failure : ""}
                </div>
            </div>

            <div className="distribution-caption">
                <span>
                    Successful: {success} ({successPercent.toFixed(1)}%)
                </span>

                <span>
                    Failed: {failure} ({failurePercent.toFixed(1)}%)
                </span>
            </div>
        </div>
    );
}

function ConvergenceChart({ values }) {
    if (
        !Array.isArray(values) ||
        values.length === 0 ||
        !values.every(Number.isFinite)
    ) {
        return <p className="muted">Convergence data unavailable.</p>;
    }

    const width = 800;
    const height = 300;

    const left = 70;
    const right = 25;
    const top = 20;
    const bottom = 55;

    const plotWidth = width - left - right;
    const plotHeight = height - top - bottom;

    const minimum = Math.min(...values);
    const maximum = Math.max(...values);

    const yMin = Math.floor((minimum - 0.001) * 100) / 100;
    const yMax = Math.ceil((maximum + 0.001) * 100) / 100;

    const x = index =>
        left + index / Math.max(values.length - 1, 1) * plotWidth;

    const y = value =>
        top + (yMax - value) / (yMax - yMin) * plotHeight;

    const points = values.map(
        (value, index) => `${x(index)},${y(value)}`
    ).join(" ");

    const area = [
        `${left},${top + plotHeight}`,
        points,
        `${x(values.length - 1)},${top + plotHeight}`
    ].join(" ");

    const yTicks = Array.from(
        { length: 5 },
        (_, i) => yMin + (yMax - yMin) * i / 4
    );

    const xTicks = [
        ...new Set(
            Array.from(
                { length: 6 },
                (_, i) => Math.round(
                    i * (values.length - 1) / 5
                )
            )
        )
    ];

    const finalFitness = values[values.length - 1];
    const firstBestIteration = values.indexOf(maximum) + 1;

    return (
        <>
            <svg
                viewBox={`0 0 ${width} ${height}`}
                className="convergence-chart"
                role="img"
                aria-label={
                    `ACO fitness across ${values.length} iterations`
                }
            >
                {yTicks.map(tick => (
                    <g key={tick}>
                        <line
                            x1={left}
                            y1={y(tick)}
                            x2={width - right}
                            y2={y(tick)}
                            stroke="#dee5df"
                            strokeDasharray="4 4"
                        />

                        <text
                            x={left - 10}
                            y={y(tick) + 4}
                            textAnchor="end"
                            fontSize="12"
                            fill="#596c68"
                        >
                            {tick.toFixed(3)}
                        </text>
                    </g>
                ))}

                <polygon
                    points={area}
                    fill="#147d75"
                    opacity="0.08"
                />

                <line
                    x1={left}
                    y1={top}
                    x2={left}
                    y2={height - bottom}
                    stroke="#9baea6"
                />

                <line
                    x1={left}
                    y1={height - bottom}
                    x2={width - right}
                    y2={height - bottom}
                    stroke="#9baea6"
                />

                <polyline
                    points={points}
                    fill="none"
                    stroke="#147d75"
                    strokeWidth="3"
                    strokeLinejoin="round"
                    strokeLinecap="round"
                />

                {values.map((value, index) => (
                    <circle
                        key={index}
                        cx={x(index)}
                        cy={y(value)}
                        r="3"
                        fill="#147d75"
                    >
                        <title>
                            Iteration {index + 1}: {value.toFixed(8)}
                        </title>
                    </circle>
                ))}

                {xTicks.map(index => (
                    <text
                        key={index}
                        x={x(index)}
                        y={height - bottom + 20}
                        fontSize="12"
                        textAnchor="middle"
                        fill="#596c68"
                    >
                        {index + 1}
                    </text>
                ))}

                <text
                    x={width / 2}
                    y={height - 8}
                    textAnchor="middle"
                    fontSize="13"
                    fill="#596c68"
                >
                    Optimization iteration
                </text>

                <text
                    transform={
                        `translate(16 ${height / 2}) rotate(-90)`
                    }
                    textAnchor="middle"
                    fontSize="13"
                    fill="#596c68"
                >
                    Best fitness
                </text>
            </svg>

            <div className="data-grid">
                <div className="data-card">
                    <small>Initial fitness</small>
                    <strong>{values[0].toFixed(4)}</strong>
                </div>

                <div className="data-card">
                    <small>Final fitness</small>
                    <strong>{finalFitness.toFixed(4)}</strong>
                </div>

                <div className="data-card">
                    <small>First best iteration</small>
                    <strong>{firstBestIteration}</strong>
                </div>
            </div>
        </>
    );
}

function OptimizationScores({ optimization }) {
    const scores = [
        ["Relevance", optimization?.relevance],
        ["Diversity", optimization?.diversity],
        ["Evidence quality", optimization?.quality],
        ["Contrastive balance", optimization?.contrastive]
    ];

    return (
        <div className="optimization-scores">
            {scores.map(([label, value]) => (
                <div key={label}>
                    <div className="distribution-heading">
                        <span>{label}</span>
                        <strong>{formatNumber(value)}</strong>
                    </div>

                    {Number.isFinite(value) && (
                        <progress
                            value={value}
                            max="1"
                            aria-label={label}
                        />
                    )}
                </div>
            ))}
        </div>
    );
}

function EvidenceTable({ evidence }) {
    if (!Array.isArray(evidence) || evidence.length === 0) {
        return <p className="muted">No historical evidence returned.</p>;
    }

    return (
        <div className="table-scroll">
            <table className="evidence-table">
                <thead>
                    <tr>
                        <th>Evidence ID</th>
                        <th>Candidate rank</th>
                        <th>Historical outcome</th>
                        <th>Relevance</th>
                        <th>Quality</th>
                        <th>Features</th>
                    </tr>
                </thead>

                <tbody>
                    {evidence.map((peer, index) => (
                        <tr key={peer.evidence_id || index}>
                            <td>
                                <strong>{peer.evidence_id}</strong>
                            </td>

                            <td>{peer.candidate_rank}</td>

                            <td>
                                <OutcomeBadge
                                    outcome={peer.historical_outcome}
                                />
                            </td>

                            <td>{formatNumber(peer.relevance)}</td>

                            <td>{formatNumber(peer.quality)}</td>

                            <td>
                                <details>
                                    <summary>View features</summary>

                                    <dl className="peer-features">
                                        {Object.entries(
                                            peer.features || {}
                                        ).map(([key, value]) => (
                                            <div key={key}>
                                                <dt>{key}</dt>
                                                <dd>
                                                    {formatNumber(value)}
                                                </dd>
                                            </div>
                                        ))}
                                    </dl>
                                </details>
                            </td>
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    );
}

export default function PredictionResults({ result }) {
    if (!result) {
        return null;
    }

    const baseline = result.baseline || {};
    const optimization = result.optimization || {};
    const retrieval = result.retrieval || {};

    const warnings = [
        ...new Set([
            ...(Array.isArray(result.warnings)
                ? result.warnings : []),
            ...(Array.isArray(result.features?.warnings)
                ? result.features.warnings : [])
        ])
    ];

    const featureNames = [
        ["total_funding", "Total funding (USD)"],
        ["funding_rounds", "Funding rounds"],
        ["company_age", "Company age (years)"],
        ["funding_velocity", "Funding velocity (USD/year)"],
        ["milestones", "Milestones"],
        ["milestone_velocity", "Milestone velocity (per year)"],
        ["relationships", "Relationships"],
        ["relationship_density", "Unique recorded people per year"]
    ];

    return (
        <div className="prediction-results">

            <section className="panel result-hero">
                <div className="result-header">
                    <div>
                        <h2>Prediction result</h2>

                        <p className="muted">
                            {result.startup_name || "Startup"}
                            {result.record_id != null
                                ? ` | Record #${result.record_id}`
                                : ""}
                        </p>
                    </div>

                    <OutcomeBadge outcome={result.prediction}/>
                </div>

                <div className="metrics-grid">
                    <Metric
                        label="Local model score"
                        value={formatNumber(baseline.success_score)}
                    />

                    <Metric
                        label="ACO fitness"
                        value={formatNumber(optimization.fitness)}
                    />

                    <Metric
                        label="ACO solutions"
                        value={formatNumber(
                            optimization.solutions_evaluated, 0
                        )}
                    />

                    <Metric
                        label="External API calls"
                        value={result.api_requests}
                    />
                </div>

                <p className="muted result-note">
                    Prediction source: {result.prediction_source}
                </p>

                <p className="muted">
                    {baseline.score_note}
                </p>
            </section>

            {warnings.length > 0 && (
                <section className="warning-panel">
                    <h2>Research limitations and input warnings</h2>

                    <ul>
                        {warnings.map((warning, index) => (
                            <li key={index}>{warning}</li>
                        ))}
                    </ul>
                </section>
            )}

            <section className="panel">
                <h2>Prediction features</h2>

                <div className="data-grid">
                    {featureNames.map(([key, label]) => (
                        <div className="data-card" key={key}>
                            <small>{label}</small>

                            <strong>
                                {formatNumber(result.features?.[key])}
                            </strong>
                        </div>
                    ))}
                </div>

                <p className="muted result-note">
                    Input evidence quality:
                    {" "}
                    {formatNumber(result.features?.evidence_quality)}
                </p>
            </section>

            <section className="panel">
                <h2>Historical context selection</h2>

                <div className="data-grid">
                    <div className="data-card">
                        <small>Eligible population</small>
                        <strong>
                            {formatNumber(retrieval.eligible_population)}
                        </strong>
                    </div>

                    <div className="data-card">
                        <small>Retrieved candidates</small>
                        <strong>
                            {formatNumber(retrieval.retrieved_candidates)}
                        </strong>
                    </div>

                    <div className="data-card">
                        <small>Selected evidence</small>
                        <strong>
                            {Array.isArray(result.evidence)
                                ? result.evidence.length
                                : "Unknown"}
                        </strong>
                    </div>
                </div>

                <DistributionBar
                    title="Retrieved historical candidates"
                    success={retrieval.successful_candidates}
                    failure={retrieval.failed_candidates}
                />

                <DistributionBar
                    title="ACO-optimized historical context"
                    success={optimization.success_peers}
                    failure={optimization.failure_peers}
                />

                <p className="muted">
                    The optimized context provides both successful
                    and failed historical examples. The outcome
                    distribution is not a predicted probability.
                </p>
            </section>

            <section className="panel">
                <h2>ACO convergence</h2>

                <ConvergenceChart values={result.convergence}/>

                <p className="muted result-note">
                    Optimization runtime:
                    {" "}
                    {formatNumber(optimization.runtime_seconds)}
                    {" seconds"}
                </p>
            </section>

            <section className="panel">
                <h2>Optimization objective components</h2>

                <OptimizationScores optimization={optimization}/>
            </section>

            <section className="panel">
                <h2>Selected historical evidence</h2>

                <p className="muted">
                    Expand an evidence entry to inspect its
                    original historical features.
                </p>

                <EvidenceTable evidence={result.evidence}/>
            </section>

            <section className="panel">
                <h2>Model explanation</h2>

                <div className="data-grid">
                    <div className="data-card">
                        <small>Baseline method</small>
                        <strong>{baseline.method || "Unavailable"}</strong>
                    </div>

                    <div className="data-card">
                        <small>Baseline prediction</small>
                        <strong>{baseline.prediction || "Unknown"}</strong>
                    </div>

                    <div className="data-card">
                        <small>Baseline score</small>
                        <strong>
                            {formatNumber(baseline.success_score)}
                        </strong>
                    </div>
                </div>

                {result.llm ? (
                    <div className="llm-explanation">
                        <h3>LLM response</h3>

                        {typeof result.llm === "string" ? (
                            <p>{result.llm}</p>
                        ) : (
                            <>
                                {typeof result.llm.explanation === "string" && (
                                    <p>{result.llm.explanation}</p>
                                )}

                                <details>
                                    <summary>Complete LLM response</summary>

                                    <pre>
                                        {JSON.stringify(result.llm, null, 2)}
                                    </pre>
                                </details>
                            </>
                        )}
                    </div>
                ) : (
                    <p className="notice result-note">
                        No Gemini explanation was returned for
                        this prediction.
                    </p>
                )}

                {result.llm_error && (
                    <p className="error">
                        {formatNumber(result.llm_error)}
                    </p>
                )}
            </section>

            <section className="panel">
                <details>
                    <summary>Complete prediction response</summary>

                    <pre>{JSON.stringify(result, null, 2)}</pre>
                </details>
            </section>
        </div>
    );
}
