"use client";

import { useState } from "react";

export default function Home() {
    const [results, setResults] = useState(null);
    const [loading, setLoading] = useState(false);

    async function checkServices() {
        setLoading(true);

        const checks = await Promise.all(
            ["health", "prediction-health"].map(
                async (endpoint) => {
                    try {
                        const response = await fetch(
                            `/api/${endpoint}`,
                            { cache: "no-store" }
                        );

                        const data = await response.json();

                        return {
                            endpoint,
                            status: response.status,
                            connected: response.ok,
                            data
                        };
                    } catch {
                        return {
                            endpoint,
                            connected: false,
                            error: "Connection failed"
                        };
                    }
                }
            )
        );

        setResults(checks);
        setLoading(false);
    }

    return (
        <main>
            <h1>Stigmergic-XRAG</h1>

            <p>
                Explainable Startup Outcome Prediction
            </p>

            <section>
                <h2>System Connectivity</h2>

                <button
                    onClick={checkServices}
                    disabled={loading}
                >
                    {loading
                        ? "Checking services..."
                        : "Check Backend Connectivity"}
                </button>

                {results && results.map((result) => (
                    <article key={result.endpoint}>
                        <h3>
                            {result.endpoint === "health"
                                ? "PHP Backend"
                                : "Python Research Engine"}
                        </h3>

                        <p className={
                            result.connected
                                ? "success"
                                : "error"
                        }>
                            {result.connected
                                ? "Connected"
                                : "Unavailable"}
                        </p>

                        <pre>
                            {JSON.stringify(result, null, 2)}
                        </pre>
                    </article>
                ))}
            </section>
        </main>
    );
}
