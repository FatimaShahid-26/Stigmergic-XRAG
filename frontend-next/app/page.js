"use client";

import { useState } from "react";
import AuthForm from "../components/AuthForm.js";
import Dashboard from "../components/Dashboard.js";
import { authApi, researchApi } from "../services/api.js";

export default function Home() {
    const [session, setSession] = useState(null);
    const [overview, setOverview] = useState(null);

    async function handleLogin(result) {
        setOverview(null);


        try {
            const data = await researchApi.overview(result.token);
            setOverview(data);
        } catch {
            setOverview(null);
        }
        setSession(result);
    }

    async function handleLogout() {
        try {
            await authApi.logout(session.token);
        } finally {
            setSession(null);
            setOverview(null);
        }
        setSession(result);
    }

    if (session) {
        return (
            <Dashboard
                key={session.token}
                user={session.user}
                token={session.token}
                initialOverview={overview}
                onLogout={handleLogout}
            />
        );
    }

    return (
        <main className="landing">
            <div className="landing-content">
                <div className="brand">Stigmergic-XRAG</div>

                <h1>
                    Explainable intelligence for startup prediction.
                </h1>

                <p className="muted">
                    A research-driven framework combining historical
                    retrieval, swarm intelligence and explainable AI.
                </p>

                <div className="landing-metrics">
                    <div>
                        <strong>630</strong>
                        <span>Historical companies</span>
                    </div>

                    <div>
                        <strong>8</strong>
                        <span>Predictive features</span>
                    </div>

                    <div>
                        <strong>ACO</strong>
                        <span>Evidence optimization</span>
                    </div>
                </div>
            </div>

            <AuthForm onLogin={handleLogin}/>
        </main>
    );
}

