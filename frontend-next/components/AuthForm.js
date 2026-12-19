"use client";

import { useState } from "react";
import { authApi } from "../services/api.js";

export default function AuthForm({ onLogin }) {
    const [mode, setMode] = useState("login");
    const [name, setName] = useState("");
    const [email, setEmail] = useState("");
    const [password, setPassword] = useState("");
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");
    const [message, setMessage] = useState("");

    function switchMode() {
        setMode(mode === "login" ? "register" : "login");
        setError("");
        setMessage("");
        setPassword("");
    }

    async function handleSubmit(event) {
        event.preventDefault();

        setLoading(true);
        setError("");
        setMessage("");

        try {
            if (mode === "register") {
                await authApi.register({
                    name,
                    email,
                    password
                });

                setMode("login");
                setPassword("");
                setMessage(
                    "Account created successfully. Please sign in."
                );
            } else {
                const result = await authApi.login({
                    email,
                    password
                });

                if (!result.token) {
                    throw new Error(
                        "Authentication token was not returned."
                    );
                }

                setPassword("");
                onLogin(result);
            }
        } catch (err) {
            setError(err.message);
        } finally {
            setLoading(false);
        }
    }

    return (
        <div className="auth-card">
            <h2>
                {mode === "login"
                    ? "Welcome back"
                    : "Create your account"}
            </h2>

            <p className="muted">
                {mode === "login"
                    ? "Sign in to access your research dashboard."
                    : "Create an account to generate and save predictions."}
            </p>

            <form onSubmit={handleSubmit}>
                {mode === "register" && (
                    <label>
                        Full name
                        <input
                            value={name}
                            onChange={(e) => setName(e.target.value)}
                            autoComplete="name"
                            required
                        />
                    </label>
                )}

                <label>
                    Email address
                    <input
                        type="email"
                        value={email}
                        onChange={(e) => setEmail(e.target.value)}
                        autoComplete="email"
                        placeholder="you@example.com"
                        required
                    />
                </label>

                <label>
                    Password
                    <input
                        type="password"
                        value={password}
                        onChange={(e) => setPassword(e.target.value)}
                        autoComplete={
                            mode === "register"
                                ? "new-password"
                                : "current-password"
                        }
                        minLength={mode === "register" ? 12 : undefined}
                        required
                    />
                </label>

                {mode === "register" && (
                    <small>Use at least 12 characters.</small>
                )}

                {error && (
                    <p className="error" role="alert">{error}</p>
                )}

                {message && (
                    <p className="success" role="status">{message}</p>
                )}

                <button
                    className="primary full-width"
                    disabled={loading}
                    type="submit"
                >
                    {loading
                        ? "Please wait..."
                        : mode === "login"
                            ? "Sign in"
                            : "Create account"}
                </button>
            </form>

            <button
                className="text-button"
                onClick={switchMode}
                disabled={loading}
            >
                {mode === "login"
                    ? "Don't have an account? Register"
                    : "Already registered? Sign in"}
            </button>
        </div>
    );
}
