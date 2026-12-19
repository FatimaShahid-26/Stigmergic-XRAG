import test from "node:test";
import assert from "node:assert/strict";

import {
    apiRequest,
    authApi,
    predictionApi,
    historyApi,
    explorerApi
} from "../services/api.js";

test("API service successfully retrieves JSON", async t => {
    t.mock.method(
        globalThis,
        "fetch",
        async (url, options) => {
            assert.equal(url, "/api/health");
            assert.equal(options.method, "GET");

            return Response.json({
                status: "ready"
            });
        }
    );

    const result = await apiRequest("health");

    assert.equal(result.status, "ready");
});

test("API service handles unauthorized requests", async t => {
    t.mock.method(
        globalThis,
        "fetch",
        async () => Response.json(
            {
                error: "Authentication is required."
            },
            {
                status: 401
            }
        )
    );

    await assert.rejects(
        () => apiRequest("predictions"),
        /Authentication is required/
    );
});

test("Login sends email and password", async t => {
    const payload = {
        email: "test@example.com",
        password: "synthetic-test-password"
    };

    t.mock.method(
        globalThis,
        "fetch",
        async (url, options) => {
            assert.equal(url, "/api/auth/login");
            assert.equal(options.method, "POST");

            assert.deepEqual(
                JSON.parse(options.body),
                payload
            );

            return Response.json({
                token: "synthetic-test-token"
            });
        }
    );

    const result = await authApi.login(payload);

    assert.equal(result.token, "synthetic-test-token");
});

test("Prediction API forwards authentication", async t => {
    t.mock.method(
        globalThis,
        "fetch",
        async (url, options) => {
            assert.equal(url, "/api/predict");

            assert.equal(
                options.headers.Authorization,
                "Bearer synthetic-test-token"
            );

            assert.equal(options.method, "POST");

            return Response.json({
                prediction: "SUCCESS",
                api_requests: 0
            });
        }
    );

    const result = await predictionApi.predict(
        { use_llm: false },
        "synthetic-test-token"
    );

    assert.equal(result.prediction, "SUCCESS");
    assert.equal(result.api_requests, 0);
});

test("Prediction history retrieves stored records", async t => {
    t.mock.method(
        globalThis,
        "fetch",
        async url => {
            assert.equal(url, "/api/predictions");

            return Response.json({
                predictions: [
                    {
                        id: 1,
                        startup_name: "Test Startup"
                    }
                ]
            });
        }
    );

    const result = await historyApi.list(
        "synthetic-test-token"
    );

    assert.equal(result.predictions.length, 1);
});

test("Prediction detail uses the correct record ID", async t => {
    t.mock.method(
        globalThis,
        "fetch",
        async url => {
            assert.equal(url, "/api/predictions/2");

            return Response.json({
                id: 2,
                result: {
                    prediction: "SUCCESS"
                }
            });
        }
    );

    const result = await historyApi.detail(
        2,
        "synthetic-test-token"
    );

    assert.equal(result.id, 2);
});

test("Research Explorer retrieves experimental tables", async t => {
    t.mock.method(
        globalThis,
        "fetch",
        async url => {
            assert.equal(url, "/api/tables/metrics");

            return Response.json({
                rows: [
                    {
                        method: "Synthetic method"
                    }
                ]
            });
        }
    );

    const result = await explorerApi.table(
        "metrics",
        "synthetic-test-token"
    );

    assert.equal(result.rows.length, 1);
});
