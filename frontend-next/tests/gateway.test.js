import test from "node:test";
import assert from "node:assert/strict";

import {
    GET,
    POST
} from "../app/api/[...path]/route.js";

function context(path) {
    return {
        params: Promise.resolve({
            path: path.split("/")
        })
    };
}

function request(path, method = "GET", body) {
    return new Request(
        `http://localhost:3000/api/${path}`,
        {
            method,
            headers: {
                "Content-Type": "application/json"
            },
            body: body === undefined
                ? undefined
                : JSON.stringify(body)
        }
    );
}

test("Gateway forwards health requests", async t => {
    const fetchMock = t.mock.method(
        globalThis,
        "fetch",
        async (url, options) => {
            assert.ok(url.endsWith("/api/health"));
            assert.equal(options.method, "GET");

            return Response.json({
                status: "ready"
            });
        }
    );

    const response = await GET(
        request("health"),
        context("health")
    );

    assert.equal(response.status, 200);
    assert.equal((await response.json()).status, "ready");
    assert.equal(fetchMock.mock.callCount(), 1);
});

test("Gateway rejects unknown endpoints", async t => {
    const fetchMock = t.mock.method(
        globalThis,
        "fetch",
        async () => Response.json({})
    );

    const response = await GET(
        request("unknown"),
        context("unknown")
    );

    assert.equal(response.status, 404);
    assert.equal(fetchMock.mock.callCount(), 0);
});

test("Gateway forwards authentication headers", async t => {
    t.mock.method(
        globalThis,
        "fetch",
        async (url, options) => {
            assert.equal(
                options.headers.get("Authorization"),
                "Bearer synthetic-test-token"
            );

            return Response.json({
                user: { name: "Test User" }
            });
        }
    );

    const req = new Request(
        "http://localhost:3000/api/auth/me",
        {
            headers: {
                Authorization: "Bearer synthetic-test-token"
            }
        }
    );

    const response = await GET(
        req,
        context("auth/me")
    );

    assert.equal(response.status, 200);
});

test("Gateway forwards prediction JSON", async t => {
    const payload = {
        startup_name: "Test Startup",
        total_funding: 1500000,
        use_llm: false
    };

    t.mock.method(
        globalThis,
        "fetch",
        async (url, options) => {
            assert.ok(url.endsWith("/api/predict"));
            assert.equal(options.method, "POST");

            assert.deepEqual(
                JSON.parse(options.body),
                payload
            );

            return Response.json({
                prediction: "SUCCESS",
                api_requests: 0
            });
        }
    );

    const response = await POST(
        request("predict", "POST", payload),
        context("predict")
    );

    assert.equal(response.status, 200);
    assert.equal((await response.json()).prediction, "SUCCESS");
});

test("Gateway preserves backend validation errors", async t => {
    t.mock.method(
        globalThis,
        "fetch",
        async () => Response.json(
            {
                error: "Invalid input."
            },
            {
                status: 400
            }
        )
    );

    const response = await POST(
        request("validate-input", "POST", {}),
        context("validate-input")
    );

    assert.equal(response.status, 400);
    assert.equal(
        (await response.json()).error,
        "Invalid input."
    );
});

test("Gateway handles backend connection failures", async t => {
    t.mock.method(
        globalThis,
        "fetch",
        async () => {
            throw new Error("Connection refused");
        }
    );

    const response = await GET(
        request("health"),
        context("health")
    );

    assert.equal(response.status, 502);
});

test("Gateway forwards saved prediction IDs", async t => {
    t.mock.method(
        globalThis,
        "fetch",
        async url => {
            assert.ok(url.endsWith("/api/predictions/2"));

            return Response.json({
                id: 2,
                startup_name: "Test Startup"
            });
        }
    );

    const response = await GET(
        request("predictions/2"),
        context("predictions/2")
    );

    assert.equal(response.status, 200);
    assert.equal((await response.json()).id, 2);
});

test("Gateway forwards research query parameters", async t => {
    t.mock.method(
        globalThis,
        "fetch",
        async url => {
            const parsed = new URL(url);

            assert.equal(
                parsed.searchParams.get("query_id"),
                "c:10179"
            );

            assert.equal(
                parsed.searchParams.get("method"),
                "Revised_ACO"
            );

            return Response.json({
                prediction: {}
            });
        }
    );

    const response = await GET(
        request(
            "prediction?query_id=c%3A10179&method=Revised_ACO"
        ),
        context("prediction")
    );

    assert.equal(response.status, 200);
});

test("Gateway rejects oversized POST requests", async t => {
    const fetchMock = t.mock.method(
        globalThis,
        "fetch",
        async () => Response.json({})
    );

    const response = await POST(
        request("predict", "POST", {
            data: "x".repeat(70000)
        }),
        context("predict")
    );

    assert.equal(response.status, 413);
    assert.equal(fetchMock.mock.callCount(), 0);
});
