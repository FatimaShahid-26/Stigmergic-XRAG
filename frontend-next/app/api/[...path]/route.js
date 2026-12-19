export const dynamic = "force-dynamic";

const getRoutes = new Set([
    "health",
    "prediction-health",
    "models",
    "auth/me",
    "predictions",
    "overview",
    "startups",
    "prediction",
    "reliability",
    "tables/metrics",
    "tables/llm-metrics",
    "tables/optimization",
    "tables/grounding",
    "tables/statistics",
    "tables/grounding-statistics",
    "tables/citations"
]);

const postRoutes = new Set([
    "auth/register",
    "auth/login",
    "auth/logout",
    "validate-input",
    "predict"
]);

function isAllowed(method, path) {
    if (method === "GET") {
        return getRoutes.has(path)
            || /^predictions\/[1-9]\d*$/.test(path);
    }

    if (method === "POST") {
        return postRoutes.has(path);
    }

    return false;
}

async function proxyRequest(request, context) {
    const { path } = await context.params;
    const endpoint = path.join("/");

    if (!isAllowed(request.method, endpoint)) {
        return Response.json(
            { error: "Unknown API endpoint." },
            { status: 404 }
        );
    }

    const baseUrl = (
        process.env.PHP_API_URL
        || "http://127.0.0.1:8081"
    ).replace(/\/+$/, "");

    const query = new URL(request.url).search;
    const target = `${baseUrl}/api/${endpoint}${query}`;

    const headers = new Headers();

    headers.set("Accept", "application/json");

    const authorization = request.headers.get("Authorization");

    if (authorization) {
        headers.set("Authorization", authorization);
    }

    const options = {
        method: request.method,
        headers,
        cache: "no-store",
        redirect: "error",
        signal: AbortSignal.timeout(100000)
    };

    try {
        if (request.method === "POST") {
            const body = await request.text();

            if (Buffer.byteLength(body, "utf8") > 65536) {
                return Response.json(
                    { error: "Request body is too large." },
                    { status: 413 }
                );
            }

            headers.set("Content-Type", "application/json");
            options.body = body;
        }

        const response = await fetch(target, options);
        const responseBody = await response.text();

        return new Response(responseBody, {
            status: response.status,
            headers: {
                "Content-Type":
                    response.headers.get("Content-Type")
                    || "application/json",
                "Cache-Control": "no-store"
            }
        });

    } catch {
        return Response.json(
            {
                error: "PHP backend is temporarily unavailable."
            },
            { status: 502 }
        );
    }
}

export async function GET(request, context) {
    return proxyRequest(request, context);
}

export async function POST(request, context) {
    return proxyRequest(request, context);
}
