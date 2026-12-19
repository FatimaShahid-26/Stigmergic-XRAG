export async function apiRequest(
    endpoint,
    { method = "GET", body, token } = {}
) {
    const headers = {
        Accept: "application/json"
    };

    if (body !== undefined) {
        headers["Content-Type"] = "application/json";
    }

    if (token) {
        headers.Authorization = `Bearer ${token}`;
    }

    const response = await fetch(`/api/${endpoint}`, {
        method,
        headers,
        body: body === undefined
            ? undefined
            : JSON.stringify(body),
        cache: "no-store"
    });

    const data = await response.json();

    if (!response.ok) {
        throw new Error(
            data.error || `Request failed: ${response.status}`
        );
    }

    return data;
}

export const authApi = {
    register: (body) =>
        apiRequest("auth/register", {
            method: "POST",
            body
        }),

    login: (body) =>
        apiRequest("auth/login", {
            method: "POST",
            body
        }),

    me: (token) =>
        apiRequest("auth/me", { token }),

    logout: (token) =>
        apiRequest("auth/logout", {
            method: "POST",
            token,
            body: {}
        })
};

export const researchApi = {
    overview: (token) =>
        apiRequest("overview", { token }),

    health: () =>
        apiRequest("health"),

    predictionHealth: () =>
        apiRequest("prediction-health")
};

export const predictionApi = {
    models: () =>
        apiRequest("models"),

    validate: (body, token) =>
        apiRequest("validate-input", {
            method: "POST",
            body,
            token
        }),

    predict: (body, token) =>
        apiRequest("predict", {
            method: "POST",
            body,
            token
        })
};

export const historyApi = {
    list: (token) =>
        apiRequest("predictions", { token }),

    detail: (id, token) =>
        apiRequest(`predictions/${id}`, { token })
};

export const explorerApi = {
    table: (name, token) =>
        apiRequest(`tables/${name}`, { token }),

    startups: (token) =>
        apiRequest("startups", { token }),

    prediction: (queryId, method, token) =>
        apiRequest(
            "prediction?" + new URLSearchParams({
                query_id: queryId,
                method
            }),
            { token }
        ),

    reliability: (token) =>
        apiRequest("reliability", { token })
};
