<?php

declare(strict_types=1);

require dirname(__DIR__) . '/vendor/autoload.php';

use StigmergicXRAG\ApiException;
use StigmergicXRAG\ApiRouter;
use StigmergicXRAG\AuthService;
use StigmergicXRAG\Database;
use StigmergicXRAG\PredictionService;
use StigmergicXRAG\ResearchClient;

header('Content-Type: application/json; charset=utf-8');
header('Cache-Control: no-store');
header('X-Content-Type-Options: nosniff');
header('Vary: Origin');

function respond(int $status, array $data): never
{
    http_response_code($status);

    echo json_encode(
        $data,
        JSON_UNESCAPED_SLASHES
        | JSON_INVALID_UTF8_SUBSTITUTE
    );

    exit;
}

$allowedOrigins = getenv('XRAG_ALLOWED_ORIGINS');

if ($allowedOrigins === false) {
    $allowedOrigins =
        'http://localhost:3000,http://127.0.0.1:3000';
}

$origins = array_map(
    'trim',
    explode(',', $allowedOrigins)
);

$origin = $_SERVER['HTTP_ORIGIN'] ?? '';

if ($origin !== '') {
    if (!in_array($origin, $origins, true)) {
        respond(403, [
            'error' => 'Origin is not allowed.'
        ]);
    }

    header(
        'Access-Control-Allow-Origin: ' . $origin
    );

    header(
        'Access-Control-Allow-Methods: GET, POST, OPTIONS'
    );

    header(
        'Access-Control-Allow-Headers: Content-Type, Authorization'
    );

    header('Access-Control-Max-Age: 600');
}

$method = $_SERVER['REQUEST_METHOD'] ?? 'GET';

if ($method === 'OPTIONS') {
    http_response_code(204);
    exit;
}

try {
    $path = parse_url(
        $_SERVER['REQUEST_URI'] ?? '/',
        PHP_URL_PATH
    );

    if (!is_string($path)) {
        throw new ApiException(
            400,
            'Invalid request path.'
        );
    }

    $body = [];

    if ($method === 'POST') {
        $contentType = strtolower(
            trim(
                explode(
                    ';',
                    $_SERVER['CONTENT_TYPE'] ?? ''
                )[0]
            )
        );

        if ($contentType !== 'application/json') {
            throw new ApiException(
                415,
                'Content-Type must be application/json.'
            );
        }

        $raw = file_get_contents(
            'php://input',
            false,
            null,
            0,
            65537
        );

        if ($raw === false) {
            throw new ApiException(
                400,
                'Unable to read request body.'
            );
        }

        if (strlen($raw) > 65536) {
            throw new ApiException(
                413,
                'Request body is too large.'
            );
        }

        try {
            $body = json_decode(
                $raw,
                true,
                512,
                JSON_THROW_ON_ERROR
            );
        } catch (JsonException) {
            throw new ApiException(
                400,
                'Invalid JSON request.'
            );
        }

        if (
            !is_array($body)
            || !str_starts_with(ltrim($raw), '{')
        ) {
            throw new ApiException(
                400,
                'Expected a JSON object.'
            );
        }
    }

    $token = '';

    $authorization =
        $_SERVER['HTTP_AUTHORIZATION'] ?? '';

    if (
        preg_match(
            '/^Bearer ([a-f0-9]{64})$/i',
            $authorization,
            $matches
        )
    ) {
        $token = $matches[1];
    }

    $pdo = Database::connect();

    $research = new ResearchClient();

    $auth = new AuthService($pdo);

    $allowLiveLlm = filter_var(
        getenv('XRAG_ALLOW_LIVE_LLM') ?: 'false',
        FILTER_VALIDATE_BOOLEAN
    );

    $predictions = new PredictionService(
        $pdo,
        $research,
        $allowLiveLlm
    );

    $router = new ApiRouter(
        $auth,
        $predictions,
        $research
    );

    $result = $router->dispatch(
        $method,
        $path,
        $body,
        $token,
        $_GET
    );

    respond(
        $result['status'],
        $result['data']
    );

} catch (ApiException $exception) {
    respond(
        $exception->status,
        ['error' => $exception->getMessage()]
    );

} catch (Throwable $exception) {
    error_log(
        'XRAG API error: '
        . get_class($exception)
    );

    respond(500, [
        'error' => 'An internal server error occurred.'
    ]);
}