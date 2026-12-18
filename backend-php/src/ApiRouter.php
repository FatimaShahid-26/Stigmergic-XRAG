<?php

declare(strict_types=1);

namespace StigmergicXRAG;

final class ApiRouter
{
    private const RESEARCH_ENDPOINTS = [
        '/api/overview',
        '/api/startups',
        '/api/reliability',
        '/api/tables/metrics',
        '/api/tables/llm-metrics',
        '/api/tables/optimization',
        '/api/tables/grounding',
        '/api/tables/statistics',
        '/api/tables/grounding-statistics',
        '/api/tables/citations'
    ];

    public function __construct(
        private readonly AuthService $auth,
        private readonly PredictionService $predictions,
        private readonly ResearchGateway $research
    ) {
    }

    public function dispatch(
        string $method,
        string $path,
        array $body = [],
        string $token = '',
        array $query = []
    ): array {
        $method = strtoupper($method);

        // Public application health.
        if ($method === 'GET' && $path === '/api/health') {
            return $this->ok([
                'status' => 'ready',
                'service' => 'stigmergic-xrag-php',
                'version' => '1.0.0',
                'database' => 'connected'
            ]);
        }

        // Public research engine health.
        if (
            $method === 'GET'
            && $path === '/api/prediction-health'
        ) {
            return $this->research->request(
                'GET',
                '/api/prediction-health'
            );
        }

        // User registration.
        if (
            $method === 'POST'
            && $path === '/api/auth/register'
        ) {
            $user = $this->auth->register(
                $this->stringField($body, 'name'),
                $this->stringField($body, 'email'),
                $this->stringField($body, 'password')
            );

            return $this->ok([
                'message' => 'Registration successful.',
                'user' => $user
            ], 201);
        }

        // User login.
        if (
            $method === 'POST'
            && $path === '/api/auth/login'
        ) {
            return $this->ok(
                $this->auth->login(
                    $this->stringField($body, 'email'),
                    $this->stringField($body, 'password')
                )
            );
        }

        // Available research models.
        if ($method === 'GET' && $path === '/api/models') {
            return $this->research->request(
                'GET',
                '/api/models'
            );
        }

        // All remaining routes require authentication.
        if ($token === '') {
            throw new ApiException(
                401,
                'Authentication is required.'
            );
        }

        $user = $this->auth->authenticate($token);

        $userId = $user['id'];

        // Current user.
        if (
            $method === 'GET'
            && $path === '/api/auth/me'
        ) {
            return $this->ok([
                'user' => $user
            ]);
        }

        // Logout.
        if (
            $method === 'POST'
            && $path === '/api/auth/logout'
        ) {
            $this->auth->logout($token);

            return $this->ok([
                'message' => 'Logout successful.'
            ]);
        }

        // Feature engineering preview.
        if (
            $method === 'POST'
            && $path === '/api/validate-input'
        ) {
            return $this->predictions->preview($body);
        }

        // Startup prediction.
        if (
            $method === 'POST'
            && $path === '/api/predict'
        ) {
            return $this->predictions->predict(
                $userId,
                $body
            );
        }

        // Personal prediction history.
        if (
            $method === 'GET'
            && $path === '/api/predictions'
        ) {
            return $this->ok(
                $this->predictions->history($userId)
            );
        }

        // Individual prediction records.
        if (
            $method === 'GET'
            && preg_match(
                '#^/api/predictions/([1-9][0-9]*)$#',
                $path,
                $matches
            )
        ) {
            return $this->ok(
                $this->predictions->details(
                    $userId,
                    (int) $matches[1]
                )
            );
        }

        // Research Explorer endpoints.
        if (
            $method === 'GET'
            && in_array(
                $path,
                self::RESEARCH_ENDPOINTS,
                true
            )
        ) {
            return $this->research->request(
                'GET',
                $path
            );
        }

        // Saved historical prediction.
        if (
            $method === 'GET'
            && $path === '/api/prediction'
        ) {
            return $this->research->request(
                'GET',
                $path,
                null,
                [
                    'query_id' => $this->stringField(
                        $query,
                        'query_id'
                    ),
                    'method' => $this->stringField(
                        $query,
                        'method'
                    )
                ]
            );
        }

        throw new ApiException(
            404,
            'API endpoint not found.'
        );
    }

    private function stringField(
        array $data,
        string $field
    ): string {
        $value = $data[$field] ?? null;

        if (!is_string($value) || $value === '') {
            throw new ApiException(
                400,
                $field . ' must be a non-empty string.'
            );
        }

        return $value;
    }

    private function ok(
        array $data,
        int $status = 200
    ): array {
        return [
            'status' => $status,
            'data' => $data
        ];
    }
}