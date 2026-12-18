<?php

declare(strict_types=1);

namespace StigmergicXRAG;

use JsonException;
use RuntimeException;

final class ResearchClient implements ResearchGateway
{
    private string $baseUrl;

    private const ALLOWED_GET_ENDPOINTS = [
        '/api/health',
        '/api/prediction-health',
        '/api/models',
        '/api/overview',
        '/api/startups',
        '/api/prediction',
        '/api/reliability',
        '/api/tables/metrics',
        '/api/tables/llm-metrics',
        '/api/tables/optimization',
        '/api/tables/grounding',
        '/api/tables/statistics',
        '/api/tables/grounding-statistics',
        '/api/tables/citations'
    ];

    private const ALLOWED_POST_ENDPOINTS = [
        '/api/validate-input',
        '/api/predict'
    ];

    public function __construct(
        ?string $baseUrl = null
    ) {
        if ($baseUrl === null) {
            $configured = getenv('XRAG_RESEARCH_URL');

            $baseUrl = $configured !== false
                && $configured !== ''
                ? $configured
                : 'http://backend:5000';
        }

        $parts = parse_url($baseUrl);

        if (
            $parts === false
            || !isset($parts['host'], $parts['scheme'])
            || !in_array(
                $parts['scheme'],
                ['http', 'https'],
                true
            )
            || isset($parts['user'])
            || isset($parts['pass'])
            || isset($parts['query'])
            || isset($parts['fragment'])
        ) {
            throw new RuntimeException(
                'Invalid research service URL.'
            );
        }

        $this->baseUrl = rtrim($baseUrl, '/');
    }

    public function request(
        string $method,
        string $path,
        ?array $body = null,
        array $query = []
    ): array {
        $method = strtoupper($method);

        $allowed = match ($method) {
            'GET' => self::ALLOWED_GET_ENDPOINTS,
            'POST' => self::ALLOWED_POST_ENDPOINTS,
            default => []
        };

        if (!in_array($path, $allowed, true)) {
            throw new ApiException(
                400,
                'Unsupported research endpoint.'
            );
        }

        if ($method === 'GET' && $body !== null) {
            throw new ApiException(
                400,
                'GET requests cannot contain a body.'
            );
        }

        $url = $this->baseUrl . $path;

        if ($query !== []) {
            $url .= '?' . http_build_query(
                $query,
                '',
                '&',
                PHP_QUERY_RFC3986
            );
        }

        $curl = curl_init($url);

        if ($curl === false) {
            throw new ApiException(
                503,
                'Unable to initialize research client.'
            );
        }

        try {
            curl_setopt_array($curl, [
                CURLOPT_RETURNTRANSFER => true,
                CURLOPT_CUSTOMREQUEST => $method,
                CURLOPT_CONNECTTIMEOUT => 5,
                CURLOPT_TIMEOUT => 90,
                CURLOPT_FOLLOWLOCATION => false,
                CURLOPT_HTTPHEADER => [
                    'Accept: application/json',
                    'Content-Type: application/json'
                ]
            ]);

            if ($method === 'POST') {
                curl_setopt(
                    $curl,
                    CURLOPT_POSTFIELDS,
                    json_encode(
                        $body ?? [],
                        JSON_THROW_ON_ERROR
                    )
                );
            }

            $response = curl_exec($curl);

            if (!is_string($response)) {
                throw new ApiException(
                    503,
                    'Research service is unavailable.'
                );
            }

            $status = (int) curl_getinfo(
                $curl,
                CURLINFO_RESPONSE_CODE
            );

            try {
                $data = json_decode(
                    $response,
                    true,
                    512,
                    JSON_THROW_ON_ERROR
                );
            } catch (JsonException) {
                throw new ApiException(
                    502,
                    'Invalid response from research service.'
                );
            }

            if (!is_array($data)) {
                throw new ApiException(
                    502,
                    'Unexpected research response format.'
                );
            }

            return [
                'status' => $status,
                'data' => $data
            ];
        } finally {
            curl_close($curl);
        }
    }
}