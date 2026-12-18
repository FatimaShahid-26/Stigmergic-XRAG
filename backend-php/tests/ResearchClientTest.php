<?php

declare(strict_types=1);

namespace StigmergicXRAG\Tests;

use PHPUnit\Framework\TestCase;
use RuntimeException;
use StigmergicXRAG\ApiException;
use StigmergicXRAG\ResearchClient;
use StigmergicXRAG\ResearchGateway;

final class ResearchClientTest extends TestCase
{
    public function testClientImplementsGateway(): void
    {
        $client = new ResearchClient(
            'http://backend:5000'
        );

        $this->assertInstanceOf(
            ResearchGateway::class,
            $client
        );
    }

    public function testInvalidBaseUrl(): void
    {
        $this->expectException(
            RuntimeException::class
        );

        new ResearchClient(
            'invalid-url'
        );
    }

    public function testUnsupportedEndpoint(): void
    {
        $client = new ResearchClient(
            'http://backend:5000'
        );

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(400);

        $client->request(
            'GET',
            '/unsupported'
        );
    }

    public function testUnsupportedMethod(): void
    {
        $client = new ResearchClient(
            'http://backend:5000'
        );

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(400);

        $client->request(
            'DELETE',
            '/api/predict'
        );
    }

    public function testGetRequestCannotHaveBody(): void
    {
        $client = new ResearchClient(
            'http://backend:5000'
        );

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(400);

        $client->request(
            'GET',
            '/api/health',
            ['test' => true]
        );
    }

    public function testExternalEndpointRejected(): void
    {
        $client = new ResearchClient(
            'http://backend:5000'
        );

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(400);

        $client->request(
            'GET',
            'https://example.com'
        );
    }
}