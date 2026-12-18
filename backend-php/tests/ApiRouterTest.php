<?php

declare(strict_types=1);

namespace StigmergicXRAG\Tests;

use PHPUnit\Framework\TestCase;
use StigmergicXRAG\ApiException;
use StigmergicXRAG\ApiRouter;
use StigmergicXRAG\AuthService;
use StigmergicXRAG\Database;
use StigmergicXRAG\PredictionService;
use StigmergicXRAG\ResearchGateway;

final class ApiRouterTest extends TestCase
{
    private ApiRouter $router;

    private ResearchGateway $research;

    protected function setUp(): void
    {
        $pdo = Database::connect(':memory:');

        $this->research = $this->createMock(
            ResearchGateway::class
        );

        $this->router = new ApiRouter(
            new AuthService($pdo),
            new PredictionService(
                $pdo,
                $this->research
            ),
            $this->research
        );
    }

    private function login(): string
    {
        $registered = $this->router->dispatch(
            'POST',
            '/api/auth/register',
            [
                'name' => 'Router Test User',
                'email' => 'router@example.com',
                'password' => 'test-password-123'
            ]
        );

        $this->assertSame(
            201,
            $registered['status']
        );

        $login = $this->router->dispatch(
            'POST',
            '/api/auth/login',
            [
                'email' => 'router@example.com',
                'password' => 'test-password-123'
            ]
        );

        $this->assertSame(
            200,
            $login['status']
        );

        return $login['data']['token'];
    }

    public function testPublicHealth(): void
    {
        $result = $this->router->dispatch(
            'GET',
            '/api/health'
        );

        $this->assertSame(
            200,
            $result['status']
        );

        $this->assertSame(
            'ready',
            $result['data']['status']
        );
    }

    public function testProtectedEndpointRequiresToken(): void
    {
        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(401);

        $this->router->dispatch(
            'GET',
            '/api/predictions'
        );
    }

    public function testRegistrationAndAuthentication(): void
    {
        $token = $this->login();

        $result = $this->router->dispatch(
            'GET',
            '/api/auth/me',
            [],
            $token
        );

        $this->assertSame(
            'router@example.com',
            $result['data']['user']['email']
        );
    }

    public function testLogoutRevokesAccess(): void
    {
        $token = $this->login();

        $result = $this->router->dispatch(
            'POST',
            '/api/auth/logout',
            [],
            $token
        );

        $this->assertSame(
            200,
            $result['status']
        );

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(401);

        $this->router->dispatch(
            'GET',
            '/api/auth/me',
            [],
            $token
        );
    }

    public function testPredictionAndHistoryFlow(): void
    {
        $token = $this->login();

        $this->research
            ->method('request')
            ->willReturn([
                'status' => 200,
                'data' => [
                    'prediction' => 'SUCCESS',
                    'prediction_source' =>
                        'local_weighted_lr',
                    'api_requests' => 0
                ]
            ]);

        $prediction = $this->router->dispatch(
            'POST',
            '/api/predict',
            [
                'startup_name' => 'Test Startup',
                'use_llm' => false
            ],
            $token
        );

        $this->assertSame(
            200,
            $prediction['status']
        );

        $recordId = $prediction['data']['record_id'];

        $history = $this->router->dispatch(
            'GET',
            '/api/predictions',
            [],
            $token
        );

        $this->assertSame(
            1,
            $history['data']['count']
        );

        $details = $this->router->dispatch(
            'GET',
            '/api/predictions/' . $recordId,
            [],
            $token
        );

        $this->assertSame(
            'SUCCESS',
            $details['data']['result']['prediction']
        );
    }

    public function testResearchExplorerForwarding(): void
    {
        $token = $this->login();

        $this->research
            ->expects($this->once())
            ->method('request')
            ->with('GET', '/api/overview')
            ->willReturn([
                'status' => 200,
                'data' => [
                    'companies' => 58
                ]
            ]);

        $result = $this->router->dispatch(
            'GET',
            '/api/overview',
            [],
            $token
        );

        $this->assertSame(
            58,
            $result['data']['companies']
        );
    }

    public function testInvalidRegistrationField(): void
    {
        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(400);

        $this->router->dispatch(
            'POST',
            '/api/auth/register',
            [
                'name' => 'Test User',
                'email' => 123,
                'password' => 'test-password-123'
            ]
        );
    }

    public function testUnknownEndpoint(): void
    {
        $token = $this->login();

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(404);

        $this->router->dispatch(
            'GET',
            '/api/unknown',
            [],
            $token
        );
    }
}