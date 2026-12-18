<?php

declare(strict_types=1);

namespace StigmergicXRAG\Tests;

use PDO;
use PHPUnit\Framework\TestCase;
use StigmergicXRAG\ApiException;
use StigmergicXRAG\Database;
use StigmergicXRAG\PredictionService;
use StigmergicXRAG\ResearchGateway;

final class PredictionServiceTest extends TestCase
{
    private PDO $pdo;

    private int $userId;

    private int $secondUserId;

    protected function setUp(): void
    {
        $this->pdo = Database::connect(':memory:');

        $this->userId = $this->createUser(
            'first@example.com'
        );

        $this->secondUserId = $this->createUser(
            'second@example.com'
        );
    }

    private function createUser(string $email): int
    {
        $statement = $this->pdo->prepare(
            'INSERT INTO users
             (name, email, password_hash)
             VALUES (?, ?, ?)'
        );

        $statement->execute([
            'Test User',
            $email,
            'test-only-placeholder'
        ]);

        return (int) $this->pdo->lastInsertId();
    }

    private function startupInput(): array
    {
        return [
            'startup_name' => 'Demo Startup',
            'total_funding' => 1500000,
            'funding_rounds' => 2,
            'company_age' => 3,
            'milestones' => 4,
            'relationships' => 8,
            'distinct_people' => 6,
            'funding_amount_coverage' => 1.0,
            'prediction_date' => '2010-06-15'
        ];
    }

    private function predictionCount(): int
    {
        return (int) $this->pdo->query(
            'SELECT COUNT(*) FROM predictions'
        )->fetchColumn();
    }

    public function testFeaturePreview(): void
    {
        $research = $this->createMock(
            ResearchGateway::class
        );

        $input = $this->startupInput();

        unset($input['startup_name']);

        $research->expects($this->once())
            ->method('request')
            ->with(
                'POST',
                '/api/validate-input',
                $input
            )
            ->willReturn([
                'status' => 200,
                'data' => [
                    'valid' => true,
                    'features' => [
                        'company_age' => 3
                    ]
                ]
            ]);

        $service = new PredictionService(
            $this->pdo,
            $research
        );

        $result = $service->preview($input);

        $this->assertSame(
            200,
            $result['status']
        );

        $this->assertTrue(
            $result['data']['valid']
        );

        $this->assertSame(
            0,
            $this->predictionCount()
        );
    }

    public function testSuccessfulPredictionIsSaved(): void
    {
        $research = $this->createMock(
            ResearchGateway::class
        );

        $input = $this->startupInput();

        $expected = $input;

        unset($expected['startup_name']);

        $expected['use_llm'] = false;

        $research->expects($this->once())
            ->method('request')
            ->with(
                'POST',
                '/api/predict',
                $expected
            )
            ->willReturn([
                'status' => 200,
                'data' => [
                    'prediction' => 'SUCCESS',
                    'prediction_source' =>
                        'local_weighted_lr',
                    'api_requests' => 0
                ]
            ]);

        $service = new PredictionService(
            $this->pdo,
            $research
        );

        $result = $service->predict(
            $this->userId,
            $input
        );

        $this->assertSame(
            200,
            $result['status']
        );

        $this->assertGreaterThan(
            0,
            $result['data']['record_id']
        );

        $this->assertSame(
            'Demo Startup',
            $result['data']['startup_name']
        );

        $this->assertSame(
            1,
            $this->predictionCount()
        );
    }

    public function testFailedPredictionIsNotSaved(): void
    {
        $research = $this->createMock(
            ResearchGateway::class
        );

        $research->method('request')
            ->willReturn([
                'status' => 400,
                'data' => [
                    'error' => 'Invalid startup features'
                ]
            ]);

        $service = new PredictionService(
            $this->pdo,
            $research
        );

        $result = $service->predict(
            $this->userId,
            $this->startupInput()
        );

        $this->assertSame(
            400,
            $result['status']
        );

        $this->assertSame(
            0,
            $this->predictionCount()
        );
    }

    public function testMissingStartupName(): void
    {
        $research = $this->createMock(
            ResearchGateway::class
        );

        $research->expects($this->never())
            ->method('request');

        $service = new PredictionService(
            $this->pdo,
            $research
        );

        $input = $this->startupInput();

        unset($input['startup_name']);

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(400);

        $service->predict(
            $this->userId,
            $input
        );
    }

    public function testLiveLlmDisabledByDefault(): void
    {
        $research = $this->createMock(
            ResearchGateway::class
        );

        $research->expects($this->never())
            ->method('request');

        $service = new PredictionService(
            $this->pdo,
            $research
        );

        $input = $this->startupInput();

        $input['use_llm'] = true;

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(403);

        $service->predict(
            $this->userId,
            $input
        );
    }

    public function testInvalidLlmFlag(): void
    {
        $research = $this->createMock(
            ResearchGateway::class
        );

        $research->expects($this->never())
            ->method('request');

        $service = new PredictionService(
            $this->pdo,
            $research
        );

        $input = $this->startupInput();

        $input['use_llm'] = 'true';

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(400);

        $service->predict(
            $this->userId,
            $input
        );
    }

    public function testIncompleteResearchResponse(): void
    {
        $research = $this->createMock(
            ResearchGateway::class
        );

        $research->method('request')
            ->willReturn([
                'status' => 200,
                'data' => []
            ]);

        $service = new PredictionService(
            $this->pdo,
            $research
        );

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(502);

        $service->predict(
            $this->userId,
            $this->startupInput()
        );
    }

    public function testHistoryAndOwnership(): void
    {
        $research = $this->createMock(
            ResearchGateway::class
        );

        $research->method('request')
            ->willReturn([
                'status' => 200,
                'data' => [
                    'prediction' => 'SUCCESS'
                ]
            ]);

        $service = new PredictionService(
            $this->pdo,
            $research
        );

        $result = $service->predict(
            $this->userId,
            $this->startupInput()
        );

        $recordId = $result['data']['record_id'];

        $history = $service->history(
            $this->userId
        );

        $this->assertSame(
            1,
            $history['count']
        );

        $this->assertSame(
            'Demo Startup',
            $history['predictions'][0]['startup_name']
        );

        $details = $service->details(
            $this->userId,
            $recordId
        );

        $this->assertSame(
            'SUCCESS',
            $details['result']['prediction']
        );

        $otherHistory = $service->history(
            $this->secondUserId
        );

        $this->assertSame(
            0,
            $otherHistory['count']
        );

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(404);

        $service->details(
            $this->secondUserId,
            $recordId
        );
    }
}