<?php

declare(strict_types=1);

namespace StigmergicXRAG\Tests;

use PDO;
use PHPUnit\Framework\TestCase;
use StigmergicXRAG\ApiException;
use StigmergicXRAG\AuthService;
use StigmergicXRAG\Database;

final class AuthServiceTest extends TestCase
{
    private PDO $pdo;

    private AuthService $auth;

    private const PASSWORD = 'test-password-123';

    protected function setUp(): void
    {
        $this->pdo = Database::connect(':memory:');

        $this->auth = new AuthService(
            $this->pdo
        );
    }

    private function registerUser(): array
    {
        return $this->auth->register(
            'Test User',
            'test@example.com',
            self::PASSWORD
        );
    }

    public function testRegistrationAndPasswordHashing(): void
    {
        $user = $this->registerUser();

        $this->assertGreaterThan(0, $user['id']);

        $this->assertSame(
            'test@example.com',
            $user['email']
        );

        $this->assertArrayNotHasKey(
            'password_hash',
            $user
        );

        $hash = $this->pdo->query(
            'SELECT password_hash FROM users'
        )->fetchColumn();

        $this->assertNotSame(
            self::PASSWORD,
            $hash
        );

        $this->assertTrue(
            password_verify(
                self::PASSWORD,
                (string) $hash
            )
        );
    }

    public function testDuplicateRegistration(): void
    {
        $this->registerUser();

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(409);

        $this->auth->register(
            'Duplicate User',
            'TEST@example.com',
            self::PASSWORD
        );
    }

    public function testInvalidEmail(): void
    {
        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(400);

        $this->auth->register(
            'Test User',
            'invalid-email',
            self::PASSWORD
        );
    }

    public function testShortPassword(): void
    {
        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(400);

        $this->auth->register(
            'Test User',
            'test@example.com',
            'short'
        );
    }

    public function testSuccessfulLogin(): void
    {
        $user = $this->registerUser();

        $result = $this->auth->login(
            'test@example.com',
            self::PASSWORD
        );

        $this->assertSame(
            64,
            strlen($result['token'])
        );

        $this->assertSame(
            'Bearer',
            $result['token_type']
        );

        $this->assertGreaterThan(
            time(),
            $result['expires_at']
        );

        $this->assertSame(
            $user,
            $result['user']
        );

        $storedHash = $this->pdo->query(
            'SELECT token_hash FROM auth_tokens'
        )->fetchColumn();

        $this->assertSame(
            hash('sha256', $result['token']),
            $storedHash
        );

        $this->assertSame(
            $user,
            $this->auth->authenticate(
                $result['token']
            )
        );
    }

    public function testIncorrectPassword(): void
    {
        $this->registerUser();

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(401);

        $this->auth->login(
            'test@example.com',
            'incorrect-password'
        );
    }

    public function testUnknownUser(): void
    {
        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(401);

        $this->auth->login(
            'unknown@example.com',
            self::PASSWORD
        );
    }

    public function testInvalidToken(): void
    {
        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(401);

        $this->auth->authenticate(
            'invalid-token'
        );
    }

    public function testExpiredToken(): void
    {
        $this->registerUser();

        $result = $this->auth->login(
            'test@example.com',
            self::PASSWORD
        );

        $statement = $this->pdo->prepare(
            'UPDATE auth_tokens
             SET expires_at = ?'
        );

        $statement->execute([
            time() - 1
        ]);

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(401);

        $this->auth->authenticate(
            $result['token']
        );
    }

    public function testLogoutRevokesToken(): void
    {
        $this->registerUser();

        $result = $this->auth->login(
            'test@example.com',
            self::PASSWORD
        );

        $this->auth->logout(
            $result['token']
        );

        $count = $this->pdo->query(
            'SELECT COUNT(*) FROM auth_tokens'
        )->fetchColumn();

        $this->assertSame(
            0,
            (int) $count
        );

        $this->expectException(
            ApiException::class
        );

        $this->expectExceptionCode(401);

        $this->auth->authenticate(
            $result['token']
        );
    }
}