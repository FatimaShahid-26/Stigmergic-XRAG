<?php

declare(strict_types=1);

namespace StigmergicXRAG\Tests;

use PDO;
use PDOException;
use PHPUnit\Framework\TestCase;
use StigmergicXRAG\Database;

final class DatabaseTest extends TestCase
{
    private PDO $pdo;

    protected function setUp(): void
    {
        $this->pdo = Database::connect(':memory:');
    }

    private function createUser(): int
    {
        $statement = $this->pdo->prepare(
            'INSERT INTO users
             (name, email, password_hash)
             VALUES (?, ?, ?)'
        );

        $statement->execute([
            'Test User',
            'test@example.com',
            password_hash(
                'test-password-123',
                PASSWORD_DEFAULT
            )
        ]);

        return (int) $this->pdo->lastInsertId();
    }

    public function testDatabaseConnection(): void
    {
        $this->assertInstanceOf(
            PDO::class,
            $this->pdo
        );
    }

    public function testRequiredTablesExist(): void
    {
        $tables = $this->pdo->query(
            "SELECT name FROM sqlite_master
             WHERE type = 'table'
             AND name NOT LIKE 'sqlite_%'
             ORDER BY name"
        )->fetchAll(PDO::FETCH_COLUMN);

        $this->assertSame(
            ['auth_tokens', 'predictions', 'users'],
            $tables
        );
    }

    public function testUserInsertion(): void
    {
        $id = $this->createUser();

        $this->assertGreaterThan(0, $id);

        $count = $this->pdo->query(
            'SELECT COUNT(*) FROM users'
        )->fetchColumn();

        $this->assertSame(1, (int) $count);
    }

    public function testDuplicateEmailRejected(): void
    {
        $this->createUser();

        $this->expectException(PDOException::class);

        $this->createUser();
    }

    public function testForeignKeyEnforcement(): void
    {
        $this->expectException(PDOException::class);

        $statement = $this->pdo->prepare(
            'INSERT INTO predictions
             (user_id, startup_name, input_json, result_json)
             VALUES (?, ?, ?, ?)'
        );

        $statement->execute([
            999,
            'Example Startup',
            '{}',
            '{}'
        ]);
    }

    public function testIdempotentInitialization(): void
    {
        $this->createUser();

        Database::initialize($this->pdo);

        $count = $this->pdo->query(
            'SELECT COUNT(*) FROM users'
        )->fetchColumn();

        $this->assertSame(1, (int) $count);
    }

    public function testCascadeDeletion(): void
    {
        $id = $this->createUser();

        $prediction = $this->pdo->prepare(
            'INSERT INTO predictions
             (user_id, startup_name, input_json, result_json)
             VALUES (?, ?, ?, ?)'
        );

        $prediction->execute([
            $id,
            'Example Startup',
            '{}',
            '{}'
        ]);

        $token = $this->pdo->prepare(
            'INSERT INTO auth_tokens
             (token_hash, user_id, expires_at)
             VALUES (?, ?, ?)'
        );

        $token->execute([
            hash('sha256', 'example-test-token'),
            $id,
            time() + 3600
        ]);

        $delete = $this->pdo->prepare(
            'DELETE FROM users WHERE id = ?'
        );

        $delete->execute([$id]);

        foreach (['auth_tokens', 'predictions'] as $table) {
            $count = $this->pdo->query(
                'SELECT COUNT(*) FROM ' . $table
            )->fetchColumn();

            $this->assertSame(0, (int) $count);
        }
    }
}