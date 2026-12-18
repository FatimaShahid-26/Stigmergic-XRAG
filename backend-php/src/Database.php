<?php

declare(strict_types=1);

namespace StigmergicXRAG;

use PDO;
use RuntimeException;

final class Database
{
    public static function connect(?string $path = null): PDO
    {
        if ($path === null) {
            $configuredPath = getenv('XRAG_DB_PATH');

            $path = $configuredPath !== false
                && $configuredPath !== ''
                ? $configuredPath
                : dirname(__DIR__) . '/storage/xrag.sqlite';
        }

        if ($path !== ':memory:') {
            $directory = dirname($path);

            if (
                !is_dir($directory)
                && !mkdir($directory, 0700, true)
                && !is_dir($directory)
            ) {
                throw new RuntimeException(
                    'Unable to create database directory.'
                );
            }
        }

        $pdo = new PDO('sqlite:' . $path);

        $pdo->setAttribute(
            PDO::ATTR_ERRMODE,
            PDO::ERRMODE_EXCEPTION
        );

        $pdo->setAttribute(
            PDO::ATTR_DEFAULT_FETCH_MODE,
            PDO::FETCH_ASSOC
        );

        $pdo->exec('PRAGMA foreign_keys = ON');

        $pdo->exec('PRAGMA busy_timeout = 5000');

        self::initialize($pdo);

        return $pdo;
    }

    public static function initialize(PDO $pdo): void
    {
        $schemaPath = dirname(__DIR__)
            . '/database/schema.sql';

        $schema = file_get_contents($schemaPath);

        if ($schema === false) {
            throw new RuntimeException(
                'Unable to read database schema.'
            );
        }

        $pdo->beginTransaction();

        try {
            $pdo->exec($schema);

            $pdo->commit();
        } catch (\Throwable $exception) {
            if ($pdo->inTransaction()) {
                $pdo->rollBack();
            }

            throw $exception;
        }
    }
}