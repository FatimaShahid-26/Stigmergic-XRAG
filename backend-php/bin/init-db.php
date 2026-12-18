<?php

declare(strict_types=1);

require dirname(__DIR__) . '/vendor/autoload.php';

use StigmergicXRAG\Database;

$pdo = Database::connect();

echo str_repeat('=', 65) . PHP_EOL;
echo 'STIGMERGIC-XRAG DATABASE INITIALIZATION' . PHP_EOL;
echo str_repeat('=', 65) . PHP_EOL;

$tables = $pdo->query(
    "SELECT name FROM sqlite_master
     WHERE type = 'table'
     AND name NOT LIKE 'sqlite_%'
     ORDER BY name"
)->fetchAll(PDO::FETCH_COLUMN);

$expected = [
    'auth_tokens',
    'predictions',
    'users'
];

foreach ($tables as $table) {
    echo 'PASS: Table available - '
        . $table . PHP_EOL;
}

if ($tables !== $expected) {
    throw new RuntimeException(
        'Unexpected database schema.'
    );
}

echo PHP_EOL;
echo 'Total application tables: '
    . count($tables) . PHP_EOL;

echo 'PASS: Database initialization complete.'
    . PHP_EOL;