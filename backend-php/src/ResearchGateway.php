<?php

declare(strict_types=1);

namespace StigmergicXRAG;

interface ResearchGateway
{
    /**
     * @param array<string, mixed>|null $body
     * @param array<string, string> $query
     * @return array{status: int, data: array<string, mixed>}
     */
    public function request(
        string $method,
        string $path,
        ?array $body = null,
        array $query = []
    ): array;
}