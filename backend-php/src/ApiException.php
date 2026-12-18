<?php

declare(strict_types=1);

namespace StigmergicXRAG;

use RuntimeException;

final class ApiException extends RuntimeException
{
    public function __construct(
        public readonly int $status,
        string $message
    ) {
        parent::__construct($message, $status);
    }
}