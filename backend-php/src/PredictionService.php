<?php

declare(strict_types=1);

namespace StigmergicXRAG;

use PDO;

final class PredictionService
{
    public function __construct(
        private readonly PDO $pdo,
        private readonly ResearchGateway $research,
        private readonly bool $allowLiveLlm = false
    ) {
    }

    public function preview(array $input): array
    {
        return $this->research->request(
            'POST',
            '/api/validate-input',
            $input
        );
    }

    public function predict(
        int $userId,
        array $input
    ): array {
        $startupName = $input['startup_name'] ?? null;

        if (!is_string($startupName)) {
            throw new ApiException(
                400,
                'Startup name is required.'
            );
        }

        $startupName = trim($startupName);

        if (
            $startupName === ''
            || strlen($startupName) > 150
        ) {
            throw new ApiException(
                400,
                'Startup name must contain 1 to 150 bytes.'
            );
        }

        unset($input['startup_name']);

        $useLlm = $input['use_llm'] ?? false;

        if (!is_bool($useLlm)) {
            throw new ApiException(
                400,
                'use_llm must be a JSON boolean.'
            );
        }

        if ($useLlm && !$this->allowLiveLlm) {
            throw new ApiException(
                403,
                'Live LLM inference is disabled.'
            );
        }

        $input['use_llm'] = $useLlm;

        $response = $this->research->request(
            'POST',
            '/api/predict',
            $input
        );

        if ($response['status'] !== 200) {
            return $response;
        }

        $result = $response['data'];

        if (!array_key_exists('prediction', $result)) {
            throw new ApiException(
                502,
                'Research prediction response is incomplete.'
            );
        }

        $statement = $this->pdo->prepare(
            'INSERT INTO predictions
             (
                user_id,
                startup_name,
                input_json,
                result_json
             )
             VALUES (?, ?, ?, ?)'
        );

        $statement->execute([
            $userId,
            $startupName,
            json_encode(
                $input,
                JSON_THROW_ON_ERROR
            ),
            json_encode(
                $result,
                JSON_THROW_ON_ERROR
            )
        ]);

        $result['record_id'] = (int)
            $this->pdo->lastInsertId();

        $result['startup_name'] = $startupName;

        return [
            'status' => 200,
            'data' => $result
        ];
    }

    public function history(int $userId): array
    {
        $statement = $this->pdo->prepare(
            'SELECT id, startup_name, created_at
             FROM predictions
             WHERE user_id = ?
             ORDER BY id DESC
             LIMIT 100'
        );

        $statement->execute([$userId]);

        $rows = $statement->fetchAll();

        return [
            'predictions' => $rows,
            'count' => count($rows)
        ];
    }

    public function details(
        int $userId,
        int $predictionId
    ): array {
        $statement = $this->pdo->prepare(
            'SELECT
                id,
                startup_name,
                input_json,
                result_json,
                created_at
             FROM predictions
             WHERE id = ?
             AND user_id = ?'
        );

        $statement->execute([
            $predictionId,
            $userId
        ]);

        $record = $statement->fetch();

        if (!is_array($record)) {
            throw new ApiException(
                404,
                'Prediction record not found.'
            );
        }

        return [
            'id' => (int) $record['id'],
            'startup_name' => $record['startup_name'],
            'created_at' => (int) $record['created_at'],
            'input' => json_decode(
                (string) $record['input_json'],
                true,
                512,
                JSON_THROW_ON_ERROR
            ),
            'result' => json_decode(
                (string) $record['result_json'],
                true,
                512,
                JSON_THROW_ON_ERROR
            )
        ];
    }
}