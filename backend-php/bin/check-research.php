<?php

declare(strict_types=1);

require dirname(__DIR__) . '/vendor/autoload.php';

use StigmergicXRAG\ResearchClient;

$client = new ResearchClient();

echo str_repeat('=', 70) . PHP_EOL;
echo 'PHP TO PYTHON RESEARCH ENGINE INTEGRATION' . PHP_EOL;
echo str_repeat('=', 70) . PHP_EOL;

function verifyResponse(
    string $name,
    array $response
): void {
    echo $name
        . ': HTTP '
        . $response['status']
        . PHP_EOL;

    if ($response['status'] !== 200) {
        echo json_encode(
            $response['data'],
            JSON_PRETTY_PRINT
        ) . PHP_EOL;

        throw new RuntimeException(
            $name . ' failed.'
        );
    }

    echo 'PASS: ' . $name . PHP_EOL;
}

echo PHP_EOL . 'Step 1: Research health' . PHP_EOL;

$health = $client->request(
    'GET',
    '/api/health'
);

verifyResponse(
    'Research health',
    $health
);

echo PHP_EOL . 'Step 2: Prediction health' . PHP_EOL;

$predictionHealth = $client->request(
    'GET',
    '/api/prediction-health'
);

verifyResponse(
    'Prediction health',
    $predictionHealth
);

echo json_encode(
    $predictionHealth['data'],
    JSON_PRETTY_PRINT
) . PHP_EOL;

$startup = [
    'total_funding' => 1500000,
    'funding_rounds' => 2,
    'company_age' => 3,
    'milestones' => 4,
    'relationships' => 8,
    'distinct_people' => 6,
    'funding_amount_coverage' => 1.0,
    'prediction_date' => '2010-06-15'
];

echo PHP_EOL . 'Step 3: Feature preview' . PHP_EOL;

$preview = $client->request(
    'POST',
    '/api/validate-input',
    $startup
);

verifyResponse(
    'Feature preview',
    $preview
);

echo json_encode(
    $preview['data'],
    JSON_PRETTY_PRINT
) . PHP_EOL;

echo PHP_EOL . 'Step 4: Offline prediction' . PHP_EOL;

$startup['use_llm'] = false;

$prediction = $client->request(
    'POST',
    '/api/predict',
    $startup
);

verifyResponse(
    'Offline prediction',
    $prediction
);

echo 'Response fields:' . PHP_EOL;

foreach (array_keys($prediction['data']) as $field) {
    echo '  - ' . $field . PHP_EOL;
}

echo PHP_EOL;
echo 'PASS: PHP-to-Python integration complete.'
    . PHP_EOL;

echo 'Live LLM requested: No' . PHP_EOL;