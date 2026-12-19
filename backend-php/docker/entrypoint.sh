#!/bin/sh

set -eu

echo "Initializing Stigmergic-XRAG PHP backend..."

mkdir -p /app/storage

chown www-data:www-data /app/storage

runuser -u www-data -- php /app/bin/init-db.php

echo "Database initialization complete."

echo "Starting Apache..."

exec docker-php-entrypoint "$@"