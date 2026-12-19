# ============================================================
# Stage 1: Shared PHP runtime
# ============================================================

FROM php:8.4-apache AS runtime-base

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libsqlite3-dev \
        libcurl4-openssl-dev \
        libxml2-dev \
        libonig-dev \
    && for extension in pdo_sqlite curl mbstring dom xml xmlwriter; do \
        if ! php -r "exit(extension_loaded('$extension') ? 0 : 1);"; then \
            docker-php-ext-install "$extension"; \
        fi; \
    done \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app


# ============================================================
# Stage 2: Development and CI toolchain
# ============================================================

FROM runtime-base AS toolchain

COPY --from=composer:2 \
    /usr/bin/composer \
    /usr/local/bin/composer

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git \
        unzip \
        curl \
    && rm -rf /var/lib/apt/lists/*

ENV COMPOSER_ALLOW_SUPERUSER=1


# ============================================================
# Stage 3: Production dependencies
# ============================================================

FROM toolchain AS dependencies

COPY composer.json composer.lock ./

COPY src/ ./src/

RUN composer install \
    --no-dev \
    --no-interaction \
    --prefer-dist \
    --no-progress \
    --optimize-autoloader


# ============================================================
# Stage 4: Production application
# ============================================================

FROM runtime-base AS production

WORKDIR /app

COPY composer.json composer.lock ./

COPY src/ ./src/
COPY public/ ./public/
COPY bin/ ./bin/
COPY database/ ./database/

COPY --from=dependencies \
    /app/vendor \
    /app/vendor

COPY docker/apache.conf \
    /etc/apache2/sites-available/000-default.conf

COPY docker/entrypoint.sh \
    /usr/local/bin/xrag-entrypoint

RUN mkdir -p /app/storage \
    && chown www-data:www-data /app/storage \
    && sed -i 's/\r$//' /usr/local/bin/xrag-entrypoint \
    && chmod +x /usr/local/bin/xrag-entrypoint

ENV XRAG_DB_PATH=/app/storage/xrag.sqlite

EXPOSE 80

ENTRYPOINT ["/usr/local/bin/xrag-entrypoint"]

CMD ["apache2-foreground"]