FROM php:8.4-apache AS toolchain

COPY --from=composer:2 /usr/bin/composer /usr/local/bin/composer

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git \
        unzip \
        curl \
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

ENV COMPOSER_ALLOW_SUPERUSER=1

WORKDIR /app