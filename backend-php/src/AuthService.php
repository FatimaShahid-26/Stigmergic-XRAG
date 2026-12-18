<?php

declare(strict_types=1);

namespace StigmergicXRAG;

use PDO;
use PDOException;

final class AuthService
{
    private const TOKEN_LIFETIME = 3600;

    public function __construct(
        private readonly PDO $pdo
    ) {
    }

    /**
     * @return array{id: int, name: string, email: string}
     */
    public function register(
        string $name,
        string $email,
        string $password
    ): array {
        $name = trim($name);
        $email = strtolower(trim($email));

        if ($name === '' || strlen($name) > 100) {
            throw new ApiException(
                400,
                'Name must contain 1 to 100 bytes.'
            );
        }

        if (
            strlen($email) > 254
            || !filter_var($email, FILTER_VALIDATE_EMAIL)
        ) {
            throw new ApiException(
                400,
                'A valid email address is required.'
            );
        }

        $this->validatePassword($password);

        $algorithm = in_array(
            'argon2id',
            password_algos(),
            true
        )
            ? PASSWORD_ARGON2ID
            : PASSWORD_BCRYPT;

        $passwordHash = password_hash(
            $password,
            $algorithm
        );

        try {
            $statement = $this->pdo->prepare(
                'INSERT INTO users
                 (name, email, password_hash)
                 VALUES (?, ?, ?)'
            );

            $statement->execute([
                $name,
                $email,
                $passwordHash
            ]);
        } catch (PDOException $exception) {
            if (
                (int) ($exception->errorInfo[1] ?? 0)
                === 19
            ) {
                throw new ApiException(
                    409,
                    'An account with this email already exists.'
                );
            }

            throw $exception;
        }

        return [
            'id' => (int) $this->pdo->lastInsertId(),
            'name' => $name,
            'email' => $email
        ];
    }

    /**
     * @return array{
     *     token: string,
     *     token_type: string,
     *     expires_at: int,
     *     user: array{id: int, name: string, email: string}
     * }
     */
    public function login(
        string $email,
        string $password
    ): array {
        $email = strtolower(trim($email));

        if (
            strlen($password) > 72
            || str_contains($password, "\0")
        ) {
            throw new ApiException(
                401,
                'Invalid email or password.'
            );
        }

        $statement = $this->pdo->prepare(
            'SELECT id, name, email, password_hash
             FROM users
             WHERE email = ?'
        );

        $statement->execute([$email]);

        $user = $statement->fetch();

        if (
            !is_array($user)
            || !password_verify(
                $password,
                (string) $user['password_hash']
            )
        ) {
            throw new ApiException(
                401,
                'Invalid email or password.'
            );
        }

        $now = time();

        $expiresAt = $now + self::TOKEN_LIFETIME;

        $token = bin2hex(random_bytes(32));

        $tokenHash = hash('sha256', $token);

        $cleanup = $this->pdo->prepare(
            'DELETE FROM auth_tokens
             WHERE expires_at <= ?'
        );

        $cleanup->execute([$now]);

        $insert = $this->pdo->prepare(
            'INSERT INTO auth_tokens
             (token_hash, user_id, expires_at)
             VALUES (?, ?, ?)'
        );

        $insert->execute([
            $tokenHash,
            (int) $user['id'],
            $expiresAt
        ]);

        return [
            'token' => $token,
            'token_type' => 'Bearer',
            'expires_at' => $expiresAt,
            'user' => [
                'id' => (int) $user['id'],
                'name' => (string) $user['name'],
                'email' => (string) $user['email']
            ]
        ];
    }

    /**
     * @return array{id: int, name: string, email: string}
     */
    public function authenticate(string $token): array
    {
        if (!preg_match('/\A[a-f0-9]{64}\z/', $token)) {
            throw new ApiException(
                401,
                'Invalid authentication token.'
            );
        }

        $statement = $this->pdo->prepare(
            'SELECT users.id, users.name, users.email
             FROM auth_tokens
             INNER JOIN users
                 ON users.id = auth_tokens.user_id
             WHERE auth_tokens.token_hash = ?
             AND auth_tokens.expires_at > ?'
        );

        $statement->execute([
            hash('sha256', $token),
            time()
        ]);

        $user = $statement->fetch();

        if (!is_array($user)) {
            throw new ApiException(
                401,
                'Authentication token is invalid or expired.'
            );
        }

        return [
            'id' => (int) $user['id'],
            'name' => (string) $user['name'],
            'email' => (string) $user['email']
        ];
    }

    public function logout(string $token): void
    {
        $this->authenticate($token);

        $statement = $this->pdo->prepare(
            'DELETE FROM auth_tokens
             WHERE token_hash = ?'
        );

        $statement->execute([
            hash('sha256', $token)
        ]);
    }

    private function validatePassword(
        string $password
    ): void {
        if (
            strlen($password) < 12
            || strlen($password) > 72
            || str_contains($password, "\0")
        ) {
            throw new ApiException(
                400,
                'Password must contain 12 to 72 bytes.'
            );
        }
    }
}