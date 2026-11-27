-- Initial schema for PostgresSessionManager's default table.
-- Apply with your application's migration system before serving requests.
CREATE TABLE IF NOT EXISTS "public"."sophons_sessions" (
    namespace TEXT NOT NULL,
    session_id TEXT NOT NULL,
    messages JSONB NOT NULL CHECK (jsonb_typeof(messages) = 'array'),
    revision BIGINT NOT NULL CHECK (revision > 0),
    generation UUID NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (namespace, session_id)
);
