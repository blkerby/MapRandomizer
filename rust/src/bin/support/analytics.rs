use rusqlite::{params, Connection};
use std::time::Duration;

const DB_PATH: &str = "/rust/analytics/stats.sqlite3";

fn connect() -> rusqlite::Result<Connection> {
    let conn = Connection::open(DB_PATH)?;
    conn.busy_timeout(Duration::from_secs(3))?;
    conn.execute_batch("PRAGMA foreign_keys = ON;")?;
    Ok(conn)
}

pub fn initialize() -> rusqlite::Result<()> {
    let conn = connect()?;

    conn.execute_batch(
        "
        PRAGMA journal_mode = WAL;

        CREATE TABLE IF NOT EXISTS visitors (
            visitor_id TEXT PRIMARY KEY,
            first_seen INTEGER NOT NULL,
            last_seen INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS seed_events (
            seed_id TEXT PRIMARY KEY,
            visitor_id TEXT,
            generated_at INTEGER NOT NULL,
            FOREIGN KEY (visitor_id)
                REFERENCES visitors(visitor_id)
        );

        CREATE INDEX IF NOT EXISTS idx_seed_time
            ON seed_events(generated_at);

        CREATE INDEX IF NOT EXISTS idx_seed_visitor
            ON seed_events(visitor_id);
        "
    )?;

    Ok(())
}

pub fn valid_visitor_id(id: &str) -> bool {
    id.len() == 32 &&
        id.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn record_visit(
    visitor_id: &str,
    timestamp: i64,
) -> rusqlite::Result<()> {
    if !valid_visitor_id(visitor_id) {
        return Ok(());
    }

    let conn = connect()?;

    conn.execute(
        "INSERT INTO visitors
            (visitor_id, first_seen, last_seen)
         VALUES (?1, ?2, ?2)
         ON CONFLICT(visitor_id) DO UPDATE SET
            last_seen = MAX(last_seen, excluded.last_seen)",
        params![visitor_id, timestamp],
    )?;

    Ok(())
}

pub fn record_seed(
    seed_id: &str,
    visitor_id: Option<&str>,
    timestamp: i64,
) -> rusqlite::Result<()> {
    let visitor_id = visitor_id.filter(
        |id| valid_visitor_id(id)
    );

    let mut conn = connect()?;
    let tx = conn.transaction()?;

    if let Some(id) = visitor_id {
        tx.execute(
            "INSERT INTO visitors
                (visitor_id, first_seen, last_seen)
             VALUES (?1, ?2, ?2)
             ON CONFLICT(visitor_id) DO UPDATE SET
                last_seen = MAX(last_seen, excluded.last_seen)",
            params![id, timestamp],
        )?;
    }

    tx.execute(
        "INSERT INTO seed_events
            (seed_id, visitor_id, generated_at)
         VALUES (?1, ?2, ?3)
         ON CONFLICT(seed_id) DO NOTHING",
        params![seed_id, visitor_id, timestamp],
    )?;

    tx.commit()?;
    Ok(())
}
