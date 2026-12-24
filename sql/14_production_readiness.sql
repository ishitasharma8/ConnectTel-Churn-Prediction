DROP TABLE IF EXISTS production_readiness_checks;
DROP TABLE IF EXISTS production_artifact_inventory;
DROP TABLE IF EXISTS monitoring_numeric_baseline;
DROP TABLE IF EXISTS monitoring_categorical_baseline;

CREATE TABLE production_readiness_checks (
    check_name TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('PASS', 'FAIL')),
    blocking INTEGER NOT NULL CHECK (blocking IN (0, 1))
);

CREATE TABLE production_artifact_inventory (
    artifact_name TEXT PRIMARY KEY,
    relative_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    validation_status TEXT NOT NULL
);

CREATE TABLE monitoring_numeric_baseline (
    feature TEXT PRIMARY KEY,
    reference_rows INTEGER NOT NULL,
    missing_rate REAL NOT NULL,
    mean REAL,
    standard_deviation REAL,
    minimum REAL,
    q05 REAL,
    q25 REAL,
    median REAL,
    q75 REAL,
    q95 REAL,
    maximum REAL
);

CREATE TABLE monitoring_categorical_baseline (
    feature TEXT NOT NULL,
    category TEXT NOT NULL,
    reference_count INTEGER NOT NULL,
    reference_proportion REAL NOT NULL,
    PRIMARY KEY (feature, category)
);
