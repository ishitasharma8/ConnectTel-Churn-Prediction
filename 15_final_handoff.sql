DROP TABLE IF EXISTS final_stage_registry;
DROP TABLE IF EXISTS final_handoff_inventory;

CREATE TABLE final_stage_registry (
    sequence INTEGER NOT NULL,
    stage_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status = 'COMPLETE'),
    evidence_path TEXT NOT NULL UNIQUE,
    evidence_sha256 TEXT NOT NULL,
    PRIMARY KEY (sequence, stage_name)
);

CREATE TABLE final_handoff_inventory (
    relative_path TEXT PRIMARY KEY,
    file_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL
);
