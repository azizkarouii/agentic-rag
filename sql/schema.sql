-- Base relationnelle : équipes, matchs et tirs (source : StatsBomb Open Data)
PRAGMA foreign_keys = ON;

CREATE TABLE equipes (
    id      INTEGER PRIMARY KEY,
    nom     TEXT NOT NULL UNIQUE          -- nom en français : 'Tunisie', 'Maroc', 'France'
);

CREATE TABLE matchs (
    id                   INTEGER PRIMARY KEY,
    competition          TEXT NOT NULL,   -- 'Coupe du monde 2022' ou 'CAN 2023'
    date                 TEXT NOT NULL,   -- AAAA-MM-JJ
    phase                TEXT NOT NULL,
    stade                TEXT,
    equipe_domicile_id   INTEGER NOT NULL REFERENCES equipes(id),
    equipe_exterieur_id  INTEGER NOT NULL REFERENCES equipes(id),
    buts_domicile        INTEGER NOT NULL,
    buts_exterieur       INTEGER NOT NULL
);

CREATE TABLE tirs (
    id              INTEGER PRIMARY KEY,
    match_id        INTEGER NOT NULL REFERENCES matchs(id),
    equipe_id       INTEGER NOT NULL REFERENCES equipes(id),
    joueur          TEXT NOT NULL,
    minute          INTEGER NOT NULL,
    xg              REAL NOT NULL CHECK (xg BETWEEN 0 AND 1),
    but             INTEGER NOT NULL CHECK (but IN (0, 1)),
    resultat        TEXT NOT NULL,        -- 'But', 'Arrêté', 'Bloqué', 'Non cadré', 'Poteau'
    type            TEXT NOT NULL,        -- 'Jeu', 'Penalty', 'Coup franc', 'Corner'
    partie_corps    TEXT NOT NULL,        -- 'Pied droit', 'Pied gauche', 'Tête', 'Autre'
    sous_pression   INTEGER NOT NULL CHECK (sous_pression IN (0, 1)),
    x               REAL NOT NULL,        -- 0 à 120, but adverse en x = 120
    y               REAL NOT NULL         -- 0 à 80, axe du but en y = 40
);

-- Vue : une ligne par équipe et par match, sans distinguer domicile et extérieur
CREATE VIEW resultats_equipe AS
SELECT m.id AS match_id, m.competition, m.date, m.phase, e.nom AS equipe, a.nom AS adversaire,
       CASE WHEN e.id = m.equipe_domicile_id THEN m.buts_domicile ELSE m.buts_exterieur END AS buts_pour,
       CASE WHEN e.id = m.equipe_domicile_id THEN m.buts_exterieur ELSE m.buts_domicile END AS buts_contre
FROM matchs m
JOIN equipes e ON e.id IN (m.equipe_domicile_id, m.equipe_exterieur_id)
JOIN equipes a ON a.id IN (m.equipe_domicile_id, m.equipe_exterieur_id) AND a.id <> e.id;

CREATE INDEX idx_tirs_match  ON tirs(match_id);
CREATE INDEX idx_tirs_equipe ON tirs(equipe_id);
CREATE INDEX idx_tirs_joueur ON tirs(joueur);
