// Neo4j import + visualization for Problem 1
// Copy outputs/centrality_scores.csv and outputs/edges.csv into the
// database's "import" folder first (Neo4j Desktop: ... > Open folder > Import).

// 1. Unique user names
CREATE CONSTRAINT FOR (u:User) REQUIRE u.name IS UNIQUE;

// 2. Users with centrality scores
LOAD CSV WITH HEADERS FROM 'file:///centrality_scores.csv' AS row
MERGE (u:User {name: row.user})
SET u.in_degree   = toFloat(row.in_degree),
    u.betweenness = toFloat(row.betweenness),
    u.pagerank    = toFloat(row.pagerank);

// 3. MENTIONS relationships (run in Neo4j Browser; expect 72,711 created)
:auto LOAD CSV WITH HEADERS FROM 'file:///edges.csv' AS row
CALL {
  WITH row
  MATCH (a:User {name: row.source}), (b:User {name: row.target})
  MERGE (a)-[:MENTIONS {weight: toInteger(row.weight)}]->(b)
} IN TRANSACTIONS OF 5000 ROWS;

// 4. Visualization: top 10 PageRank users + their 30 strongest mentioners
MATCH (u:User) WITH u ORDER BY u.pagerank DESC LIMIT 10
MATCH (a:User)-[r:MENTIONS]->(u)
WITH u, a, r ORDER BY r.weight DESC
WITH u, collect([a, r])[0..30] AS pairs
UNWIND pairs AS p
RETURN u, p[0] AS a, p[1] AS r;
