# Changelog

## Unreleased

- Add an opt-in `--region WEST,SOUTH,EAST,NORTH` option to `rts anomalies` (and `region` on `AnomalyRun`) that checks inputs and outputs for every cell of a quarter-degree rectangle instead of the global grid. Runs without it still require the full 1440 by 721 grid, and the weighted-score and later stages still require global anomalies.
- Assign storm names by birth date and birth ordering key, with the next unused
  name position stored in tracking checkpoints.
- Generate permanent storm IDs from the birth date and first occupied cell on
  the fixed 0.25° grid, independent of polygon text and ring order.
- Resolve equal overlaps by birth date and daily footprint ordering.
- Require complete daily native-cell coverage when preparing footprint ordering.
- Pin Shapely to 2.2.0 and accept GEOS 3.13.1 or 3.14.1 for footprint ordering. Outputs were compared against Shapely 2.1.2 and are byte-identical.
- Store `birth_cell_id`, `order_digest`, `birth_order_digest` and the next unused
  name position in checkpoints.
- Generate names from the packaged library and seed, independently of the bundled
  storm catalog.
- Use the full README as the package description on PyPI.
