- Model searches keep named matches ahead of incidental results when space runs out.
  If shortening a named model's lists makes its guidance fit within 8,192 bytes,
  the search returns the shortened row with `trimmed: true`. Rows that still exceed
  the limit can be omitted.
