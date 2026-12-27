- Searching for a model by name returns its curated row even when the row is over the 8,192-byte
  knowledge ceiling. The row's longest lists are shortened and it carries `trimmed: true`; before,
  the whole row was dropped and the search came back with no guidance.
