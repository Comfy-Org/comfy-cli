- Comfy Cloud catalog requests now include the caller's imported models, so
  catalog-driven widget enumeration and validation can use those model names.
  Cloud catalog caches are versioned past the narrower response and isolated by
  project and selected credential; local `/object_info` requests are unchanged.
