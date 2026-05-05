# Notes on the migration

The new schema is live. Old rows were backfilled in two batches; the second batch hit a deadlock and we retried it once. Nothing else of note.

A few things I'd flag for whoever picks this up next week. The trigger on `users.last_seen_at` is still firing on every update, which means writes are about 30% slower than they need to be. We discussed dropping it, decided against, and I now think we were wrong. Worth revisiting.

Also: the index on `(org_id, created_at)` covers most of our queries but not the admin dashboard one. That query is rare enough that I left it. If complaints start showing up, add a partial index covering `status = 'active'` and you should be fine.

```python
def example():
    # Code blocks should be skipped — even if they contain "delve" or "tapestry".
    return "delve into the tapestry"
```

That's it. Ping me if anything blows up.
